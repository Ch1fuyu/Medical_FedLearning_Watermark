import copy
import os
import sys
import time
from datetime import datetime
import logging
import gc

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config.globals import set_seed
from models.alexnet import AlexNet
from models.resnet import resnet18
from utils.args import parser_args
from utils.base import Experiment
from utils.dataset import get_data, DatasetSplit
from utils.trainer_private import TrainerPrivate, TesterPrivate
from utils.trainer_private_enhanced import TrainerPrivateEnhanced
from utils.autoencoder_finetuner import AutoencoderFinetuner, finetune_autoencoder_encoder
from utils.rng_utils import isolated_rng
import pandas as pd

set_seed()


def _to_float_or_none(value):
    """安全地把统计量转成 float；None / NaN 保持为 None（写入 Excel 为空单元格）。"""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(f) or np.isinf(f):
        return None
    return f


# 配置 logging
args = parser_args()
log_file_name = args.log_file

# 检查日志文件行数，如果超过阈值则备份并创建新的
MAX_LOG_LINES = 10000
if os.path.exists(log_file_name):
    with open(log_file_name, 'r', encoding='utf-8') as f:
        line_count = sum(1 for _ in f)
    if line_count > MAX_LOG_LINES:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_name = log_file_name.replace('.logs', f'_{timestamp}.logs')
        os.rename(log_file_name, backup_name)
        backup_done = True
    else:
        backup_done = False
else:
    backup_done = False

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H-%M-%S',  # 日期格式
    handlers=[
        logging.StreamHandler(sys.stdout),  # 输出到控制台
        logging.FileHandler(log_file_name, mode='a', encoding='utf-8')  # 追加模式
    ],
    # force=True：utils.args.parser_args() 在本行之前可能已经触发过一次
    # 隐式的 basicConfig()（logging.info 在无 handler 时自动执行，装的是
    # stderr + WARNING 级别）。不加 force 时本配置会被静默忽略，
    # 导致所有 INFO 日志消失（控制台只剩 print/tqdm 的内容）。
    force=True,
)

# 备份后立即记录信息
if backup_done:
    logging.info(f"日志文件过大 ({line_count}行)，已备份至 {backup_name}")
    # 立即刷新缓冲区，确保备份信息写入文件
    for h in logging.root.handlers:
        h.flush()


class FederatedLearningOnChestMNIST(Experiment):
    def __init__(self, args):
        super().__init__(args)
        
        self.random_positions = None
        self.args = args
        self.dp = args.dp
        self.sigma = args.sigma
        self.key_matrix_dir = getattr(args, 'key_matrix_dir', './save/key_matrix')
        
        logging.info('--------------------------------Start--------------------------------------')
        logging.info(args)
        logging.info('==> Preparing data...')
        
        # 数据集配置
        self.num_classes = args.num_classes
        self.in_channels = args.in_channels
            
        # 确保数据根目录存在以避免Windows权限/路径问题
        os.makedirs(self.data_root, exist_ok=True)

        self.train_set, self.test_set, self.dict_users = get_data(dataset_name=self.dataset,
                                                                  data_root=self.data_root,
                                                                  iid=self.iid,
                                                                  client_num=self.client_num,
                                                                  )
        logging.info('==> Training model...')
        self.logs = {'best_train_acc': -np.inf, 'best_train_loss': -np.inf,
                     'val_acc': [], 'val_loss': [],
                     'best_model_acc': -np.inf, 'best_model_loss': -np.inf,
                     'best_model_auc': -np.inf,
                     'best_model': [],
                     'local_loss': [],
                     # 独立跟踪历史最高指标
                     'highest_acc_ever': -np.inf,     # 历史最高准确率（纯准确率）
                     'highest_auc_ever': -np.inf,     # 历史最高AUC（纯AUC）
                     'acc_when_highest_auc': -np.inf, # 达到历史最高AUC时的准确率
                     'auc_when_highest_acc': -np.inf, # 达到历史最高准确率时的AUC
                     }

        self.construct_model()
        self.w_t = copy.deepcopy(self.model.state_dict())

        # ========== 服务器端权威模型（与下发模型完全分离） ==========
        # server_authoritative_model: 仅保存在服务器端，带有所有客户端的完整水印
        #   （每个水印位置 P_k 均为该客户端的 encoder 权威值）。
        #   用途：训练结束后/训练中用于水印鲁棒性检测、存活分析、权威性验证等。
        #   它**不会**下发给任何客户端。
        #
        # w_t: 联邦学习中实际参与训练与下发的全局模型。
        #   其水印区域 P_k 保持纯 FedAvg 结果（每轮变动），
        #   只有在生成定制模型 M_k 时才把客户端 k 自己的 P_k 覆盖为权威值。
        #
        # 两者是**不同的对象**：服务器端权威模型满足「完整水印」，
        # 下发模型满足「客户端之间可区分」，从而同时支持
        # 「训练后偏差检测」与「训练前泄漏追踪」两个指标。
        self.server_authoritative_model = None

        # 根据参数选择水印模式
        self.random_positions = {}
        # 设置密钥矩阵目录
        self.args.key_matrix_dir = self.key_matrix_dir
        self.args.use_key_matrix = True
        
        # ========== 模型追踪功能初始化 ==========
        # 用于存储每轮下发给各客户端的"定制模型"
        self.customized_models = {}  # {client_id: model_state_dict}
        # 用于记录每次泄漏事件
        self.leakage_records = []  # [{round, leaked_client, model_params}]
        # 用于记录追踪结果
        self.trace_results = []  # [{round, actual_leaked, detected_leaked, similarity_rankings}]
        # 用于存储用于追踪的基准值（其他客户端水印区域的聚合结果）
        self.watermark_baseline = {}  # {client_id: aggregated_watermark_params}

        # ========== 抗合谋检测（见证点）功能初始化 ==========
        # 记录每次合谋归因的结果
        # [{round, actual_colluders, detected_colluders, is_correct, estimated_size, ...}]
        self.collusion_detection_results = []
        
        # ========== 水印偏差检测功能初始化 ==========
        # 用于记录每次水印偏差检测的结果
        self.watermark_detection_results = []  # [{round, client_assessments, detected_malicious, ...}]
        # 统计所有检测的偏差值（用于确定阈值）
        self.all_detection_deviations = []  # [[deviation, ...], ...] 每轮一个列表
        # 用于记录当前轮次的恶意客户端（模拟泄漏）
        self.current_malicious_client = None  # int or None
        
        # 根据watermark_mode参数选择trainer
        if self.args.watermark_mode == 'enhanced':
            logging.info('==> 使用增强水印系统（密钥矩阵 + 自编码器）')
            self.trainer = TrainerPrivateEnhanced(self.model, self.device, self.dp, self.sigma, self.args)
            
            # 初始化自编码器微调器
            self.autoencoder_finetuner = AutoencoderFinetuner(self.device)
            logging.info('==> 自编码器微调器已初始化')
        else:
            logging.info('==> 使用普通水印系统')
            self.trainer = TrainerPrivate(self.model, self.device, self.dp, self.sigma, self.random_positions, self.args)
            self.autoencoder_finetuner = None
            
        self.tester = TesterPrivate(self.model, self.device, args=self.args)

        # ========== ΔPCC 侵权评估 (合谋场景) ==========
        # 与 grad_redu_exact_detect 分支同一标尺: 衡量攻击对水印完整性的
        # 破坏程度, 而非仅仅"归因对不对"。
        self._delta_pcc_evaluator = None
        self._delta_pcc_enabled = not getattr(args, 'no_delta_pcc', False)
        if self._delta_pcc_enabled:
            logging.info('[ΔPCC] 已启用 (合谋场景)')
        else:
            logging.info('[ΔPCC] 已通过 --no_delta_pcc 关闭')

        self._log_leak_mode_summary()

    def _log_leak_mode_summary(self):
        """打印泄漏/追踪模式的配置摘要。

        单客户端泄漏与合谋泄漏是两种互斥的威胁模型，混跑会让日志
        和指标含义混乱，所以启动时明确打印当前生效的模式。
        """
        single_disabled = self._single_client_leak_disabled()
        collusion_on = bool(getattr(self.args, 'enable_collusion_detection', False))
        tracing_on = bool(getattr(self.args, 'enable_source_tracing', True))

        if single_disabled:
            mode = '仅合谋泄漏（单客户端泄漏已关闭）'
        elif collusion_on:
            mode = '合谋泄漏 + 单客户端泄漏（混合）'
        else:
            mode = '单客户端泄漏追踪' if tracing_on else '无泄漏仿真'

        logging.info('=' * 60)
        logging.info(f'==> 泄漏评测模式: {mode}')
        logging.info(f'    单客户端泄漏仿真: {"关闭" if single_disabled else "开启"}'
                     f' | 泄漏源追踪: {"开启" if tracing_on else "关闭"}'
                     f' | 合谋检测: {"开启" if collusion_on else "关闭"}')
        if collusion_on:
            logging.info(f'    合谋规模 K={getattr(self.args, "collusion_size", 2)}'
                         f' | 阶段={getattr(self.args, "collusion_leak_stage", "?")}'
                         f' | 攻击=纯参数平均')
            spec = getattr(self.args, 'collusion_spec', None)
            if spec is not None:
                cap = spec.search_cap
                logging.info(f'    抗合谋规格: client_num={spec.client_num}'
                             f' | model_name={spec.model_name}'
                             f' | design_K={spec.design_K}'
                             f' | 搜索上限={cap if cap is not None else "自适应"}')
        logging.info(f'    密钥矩阵: {getattr(self.args, "key_matrix_path", "?")}')
        logging.info('=' * 60)

    def construct_model(self):
        if self.model_name == 'resnet':
            model = resnet18(num_classes=self.num_classes, in_channels=self.in_channels, input_size=self.args.input_size)
        else:
            dropout_rate = getattr(self.args, 'dropout_rate', 0.5)
            model = AlexNet(self.in_channels, self.num_classes, input_size=self.args.input_size, dropout_rate=dropout_rate)
        self.model = model.to(self.device)

    def _cleanup_memory(self):
        """清理内存和GPU缓存"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    def _optimize_model_storage(self, model_state, watermark_only=None, compress=None):
        """
        优化模型状态存储，减少内存和磁盘占用

        优化策略：
        1. watermark_only=True: 只保存水印区域的参数（非水印区域对检测无意义）
        2. compress=True: 使用 float16 压缩（精度损失可接受）

        watermark_only / compress 默认为 None，表示读取 args 中的配置：
        - args.save_full_weights (默认 True): 保存**完整模型权重**，
          剪枝 / 微调攻击等下游实验需要完整权重才能 load_state_dict 加载模型；
          水印元信息可由完整权重按位置反推
          （见 _extract_client_watermark 的优先级2分支），不会丢失。
        - args.compress_model (默认 False): 不做 float16 压缩，
          剪枝攻击依赖精确的 0/非0 判定，半精度会引入数值误差。

        Args:
            model_state: 模型参数字典
            watermark_only: 是否只保存水印区域参数；None 表示读取 args 配置
            compress: 是否使用 float16 压缩；None 表示读取 args 配置

        Returns:
            optimized_state: 优化后的字典
        """
        if watermark_only is None:
            watermark_only = not getattr(self.args, 'save_full_weights', True)
        if compress is None:
            compress = getattr(self.args, 'compress_model', False)

        optimized_state = {}

        if watermark_only:
            # ========== 策略1：只保存水印区域参数 ==========
            # 对于后验泄露检测，只需要水印区域的参数
            try:
                from utils.key_matrix_utils import KeyMatrixManager
                key_manager = KeyMatrixManager(self.args.key_matrix_path, args=self.args)

                # 构建偏移映射
                offset_map, _ = self._build_param_offset_map(model_state)

                # 按客户端独立提取水印值（关键：保持客户端特定信息）
                client_watermark_values = {}  # {client_id: [values]}
                all_values = []  # 全局水印值（用于兼容旧格式）

                for client_id in range(self.client_num):
                    positions = key_manager.load_positions(client_id)
                    client_values = []
                    for param_name, global_idx in positions:
                        local_idx, actual_param_name = self._convert_global_to_local_idx(
                            global_idx, param_name, model_state, offset_map
                        )
                        if actual_param_name and local_idx is not None:
                            if actual_param_name in model_state:
                                param_flat = model_state[actual_param_name].view(-1)
                                if local_idx < param_flat.numel():
                                    value = param_flat[local_idx].item()
                                    if compress:
                                        value = float(torch.tensor(value).half().item())
                                    client_values.append(value)
                    client_watermark_values[client_id] = client_values
                    all_values.extend(client_values)

                optimized_state['_watermark_only'] = True
                optimized_state['_watermark_count'] = len(all_values)
                optimized_state['watermark_values'] = all_values  # 兼容旧格式
                optimized_state['client_watermark_values'] = client_watermark_values  # 新格式：客户端特定

            except Exception as e:
                logging.warning(f"[存储优化] 水印区域提取失败，使用完整模型存储: {e}")
                # 回退到完整模型存储
                for key, value in model_state.items():
                    optimized_state[key] = value.detach().cpu()
        else:
            # ========== 策略2：完整模型存储（可选压缩）==========
            for key, value in model_state.items():
                tensor = value.detach().cpu()
                if compress:
                    tensor = tensor.half()  # float32 → float16
                optimized_state[key] = tensor

        return optimized_state

    def _restore_model_from_optimized(self, optimized_state, base_model_state):
        """
        从优化后的存储恢复模型状态

        Args:
            optimized_state: 优化后的字典
            base_model_state: 基础模型状态（用于填充非水印区域）

        Returns:
            model_state: 恢复后的模型状态字典
        """
        if optimized_state.get('_watermark_only', False):
            # 从水印值恢复
            try:
                from utils.key_matrix_utils import KeyMatrixManager
                key_manager = KeyMatrixManager(self.args.key_matrix_path, args=self.args)

                # 获取所有客户端的水印位置
                all_positions = []
                for client_id in range(self.client_num):
                    positions = key_manager.load_positions(client_id)
                    all_positions.extend(positions)
                all_positions = list(set(all_positions))

                # 从 base_model_state 复制完整模型
                model_state = {}
                for key, value in base_model_state.items():
                    model_state[key] = value.clone()

                # 填充水印值
                offset_map, _ = self._build_param_offset_map(model_state)
                watermark_values = optimized_state['watermark_values']
                wm_idx = 0

                for param_name, global_idx in all_positions:
                    if wm_idx >= len(watermark_values):
                        break
                    local_idx, actual_param_name = self._convert_global_to_local_idx(
                        global_idx, param_name, model_state, offset_map
                    )
                    if actual_param_name and local_idx is not None:
                        if actual_param_name in model_state:
                            param_flat = model_state[actual_param_name].view(-1)
                            if local_idx < param_flat.numel():
                                param_flat[local_idx] = watermark_values[wm_idx]
                                wm_idx += 1

                return model_state

            except Exception as e:
                logging.warning(f"[存储恢复] 恢复失败: {e}")
                return base_model_state
        else:
            # 完整模型，直接返回
            return optimized_state

    def training(self):
        start = time.time()
        # these dataloader would only be used in calculating accuracy and loss
        train_ldr = DataLoader(self.train_set, batch_size=self.batch_size, shuffle=False, num_workers=0, pin_memory=False)
        val_ldr = DataLoader(self.test_set, batch_size=self.batch_size * 2, shuffle=False, num_workers=0, pin_memory=False)

        local_train_loader = []

        for i in range(self.client_num):
            local_train_ldr = DataLoader(DatasetSplit(self.train_set, self.dict_users[i]),
                                         batch_size=self.batch_size,
                                         shuffle=True, num_workers=0, pin_memory=False)
            local_train_loader.append(local_train_ldr)

        idxs_users = []

        # 决定模型选择依据：ChestMNIST 按 AUC，其他（如 CIFAR-10/100）按准确率
        dataset_key = (self.dataset or '').lower()
        select_by_auc = (dataset_key == 'chestmnist')

        # 早停配置
        use_early_stopping = self.args.patience > 0
        early_stop_counter = 0
        best_val_acc = -np.inf
        best_val_auc = -np.inf

        # 统计记录
        stats_rows = []

        for epoch in range(self.epochs): # 均匀采样，frac 默认为 1，即每轮中全体客户端参与训练
            # 均匀采样
            self.m = max(int(self.frac * self.client_num), 1)
            idxs_users = np.random.choice(range(self.client_num), self.m, replace=False)

            logging.info('Epoch: %d / %d' % (epoch + 1, self.epochs))
            
            # ========== 第一步：下发前生成定制模型 ==========
            # 基于上一轮聚合模型 w_t 生成每个客户端的独特模型
            self.customized_models = self._generate_all_customized_models(
                self.w_t, idxs_users, epoch
            )
            
            # ========== 第二步：下发前泄漏模拟 ==========
            # 只有启用泄漏源追踪时才执行泄漏模拟
            # 注意：--disable_single_client_leak 会完全关闭单客户端泄漏，
            #      此时只保留合谋泄漏（抗合谋水印的评测场景）。
            leak_info = None
            if (getattr(self.args, 'enable_source_tracing', True)
                    and not self._single_client_leak_disabled()):
                leak_info = self._simulate_pre_training_leakage(epoch, idxs_users)

            # ========== 第三步：模型泄漏追踪 ==========
            if leak_info is not None:
                actual_leaker = leak_info['leaked_client']
                attack_mode = leak_info.get('attack_mode', 'none')

                if attack_mode == 'gaussian_noise' and 'attacked_models' in leak_info:
                    # 三种噪声等级分别追踪
                    attack_results = {}
                    for level, attacked_model in leak_info['attacked_models'].items():
                        similarity_rankings, detected_leaker = self._track_model_leakage(
                            attacked_model, idxs_users
                        )
                        attack_results[level] = {
                            'detected_leaker': detected_leaker,
                            'similarity_rankings': similarity_rankings,
                            'is_correct': (actual_leaker == detected_leaker)
                        }

                        # 精简日志：每个噪声等级只输出 Top-1 + 实际泄漏者，避免冗长
                        actual_sim = next((sim for c, sim in similarity_rankings if c == actual_leaker), 0.0)
                        detected_sim = similarity_rankings[0][1] if similarity_rankings else 0.0
                        status = '✓' if attack_results[level]['is_correct'] else '✗'
                        logging.info(
                            f"[追踪] 轮次{epoch + 1} 等级{level} | "
                            f"实际C{actual_leaker}(sim={actual_sim:.4f}) | "
                            f"检测C{detected_leaker}(sim={detected_sim:.4f}) {status}"
                        )

                    # 记录汇总结果（使用等级2的结果作为主要判断）
                    primary_result = attack_results.get(2, attack_results.get(1, {}))
                    trace_result = {
                        'round': epoch + 1,
                        'actual_leaked_client': actual_leaker,
                        'detected_leaked_client': primary_result.get('detected_leaker'),
                        'is_correct': primary_result.get('is_correct', False),
                        'similarity_rankings': primary_result.get('similarity_rankings', []),
                        'attack_results': attack_results
                    }
                    self.trace_results.append(trace_result)
                else:
                    # 无攻击模式，使用原始模型追踪
                    leaked_model_state = leak_info['model_params']
                    similarity_rankings, detected_leaker = self._track_model_leakage(
                        leaked_model_state, idxs_users
                    )

                    trace_result = {
                        'round': epoch + 1,
                        'actual_leaked_client': actual_leaker,
                        'detected_leaked_client': detected_leaker,
                        'is_correct': (actual_leaker == detected_leaker),
                        'similarity_rankings': similarity_rankings
                    }
                    self.trace_results.append(trace_result)

                    logging.info(f"[追踪结果] 轮次 {epoch + 1}")
                    logging.info(f"  实际泄漏者: 客户端 {actual_leaker}")
                    logging.info(f"  检测结果: 客户端 {detected_leaker}")
                    logging.info(f"  追踪正确性: {'✓ 正确' if trace_result['is_correct'] else '✗ 错误'}")
                    logging.info(f"  相似度排名:")
                    for rank, (cid, sim) in enumerate(similarity_rankings[:5], 1):
                        marker = " <-- 检测" if cid == detected_leaker else ""
                        actual_marker = " (实际泄漏者)" if cid == actual_leaker else ""
                        logging.info(f"    {rank}. 客户端 {cid}: 相似度 = {sim:.6f}{marker}{actual_marker}")
            
            # ========== 第四步：本地训练（使用下发的定制模型） ==========
            local_ws, local_losses = [], []

            # 重置本轮 capping 统计（用于 Excel 运行时诊断）
            if hasattr(self.trainer, 'multi_loss') and hasattr(self.trainer.multi_loss, 'reset_epoch_cap_stats'):
                self.trainer.multi_loss.reset_epoch_cap_stats()

            # 确定本轮的恶意客户端（用于模拟泄漏）
            # 注意：--disable_single_client_leak 会关闭单客户端泄漏，
            #      因此不选取恶意客户端（也不会有梯度缩放的特殊处理）。
            if self._single_client_leak_disabled():
                self.current_malicious_client = None
            else:
                self.current_malicious_client = self._get_current_malicious_client(
                    epoch, idxs_users)
                if self.current_malicious_client is not None:
                    logging.info(f"[本地训练] 第 {epoch + 1} 轮恶意客户端: {self.current_malicious_client}")
            
            for i, idx in enumerate(tqdm(idxs_users, desc='Progress: %d / %d' % (epoch + 1, self.epochs))):
                # 使用下发给该客户端的定制模型作为起点
                self.model.load_state_dict(self.customized_models[idx])

                # 判断是否为恶意客户端（跳过梯度缩放）
                skip_gradient_scaling = (idx == self.current_malicious_client)
                
                # 统一调用：始终传入 current_epoch/total_epochs；
                # 普通 Trainer 会通过 **kwargs 忽略
                local_w, local_loss, local_acc = self.trainer.local_update(
                    dataloader=local_train_loader[idx], 
                    local_ep=self.local_ep, 
                    lr=self.lr, 
                    client_id=idx,
                    current_epoch=epoch,
                    total_epochs=self.epochs,
                    skip_gradient_scaling=skip_gradient_scaling
                )

                local_ws.append(copy.deepcopy(local_w))
                local_losses.append(local_loss)
                
                # 清理临时变量，释放内存
                del local_w, local_loss, local_acc
            
            # ========== 第四步半：训练后泄露模拟 + 水印偏差检测（每leak_interval轮执行一次） ==========
            if self.args.leak_interval > 0 and (epoch + 1) % self.args.leak_interval == 0:
                # 首先模拟训练后的泄露（从local_ws中获取训练后的模型）
                # 注意：--disable_single_client_leak 会关闭单客户端泄漏，
                #      此时 post_train_leak_info 为 None，水印偏差检测退化为
                #      "无泄漏"场景（不产生误报）。
                if self._single_client_leak_disabled():
                    post_train_leak_info = None
                else:
                    post_train_leak_info = self._simulate_post_training_leakage(
                        epoch, idxs_users, local_ws
                    )
                # 执行水印相似度检测（对比训练后的模型）
                detection_result = self._watermark_deviation_detection(
                    local_ws, idxs_users, current_round=epoch + 1,
                    post_train_leak_info=post_train_leak_info
                )
                if detection_result is not None:
                    self.watermark_detection_results.append(detection_result)

                # 抗合谋：模拟 K 个客户端合谋发布参数平均值，并做见证点归因
                # --collusion_sizes "2,3" 时同一轮内对各规模分别抽样、分别归因，
                # 因此 K=2/3 共享同一次联邦训练轨迹，无需各跑一遍。
                if getattr(self.args, 'enable_collusion_detection', False):
                    for _K in getattr(self.args, 'collusion_eval_sizes',
                                     [getattr(self.args, 'collusion_size', 2)]):
                        collusion_info = self._simulate_collusion_leakage(
                            epoch, idxs_users, local_ws,
                            local_train_loader=local_train_loader,
                            K=_K
                        )
                        if collusion_info is not None:
                            self._detect_collusion_leakage(collusion_info, idxs_users)

            # ========== 聚合前：计算参与训练的客户端的权重（相对于总数据集） ==========
            client_weights = []
            for idx in idxs_users:
                client_weight = len(DatasetSplit(self.train_set, self.dict_users[idx])) / len(self.train_set)
                client_weights.append(client_weight)

            # ========== 第五步：聚合更新全局模型 ==========
            watermark_baseline = self._fed_avg(local_ws, client_weights, idxs_users)

            # 加载聚合后的权重并确保模型处于正确状态
            self.model.load_state_dict(self.w_t)
            self.model.train()  # 确保模型处于训练状态
            
            # 清理优化器状态，避免梯度累积
            if hasattr(self.trainer, 'optimizer') and self.trainer.optimizer is not None:
                self.trainer.optimizer.zero_grad()

            # 评估
            train_metrics = self.trainer.test(train_ldr)
            val_metrics = self.trainer.test(val_ldr)

            # (loss, acc_label, auc, acc_sample)
            loss_train_mean, acc_train_label_mean, auc_train, acc_train_sample_mean = train_metrics
            loss_val_mean, acc_val_label_mean, auc_val, acc_val_sample_mean = val_metrics

            # 创建本轮记录行
            stats_row = {
                'round': epoch + 1,
                'lr': self.lr,
                # 记录当前生效的梯度比例阈值，便于跨实验对照
                'wm_grad_target_ratio': float(getattr(self.args, 'watermark_grad_target_ratio', 0.3)),
            }

            self.logs['val_acc'].append(acc_val_label_mean)
            self.logs['val_loss'].append(loss_val_mean)
            self.logs['local_loss'].append(np.mean(local_losses))

            # 更新历史最高值跟踪
            if self.logs['highest_acc_ever'] < acc_val_label_mean:
                self.logs['highest_acc_ever'] = acc_val_label_mean
                self.logs['auc_when_highest_acc'] = auc_val
                
            if self.logs['highest_auc_ever'] < auc_val:
                self.logs['highest_auc_ever'] = auc_val
                self.logs['acc_when_highest_auc'] = acc_val_label_mean

            # 模型选择标准：ChestMNIST 按 AUC；否则按准确率
            #
            # 保存内容：使用**当前 FedAvg 聚合模型**（self.model）。
            # 该模型与本轮评估（train/val metrics）所用的权重完全一致，
            # 因此落盘模型的文件名 AUC/ACC 与下游攻击脚本加载后复算的结果一致。
            save_state = self.model.state_dict()

            if select_by_auc:
                if self.logs['best_model_auc'] < auc_val:
                    self.logs['best_model_acc'] = acc_val_label_mean
                    self.logs['best_model_loss'] = loss_val_mean
                    self.logs['best_model_auc'] = auc_val
                    # 优化模型存储，减少内存占用
                    optimized_state = self._optimize_model_storage(save_state)
                    self.logs['best_model'] = [optimized_state]
                    logging.info(f'🌟 最佳模型已保存! AUC↑{auc_val:.4f}')
            else:
                if self.logs['best_model_acc'] < acc_val_label_mean:
                    self.logs['best_model_acc'] = acc_val_label_mean
                    self.logs['best_model_loss'] = loss_val_mean
                    self.logs['best_model_auc'] = auc_val
                    optimized_state = self._optimize_model_storage(save_state)
                    self.logs['best_model'] = [optimized_state]
                    logging.info(f'🌟 最佳模型已保存! ACC↑{acc_val_label_mean:.4f}')

            if self.logs['best_train_acc'] < acc_train_label_mean:
                self.logs['best_train_acc'] = acc_train_label_mean
                self.logs['best_train_loss'] = loss_train_mean

            # 合并训练和验证指标到一行
            logging.info(
                f"轮次{epoch+1} | Train Loss:{loss_train_mean:.4f} Acc:{acc_train_label_mean:.4f} AUC:{auc_train:.4f} | "
                f"Val Loss:{loss_val_mean:.4f} Acc:{acc_val_label_mean:.4f} AUC:{auc_val:.4f} | "
                f"Best Acc:{self.logs['highest_acc_ever']:.4f} Best AUC:{self.logs['highest_auc_ever']:.4f}")
            
            # MultiLoss统计信息
            if hasattr(self.trainer, 'multi_loss'):
                stats = self.trainer.multi_loss.get_stats()
                logging.info(f"MultiLoss - GM:{stats['prevGM']:.6f} GH:{stats['prevGH']:.6f} Ratio:{stats['prevRatio']:.6f}")
                # capping 运行时诊断（受 watermark_grad_target_ratio 直接影响）
                cap_rate = stats.get('cap_trigger_rate')
                if cap_rate is not None:
                    logging.info(
                        f"  [Capping] 目标比例:{getattr(self.args, 'watermark_grad_target_ratio', 0.3):.3f} | "
                        f"触发率:{cap_rate:.2%} | 缩放系数:{stats.get('cap_scale_mean', 1.0):.4f} | "
                        f"梯度比例:{stats.get('wm_ratio_mean', 0.0):.4f} -> {stats.get('wm_ratio_after_cap_mean', 0.0):.4f}"
                    )
                else:
                    logging.info('  [Capping] 本轮未进入对比正则化分支（第 1 轮仅主任务训练），无 capping 数据')
            
            # 更新评估指标到记录行
            stats_row.update({
                'train_loss': float(loss_train_mean),
                'val_loss': float(loss_val_mean),
                'train_acc_label': float(acc_train_label_mean),
                'train_auc': float(auc_train),
                'val_acc_label': float(acc_val_label_mean),
                'val_auc': float(auc_val),
                'best_val_acc_so_far': float(self.logs['highest_acc_ever']),
                'best_val_auc_so_far': float(self.logs['highest_auc_ever']),
                'train_acc_sample': float(acc_train_sample_mean),
                'val_acc_sample': float(acc_val_sample_mean),
            })
            
            # 早停检查：patience > 0 时启用
            if use_early_stopping:
                if select_by_auc:
                    if auc_val > best_val_auc:
                        best_val_auc = auc_val
                        early_stop_counter = 0
                    else:
                        early_stop_counter += 1
                        if early_stop_counter >= self.args.patience:
                            logging.info(f'Early stopping triggered at epoch {epoch + 1}. Best Val AUC: {best_val_auc:.4f}')
                            break
                else:
                    if acc_val_label_mean > best_val_acc:
                        best_val_acc = acc_val_label_mean
                        early_stop_counter = 0
                    else:
                        early_stop_counter += 1
                        if early_stop_counter >= self.args.patience:
                            logging.info(f'Early stopping triggered at epoch {epoch + 1}. Best Val ACC: {best_val_acc:.4f}')
                            break
            
            # 每轮训练后清理内存
            self._cleanup_memory()
            
            # 清理临时变量
            del train_metrics, val_metrics
            del loss_train_mean, acc_train_label_mean, auc_train, acc_train_sample_mean
            del loss_val_mean, acc_val_label_mean, auc_val, acc_val_sample_mean
            
            # 添加自编码器微调统计信息
            if self.autoencoder_finetuner is not None and hasattr(self.trainer, 'autoencoder'):
                try:
                    # 获取当前自编码器性能
                    current_performance = self.autoencoder_finetuner.evaluate_encoder_performance(
                        self.trainer.autoencoder, 
                        test_samples=500  # 使用较少样本进行快速评估
                    )
                    stats_row['autoencoder_performance'] = float(current_performance)
                    logging.info(f'📊 自编码器性能: {current_performance:.6f}')
                except Exception as e:
                    stats_row['autoencoder_performance'] = float('inf')
                    logging.warning(f'⚠️ 无法评估自编码器性能: {e}')
            else:
                stats_row['autoencoder_performance'] = None
            
            # 添加增强水印系统统计信息
            if hasattr(self.trainer, 'multi_loss'):
                multi_loss_stats = self.trainer.multi_loss.get_stats()
            stats_row.update({
                'prevGM': float(multi_loss_stats['prevGM']),
                'prevGH': float(multi_loss_stats['prevGH']),
                'prevRatio': float(multi_loss_stats['prevRatio']),
                'current_grad_M': float(multi_loss_stats['current_grad_M']),
                'current_grad_H': float(multi_loss_stats['current_grad_H']),
                'current_var_M': float(multi_loss_stats['current_var_M']),
                'current_var_H': float(multi_loss_stats['current_var_H']),
            })

            # ---- 运行时诊断：受 watermark_grad_target_ratio 直接影响的量 ----
            # 1) capping 行为：触发率 / 缩放系数 / 前后梯度比例
            if hasattr(self.trainer, 'multi_loss'):
                # 自检：MultiLoss.get_stats() 必须提供这些键，否则下面的 .get() 会静默变 None
                _expected = (
                    'wm_ratio_mean', 'wm_ratio_after_cap_mean',
                    'cap_trigger_rate', 'cap_scale_mean',
                    'cap_trigger_count', 'cap_batch_count',
                    'cap_trigger_count_cumulative', 'cap_batch_count_cumulative',
                )
                _missing = [k for k in _expected if k not in multi_loss_stats]
                if _missing:
                    logging.warning(f'[诊断] MultiLoss.get_stats() 缺少字段: {_missing}')
                stats_row.update({
                    'wm_grad_ratio_mean': _to_float_or_none(multi_loss_stats.get('wm_ratio_mean')),
                    'wm_grad_ratio_after_cap_mean': _to_float_or_none(multi_loss_stats.get('wm_ratio_after_cap_mean')),
                    'cap_trigger_rate': _to_float_or_none(multi_loss_stats.get('cap_trigger_rate')),
                    'cap_scale_mean': _to_float_or_none(multi_loss_stats.get('cap_scale_mean')),
                    'cap_trigger_count': int(multi_loss_stats.get('cap_trigger_count', 0)),
                    'cap_batch_count': int(multi_loss_stats.get('cap_batch_count', 0)),
                    'cap_trigger_count_cum': int(multi_loss_stats.get('cap_trigger_count_cumulative', 0)),
                    'cap_batch_count_cum': int(multi_loss_stats.get('cap_batch_count_cumulative', 0)),
                })

            # 2) 水印区参数漂移：相对权威水印的偏差（决定抗微调能力的核心量）
            wm_region = self._compute_watermark_region_metrics(self.w_t)
            if wm_region is not None:
                stats_row.update({
                    'wm_cos_to_auth': float(wm_region['wm_cos_to_auth']),
                    'wm_dev_norm': float(wm_region['wm_dev_norm']),
                    'wm_dev_rel': float(wm_region['wm_dev_rel']),
                    'wm_norm': float(wm_region['wm_norm']),
                    'wm_rms': float(wm_region['wm_rms']),
                    'auth_norm': float(wm_region['auth_norm']),
                })
            else:
                stats_row.update({
                    'wm_cos_to_auth': None, 'wm_dev_norm': None, 'wm_dev_rel': None,
                    'wm_norm': None, 'wm_rms': None, 'auth_norm': None,
                })

            # 添加三种噪声等级的泄露检测详细记录
            current_round = epoch + 1
            trace_record = next((r for r in self.trace_results if r.get('round') == current_round), None)
            if trace_record:
                actual_leaked = trace_record.get('actual_leaked_client')
                stats_row['leakage_actual_client'] = actual_leaked
                attack_results = trace_record.get('attack_results', {})
                for noise_level in [1, 2, 3]:
                    if noise_level in attack_results:
                        ar = attack_results[noise_level]
                        ar_detected = ar.get('detected_leaker')
                        ar_rankings = ar.get('similarity_rankings', [])
                        ar_actual_sim = next((sim for cid, sim in ar_rankings if cid == actual_leaked), None)
                        ar_detected_sim = next((sim for cid, sim in ar_rankings if cid == ar_detected), None)
                        stats_row[f'leakage_noise{noise_level}_detected'] = ar_detected
                        stats_row[f'leakage_noise{noise_level}_similarity_actual'] = float(ar_actual_sim) if ar_actual_sim is not None else None
                        stats_row[f'leakage_noise{noise_level}_similarity_detected'] = float(ar_detected_sim) if ar_detected_sim is not None else None
                        stats_row[f'leakage_noise{noise_level}_correct'] = 1 if ar.get('is_correct') else 0
                    else:
                        stats_row[f'leakage_noise{noise_level}_detected'] = None
                        stats_row[f'leakage_noise{noise_level}_similarity_actual'] = None
                        stats_row[f'leakage_noise{noise_level}_similarity_detected'] = None
                        stats_row[f'leakage_noise{noise_level}_correct'] = None
            else:
                stats_row['leakage_actual_client'] = None
                for noise_level in [1, 2, 3]:
                    stats_row[f'leakage_noise{noise_level}_detected'] = None
                    stats_row[f'leakage_noise{noise_level}_similarity_actual'] = None
                    stats_row[f'leakage_noise{noise_level}_similarity_detected'] = None
                    stats_row[f'leakage_noise{noise_level}_correct'] = None

            # 添加水印偏差检测信息
            wm_record = next((r for r in self.watermark_detection_results if r.get('round') == current_round), None)
            if wm_record:
                actual_client = wm_record.get('actual_leaked_client')
                detected_client = wm_record.get('detected_malicious_client')
                client_assessments = wm_record.get('client_assessments', {})

                # client_assessments 的 key 可能是 numpy.int32/int/str，统一处理
                def get_similarity(d, client_id, assessments):
                    if client_id is None:
                        return None
                    # 尝试转换为 int 再查找
                    key = int(client_id)
                    if key in assessments:
                        return assessments[key].get('similarity')
                    if str(key) in assessments:
                        return assessments[str(key)].get('similarity')
                    return None

                actual_sim = get_similarity(wm_record, actual_client, client_assessments)
                detected_sim = get_similarity(wm_record, detected_client, client_assessments)

                stats_row['watermark_actual_client'] = actual_client
                stats_row['watermark_detected_client'] = detected_client
                stats_row['watermark_similarity_actual'] = float(actual_sim) if actual_sim is not None else None
                stats_row['watermark_similarity_detected'] = float(detected_sim) if detected_sim is not None else None
                stats_row['watermark_detection_correct'] = 1 if wm_record.get('is_detection_correct') else 0
            else:
                stats_row['watermark_actual_client'] = None
                stats_row['watermark_detected_client'] = None
                stats_row['watermark_similarity_actual'] = None
                stats_row['watermark_similarity_detected'] = None
                stats_row['watermark_detection_correct'] = None

            # 添加抗合谋归因信息（见证点子集匹配）
            # 同一轮可能有多个攻击档位 (none / finetune / noise1..3)。
            #  - 主档位 (noise2 / finetune / none) 写到无后缀的列, 兼容旧表;
            #  - 每个档位再写一组 collusion_<variant>_* 后缀列, 便于按档位统计。
            coll_records = [r for r in self.collusion_detection_results
                            if r.get('round') == current_round]
            # 注意: 攻击模式 / 规模列表 / 档位列表属于整次实验的元信息,
            # 已随 experiment_info 写入 collusion 结果 JSON(和文件名),
            # 不再逐行写入 Excel, 避免几十列重复的常量字符串。

            def _fill_collusion_cols(prefix, rec, include_shared=True):
                # include_shared=False 时跳过与攻击档位无关的列
                # (合谋者身份 / 攻击前性能 / τ), 这些量同一 K 的各个档位完全相同,
                # 由 collusion_K<K>_ 前缀统一记录一次。
                if include_shared:
                    stats_row[f'{prefix}actual_clients'] = ','.join(
                        str(c) for c in (rec.get('actual_colluders') or []))
                stats_row[f'{prefix}detected_clients'] = ','.join(
                    str(c) for c in (rec.get('detected_colluders') or []))
                stats_row[f'{prefix}estimated_size'] = rec.get('estimated_size')
                stats_row[f'{prefix}attribution_correct'] = (
                    1 if rec.get('is_correct') else 0)
                stats_row[f'{prefix}abstained'] = 1 if rec.get('abstained') else 0
                stats_row[f'{prefix}abstain_reason'] = rec.get('abstain_reason')
                _dp = rec.get('delta_pcc')
                stats_row[f'{prefix}delta_pcc'] = (
                    _to_float_or_none(_dp['delta_pcc']) if _dp else None)
                if include_shared:
                    stats_row[f'{prefix}pcc_perf_before'] = (
                        _to_float_or_none(_dp['perf_before']) if _dp else None)
                stats_row[f'{prefix}pcc_perf_after'] = (
                    _to_float_or_none(_dp['perf_after']) if _dp else None)
                if include_shared:
                    stats_row[f'{prefix}pcc_tau'] = (
                        _to_float_or_none(_dp['tau']) if _dp else None)
                stats_row[f'{prefix}pcc_infringement'] = (
                    (1 if _dp['is_infringement'] else 0) if _dp else None)

            def _fill_shared_collusion_cols(prefix, rec):
                # 同一合谋规模下所有攻击档位共用的量, 只记录一次。
                stats_row[f'{prefix}actual_clients'] = ','.join(
                    str(c) for c in (rec.get('actual_colluders') or []))
                _dp = rec.get('delta_pcc')
                stats_row[f'{prefix}pcc_perf_before'] = (
                    _to_float_or_none(_dp['perf_before']) if _dp else None)
                stats_row[f'{prefix}pcc_tau'] = (
                    _to_float_or_none(_dp['tau']) if _dp else None)

            def _clear_collusion_cols(prefix):
                for suffix in ('actual_clients', 'detected_clients',
                               'estimated_size', 'attribution_correct',
                               'abstained', 'abstain_reason',
                               'delta_pcc', 'pcc_perf_before', 'pcc_perf_after',
                               'pcc_tau', 'pcc_infringement'):
                    stats_row[f'{prefix}{suffix}'] = None

            if coll_records:
                primary = next((r for r in coll_records
                                if r.get('attack_variant')
                                in ('noise2', 'finetune', 'none')), coll_records[0])
                _fill_collusion_cols('collusion_', primary)
                seen_sizes = set()
                for rec in coll_records:
                    k = rec.get('collusion_size')
                    # 每个 K 的公共量只记一次: collusion_K2_actual_clients /
                    # collusion_K2_pcc_perf_before / collusion_K2_pcc_tau
                    if k not in seen_sizes:
                        seen_sizes.add(k)
                        _fill_shared_collusion_cols(f'collusion_K{k}_', rec)
                    # 各攻击档位只记自身特有的指标:
                    # collusion_K2_noise1_delta_pcc / _attribution_correct / ...
                    _fill_collusion_cols(
                        f"collusion_K{k}_{rec.get('attack_variant')}_", rec,
                        include_shared=False)
            else:
                _clear_collusion_cols('collusion_')

            stats_rows.append(stats_row)

        logging.info('='*60 + ' 训练结果 ' + '='*60)

        # ========== 模型泄漏追踪结果汇总 ==========
        if len(self.trace_results) > 0:
            logging.info('='*60 + ' 模型泄漏追踪结果 ' + '='*60)
            logging.info(f'总共发生 {len(self.trace_results)} 次模型泄漏事件')
            correct_count = sum(1 for r in self.trace_results if r['is_correct'])
            accuracy = correct_count / len(self.trace_results) * 100
            logging.info(f'追踪准确率: {accuracy:.2f}% ({correct_count}/{len(self.trace_results)})')

            logging.info('详细追踪记录:')
            for trace in self.trace_results:
                status = '✓' if trace['is_correct'] else '✗'
                logging.info(
                    f"  轮次 {trace['round']}: 实际={trace['actual_leaked_client']}, "
                    f"检测={trace['detected_leaked_client']} [{status}]"
                )

            # 保存追踪结果到文件（保存到 save/trace 目录）
            try:
                import json
                # 创建 trace 专用目录
                trace_dir = os.path.join('save', 'trace')
                os.makedirs(trace_dir, exist_ok=True)
                trace_log_path = os.path.join(
                    trace_dir,
                    f'trace_results_{self.model_name}_{self.dataset}_{datetime.now().strftime("%Y%m%d%H%M%S")}.json'
                )
                # 将trace_results转换为可序列化的格式
                serializable_trace = []
                for trace in self.trace_results:
                    trace_entry = {
                        'round': int(trace['round']),
                        'actual_leaked_client': int(trace['actual_leaked_client']),
                        'detected_leaked_client': int(trace['detected_leaked_client']),
                        'is_correct': bool(trace['is_correct']),
                        'similarity_rankings': [
                            [int(cid), float(sim)] for cid, sim in trace['similarity_rankings']
                        ]
                    }
                    # 包含三种噪声等级的详细结果
                    if 'attack_results' in trace:
                        attack_results_serializable = {}
                        for level, ar in trace['attack_results'].items():
                            attack_results_serializable[str(level)] = {
                                'noise_level': int(level),
                                'noise_name': {1: 'weak', 2: 'medium', 3: 'strong'}.get(int(level), 'unknown'),
                                'noise_scale': {1: 0.01, 2: 0.05, 3: 0.10}.get(int(level), 0.0),
                                'detected_leaker': int(ar['detected_leaker']) if ar['detected_leaker'] is not None else None,
                                'is_correct': bool(ar['is_correct']),
                                'similarity_rankings': [
                                    [int(cid), float(sim)] for cid, sim in ar['similarity_rankings']
                                ]
                            }
                        trace_entry['attack_results'] = attack_results_serializable
                    serializable_trace.append(trace_entry)

                def convert_to_serializable(obj):
                    """处理numpy类型以便JSON序列化"""
                    if isinstance(obj, (np.integer,)):
                        return int(obj)
                    elif isinstance(obj, (np.floating,)):
                        return float(obj)
                    elif isinstance(obj, np.ndarray):
                        return obj.tolist()
                    return obj

                # 计算每种噪声等级的准确率
                level_stats = {}
                for level in [1, 2, 3]:
                    level_correct = sum(1 for t in self.trace_results
                                       if 'attack_results' in t
                                       and level in t['attack_results']
                                       and t['attack_results'][level]['is_correct'])
                    level_total = sum(1 for t in self.trace_results
                                     if 'attack_results' in t
                                     and level in t['attack_results'])
                    level_acc = level_correct / level_total * 100 if level_total > 0 else 0
                    level_stats[str(level)] = {
                        'noise_name': {1: 'weak', 2: 'medium', 3: 'strong'}[level],
                        'noise_scale': {1: 0.01, 2: 0.05, 3: 0.10}[level],
                        'correct': int(level_correct),
                        'total': int(level_total),
                        'accuracy': float(level_acc)
                    }

                with open(trace_log_path, 'w', encoding='utf-8') as f:
                    json.dump({
                        'total_leakages': int(len(self.trace_results)),
                        'overall_correct': int(correct_count),
                        'overall_accuracy': float(accuracy),
                        'description': 'Trace results during training. customized model leakage is attacked with 3 noise levels.',
                        'attack_mode': 'gaussian_noise (3 levels)',
                        'noise_level_stats': level_stats,
                        'details': serializable_trace
                    }, f, indent=2, ensure_ascii=False, default=convert_to_serializable)
                logging.info(f'追踪结果已保存到: {trace_log_path}')
                logging.info('各噪声等级准确率:')
                for level_str, stats in level_stats.items():
                    logging.info(f"  等级 {level_str} ({stats['noise_name']}, scale={stats['noise_scale']}): {stats['accuracy']:.2f}% ({stats['correct']}/{stats['total']})")
            except Exception as e:
                logging.warning(f'保存追踪结果失败: {e}')
        else:
            logging.info('本轮训练未发生模型泄漏事件')
        
        # ========== 水印偏差检测结果汇总 ==========
        if len(self.watermark_detection_results) > 0:
            logging.info('='*60 + ' 水印偏差检测结果 ' + '='*60)
            logging.info(f'总共执行 {len(self.watermark_detection_results)} 次水印偏差检测')
            
            correct_detections = sum(1 for r in self.watermark_detection_results 
                                    if r.get('is_detection_correct') == True)
            accuracy = correct_detections / len(self.watermark_detection_results) * 100
            logging.info(f'检测准确率: {accuracy:.2f}% ({correct_detections}/{len(self.watermark_detection_results)})')
            
            logging.info('详细检测记录:')
            for result in self.watermark_detection_results:
                status = '✓' if result.get('is_detection_correct') else ('✗' if result.get('is_detection_correct') == False else '?')
                actual = result.get('actual_leaked_client', 'N/A')
                detected = result.get('detected_malicious_client', 'N/A')
                logging.info(
                    f"  轮次 {result['round']}: 实际={actual}, "
                    f"检测={detected} [{status}]"
                )
            
            # 保存检测结果到文件
            try:
                import json
                # 创建 detection 专用目录
                detection_dir = os.path.join('save', 'detection')
                os.makedirs(detection_dir, exist_ok=True)
                detection_log_path = os.path.join(
                    detection_dir,
                    f'watermark_deviation_detection_{self.model_name}_{self.dataset}_{datetime.now().strftime("%Y%m%d%H%M%S")}.json'
                )
                
                # 计算统计信息
                all_devs = []
                for devs in self.all_detection_deviations:
                    all_devs.extend(devs)
                
                threshold_stats = {
                    'mean': float(np.mean(all_devs)) if all_devs else 0,
                    'std': float(np.std(all_devs)) if all_devs else 0,
                    'threshold_3sigma': float(np.mean(all_devs) + 3 * np.std(all_devs)) if all_devs else 0
                }
                
                # 构建要保存的检测结果（确保所有值都是Python原生类型）
                detection_rounds = []
                for r in self.watermark_detection_results:
                    round_data = {
                        'round': int(r['round']),
                        'detected_malicious_client': r['detected_malicious_client'],
                        'actual_leaked_client': r['actual_leaked_client'],
                        'is_correct': bool(r.get('is_detection_correct')) if r.get('is_detection_correct') is not None else None,
                        'threshold_info': {
                            'mean': float(r['threshold_info']['mean']),
                            'std': float(r['threshold_info']['std']),
                            'threshold_2sigma': float(r['threshold_info']['threshold_2sigma'])
                        },
                        'client_assessments': {}
                    }
                    for k, v in r['client_assessments'].items():
                        round_data['client_assessments'][str(k)] = {
                            'similarity': float(v['similarity']) if v.get('similarity') is not None else None,
                            'watermark_mean': float(v['watermark_mean']) if v.get('watermark_mean') is not None else None,
                            'watermark_std': float(v['watermark_std']) if v.get('watermark_std') is not None else None,
                            'similarity_rank': int(v['similarity_rank']) if v.get('similarity_rank') is not None else None,
                            'is_suspicious': bool(v['is_suspicious']) if v.get('is_suspicious') is not None else None,
                        }
                    detection_rounds.append(round_data)
                
                with open(detection_log_path, 'w', encoding='utf-8') as f:
                    json.dump({
                        'experiment_info': {
                            'model': self.model_name,
                            'dataset': self.dataset,
                            'client_num': self.client_num,
                            'epochs': self.epochs,
                            'leak_interval': getattr(self.args, 'leak_interval', 0)
                        },
                        'total_detections': int(len(self.watermark_detection_results)),
                        'correct_detections': int(correct_detections),
                        'detection_accuracy': float(accuracy),
                        'threshold_stats': threshold_stats,
                        'rounds': detection_rounds
                    }, f, indent=2, ensure_ascii=False)
                logging.info(f'水印相似度检测结果已保存到: {detection_log_path}')
            except Exception as e:
                logging.warning(f'保存水印相似度检测结果失败: {e}')

        # ========== 抗合谋归因结果汇总 ==========
        if len(self.collusion_detection_results) > 0:
            logging.info('='*60 + ' 抗合谋归因结果 ' + '='*60)
            logging.info(f'总共发生 {len(self.collusion_detection_results)} 次合谋泄漏事件')

            correct_coll = sum(1 for r in self.collusion_detection_results
                               if r.get('is_correct'))
            coll_accuracy = correct_coll / len(self.collusion_detection_results) * 100
            logging.info(f'合谋归因准确率: {coll_accuracy:.2f}% '
                         f'({correct_coll}/{len(self.collusion_detection_results)})')

            # 按 (合谋规模, 攻击档位) 分组统计
            by_K = {}
            for r in self.collusion_detection_results:
                k = len(r.get('actual_colluders', []) or [])
                key = (k, r.get('attack_variant', 'none'))
                slot = by_K.setdefault(key, {'total': 0, 'correct': 0})
                slot['total'] += 1
                if r.get('is_correct'):
                    slot['correct'] += 1
            for k, variant in sorted(by_K):
                s = by_K[(k, variant)]
                logging.info(f'  K={k} [{variant}]: {s["correct"]}/{s["total"]} = '
                             f'{s["correct"] / s["total"] * 100:.2f}%')

            logging.info('详细合谋归因记录:')
            for r in self.collusion_detection_results:
                status = '✓' if r.get('is_correct') else '✗'
                logging.info(
                    f"  轮次 {r['round']} ({r.get('leak_stage', '?')}/"
                    f"{r.get('attack_variant', 'none')}): "
                    f"实际={r.get('actual_colluders')}, "
                    f"检出={r.get('detected_colluders')} "
                    f"(估计规模={r.get('estimated_size')}) [{status}]"
                )

            # 保存合谋归因结果
            try:
                import json
                collusion_dir = os.path.join('save', 'collusion')
                os.makedirs(collusion_dir, exist_ok=True)
                collusion_log_path = os.path.join(
                    collusion_dir,
                    f'collusion_attribution_{self.model_name}_{self.dataset}_'
                    f'{datetime.now().strftime("%Y%m%d%H%M%S")}.json'
                )

                rounds_data = []
                for r in self.collusion_detection_results:
                    rounds_data.append({
                        'round': int(r['round']),
                        'leak_stage': r.get('leak_stage'),
                        'collusion_size': (int(r['collusion_size'])
                                           if r.get('collusion_size') is not None
                                           else None),
                        'attack_mode': r.get('attack_mode'),
                        'attack_variant': r.get('attack_variant'),
                        'actual_colluders': [int(c) for c in
                                             (r.get('actual_colluders') or [])],
                        'detected_colluders': [int(c) for c in
                                               (r.get('detected_colluders') or [])],
                        'is_correct': bool(r.get('is_correct')),
                        'estimated_size': (int(r['estimated_size'])
                                           if r.get('estimated_size') is not None
                                           else None),
                        'error': (float(r['error'])
                                  if isinstance(r.get('error'), (int, float))
                                  else None),
                        'margin': (float(r['margin'])
                                   if isinstance(r.get('margin'), (int, float))
                                   else None),
                        # P0: 归因质量
                        'abstained': bool(r.get('abstained')),
                        'abstain_reason': r.get('abstain_reason'),
                        'decoder': r.get('decoder'),
                        'n_points': (int(r['n_points'])
                                     if r.get('n_points') is not None else None),
                        'per_size_error': (
                            {str(k): float(v) for k, v in r['per_size_error'].items()}
                            if r.get('per_size_error') else None),
                        # P1: 规模估计误差
                        'size_error': (int(r['size_error'])
                                       if r.get('size_error') is not None else None),
                        # P1: ΔPCC
                        'delta_pcc': (
                            {k: (float(v) if isinstance(v, (int, float)) else v)
                             for k, v in r['delta_pcc'].items()}
                            if r.get('delta_pcc') else None),
                    })

                with open(collusion_log_path, 'w', encoding='utf-8') as f:
                    json.dump({
                        'experiment_info': {
                            'model': self.model_name,
                            'dataset': self.dataset,
                            'client_num': self.client_num,
                            'epochs': self.epochs,
                            'leak_interval': getattr(self.args, 'leak_interval', 0),
                            'collusion_size': getattr(self.args, 'collusion_size', 2),
                            'collusion_sizes_tested': getattr(
                                self.args, 'collusion_eval_sizes', None),
                            'collusion_leak_stage': getattr(self.args,
                                                            'collusion_leak_stage',
                                                            'pre_training'),
                            'collusion_attack_mode': getattr(self.args,
                                                             'collusion_attack_mode',
                                                             'none'),
                            'collusion_ft_epochs': getattr(self.args,
                                                          'collusion_ft_epochs', None),
                            'collusion_noise_configs': (
                                {str(k): v for k, v in
                                 getattr(self.args, 'collusion_noise_configs', {}).items()}),
                            'witness_enabled': getattr(self.args, 'enable_witness', True),
                        },
                        'total_collusions': int(len(self.collusion_detection_results)),
                        'correct_attributions': int(correct_coll),
                        'attribution_accuracy': float(coll_accuracy),
                        # P0: 弃权统计。弃权与"选错"是不同性质的失败,
                        # 分开统计才能判断瓶颈在证据量还是见证点区分度。
                        'abstentions': int(sum(1 for r in self.collusion_detection_results
                                               if r.get('abstained'))),
                        # P1: 规模估计准确率 (只统计真正给出结论的事件)
                        'size_estimate_accuracy': (
                            float(np.mean([
                                1.0 if r.get('size_error') == 0 else 0.0
                                for r in self.collusion_detection_results
                                if r.get('size_error') is not None]))
                            if any(r.get('size_error') is not None
                                   for r in self.collusion_detection_results) else None),
                        # P1: ΔPCC 汇总
                        'delta_pcc_stats': self._delta_pcc_stats(),
                        'by_collusion_size': {
                            f'{k}|{variant}': {
                                'total': v['total'], 'correct': v['correct'],
                                'accuracy': float(v['correct'] / v['total'] * 100)}
                            for (k, variant), v in sorted(by_K.items())
                        },
                        'rounds': rounds_data,
                    }, f, indent=2, ensure_ascii=False)
                logging.info(f'合谋归因结果已保存到: {collusion_log_path}')
            except Exception as e:
                logging.warning(f'保存合谋归因结果失败: {e}')

        logging.info(
            f'最佳模型 | Loss:{self.logs["best_model_loss"]:.4f} Acc:{self.logs["best_model_acc"]:.4f} AUC:{self.logs["best_model_auc"]:.4f}')
        logging.info(
            f'历史最高 | Acc:{self.logs["highest_acc_ever"]:.4f}(AUC:{self.logs["auc_when_highest_acc"]:.4f}) | '
            f'AUC:{self.logs["highest_auc_ever"]:.4f}(Acc:{self.logs["acc_when_highest_auc"]:.4f})')
        end = time.time()
        self._train_minutes = (end - start) / 60
        logging.info(f'训练耗时: {self._train_minutes:.1f} 分钟')
        
        # 最终内存清理
        self._cleanup_memory()
        logging.info('🧹 训练完成，已清理内存缓存')

        # 导出Excel
        try:
            os.makedirs(self.args.save_excel_dir, exist_ok=True)
            # 基础列 + 增强水印系统统计列 + 自编码器性能列
            columns = [
                # 基础信息
                'round', 'lr', 'train_loss', 'val_loss',
                'wm_grad_target_ratio',
                'train_acc_label', 'train_auc', 'val_acc_label', 'val_auc',
                'best_val_acc_so_far', 'best_val_auc_so_far',
                'train_acc_sample', 'val_acc_sample',
                # 增强水印系统统计
                'prevGM', 'prevGH', 'prevRatio',
                'current_grad_M', 'current_grad_H', 'current_var_M', 'current_var_H',
                # 运行时诊断：watermark_grad_target_ratio 的实际作用
                'wm_grad_ratio_mean', 'wm_grad_ratio_after_cap_mean',
                'cap_trigger_rate', 'cap_scale_mean',
                'cap_trigger_count', 'cap_batch_count',
                'cap_trigger_count_cum', 'cap_batch_count_cum',
                # 水印区相对权威水印的偏差（抗微调鲁棒性的核心指标）
                'wm_cos_to_auth', 'wm_dev_norm', 'wm_dev_rel',
                'wm_norm', 'wm_rms', 'auth_norm',
                # 自编码器性能
                'autoencoder_performance',
                # 抗合谋归因（见证点子集匹配）
                'collusion_actual_clients', 'collusion_detected_clients',
                'collusion_estimated_size', 'collusion_attribution_correct',
                # 归因质量 (P0)
                'collusion_abstained', 'collusion_abstain_reason',
                # ΔPCC 侵权评估 (P1)
                'collusion_delta_pcc', 'collusion_pcc_perf_before',
                'collusion_pcc_perf_after', 'collusion_pcc_tau',
                'collusion_pcc_infringement',
            ]
            # 先按固定列顺序整理, 再追加运行时动态产生的列
            # (例如 collusion_K2_noise1_delta_pcc: 多档位/多规模的合谋记录)。
            # 若直接 columns=columns, 这些动态列会被静默丢弃。
            present = set()
            for row in stats_rows:
                present.update(row.keys())
            extra_columns = sorted(present - set(columns))
            # 剔除整列全空的可选列 (如未触发的 leakage_*/watermark_* 旧路径、
            # 从未弃权时的 abstain_reason), 避免导出无意义的空列。
            # 注意: 必须保留固定列中的基础训练指标, 因此只在"全为 None/NaN/空串"时剔除。
            def _is_empty_col(name):
                for row in stats_rows:
                    v = row.get(name)
                    if v is None:
                        continue
                    if isinstance(v, float) and v != v:  # NaN
                        continue
                    if isinstance(v, str) and not v.strip():
                        continue
                    return False
                return True
            empty_columns = [c for c in columns + extra_columns if _is_empty_col(c)]
            if empty_columns:
                logging.info(f'Excel 导出: 跳过 {len(empty_columns)} 个全空列 {empty_columns}')
            kept_columns = [c for c in columns + extra_columns if c not in empty_columns]
            df = pd.DataFrame(stats_rows, columns=kept_columns)
            now = datetime.now().strftime('%Y%m%d%H%M%S')
            excel_path = f'{self.args.save_excel_dir}/metrics_{self.model_name}_{self.dataset}_{now}.xlsx'
            df.to_excel(excel_path, index=False, engine='openpyxl')
            logging.info(f'Excel metrics saved to: {excel_path}')
        except Exception as e:
            logging.warning(f'Failed to export Excel metrics: {e}')

        # 返回用于模型选择的指标与其名称，便于上层命名保存
        best_metric_value = self.logs['best_model_auc'] if select_by_auc else self.logs['best_model_acc']
        best_metric_name = 'auc' if select_by_auc else 'acc'
        return self.logs, best_metric_value, best_metric_name


    def _build_server_authoritative_model(self, base_model):
        """
        构建服务器端权威模型：带所有客户端完整水印的模型副本。

        与下发模型严格分离：
        - 下发模型 `w_t` 的水印区域保持纯 FedAvg（每轮变动），客户端之间可区分；
        - 权威模型的每个水印位置 P_k 都是客户端 k 的 encoder 权威值，
          即「服务器端持有完整水印信息」。

        权威模型**不会**下发给客户端，仅用于服务器端的
        水印鲁棒性检测 / 存活分析 / 权威性验证等实验。

        Args:
            base_model: 基础模型权重字典（通常为 FedAvg 聚合结果）

        Returns:
            权威模型权重字典；若无法构建则返回 None
        """
        try:
            from utils.key_matrix_utils import KeyMatrixManager
            key_manager = KeyMatrixManager(self.args.key_matrix_path, args=self.args)

            encoder_params = self.trainer._extract_encoder_parameters()
            if encoder_params is None:
                logging.warning('[权威模型] 无法提取 encoder_params，无法构建权威模型')
                return None

            # 复制基础模型（非水印区域沿用 FedAvg 结果）
            auth_model = {k: v.clone() for k, v in base_model.items()}

            # 构建参数偏移映射（用于全局/局部索引转换）
            offset_map, _ = self._build_param_offset_map(auth_model)

            # encoder_params 按 client_id 顺序连续存储各客户端水印
            # 权威水印区间: encoder_params[offset_k : offset_k + len(P_k)]
            # 布局（见证点启用时）：
            #   [见证点权威值区 [0, v*G) | 独占切片区 [v*G, ...)]
            # 见 _get_encoder_offsets 的说明：两者不可重叠。
            encoder_offsets = self._get_encoder_offsets(key_manager)

            # 将所有客户端的水印区域 P_k 覆盖为权威值
            for cid in range(self.client_num):
                positions = key_manager.load_positions(cid)
                encoder_offset = encoder_offsets[cid]

                for wm_local_idx, (param_name, global_idx) in enumerate(positions):
                    local_idx, actual_param_name = self._convert_global_to_local_idx(
                        global_idx, param_name, auth_model, offset_map
                    )
                    if local_idx is None or actual_param_name is None:
                        continue

                    enc_global_idx = encoder_offset + wm_local_idx
                    if enc_global_idx < len(encoder_params):
                        auth_model[actual_param_name].view(-1)[local_idx] = \
                            encoder_params[enc_global_idx].item()

            logging.info('[权威模型] 已构建：包含全部客户端的完整水印信息')
            return auth_model

        except Exception as e:
            logging.warning(f'[权威模型] 构建失败: {e}')
            return None

    def _single_client_leak_disabled(self):
        """是否已关闭单客户端泄漏仿真。

        合谋泄漏（K 个客户端参数平均）与单客户端泄漏是两种互斥的
        威胁模型：前者的泄漏模型是多个模型的平均，单客户端的
        "余弦相似度溯源"完全失效；后者则不需要见证点。

        因此本分支（抗合谋评测）用 ``--disable_single_client_leak``
        关闭单客户端泄漏的**全部**路径：
            - 训练前泄漏仿真（``_simulate_pre_training_leakage``）
            - 训练后泄漏仿真（``_simulate_post_training_leakage``）
            - 恶意客户端选取（``_get_current_malicious_client``）

        Returns:
            bool
        """
        return bool(getattr(self.args, 'disable_single_client_leak', False))

    def _fed_avg(self, local_ws, client_weights, idxs_users):
        """联邦平均算法，FedAvg with exclusive watermark aggregation"""
        # 计算参与训练的客户端权重总和
        total_weight = sum(client_weights)

        # 归一化权重，确保权重和为1
        normalized_weights = [w / total_weight for w in client_weights]

        # 验证权重和是否为1
        weight_sum = sum(normalized_weights)
        if abs(weight_sum - 1.0) > 1e-6:
            logging.warning(f"Weight sum is {weight_sum:.6f}, not 1.0. Normalizing...")
            normalized_weights = [w / weight_sum for w in normalized_weights]

        # 初始化平均权重
        w_avg = {}
        for k in local_ws[0].keys():
            w_avg[k] = local_ws[0][k].clone() * normalized_weights[0]

        # 累加其他客户端的权重
        for i in range(1, len(local_ws)):
            for k in w_avg.keys():
                w_avg[k] += local_ws[i][k] * normalized_weights[i]

        # 水印聚合：下发用的全局模型 w_t 保持纯 FedAvg（不做服务器端权威覆盖），
        # 以保留客户端之间的水印区分性，保证训练前泄漏追踪可正确定位泄漏源。
        self._watermark_aggregation(local_ws, idxs_users, w_avg)

        # 更新全局模型权重（下发用）
        for k in w_avg.keys():
            self.w_t[k] = w_avg[k]

        # 构建服务器端权威模型（与下发模型分离，带完整水印，仅存服务器端）
        self.server_authoritative_model = self._build_server_authoritative_model(w_avg)

    # ================================================================
    # 抗合谋水印（见证点）：布局加载 / offset 计算 / 嵌入
    # ================================================================

    def _load_witness_layout(self):
        """加载见证点布局（抗合谋水印）。

        布局文件由 train_key_matrix.py 生成，位于 key_matrix 目录下：
            <key_matrix_path>/<model_type>/client<N>/witness_layout.json

        **只有抗合谋分支（key_matrix_profile == 'collusion'）才会加载见证点。**
        默认分支（传统水印基线）不嵌入见证点水印，两条分支彻底分离，
        避免来回切分支时 key_matrix 与 witness_layout 互相串味。

        Returns:
            WitnessLayout 或 None（未启用 / 文件不存在）
        """
        if getattr(self, '_witness_layout', None) is not None:
            return self._witness_layout
        if not getattr(self.args, 'enable_witness', True):
            self._witness_layout = None
            return None

        # 分支隔离：默认分支不碰见证点
        # 注意用 `profile == 'default'` 而非 `!= 'collusion'`：
        # 手工构造 args 的调用方（测试/脚本）可能没设该属性，
        # 此时不应擅自禁用见证点。真实运行时 utils/args.py 已确保
        # 默认分支的 enable_witness=False（这里是第二道保险）。
        profile = getattr(self.args, 'key_matrix_profile', None)
        if profile == 'default':
            logging.info('[见证点] 当前为默认分支（传统水印基线），'
                         '不加载见证点布局。抗合谋分支请用 --collusion_only '
                         '或 --key_matrix_profile collusion。')
            self._witness_layout = None
            return None

        try:
            from utils.collusion_resistant import (
                find_witness_layout,
                load_witness_layout,
            )

            # args.key_matrix_path 已指向 <base>/<model_type>/client<N>
            path = find_witness_layout(
                self.args.key_matrix_path,
                model_type=getattr(self.args, 'model_name', None),
                client_num=self.client_num)
            if path:
                self._witness_layout = load_witness_layout(path)
                logging.info(f'[见证点] 已加载布局: {path} '
                             f'(v={self._witness_layout.v}, '
                             f'G={self._witness_layout.G}, '
                             f'secret_id={self._witness_layout.secret_id})')
                if self._witness_layout.point_values is None:
                    logging.warning(
                        '[见证点] 该布局为 v1 旧格式（见证点值取自 encoder 切片），'
                        '计数解码不可用。请重新运行 train_key_matrix.py '
                        '生成 v2 布局以启用密钥派生的见证点水印。')
                return self._witness_layout

            logging.info('[见证点] 未找到布局文件，跳过见证点嵌入')
            logging.warning(
                f'[见证点] 目录 {self.args.key_matrix_path} 下缺少 witness_layout.json。\n'
                f'         若要使用抗合谋水印，请先生成：\n'
                f'           python train_key_matrix.py --model_type {getattr(self.args, "model_name", "?")} '
                f'--client_num {self.client_num} --profile {profile}\n'
                f'         当前将只使用传统独占切片水印（无见证点嵌入）。'
            )
            self._witness_layout = None
        except Exception as e:
            logging.warning(f'[见证点] 加载布局失败: {e}')
            self._witness_layout = None
        return self._witness_layout

    def _get_encoder_offsets(self, key_manager):
        """计算每个客户端在 encoder_params 中的偏移量。

        布局（v2，当见证点启用时）：
            [ 独占切片区 [0, n*slice_size) ]   <- 独占切片，offset 不变

        **见证点权威值不再取自 encoder 参数向量的任何区间**，
        而是由服务器密钥单向派生（见 utils/collusion_resistant.py::
        derive_witness_values）。因此：
          - 见证点值与任何客户端的私有切片**没有数值重叠**，
            客户端 0 不再独自掌握全部见证点权威值；
          - 合谋者即便拼齐自己分到的 encoder 切片，也无法反推见证点权威值；
          - 合谋者无法伪造指向无辜客户端的见证点签名（陷害）。

        没有见证点布局时，本方法等价于原有的"从 0 开始连续切分"。

        Args:
            key_manager: KeyMatrixManager

        Returns:
            {client_id: offset}
        """
        offsets = {}
        cumulative = 0
        for cid in range(self.client_num):
            offsets[cid] = cumulative
            cumulative += len(key_manager.load_positions(cid))
        return offsets

    def _embed_witness_points(self, model_state, client_id, encoder_params,
                              layout=None):
        """把见证点水印写入客户端的定制模型（就地修改）。

        规则（v2）：
            - 对见证点 p，若 A[p, client_id]==1，则在点 p 的 G 个**分散**位置
              写入共享权威值 e_p（由服务器密钥派生）；
            - 否则在同样的 G 个位置写入**固定基线** b_p（默认 0）。

        为什么未标记点也要写基线：
            见证点区域对所有客户端、所有轮次都写成"固定值"，
            只有标记点随客户端不同。这样合谋平均后的取值满足

                L[p] = (m_p / K) * e_p + (1 - m_p / K) * b_p

            服务器据此可直接反解 m_p（该点被多少个合谋者标记），
            且由于基线固定，信号不会随轮次衰减。

        Args:
            model_state: 模型参数字典（就地修改）
            client_id: 客户端 ID
            encoder_params: encoder 参数向量（torch tensor，v1 兼容路径）
            layout: 见证点布局；None 时自动加载

        Returns:
            是否成功嵌入
        """
        if layout is None:
            layout = self._load_witness_layout()
        if layout is None:
            return False

        try:
            from utils.collusion_resistant import embed_witness_watermark_torch

            embed_witness_watermark_torch(model_state, layout, client_id,
                                          encoder_params)
            return True
        except Exception as e:
            logging.warning(f'[见证点] 嵌入失败 (client={client_id}): {e}')
            return False

    def _collusion_search_cap(self, layout):
        """归因搜索的合谋规模上界。

        规则：``cap = design.K + SEARCH_MARGIN``，其中 ``SEARCH_MARGIN``
        由抗合谋配置表统一约定（``utils.collusion_presets``），保证
        "配置表声明的 design_K"与"运行时真正搜索的范围"一致。

        额外兜底：若抗合谋配置表里声明了当前合谋规模 K，而布局的
        design.K 偏小导致上界覆盖不了 K，则**直接按 K 放宽**——
        否则真解不在搜索空间内，归因会静默失败（输出空列表），
        很容易被误读成"方案缺陷"。配置表本身在 args 阶段已校验过
        design_K >= K - SEARCH_MARGIN，这里只是防御性兜底。

        Args:
            layout: 已加载的 WitnessLayout。

        Returns:
            搜索上界（int）。
        """
        from utils.collusion_presets import SEARCH_MARGIN

        design_k = int(getattr(getattr(layout, 'design', None), 'K', 0) or 0)
        cap = design_k + SEARCH_MARGIN

        target = int(getattr(self.args, 'collusion_size', 0) or 0)
        if target > cap:
            # 见证点计数解码对任意 K <= 客户端数 都成立（代数精确解），
            # 因此这里按实际合谋规模放宽搜索空间是**安全**的，
            # 不会引入"真解不在搜索空间内 -> 静默失败"的风险。
            logging.info(
                f'[合谋检测] 布局 design.K={design_k} 推出的搜索上界 {cap} '
                f'< 合谋规模 K={target}，已自动放宽到 {target}。')
            cap = target

        # 也不能超过客户端总数（再大也没有意义）
        n_clients = int(getattr(self, 'client_num', 0) or 0)
        if n_clients:
            cap = min(cap, n_clients)

        return max(1, cap)

    def _detect_colluders(self, leaked_model_state, client_models,
                          max_colluders=None, auto_size=True):
        """抗合谋归因：从泄漏模型中识别出合谋的客户端集合。

        原理：合谋者对各自收到的定制模型做参数平均，得到泄漏模型
            L = mean({M_c : c ∈ S})
        服务器对每个客户端都持有其模型 M_c，故只需在候选集合中
        找到使残差最小的那一个：

            S_hat = argmin_{S'} || L - mean({M_c : c ∈ S'}) ||^2

        这是高斯噪声下的 ML 估计；若不指定合谋规模，可由残差随规模的
        V 形曲线自动推断（见 estimate_collusion_size）。

        Args:
            leaked_model_state: 泄漏模型参数字典（torch tensor）
            client_models: {client_id: 模型参数字典}
            max_colluders: 最大搜索规模；None 时用布局的 K
            auto_size: 是否自动推断合谋规模

        Returns:
            诊断信息字典（包含 'colluders' / 'estimated_size' / 'error' 等）
        """
        diag = {
            'colluders': [],
            'estimated_size': None,
            'error': None,
            'margin': None,
            'n_candidates': 0,
            'enabled': False,
            # ---- P0: 归因质量诊断 ----
            # 归因失败时, 区分"选错了人"与"弃权"至关重要:
            #   弃权 = 证据不足, 算法主动不下结论;
            #   选错 = 有结论但错了, 说明见证点区分度不够。
            'abstained': False,
            'abstain_reason': None,
            'n_points': None,
            'decoder': None,
            # 规模推断的 V 形曲线 {r: 该规模下最优残差}
            'per_size_error': None,
            'size_error': None,
        }
        layout = self._load_witness_layout()
        if layout is None:
            return diag
        if not client_models:
            return diag

        try:
            from utils.collusion_resistant import (
                decode_colluders,
                decode_colluders_by_count,
                estimate_collusion_size,
                estimate_collusion_size_by_count,
            )

            # torch -> numpy
            leaked_np = {k: v.detach().cpu().numpy().astype(np.float64)
                         for k, v in leaked_model_state.items()
                         if hasattr(v, 'detach')}
            clients_np = {
                cid: {k: v.detach().cpu().numpy().astype(np.float64)
                      for k, v in m.items() if hasattr(v, 'detach')}
                for cid, m in client_models.items()
            }

            # ---- 合谋规模推断 ----
            # 优先用"计数域"的 V 形曲线（对噪声/漂移更鲁棒）；
            # 若布局是 v1 旧格式（无密钥派生值），回退到原始残差匹配。
            #
            # 搜索上限：design.K + 余量。余量由抗合谋配置表统一约定
            # （utils.collusion_presets.SEARCH_MARGIN），确保"配置表声明的
            # design_K"与"运行时真正搜索的范围"始终一致。
            if auto_size:
                k_search_cap = max_colluders or self._collusion_search_cap(layout)
                est_k, est_err = estimate_collusion_size_by_count(
                    leaked_np, layout, max_colluders=k_search_cap)
                if est_k is None:
                    est_k, est_err = estimate_collusion_size(
                        leaked_np, clients_np, layout.design,
                        max_colluders=k_search_cap)
                diag['estimated_size'] = est_k
                k_search = est_k
            else:
                k_search = max_colluders or self._collusion_search_cap(layout)

            # ---- 优先使用"见证点计数"解码（v2 推荐路径）----
            # 见证点区域被冻结且取值固定，因此可由泄漏模型直接反解
            # 每个点被多少个合谋者标记，再做子集计数匹配。
            # 该路径对噪声与局部攻击更鲁棒，并且支持"弃权"。
            count_found, count_diag = decode_colluders_by_count(
                leaked_np, clients_np, layout, max_colluders=k_search)

            # P0: 无论成败, 先把计数解码的质量指标记下来,
            # 否则归因失败时无法区分"弃权"和"选错"。
            diag['abstained'] = bool(count_diag.get('abstained'))
            diag['abstain_reason'] = count_diag.get('reason')
            diag['n_points'] = count_diag.get('n_points')
            if count_diag.get('per_size_error') is not None:
                diag['per_size_error'] = {
                    int(r): float(e) for r, e in count_diag['per_size_error'].items()
                    if e is not None and np.isfinite(e)
                }

            if count_diag.get('enabled') and not count_diag.get('abstained'):
                diag['colluders'] = count_found
                diag['error'] = count_diag.get('avg_error')
                diag['margin'] = count_diag.get('margin')
                diag['n_candidates'] = count_diag.get('n_candidates', 0)
                diag['enabled'] = True
                diag['decoder'] = 'count'
                logging.info(
                    f'[合谋检测] 识别出合谋者 = {count_found} '
                    f'(计数解码, 平均残差={count_diag.get("avg_error"):.4f}, '
                    f'margin={count_diag.get("margin"):.4f}, '
                    f'有效见证点={count_diag.get("n_points")}, '
                    f'规模={diag["estimated_size"] or k_search})')
                return diag

            # 计数解码弃权或不可用 -> 回退到 v1 的原始残差匹配
            diag['decoder'] = 'residual'
            diag['count_abstained'] = bool(count_diag.get('abstained'))
            if count_diag.get('reason'):
                diag['count_reason'] = count_diag['reason']

            found, d2 = decode_colluders(leaked_np, clients_np, layout.design,
                                         max_colluders=k_search)
            diag['colluders'] = found
            diag['error'] = d2.get('best_error')
            diag['margin'] = d2.get('margin')
            diag['n_candidates'] = d2.get('n_candidates', 0)
            diag['enabled'] = True

            logging.info(f'[合谋检测] 识别出合谋者 = {found} '
                         f'(残差匹配, 残差={d2.get("best_error")}, '
                         f'规模={diag["estimated_size"] or k_search})')
        except Exception as e:
            logging.warning(f'[合谋检测] 失败: {e}')
            diag['error'] = str(e)
        return diag

    # ================================================================
    # 合谋仿真：K 个客户端的定制模型/训练后模型做参数平均
    # ================================================================

    def _average_models(self, models):
        """对若干模型 state_dict 做等权参数平均（合谋威胁模型的基础操作）。

        Args:
            models: {client_id: model_state_dict}

        Returns:
            平均后的 state_dict；输入为空时返回 None。
        """
        if not models:
            return None
        keys = list(next(iter(models.values())).keys())
        n = len(models)
        avg = {}
        for k in keys:
            acc = None
            for m in models.values():
                v = m.get(k)
                if not isinstance(v, torch.Tensor):
                    continue
                t = v.detach().clone().float()
                acc = t if acc is None else acc + t
            if acc is None:
                continue
            avg[k] = acc / n
        return avg

    def _add_noise_to_client_watermark(self, model_state, client_id, noise_scale):
        """对指定客户端的专属水印区域 P_k 叠加高斯噪声。

        与 grad_redu_exact_detect 分支的实现保持一致:
        噪声标准差 = |水印参数均值| × noise_scale (相对幅度, 非绝对值),
        因此不同模型/不同轮次之间可比。

        Args:
            model_state: 模型参数字典
            client_id: 客户端 ID
            noise_scale: 噪声尺度 (相对水印参数均值)

        Returns:
            加噪后的模型参数字典 (新字典, 不修改入参)
        """
        try:
            from utils.key_matrix_utils import KeyMatrixManager
            key_manager = KeyMatrixManager(self.args.key_matrix_path, args=self.args)

            noisy_model = {k: (v.clone().detach() if isinstance(v, torch.Tensor) else v)
                           for k, v in model_state.items()}

            positions = key_manager.load_positions(client_id)
            offset_map, _ = self._build_param_offset_map(model_state)

            # 第一遍: 收集水印区域取值, 用来定噪声幅度
            watermark_values = []
            resolved = []
            for param_name, global_idx in positions:
                local_idx, actual_name = self._convert_global_to_local_idx(
                    global_idx, param_name, noisy_model, offset_map)
                if local_idx is None or actual_name is None:
                    continue
                resolved.append((actual_name, local_idx))
                watermark_values.append(
                    float(noisy_model[actual_name].view(-1)[local_idx].item()))

            if watermark_values:
                noise_std = max(float(np.mean(np.abs(watermark_values))) * noise_scale,
                                1e-6)
            else:
                noise_std = noise_scale

            # 第二遍: 注入噪声
            for actual_name, local_idx in resolved:
                flat = noisy_model[actual_name].view(-1)
                flat[local_idx] = float(flat[local_idx].item()) + float(
                    np.random.normal(0, noise_std))

            return noisy_model
        except Exception as e:  # noqa: BLE001
            logging.warning(f'[合谋攻击] 加噪失败: {e}')
            return model_state

    def _fine_tune_colluder(self, model_state, dataloader, epochs, lr=None,
                            current_epoch=0, client_id=None):
        """让单个合谋者在自己的私有数据上微调若干轮。

        在 self.model 上就地执行, 但**调用方必须先深拷贝返回结果**,
        且整段运行在 isolated_rng 内, 不污染主任务的随机数流。

        Args:
            model_state: 起始模型 (下发的定制模型)
            dataloader: 该客户端的本地训练数据加载器
            epochs: 微调轮数
            lr: 学习率; None 时沿用 self.lr
            current_epoch: 当前全局轮次 (学习率调度用)
            client_id: 该合谋者的客户端 ID。**必须传真实 ID**:
                训练器用它计算"客户端自有水印切片"的编码器掩码,
                传 None 会导致掩码计算失败、水印嵌入被跳过。

        Returns:
            微调后的 state_dict; 失败时返回 None
        """
        if epochs <= 0 or dataloader is None:
            return None
        try:
            with isolated_rng():
                self.model.load_state_dict(model_state)
                base_lr = getattr(self, 'lr', None)
                if lr is None and base_lr is None:
                    base_lr = 0.01
                local_w, _, _ = self.trainer.local_update(
                    dataloader=dataloader,
                    local_ep=epochs,
                    lr=base_lr if lr is None else lr,
                    client_id=client_id,
                    current_epoch=current_epoch,
                    total_epochs=self.epochs,
                    skip_gradient_scaling=True,
                )
            return copy.deepcopy(local_w)
        except Exception as e:  # noqa: BLE001
            logging.warning(f'[合谋攻击] 微调失败: {e}')
            return None

    def _simulate_collusion_leakage(self, epoch, idxs_users, local_ws=None,
                                   local_train_loader=None, K=None):
        """模拟多客户端合谋泄漏事件。

        威胁模型：K 个恶意客户端把各自收到的定制模型（训练前）或
        训练后的模型（训练后）做**参数平均**，然后发布平均值。
        目的是削弱水印并阻止溯源。

        与单客户端泄漏的关键区别：泄漏模型是**多个模型的平均**，
        因此"哪个客户端的水印还在里面"不再是有效线索 ——
        必须用见证点子集匹配来归因。

        Args:
            epoch: 当前轮次
            idxs_users: 参与训练的客户端ID列表
            local_ws: 本地训练后的模型列表（post_training 阶段需要）
            local_train_loader: {client_id: DataLoader}，finetune 攻击需要
            K: 本次仿真的合谋规模；None 时取 args.collusion_size。
               --collusion_sizes 给出多个规模时，调用方对每个 K 各调一次。

        Returns:
            leak_info 字典；本轮不进行合谋仿真时返回 None
        """
        if not getattr(self.args, 'enable_collusion_detection', False):
            return None

        # 合谋攻击有独立间隔: 不必每轮都模拟 (默认每 10 轮一次)。
        # 与 leak_interval 解耦, 单客户端泄漏的节奏不受影响。
        collusion_interval = int(getattr(self.args, 'collusion_interval', 10) or 0)
        if collusion_interval <= 0:
            return None
        if (epoch + 1) % collusion_interval != 0:
            return None

        if K is None:
            K = max(2, int(getattr(self.args, 'collusion_size', 2)))
        K = max(2, int(K))
        if len(idxs_users) < K:
            logging.info(f'[合谋仿真] 参与客户端 {len(idxs_users)} < K={K}，跳过')
            return None

        stage = getattr(self.args, 'collusion_leak_stage', 'pre_training')

        # 选取合谋者
        colluders = sorted(np.random.choice(list(idxs_users), K,
                                            replace=False).tolist())

        # 收集各合谋者的模型
        client_models = {}
        if stage == 'pre_training':
            # 训练前：各客户端收到的定制模型
            for cid in colluders:
                if cid not in self.customized_models:
                    logging.warning(f'[合谋仿真] 定制模型不存在于客户端 {cid}')
                    return None
                client_models[cid] = self.customized_models[cid]
        else:
            # 训练后：各客户端本地训练得到的模型
            if local_ws is None:
                return None
            for i, cid in enumerate(idxs_users):
                if cid in colluders:
                    client_models[cid] = local_ws[i]

        attack_mode = getattr(self.args, 'collusion_attack_mode', 'none')

        # 各攻击档位下的"合谋者模型集合", 键为档位名:
        #   none           -> {'none': ...}
        #   finetune       -> {'finetune': ...}
        #   gaussian_noise -> {'noise1': ..., 'noise2': ..., 'noise3': ...}
        #   all            -> 以上全部 (同一个合谋者集合, 三种攻击并排对比)
        variants = {}

        run_finetune = attack_mode in ('finetune', 'all')
        run_noise = attack_mode in ('gaussian_noise', 'all')
        run_plain = attack_mode in ('none', 'all')
        failed = []   # 微调失败的合谋者 (finetune 档位不可信时非空)

        if run_plain:
            variants['none'] = dict(client_models)

        if run_finetune:
            if local_train_loader is None:
                logging.warning('[合谋攻击] 缺少本地数据加载器，跳过微调攻击')
            else:
                ft_epochs = int(getattr(self.args, 'collusion_ft_epochs', 10) or 0)
                ft_lr = getattr(self.args, 'collusion_ft_lr', None)
                tuned = {}
                for cid in colluders:
                    w = self._fine_tune_colluder(
                        client_models[cid], local_train_loader[cid],
                        ft_epochs, lr=ft_lr, current_epoch=epoch, client_id=cid)
                    if w is None:
                        failed.append(cid)
                        tuned[cid] = client_models[cid]
                    else:
                        tuned[cid] = w
                variants['finetune'] = tuned
                if failed:
                    # 不静默: 失败时该档位会退化成"纯平均", 数据会误导分析,
                    # 因此显式告警并记录到 leak_info, 便于事后剔除。
                    logging.warning(
                        f'[合谋攻击] 微调失败于客户端 {failed}，这些合谋者退回原模型；'
                        f'本次 finetune 档位的数据不可作为"微调攻击"结论')
                logging.info(f'[合谋攻击] 每个合谋者在私有数据上微调 {ft_epochs} 轮 '
                             f'(lr={ft_lr or getattr(self, "lr", None)})')

        if run_noise:
            noise_configs = getattr(self.args, 'collusion_noise_configs', {})
            for level, scale in noise_configs.items():
                variants[f'noise{level}'] = {
                    cid: self._add_noise_to_client_watermark(m, cid, scale)
                    for cid, m in client_models.items()
                }
            logging.info(f'[合谋攻击] 各合谋者在专属水印区域叠加高斯噪声, '
                         f'三档 scale={list(noise_configs.values())}')

        if not variants:
            return None

        # 对每个档位做参数平均（合谋）
        colluded_by_variant = {name: (self._average_models(models) or {})
                               for name, models in variants.items()}

        # 威胁模型：主指标默认取 none (直接平均) 或 finetune, 噪声取中等强度。
        primary_key = 'noise2' if 'noise2' in colluded_by_variant else next(
            iter(colluded_by_variant))
        colluded = colluded_by_variant[primary_key]

        leak_info = {
            'round': epoch + 1,
            'leak_type': 'collusion',
            'leak_stage': stage,
            'colluders': colluders,
            'K': K,
            'attack_mode': attack_mode,
            'model_params': colluded,
            'client_models': client_models,
            # 各攻击档位的平均模型, 供逐档归因
            'attacked_models': colluded_by_variant,
            # 微调失败的合谋者 (非空时 finetune 档位不可信)
            'finetune_failed_clients': failed,
            # ΔPCC 的基准: 合谋者"各自定制模型"的平均。
            # pre_training 阶段它与纯平均的 colluded 完全相同 (ΔPCC=0,
            # 说明没有额外破坏); 攻击档位下两者之差即攻击的额外影响。
            'colluded_baseline': self._average_models(
                {cid: self.customized_models[cid]
                 for cid in colluders if cid in self.customized_models}
            ) if self.customized_models else None,
        }

        logging.info(f'[合谋仿真] 第 {epoch + 1} 轮 - 客户端 {colluders} '
                     f'(K={K}, {stage}, 攻击={attack_mode}) 合谋发布参数平均值')

        return leak_info

    def _get_delta_pcc_evaluator(self):
        """获取 ΔPCC 评估器 (懒加载)。不可用时返回 None。"""
        if not self._delta_pcc_enabled:
            return None

        if self._delta_pcc_evaluator is None:
            try:
                from utils.main_delta_pcc import DeltaPCCEvaluator

                self._delta_pcc_evaluator = DeltaPCCEvaluator(
                    key_matrix_path=self.args.key_matrix_path,
                    autoencoder_weights_dir=os.path.join('save', 'autoencoder'),
                    model=self.model,
                    perf_fail_ratio=getattr(self.args, 'perf_fail_ratio', 0.5),
                    tau_abs=getattr(self.args, 'tau_abs', 0.01),
                    data_root=getattr(self.args, 'data_root', './data'),
                )
            except Exception as e:  # noqa: BLE001
                logging.warning(f'初始化 ΔPCC 评估器失败: {e}')
                self._delta_pcc_evaluator = None

        return self._delta_pcc_evaluator

    def _evaluate_delta_pcc(self, baseline_state, target_state, label=''):
        """计算 ΔPCC 并记录日志 (失败返回 None, 不中断训练)。"""
        evaluator = self._get_delta_pcc_evaluator()
        if evaluator is None:
            return None

        result = evaluator.evaluate(baseline_state, target_state, model=self.model)
        if result is None:
            return None

        logging.info(f'[ΔPCC] {label} ΔPCC={result["delta_pcc"]:.6f} '
                     f'(perf {result["perf_before"]:.4f} -> {result["perf_after"]:.4f}, '
                     f'τ={result["tau"]:.4f}) -> {result["result_text"]}')
        return result

    def _delta_pcc_stats(self):
        """汇总所有合谋事件的 ΔPCC。

        只统计真正算出 ΔPCC 的事件；一个都没有时返回 None，
        避免对空列表求均值得到 nan。
        """
        vals, flags = [], []
        for r in self.collusion_detection_results:
            dp = r.get('delta_pcc')
            if not dp:
                continue
            v = dp.get('delta_pcc')
            if v is not None:
                vals.append(float(v))
            if dp.get('is_infringement') is not None:
                flags.append(1.0 if dp['is_infringement'] else 0.0)
        if not vals and not flags:
            return None
        return {
            'mean': float(np.mean(vals)) if vals else None,
            'min': float(np.min(vals)) if vals else None,
            'max': float(np.max(vals)) if vals else None,
            'infringement_rate': float(np.mean(flags)) if flags else None,
        }

    def _detect_collusion_leakage(self, leak_info, idxs_users):
        """对合谋泄漏事件做归因。

        不同攻击方式下的档位不同:
          - none           -> 只有一个档位 ('none')
          - finetune       -> 只有一个档位 ('finetune')
          - gaussian_noise -> 三个档位 ('noise1'/'noise2'/'noise3')

        每个档位各写一条记录到 ``self.collusion_detection_results``,
        便于在 Excel 里按 ``collusion_attack_variant`` 分组统计。

        Args:
            leak_info: 合谋泄漏信息字典
            idxs_users: 参与训练的客户端ID列表

        Returns:
            主档位的检测结果字典
        """
        variants = leak_info.get('attacked_models') or {
            'none': leak_info.get('model_params')}
        primary = 'noise2' if 'noise2' in variants else next(iter(variants))

        primary_result = None
        for variant, leak_model in variants.items():
            result = self._detect_one_collusion(
                leak_info, idxs_users, variant, leak_model)
            if variant == primary:
                primary_result = result
        return primary_result

    def _detect_one_collusion(self, leak_info, idxs_users, variant, leak_model):
        """对单个攻击档位的泄漏模型做归因并记录。"""
        result = {
            'round': leak_info.get('round'),
            'leak_stage': leak_info.get('leak_stage'),
            'collusion_size': leak_info.get('K'),
            'attack_mode': leak_info.get('attack_mode', 'none'),
            'attack_variant': variant,
            'actual_colluders': leak_info.get('colluders', []),
            'detected_colluders': [],
            'is_correct': False,
            'estimated_size': None,
            'error': None,
            'margin': None,
            # ---- P0: 归因质量 ----
            'abstained': False,
            'abstain_reason': None,
            'n_points': None,
            'decoder': None,
            'per_size_error': None,
            # ---- P1: 规模估计误差 ----
            'size_error': None,
            # ---- P1: ΔPCC (合谋攻击对水印完整性的破坏程度) ----
            'delta_pcc': None,
        }

        try:
            # 服务器持有的各客户端模型（用于匹配）
            # 合谋者用其真实模型，其余用定制模型（服务器本就知道定制模型）
            #
            # 注意: 计数解码 (decode_colluders_by_count) 只用 layout.A 与
            # 泄漏模型的见证点取值, client_models 仅提供候选 ID 列表,
            # 因此这个候选池不污染 v2 路径的结论。但 v1 残差匹配
            # (decode_colluders) 与 estimate_collusion_size 会读取候选向量,
            # 混入合谋者真实模型会让这些回退路径产生偏差。
            client_models = {}
            for cid in idxs_users:
                if cid in leak_info.get('client_models', {}):
                    client_models[cid] = leak_info['client_models'][cid]
                elif cid in self.customized_models:
                    client_models[cid] = self.customized_models[cid]

            diag = self._detect_colluders(leak_model, client_models, auto_size=True)

            result['detected_colluders'] = diag.get('colluders', [])
            result['estimated_size'] = diag.get('estimated_size')
            result['error'] = diag.get('error')
            result['margin'] = diag.get('margin')
            result['abstained'] = diag.get('abstained', False)
            result['abstain_reason'] = diag.get('abstain_reason')
            result['n_points'] = diag.get('n_points')
            result['decoder'] = diag.get('decoder')
            result['per_size_error'] = diag.get('per_size_error')
            if result['estimated_size'] is not None and result['actual_colluders']:
                result['size_error'] = (int(result['estimated_size'])
                                        - len(result['actual_colluders']))
            result['is_correct'] = (set(result['detected_colluders'])
                                    == set(result['actual_colluders']))

            # ---- ΔPCC: 合谋平均对水印完整性的破坏程度 ----
            # 基准 = 各合谋者定制模型的平均 (即"未做任何攻击"的理论泄漏模型);
            # 目标 = 该档位实际用于归因的泄漏模型。
            # 与 Mode A/B 的 ΔPCC 同一标尺, 可横向对比。
            baseline = leak_info.get('colluded_baseline')
            if baseline is not None:
                result['delta_pcc'] = self._evaluate_delta_pcc(
                    baseline, leak_model,
                    label=f"轮次{leak_info.get('round')} 档位{variant} "
                          f"合谋K={len(result['actual_colluders'])}"
                )
        except Exception as e:
            logging.warning(f'[合谋检测] 归因失败 ({variant}): {e}')
            result['error'] = str(e)

        status = '✓' if result['is_correct'] else ('∅' if result['abstained'] else '✗')
        logging.info(
            f"[合谋归因] 轮次{result['round']} 档位{variant} | "
            f"实际{result['actual_colluders']} | "
            f"检出{result['detected_colluders']} "
            f"(估计规模={result['estimated_size']}, 解码={result['decoder']}) {status}"
            + (f" 弃权原因: {result['abstain_reason']}" if result['abstained'] else '')
        )

        self.collusion_detection_results.append(result)
        return result

    def _generate_all_customized_models(self, global_model, idxs_users, epoch):
        """
        为所有参与本轮训练的客户端生成定制模型（下发前生成）

        定制模型规则：
        - 客户端 k 的水印区域 P_k：覆盖为服务器端 encoder_params 中的权威值
          （客户端 k 的权威值 = encoder_params[encoder_offset_k : +len(P_k)]）
        - 其它水印区域 P_j (j≠k)：保持 w_t 原值（即上一轮 FedAvg 结果）
        - 非水印区域：保持 w_t 原值

        Args:
            global_model: 全局模型参数 (w_t)
            idxs_users: 参与训练的客户端ID列表
            epoch: 当前轮次

        Returns:
            customized_models: 字典 {client_id: model_state_dict}
        """
        customized_models = {}

        try:
            from utils.key_matrix_utils import KeyMatrixManager
            key_manager = KeyMatrixManager(self.args.key_matrix_path, args=self.args)

            # 提取服务器端编码器参数作为权威水印源
            encoder_params = self.trainer._extract_encoder_parameters()

            if encoder_params is None:
                logging.warning('无法提取 encoder_params，所有客户端下发 w_t 原值')
                for client_id in idxs_users:
                    customized_models[client_id] = {k: v.clone() for k, v in global_model.items()}
                return customized_models

            # 收集所有客户端的水印位置与长度
            # encoder_params 按 client_id 顺序存储（0, 1, 2, ..., client_num-1）
            # 所以 offset 必须按 client_id 顺序计算，不能按 idxs_users 顺序
            all_watermark_positions = {}
            all_position_lengths = {}
            for client_id in idxs_users:
                positions = key_manager.load_positions(client_id)
                all_watermark_positions[client_id] = positions
                all_position_lengths[client_id] = len(positions)

            # 计算每个客户端在 encoder_params 中的偏移量（按 client_id 顺序）
            # encoder_params[0 : len(P_0)] = client0
            # encoder_params[len(P_0) : len(P_0)+len(P_1)] = client1
            # 注意：必须对所有客户端（0到client_num-1）计算偏移，不能只对idxs_users中的客户端
            # 因为 encoder_params 是按 client_id 顺序完整排列所有客户端的水印
            # 布局（见证点启用时）：
            #   [见证点权威值区 [0, v*G) | 独占切片区 [v*G, ...)]
            # 见 _get_encoder_offsets 的说明：两者不可重叠。
            encoder_offsets = self._get_encoder_offsets(key_manager)

            # 构建参数偏移映射
            offset_map, _ = self._build_param_offset_map(global_model)

            for client_id in idxs_users:
                customized_models[client_id] = self._generate_customized_model(
                    client_id, global_model, all_watermark_positions[client_id],
                    encoder_params, encoder_offsets[client_id], offset_map
                )

            # 嵌入见证点水印（抗合谋）：在共享位置上写入共享权威值
            layout = self._load_witness_layout()
            if layout is not None:
                n_embedded = 0
                for client_id in idxs_users:
                    if self._embed_witness_points(customized_models[client_id],
                                                  client_id, encoder_params,
                                                  layout=layout):
                        n_embedded += 1
                logging.info(f'[见证点] 第 {epoch + 1} 轮已为 {n_embedded} 个客户端 '
                             f'嵌入见证点水印 (v={layout.v}, G={layout.G})')
        except Exception as e:
            logging.warning(f'_generate_all_customized_models 失败: {e}')
            for client_id in idxs_users:
                customized_models[client_id] = {k: v.clone() for k, v in global_model.items()}

        return customized_models

    def _generate_customized_model(self, client_id, global_model, client_positions,
                                   encoder_params, encoder_offset, offset_map):
        """
        为指定客户端生成"定制模型"

        定制模型规则：
        - 客户端 k 的水印区域 P_k：覆盖为 encoder_params[encoder_offset : +len(P_k)] 权威值
        - 其它水印区域 P_j (j≠k)：保持 w_t 原值
        - 非水印区域：保持 w_t 原值

        Args:
            client_id: 目标客户端ID
            global_model: 全局模型参数 (w_t)
            client_positions: 客户端 k 的水印位置 [(param_name, global_idx), ...]
            encoder_params: 服务器端权威水印源（autoencoder 编码器参数）
            encoder_offset: 客户端 k 在 encoder_params 中的起始偏移
            offset_map: 参数偏移映射

        Returns:
            customized_model: 定制模型参数字典
        """
        customized_model = {}

        try:
            for param_name in global_model.keys():
                param_tensor = global_model[param_name].clone()
                param_flat = param_tensor.view(-1)

                # 在该客户端的水印位置覆盖为 encoder 权威值
                for wm_local_idx, (param_name_w, global_idx) in enumerate(client_positions):
                    if param_name_w != param_name:
                        continue

                    local_idx = None

                    # 直接使用局部索引
                    if global_idx < param_flat.numel():
                        local_idx = global_idx
                    # 全局索引转换
                    elif param_name in offset_map:
                        param_offset = offset_map[param_name]
                        if param_offset <= global_idx < param_offset + param_flat.numel():
                            local_idx = global_idx - param_offset

                    if local_idx is not None:
                        enc_global_idx = encoder_offset + wm_local_idx
                        if enc_global_idx < len(encoder_params):
                            param_flat[local_idx] = encoder_params[enc_global_idx].item()

                customized_model[param_name] = param_tensor

        except Exception as e:
            logging.warning(f'Failed to generate customized model for client {client_id}: {e}')
            return {k: v.clone() for k, v in global_model.items()}

        return customized_model

    def _compute_watermark_region_metrics(self, model_state):
        """
        计算模型「水印区域」相对于服务器端权威水印的偏差指标。

        这是判断 ``--watermark_grad_target_ratio`` 是否真的影响水印抗微调能力的
        核心依据：该超参压制水印区梯度 -> 水印区参数被任务梯度推动得更少
        -> 水印区更贴近权威值 -> 微调攻击时越难把水印冲掉。

        Args:
            model_state: 模型参数字典

        Returns:
            指标字典；无法计算时返回 None
        """
        try:
            from utils.key_matrix_utils import KeyMatrixManager
            key_manager = KeyMatrixManager(self.args.key_matrix_path, args=self.args)

            encoder_params = self.trainer._extract_encoder_parameters()
            if encoder_params is None:
                return None

            if torch.is_tensor(encoder_params):
                enc_flat = encoder_params.detach().view(-1).float()
            else:
                enc_flat = torch.as_tensor(encoder_params, dtype=torch.float32).view(-1)

            offset_map, _ = self._build_param_offset_map(model_state)

            # encoder_params 按 client_id 顺序连续存储各客户端水印
            # 布局（见证点启用时）独占切片区整体后移，见 _get_encoder_offsets
            encoder_offsets = self._get_encoder_offsets(key_manager)

            cur_vals, auth_vals = [], []
            for cid in range(self.client_num):
                positions = key_manager.load_positions(cid)
                enc_off = encoder_offsets[cid]
                for i, (param_name, global_idx) in enumerate(positions):
                    local_idx, actual_name = self._convert_global_to_local_idx(
                        global_idx, param_name, model_state, offset_map
                    )
                    if actual_name is None or local_idx is None:
                        continue
                    if actual_name not in model_state:
                        continue
                    flat = model_state[actual_name].view(-1)
                    if local_idx >= flat.numel():
                        continue
                    cur_vals.append(flat[local_idx].detach().float().item())
                    enc_idx = enc_off + i
                    auth_vals.append(enc_flat[enc_idx].item() if enc_idx < enc_flat.numel() else 0.0)

            if not cur_vals:
                return None

            cur = torch.tensor(cur_vals, dtype=torch.float32)
            auth = torch.tensor(auth_vals, dtype=torch.float32)
            dev = cur - auth

            return {
                'wm_cos_to_auth': float(torch.nn.functional.cosine_similarity(
                    cur.unsqueeze(0), auth.unsqueeze(0)).item()),
                'wm_dev_norm': float(dev.norm().item()),
                'wm_dev_rel': float(dev.norm().item() / (auth.norm().item() + 1e-12)),
                'wm_norm': float(cur.norm().item()),
                'wm_rms': float(cur.pow(2).mean().sqrt().item()),
                'auth_norm': float(auth.norm().item()),
                'wm_count': len(cur_vals),
            }
        except Exception as e:
            logging.warning(f'_compute_watermark_region_metrics 失败: {e}')
            return None

    def _cosine_similarity(self, vec1, vec2):
        """
        计算两个向量之间的余弦相似度

        Args:
            vec1, vec2: torch.Tensor 或 numpy.ndarray

        Returns:
            similarity: float
        """
        # 统一转为 numpy 处理
        if isinstance(vec1, torch.Tensor):
            vec1 = vec1.cpu().numpy()
        if isinstance(vec2, torch.Tensor):
            vec2 = vec2.cpu().numpy()

        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(dot_product / (norm1 * norm2))

    def _extract_watermark_params_for_tracking(self, model_state, exclude_client_id):
        """
        提取用于追踪的参数（水印区域，但排除指定客户端的水印）

        Args:
            model_state: 模型参数字典
            exclude_client_id: 排除的客户端ID（通常是泄漏模型的那个客户端）

        Returns:
            concatenated_params: 拼接后的参数向量
        """
        try:
            from utils.key_matrix_utils import KeyMatrixManager
            key_manager = KeyMatrixManager(self.args.key_matrix_path, args=self.args)

            # 构建参数偏移映射
            offset_map, param_order = self._build_param_offset_map(model_state)

            all_watermark_indices = []  # [(param_name, global_idx), ...]

            # 收集所有客户端的水印位置（除非指定了排除的客户端）
            for client_id in range(self.client_num):
                if exclude_client_id is not None and client_id == exclude_client_id:
                    continue
                positions = key_manager.load_positions(client_id)
                all_watermark_indices.extend(positions)

            # 去重
            all_watermark_indices = list(set(all_watermark_indices))

            # 提取对应的参数值
            watermark_values = []
            for param_name, global_idx in all_watermark_indices:
                local_idx = None
                actual_param_name = None

                # 首先检查是否可以直接使用
                if param_name in model_state:
                    param_size = model_state[param_name].numel()
                    if global_idx < param_size:
                        actual_param_name = param_name
                        local_idx = global_idx

                # 如果是全局索引，需要转换
                if actual_param_name is None and param_name in offset_map:
                    param_offset = offset_map[param_name]
                    param_size = model_state[param_name].numel()
                    if param_offset <= global_idx < param_offset + param_size:
                        actual_param_name = param_name
                        local_idx = global_idx - param_offset

                # 如果还是找不到，遍历找正确的参数
                if actual_param_name is None:
                    for name, offset in offset_map.items():
                        param_size = model_state[name].numel()
                        if offset <= global_idx < offset + param_size:
                            actual_param_name = name
                            local_idx = global_idx - offset
                            break

                if actual_param_name and local_idx is not None:
                    if actual_param_name in model_state:
                        param_flat = model_state[actual_param_name].view(-1)
                        watermark_values.append(param_flat[local_idx].item())

            return torch.tensor(watermark_values) if watermark_values else torch.tensor([])

        except Exception as e:
            logging.warning(f"Failed to extract watermark params for tracking: {e}")
            return torch.tensor([])

    def _extract_client_watermark(self, model_state, client_id):
        """
        提取指定客户端的水印值（统一接口，支持多种存储格式）

        优先级：
        1. client_watermark_values 字典（新格式，按客户端独立存储）
        2. 从完整模型参数按位置提取（_extract_single_client_watermark_params）
        3. watermark_values 列表（旧格式，返回整个列表）

        Args:
            model_state: 模型状态字典
            client_id: 客户端ID

        Returns:
            watermark_values: numpy 数组
        """
        # 优先级1：新格式（按客户端独立存储）
        if isinstance(model_state, dict) and 'client_watermark_values' in model_state:
            client_values = model_state['client_watermark_values'].get(client_id, [])
            if len(client_values) > 0:
                return np.array(client_values, dtype=np.float32)

        # 优先级2：从完整模型参数按位置提取
        try:
            if isinstance(model_state, dict) and not model_state.get('_watermark_only', False):
                result = self._extract_single_client_watermark_params(model_state, client_id)
                if len(result) > 0:
                    return np.array(result, dtype=np.float32)
        except Exception:
            pass

        # 优先级3：旧格式（仅返回整个列表，无法区分客户端）
        if isinstance(model_state, dict) and model_state.get('_watermark_only', False):
            wv = model_state.get('watermark_values', [])
            if len(wv) > 0:
                return np.array(wv, dtype=np.float32)

        return np.array([], dtype=np.float32)

    def _extract_single_client_watermark_params(self, model_state, client_id):
        """
        提取指定客户端的水印参数

        Args:
            model_state: 模型参数字典
            client_id: 客户端ID

        Returns:
            watermark_params: 该客户端水印区域的参数（numpy数组）
        """
        try:
            from utils.key_matrix_utils import KeyMatrixManager
            key_manager = KeyMatrixManager(self.args.key_matrix_path, args=self.args)

            # 构建参数偏移映射
            offset_map, param_order = self._build_param_offset_map(model_state)

            # 获取该客户端的水印位置
            positions = key_manager.load_positions(client_id)

            watermark_values = []
            for param_name, global_idx in positions:
                local_idx = None
                actual_param_name = None

                # 检查是否可以直接使用
                if param_name in model_state:
                    param_flat = model_state[param_name].view(-1)
                    if global_idx < param_flat.numel():
                        local_idx = global_idx
                        actual_param_name = param_name

                # 全局索引转换
                if actual_param_name is None and param_name in offset_map:
                    param_offset = offset_map[param_name]
                    param_flat = model_state[param_name].view(-1)
                    if param_offset <= global_idx < param_offset + param_flat.numel():
                        local_idx = global_idx - param_offset
                        actual_param_name = param_name

                # 遍历查找
                if actual_param_name is None:
                    for name, offset in offset_map.items():
                        param_size = model_state[name].numel()
                        if offset <= global_idx < offset + param_size:
                            actual_param_name = name
                            local_idx = global_idx - offset
                            break

                if actual_param_name and local_idx is not None:
                    if actual_param_name in model_state:
                        param_flat = model_state[actual_param_name].view(-1)
                        watermark_values.append(param_flat[local_idx].item())

            return np.array(watermark_values) if watermark_values else np.array([])

        except Exception as e:
            logging.warning(f"Failed to extract watermark params for client {client_id}: {e}")
            return np.array([])

    def _track_model_leakage(self, leaked_model_state, idxs_users):
        """
        追踪模型泄漏源

        原理：
        - 服务器端 encoder_params 中按 idxs_users 顺序连续存储各客户端的权威水印
        - 客户端 k 的权威水印 = encoder_params[encoder_offset_k : +len(P_k)]
        - 从泄漏模型中逐个客户端提取其负责的水印区域 P_k 分片
        - 计算泄漏模型的 P_k 分片与 encoder_params 中客户端 k 权威水印的余弦相似度
        - 相似度最高的客户端即为泄漏者

        Args:
            leaked_model_state: 泄漏的模型参数字典
            idxs_users: 参与训练的客户端ID列表

        Returns:
            similarity_rankings: 相似度排名列表 [(client_id, similarity), ...]
            detected_leaker: 检测到的泄漏者ID
        """
        try:
            from utils.key_matrix_utils import KeyMatrixManager
            key_manager = KeyMatrixManager(self.args.key_matrix_path, args=self.args)

            # 读取服务器端 encoder 权威水印
            # encoder_params 按 client_id 顺序存储（0, 1, 2, ..., client_num-1）
            encoder_params = self.trainer._extract_encoder_parameters()
            if encoder_params is None:
                logging.warning('无法提取 encoder_params，跳过泄漏追踪')
                return [], None

            encoder_params_np = encoder_params.cpu().numpy() if hasattr(encoder_params, 'cpu') else np.array(encoder_params)

            # 计算每个客户端在 encoder_params 中的累计偏移（按 client_id 顺序）
            # encoder_params[0 : len(P_0)] = client0 的权威水印
            # encoder_params[len(P_0) : len(P_0)+len(P_1)] = client1 的权威水印
            # ...
            # 布局（见证点启用时）独占切片区整体后移，见 _get_encoder_offsets
            encoder_offsets = self._get_encoder_offsets(key_manager)

            client_authority_wm = {}  # {client_id: numpy权威水印数组}
            for cid in range(self.client_num):
                positions = key_manager.load_positions(cid)
                wm_len = len(positions)
                off = encoder_offsets[cid]
                client_authority_wm[cid] = encoder_params_np[off:off + wm_len]

            # 逐个客户端从泄漏模型中提取其水印区域 P_k 分片，与该客户端的权威水印做余弦相似度
            similarity_rankings = []
            for client_id in idxs_users:
                leaked_wm_k = self._extract_single_client_watermark_params(leaked_model_state, client_id)
                authority_wm_k = client_authority_wm[client_id]

                if len(leaked_wm_k) > 0 and len(authority_wm_k) > 0:
                    min_len = min(len(leaked_wm_k), len(authority_wm_k))
                    similarity = self._cosine_similarity(
                        leaked_wm_k[:min_len],
                        authority_wm_k[:min_len]
                    )
                else:
                    similarity = 0.0

                similarity_rankings.append((client_id, similarity))

            # 按相似度降序排序
            similarity_rankings.sort(key=lambda x: x[1], reverse=True)

            # 检测到的泄漏者就是相似度最高的客户端
            detected_leaker = similarity_rankings[0][0] if similarity_rankings else None

            return similarity_rankings, detected_leaker

        except Exception as e:
            logging.warning(f"Failed to track model leakage: {e}")
            return [], None

    def _simulate_pre_training_leakage(self, epoch, idxs_users):
        """
        模拟模型泄漏事件（发生在本地训练之前）

        根据配置的泄漏间隔从参与训练的客户端中随机选择一个泄漏其下发的定制模型
        同时应用三种等级的噪声攻击，用于测试追踪系统在有攻击情况下的表现

        Args:
            epoch: 当前轮次
            idxs_users: 参与训练的客户端ID列表

        Returns:
            leak_info: 泄漏信息字典，如果本轮不泄漏则返回None
        """
        leak_interval = self.args.leak_interval

        # 如果泄漏间隔为0或负数，则禁用泄漏模拟
        if leak_interval <= 0:
            return None

        if (epoch + 1) % leak_interval != 0:
            return None

        # 从参与训练的客户端中随机选择一个
        leaked_client = int(np.random.choice(idxs_users, 1)[0])

        # 获取该客户端下发的定制模型（此时尚未进行本地训练）
        if leaked_client not in self.customized_models:
            logging.warning(f"定制模型不存在于客户端 {leaked_client}，跳过泄漏模拟")
            return None

        leaked_model = self.customized_models[leaked_client]

        # 深拷贝以保存泄漏的模型
        leaked_model_copy = {}
        for k, v in leaked_model.items():
            if isinstance(v, torch.Tensor):
                leaked_model_copy[k] = v.clone().detach().cpu()
            else:
                leaked_model_copy[k] = v

        # 获取配置的噪声攻击设置
        attack_mode = getattr(self.args, 'leak_attack_mode', 'none')

        leak_info = {
            'round': epoch + 1,
            'leaked_client': leaked_client,
            'original_model_params': leaked_model_copy,
            'attack_mode': attack_mode
        }

        # 根据攻击模式生成不同版本的泄漏模型
        if attack_mode == 'gaussian_noise':
            # 三种噪声等级：1=弱, 2=中, 3=强
            noise_configs = self.args.leak_noise_configs  # 从配置中心获取
            attacked_models = {}

            for level, scale in noise_configs.items():
                attacked_models[level] = self._add_noise_to_client_watermark(
                    leaked_model_copy, leaked_client, scale
                )

            leak_info['attacked_models'] = attacked_models
            # 默认使用中等强度进行追踪（便于观察）
            leak_info['model_params'] = attacked_models.get(2, leaked_model_copy)
            # 一次性汇总攻击配置（避免每个等级重复打印）
            logging.info(f"   [攻击配置] 客户端 {leaked_client} | 等级1/2/3 scale={list(noise_configs.values())}")
        else:
            # 无攻击模式，直接使用原始模型
            leak_info['model_params'] = leaked_model_copy
            leak_info['attacked_models'] = {}

        # 记录泄漏事件
        self.leakage_records.append(leak_info)

        logging.info(f"[模型泄漏模拟] 第 {epoch + 1} 轮 - 客户端 {leaked_client} 的定制模型在下发时泄漏")

        return leak_info

    def _get_current_malicious_client(self, epoch, idxs_users):
        """
        获取当前轮次的恶意客户端ID

        如果本轮不进行泄漏模拟，返回None

        Args:
            epoch: 当前轮次（0索引）
            idxs_users: 参与训练的客户端ID列表

        Returns:
            malicious_client: 恶意客户端ID，如果本轮不泄漏则返回None
        """
        leak_interval = self.args.leak_interval

        # 如果泄漏间隔为0或负数，则不设置恶意客户端
        if leak_interval <= 0:
            return None

        # 检查是否为本轮的泄漏检测轮次
        if (epoch + 1) % leak_interval != 0:
            return None

        # 从参与训练的客户端中随机选择一个作为恶意客户端
        malicious_client = int(np.random.choice(idxs_users, 1)[0])
        return malicious_client

    def _simulate_post_training_leakage(self, epoch, idxs_users, local_ws):
        """
        模拟模型泄漏事件（发生在本地训练之后）

        从本地训练后的模型中选择一个客户端泄露其训练后的模型
        用于测试水印相似度检测在训练后泄露场景下的表现

        Args:
            epoch: 当前轮次
            idxs_users: 参与训练的客户端ID列表
            local_ws: 本地训练后的模型列表

        Returns:
            leak_info: 泄漏信息字典，如果本轮不泄漏则返回None
        """
        leak_interval = self.args.leak_interval

        # 如果泄漏间隔为0或负数，则禁用泄漏模拟
        if leak_interval <= 0:
            return None

        # 模拟训练后泄露（每leak_interval轮一次，与训练前泄露同步）
        if (epoch + 1) % leak_interval != 0:
            return None

        # 使用预先确定的恶意客户端
        leaked_client = self.current_malicious_client
        if leaked_client is None or leaked_client not in idxs_users:
            logging.warning(f"未确定恶意客户端或客户端不在参与者中，跳过泄漏模拟")
            return None

        client_idx = list(idxs_users).index(leaked_client)
        leaked_model = local_ws[client_idx]

        # 深拷贝以保存泄漏的模型
        leaked_model_copy = {}
        for k, v in leaked_model.items():
            if isinstance(v, torch.Tensor):
                leaked_model_copy[k] = v.clone().detach().cpu()
            else:
                leaked_model_copy[k] = v

        leak_info = {
            'round': epoch + 1,
            'leaked_client': leaked_client,
            'model_params': leaked_model_copy,
            'leak_type': 'post_training'  # 标记为训练后泄露
        }

        logging.info(f"[训练后泄漏模拟] 第 {epoch + 1} 轮 - 客户端 {leaked_client} 的训练后模型泄漏")

        return leak_info

    def _add_noise_to_client_watermark(self, model_state, client_id, noise_scale):
        """
        对指定客户端的水印区域添加高斯噪声

        Args:
            model_state: 模型参数字典
            client_id: 客户端ID
            noise_scale: 噪声标准差（相对于水印参数值）

        Returns:
            添加噪声后的模型参数字典
        """
        try:
            from utils.key_matrix_utils import KeyMatrixManager
            key_manager = KeyMatrixManager(self.args.key_matrix_path, args=self.args)

            # 深拷贝模型
            noisy_model = {}
            for k, v in model_state.items():
                if isinstance(v, torch.Tensor):
                    noisy_model[k] = v.clone().detach()
                else:
                    noisy_model[k] = v

            # 获取该客户端的水印位置
            positions = key_manager.load_positions(client_id)

            # 构建参数偏移映射
            offset_map, _ = self._build_param_offset_map(model_state)

            # 计算水印区域的参数统计
            watermark_values = []
            for param_name, global_idx in positions:
                local_idx = None
                actual_param_name = None

                # 检查是否可以直接使用
                if param_name in noisy_model:
                    param_flat = noisy_model[param_name].view(-1)
                    if global_idx < param_flat.numel():
                        local_idx = global_idx
                        watermark_values.append(param_flat[local_idx].item())
                        continue

                # 全局索引转换
                if param_name in offset_map:
                    param_offset = offset_map[param_name]
                    param_flat = noisy_model[param_name].view(-1)
                    if param_offset <= global_idx < param_offset + param_flat.numel():
                        local_idx = global_idx - param_offset
                        watermark_values.append(param_flat[local_idx].item())

            # 计算噪声标准差
            if watermark_values:
                value_std = np.std(watermark_values)
                value_mean = np.mean(np.abs(watermark_values))
                # 使用参数值的相对值作为噪声基准
                noise_std = max(value_mean * noise_scale, 1e-6)
            else:
                noise_std = noise_scale

            # 添加噪声
            for param_name, global_idx in positions:
                local_idx = None
                actual_param_name = None

                if param_name in noisy_model:
                    param_flat = noisy_model[param_name].view(-1)
                    if global_idx < param_flat.numel():
                        local_idx = global_idx
                        actual_param_name = param_name

                if actual_param_name is None and param_name in offset_map:
                    param_offset = offset_map[param_name]
                    param_flat = noisy_model[param_name].view(-1)
                    if param_offset <= global_idx < param_offset + param_flat.numel():
                        local_idx = global_idx - param_offset
                        actual_param_name = param_name

                if actual_param_name and local_idx is not None:
                    original_value = param_flat[local_idx].item()
                    noise = np.random.normal(0, noise_std)
                    new_value = original_value + noise
                    param_flat[local_idx] = new_value

            return noisy_model

        except Exception as e:
            logging.warning(f"Failed to add noise to watermark: {e}")
            return model_state

    def _get_watermark_positions_for_client(self, client_id):
        """
        获取指定客户端的水印位置集合

        Args:
            client_id: 客户端ID

        Returns:
            watermark_positions: 集合 {(param_name, param_idx), ...}
        """
        try:
            from utils.key_matrix_utils import KeyMatrixManager
            key_manager = KeyMatrixManager(self.args.key_matrix_path, args=self.args)
            positions = key_manager.load_positions(client_id)
            return set(positions)
        except Exception as e:
            logging.warning(f"Failed to load watermark positions for client {client_id}: {e}")
            return set()

    def _build_param_offset_map(self, model_params):
        """
        构建参数全局偏移映射（用于将全局索引转换为局部索引）

        Args:
            model_params: 模型参数字典

        Returns:
            offset_map: 每个参数的全局起始偏移量字典
            param_order: 参数名列表（按顺序）
        """
        offset_map = {}
        param_order = []
        current_offset = 0

        for name, param in model_params.items():
            # 检查是否为卷积层参数
            is_conv_weight = (
                'conv' in name.lower() and 'weight' in name.lower()
            ) or (
                'downsample.0.weight' in name.lower()
            )

            if is_conv_weight and len(param.shape) == 4:
                offset_map[name] = current_offset
                param_order.append(name)
                current_offset += param.numel()

        return offset_map, param_order

    def _watermark_aggregation(self, local_ws, idxs_users, w_avg):
        """
        服务器端水印聚合：**不做任何水印覆盖**（保持 FedAvg 结果）。

        历史说明
        --------
        本函数曾在提交 4877a2c 中被改为：把 w_avg 中**所有**客户端的水印区域
        P_k (k=0..N-1) 统一覆盖为 encoder_params 权威值。该改动引入了一个
        训练前泄漏追踪的回归，现已回退，原因如下。

        回归机理
        --------
        定制模型 M_k 的水印区域内容由「w_t 的 P_j」决定：

        - 4877a2c 之前：w_t 的 P_j = FedAvg 结果（每轮变化，**各客户端不同**）
          → M_k 的 P_j (j≠k) 是上一轮 FedAvg 的不同值
          → 泄漏者 k 的定制模型中，只有 P_k 是权威值，P_j (j≠k) 是 FedAvg 值
          → 追踪时「泄漏模型 P_k 分片 vs 客户端 k 权威水印」相似度 ≈ 1.0，
            而其它客户端 j 的相似度很低 → 可区分，能正确定位泄漏者

        - 4877a2c 之后：w_t 的 P_j = 权威值（对所有客户端完全相同）
          → M_k 的所有水印区域 P_j 都是权威值
          → 泄漏模型的每个 P_j 分片都等于对应的权威水印
          → 所有客户端的相似度**全部并列在 1.0**，无法区分 → 退化为随机

        实测证据（chestmnist / alexnet / K=5）：
          - 4877a2c 之前（2026-10-21，150 轮）：追踪准确率 100%
          - 4877a2c 之后（2026-10-26）：追踪准确率 3.33%（≈ 随机 1/K）
            逐轮相似度：第 1 轮 0.9987（正确，第 1 轮 w_t 尚未被聚合覆盖），
            第 2 轮起全部并列为 1.0000

        为什么不需要服务器端覆盖
        ----------------------
        水印权威值**本来就在下发阶段被正确写入**：
        `_generate_customized_model` 会把客户端 k 的 P_k 覆盖为权威值，
        `_embed_watermark` 也会在本地训练前把权威值写回模型。

        因此「训练后水印偏差检测」（`_watermark_deviation_detection`）
        并不依赖服务器端聚合阶段的覆盖——它比较的是
        「泄漏模型在 P_leaked 的分片」与「各客户端定制模型在 P_client 的分片」，
        而定制模型的 P_client 恒为权威值。2026-10-21（覆盖之前）的历史结果
        显示该指标当时同样是 100%。

        结论：聚合阶段保持纯 FedAvg，可同时满足
        「训练后偏差检测 100%」与「训练前泄漏追踪 100%」。

        与服务器端权威模型的关系
        ------------------------
        「服务器端持有完整水印」这一需求由**独立对象**
        `self.server_authoritative_model` 满足（见 `_build_server_authoritative_model`）：
        它是 FedAvg 结果叠加全部客户端权威水印的模型副本，
        **不下发给任何客户端**，仅用于服务器端的水印鲁棒性实验。

        因此本函数不需要（也不应该）修改下发用的 `w_t`：
        权威水印写入下发模型的工作由 `_generate_customized_model` 完成
        （只写客户端 k 自己的 P_k），其余区域保持 FedAvg。

        Args:
            local_ws: 本地模型权重列表（仅用于签名，函数不修改）
            idxs_users: 参与训练的客户端ID列表
            w_avg: FedAvg 聚合后的权重字典（不做修改）

        Returns:
            None
        """
        # 不做任何水印覆盖！所有水印位置保持 FedAvg 结果。
        # 水印覆盖仅在 _generate_customized_model 中进行（对客户端自己的 P_k）。
        return None

    def _convert_global_to_local_idx(self, global_idx, param_name, model_state, offset_map):
        """将全局索引转换为局部索引"""
        local_idx = None
        actual_param_name = None

        if param_name in model_state:
            param_size = model_state[param_name].numel()
            if global_idx < param_size:
                actual_param_name = param_name
                local_idx = global_idx

        if actual_param_name is None and param_name in offset_map:
            param_offset = offset_map[param_name]
            param_size = model_state[param_name].numel()
            if param_offset <= global_idx < param_offset + param_size:
                actual_param_name = param_name
                local_idx = global_idx - param_offset

        if actual_param_name is None:
            for name, offset in offset_map.items():
                param_size = model_state[name].numel()
                if offset <= global_idx < offset + param_size:
                    actual_param_name = name
                    local_idx = global_idx - offset
                    break

        return local_idx, actual_param_name

    def _watermark_deviation_detection(self, local_ws, idxs_users, current_round, post_train_leak_info=None):
        """
        水印相似度检测：计算每个客户端的水印区域与泄漏模型的相似度

        原理（与泄露检测一致）：
        - 如果某轮发生泄漏，泄漏模型的来源客户端与该客户端的训练后模型高度相似
        - 通过计算各客户端模型与泄漏模型的相似度，相似度最高的客户端即为泄漏者

        Args:
            local_ws: 本地模型列表
            idxs_users: 参与训练的客户端ID列表
            current_round: 当前训练轮次
            post_train_leak_info: 训练后泄露信息（优先使用）

        Returns:
            detection_result: 检测结果字典
        """
        try:
            from utils.key_matrix_utils import KeyMatrixManager
            key_manager = KeyMatrixManager(self.args.key_matrix_path, args=self.args)

            # 优先使用训练后的泄露信息（最准确）
            if post_train_leak_info is not None:
                leaked_model_state = post_train_leak_info.get('model_params')
                actual_leaked = post_train_leak_info.get('leaked_client')
            else:
                # 查找当前轮次的泄漏记录（训练前的定制模型）
                leaked_model_state = None
                actual_leaked = None
                for record in self.leakage_records:
                    if record.get('round') == current_round:
                        leaked_model_state = record.get('model_params')
                        actual_leaked = record.get('leaked_client')
                        break

            # 如果本轮没有泄漏，则跳过检测
            if leaked_model_state is None:
                logging.info(f"[水印相似度检测] 第 {current_round} 轮未发生泄漏，跳过检测")
                return None

            logging.info(f"[水印相似度检测] 第 {current_round} 轮发生泄漏，实际泄漏者: 客户端 {actual_leaked}")

            # 存储每个客户端的检测结果
            client_assessments = {}
            all_similarities = []

            # 提取泄漏模型中泄漏者的水印区域参数（使用泄漏者的位置）
            leaked_watermark_params = self._extract_single_client_watermark_params(
                leaked_model_state, actual_leaked
            )

            # 对每个客户端进行检测：计算其定制模型的水印区域与泄漏模型中泄漏者水印的相似度
            for client_id in idxs_users:
                # 获取该客户端的定制模型
                if client_id not in self.customized_models:
                    continue
                customized_model = self.customized_models[client_id]

                # 提取该客户端定制模型的水印区域参数
                client_watermark_params = self._extract_single_client_watermark_params(
                    customized_model, client_id
                )

                # 计算余弦相似度
                if len(leaked_watermark_params) > 0 and len(client_watermark_params) > 0:
                    min_len = min(len(leaked_watermark_params), len(client_watermark_params))
                    similarity = self._cosine_similarity(
                        leaked_watermark_params[:min_len],
                        client_watermark_params[:min_len]
                    )
                else:
                    similarity = 0.0

                # 计算水印区域的统计量
                if len(client_watermark_params) > 0:
                    wm_mean = np.mean(client_watermark_params)
                    wm_std = np.std(client_watermark_params)
                else:
                    wm_mean, wm_std = None, None

                client_assessments[client_id] = {
                    'similarity': float(similarity),
                    'watermark_mean': float(wm_mean) if wm_mean is not None else None,
                    'watermark_std': float(wm_std) if wm_std is not None else None,
                }

                all_similarities.append((client_id, similarity))

            # 按相似度降序排序（相似度最高的为可疑）
            all_similarities.sort(key=lambda x: x[1], reverse=True)

            # 为每个客户端添加排名（相似度最高排名1）
            for rank, (cid, sim) in enumerate(all_similarities, 1):
                client_assessments[cid]['similarity_rank'] = rank

            # 检测到的恶意客户端（相似度最高的）
            detected_malicious = all_similarities[0][0] if all_similarities else None

            # 确定阈值（均值 + 2倍标准差）
            if all_similarities:
                sim_values = [sim for _, sim in all_similarities]
                mean_sim = np.mean(sim_values)
                std_sim = np.std(sim_values) if len(sim_values) > 1 else 0
                threshold = mean_sim + 2 * std_sim if std_sim > 0 else mean_sim * 1.2
            else:
                mean_sim, std_sim, threshold = 0.0, 0.0, 0.0

            # 标记可疑客户端（相似度高于阈值的）
            for cid in client_assessments:
                sim = client_assessments[cid]['similarity']
                client_assessments[cid]['is_suspicious'] = sim > threshold

            # 构建检测结果
            detection_result = {
                'round': current_round,
                'total_clients': self.client_num,
                'participating_clients': [int(c) for c in idxs_users],
                'client_assessments': client_assessments,
                'detected_malicious_client': int(detected_malicious) if detected_malicious is not None else None,
                'detection_method': 'watermark_similarity',
                'actual_leaked_client': int(actual_leaked) if actual_leaked is not None else None,
                'is_detection_correct': (actual_leaked == detected_malicious) if actual_leaked is not None and detected_malicious is not None else None,
                'threshold_info': {
                    'mean': float(mean_sim),
                    'std': float(std_sim),
                    'threshold_2sigma': float(threshold)
                }
            }

            # 保存所有相似度值（用于后续统计）
            self.all_detection_deviations.append([sim for _, sim in all_similarities])

            # 打印检测结果日志
            self._log_watermark_detection(detection_result, all_similarities)

            return detection_result

        except Exception as e:
            logging.warning(f"[水印相似度检测] 检测失败: {e}")
            import traceback
            logging.warning(traceback.format_exc())
            return None

    def _compute_client_watermark_similarity(self, client_model, client_id, encoder_params, offset_map):
        """
        计算指定客户端的水印相似度（与该客户端专属的 encoder 切片比较）

        水印值来自 encoder_params，各客户端连续存储（按 client_id 顺序）：
        - 客户端 0: encoder_params[0 : len(positions_0)]
        - 客户端 1: encoder_params[len(positions_0) : len(positions_0)+len(positions_1)]
        - ...

        Args:
            client_model: 客户端模型参数字典
            client_id: 客户端ID
            encoder_params: 编码器参数（完整的水印值）
            offset_map: 参数偏移映射

        Returns:
            similarity: 余弦相似度
            wm_mean: 水印区域参数均值
            wm_std: 水印区域参数标准差
            wm_values: 水印区域参数值列表
        """
        try:
            from utils.key_matrix_utils import KeyMatrixManager
            key_manager = KeyMatrixManager(self.args.key_matrix_path, args=self.args)

            # 获取该客户端的水印位置
            positions = key_manager.load_positions(client_id)

            if not positions:
                return None, None, None, []

            # 计算该客户端在 encoder_params 中的偏移量（累计）
            # 需要知道所有客户端的水印长度来计算偏移
            encoder_offset = 0
            for cid in range(client_id):
                try:
                    cid_positions = key_manager.load_positions(cid)
                    encoder_offset += len(cid_positions)
                except Exception:
                    pass  # 如果加载失败，跳过

            # 提取该客户端专属的 encoder 切片
            enc_slice_start = encoder_offset
            enc_slice_end = enc_slice_start + len(positions)
            client_encoder_slice = encoder_params[enc_slice_start:enc_slice_end]

            # 提取水印区域的参数值
            watermark_values = []

            for param_name, global_idx in positions:
                local_idx, actual_param_name = self._convert_global_to_local_idx(
                    global_idx, param_name, client_model, offset_map
                )

                if actual_param_name and local_idx is not None:
                    if actual_param_name in client_model:
                        param_flat = client_model[actual_param_name].view(-1)
                        if local_idx < param_flat.numel():
                            wm_value = param_flat[local_idx].item()
                            watermark_values.append(wm_value)

            # 计算统计量
            if watermark_values:
                wm_mean = np.mean(watermark_values)
                wm_std = np.std(watermark_values)
            else:
                wm_mean, wm_std = None, None

            # 计算与该客户端专属 encoder 切片的余弦相似度
            if watermark_values and len(client_encoder_slice) > 0:
                # 确保长度一致
                min_len = min(len(watermark_values), len(client_encoder_slice))
                wm_tensor = torch.tensor(watermark_values[:min_len])
                enc_tensor = client_encoder_slice[:min_len].clone().detach().cpu()

                # 统一到 CPU 计算，避免设备不匹配
                similarity = self._cosine_similarity(wm_tensor, enc_tensor)
            else:
                similarity = None

            return similarity, wm_mean, wm_std, watermark_values

        except Exception as e:
            logging.warning(f"[水印相似度检测] 计算客户端 {client_id} 的相似度失败: {e}")
            return None, None, None, []

    def _log_watermark_detection(self, detection_result, sorted_similarities):
        """
        打印水印相似度检测的日志（精简版）
        """
        # 一行汇总：检测 + 实际 + 正确性 + 阈值
        det = detection_result.get('detected_malicious_client')
        act = detection_result.get('actual_leaked_client')
        is_correct = detection_result.get('is_detection_correct')
        status = '✓' if is_correct else ('✗' if is_correct is False else '?')
        th = detection_result['threshold_info']
        logging.info(
            f"[水印检测] 轮次{detection_result['round']} | "
            f"实际C{act} | 检测C{det}(sim={sorted_similarities[0][1]:.4f}) {status} | "
            f"阈值(th={th['threshold_2sigma']:.4f}, mean={th['mean']:.4f})"
        )

        # 仅打印可疑客户端
        for cid in detection_result['participating_clients']:
            assessment = detection_result['client_assessments'].get(cid, {})
            if assessment.get('is_suspicious') or cid in (det, act):
                sim = assessment.get('similarity')
                rank = assessment.get('similarity_rank', '-')
                actual_marker = "(实际)" if cid == act else ""
                det_marker = "[检测]" if cid == det else ""
                logging.info(f"    客户端 {cid}: sim={sim:.4f} (排名{rank}) {det_marker}{actual_marker}")

def main(args):
    logs = {'net_info': None,
            'arguments': {
                'frac': args.frac,
                'local_ep': args.local_ep,
                'local_bs': args.batch_size,
                'lr_inner': args.lr,
                'iid': args.iid,
                'wd': args.wd,
                'optim': args.optim,
                'model_name': args.model_name,
                'dataset': args.dataset,
                'log_interval': args.log_interval,
                'num_classes': args.num_classes,
                'epochs': args.epochs,
                'client_num': args.client_num,
                'console_log': os.path.basename(log_file_name),
                'save_full_weights': getattr(args, 'save_full_weights', True),
                'compress_model': getattr(args, 'compress_model', False),
            }
            }
    fl = FederatedLearningOnChestMNIST(args)
    logg, best_metric_value, best_metric_name = fl.training()
    logs['net_info'] = logg
    # 兼容：总是记录 test_auc；当指标为 acc 时也额外记录
    logs['test_auc'] = {'value': logg.get('best_model_auc', best_metric_value if best_metric_name == 'auc' else 0.0)}
    if best_metric_name == 'acc':
        logs['test_acc'] = {'value': best_metric_value}
    logs['bp_local'] = {'value': False}

    save_dir = os.path.join(args.save_model_dir, args.model_name, args.dataset)
    os.makedirs(save_dir, exist_ok=True)

    now = datetime.now()
    formatted_now = now.strftime("%Y%m%d%H%M")
    # 构建文件名
    enhanced = "_enhanced" if args.watermark_mode == 'enhanced' else ""

    # 根据选择指标命名文件
    watermark_suffix = f"wm_{args.watermark_mode}" if hasattr(args, 'watermark_mode') and args.watermark_mode else "wm_basic"
    file_name = '{}_Dp_{}_iid_{}_{}_ep_{}_le_{}_cn_{}_fra_{:.4f}_{}_{{:.4f}}{}.pkl'.format(
        formatted_now, args.sigma, args.iid, watermark_suffix,
        args.epochs, args.local_ep, args.client_num, args.frac, best_metric_name, enhanced
    )
    file_name = file_name.format(best_metric_value)
    torch.save(logs, os.path.join(save_dir, file_name))
    logging.info(f"训练日志已保存: {file_name}")
    logging.info('-------------------------------Finish--------------------------------------')

    return

if __name__ == '__main__':
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    main(args)