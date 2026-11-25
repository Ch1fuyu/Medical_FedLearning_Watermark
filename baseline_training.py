"""
基准联邦学习实验（不含水印）—— 作为论文中"无水印基线"的对照组。

本脚本除**水印相关功能**被完全禁用外，其余训练流程与 main.py 保持一致，
以保证基线与水印实验之间的对比是公平的（唯一变量是水印本身）。

与 main.py 对齐的关键点：
  1. 客户端从**本轮下发的全局模型 w_t** 出发（并行 FedAvg，
     而非顺序训练 —— trainer.local_update 是就地训练，必须逐客户端重置）
  2. FedAvg 按客户端**数据量加权**（client_weights），非简单平均
  3. 整型 buffer（如 BN 的 num_batches_tracked）在聚合后保持整型
  4. 评估使用固定的 train_ldr / val_ldr（val 用 test_set，与 main.py 同口径）
  5. 早停用独立的 best_val_acc / best_val_auc 追踪量
  6. 最佳模型保存为 main.py 相同的 checkpoint 结构（.pkl），
     下游脚本（finetune_attack.py 等）可直接加载
  7. 指标同时导出 Excel，字段与 main.py 的 stats_rows 对齐

用法:
    # 不带参数直接跑，全部使用 get_baseline_config() 里的默认值
    python baseline_training.py

    # 覆盖主要参数（批量脚本用的就是这些）
    python baseline_training.py --dataset chestmnist --model_name resnet --client_num 20

    # 其他可选参数
    python baseline_training.py --epochs 150 --local_ep 2 --lr 0.001 --patience 10

批量运行多个组合请用配套脚本：
    python utils/run_baseline_sweep.py --dry_run   # 先看会跑哪些
    python utils/run_baseline_sweep.py --yes       # 正式运行
"""

import copy
import os
import sys
import time
from datetime import datetime
import logging
import gc
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config.globals import set_seed
from models.alexnet import AlexNet
from models.resnet import resnet18
from utils.base import Experiment
from utils.dataset import get_data, DatasetSplit
from utils.trainer_private import TrainerPrivate, TesterPrivate
import pandas as pd



# ========================= 基准测试配置参数 ========================
#: 数据集预设（与 utils/dataset.py、utils/args.py 保持一致）
DATASET_PRESETS = {
    'chestmnist': {'num_classes': 14, 'in_channels': 1, 'input_size': 28,
                   'task_type': 'multilabel'},
    'cifar10': {'num_classes': 10, 'in_channels': 3, 'input_size': 32,
                'task_type': 'multiclass'},
    'cifar100': {'num_classes': 100, 'in_channels': 3, 'input_size': 32,
                 'task_type': 'multiclass'},
}


def get_baseline_config(overrides=None):
    """
    基准测试配置 - 所有参数都在这里设置
    不依赖 args.py 和命令行参数

    Args:
        overrides: 可选的覆盖字典（键为属性名），会覆盖下面的默认值。
                   用于批量脚本按实验维度注入参数。
    """
    config = SimpleNamespace()

    # ==================== 实验基础配置 ====================
    config.gpu = '0'  # GPU设备ID
    config.dataset = 'chestmnist'  # 数据集: 'chestmnist', 'cifar10', 'cifar100'
    config.model_name = 'alexnet'  # 模型: 'alexnet', 'resnet'

    # ==================== 联邦学习参数 ====================
    config.epochs = 150  # 全局训练轮次
    config.local_ep = 2  # 每个客户端的本地训练轮次
    config.batch_size = 128  # 批次大小
    config.client_num = 10  # 客户端数量
    config.frac = 1.0  # 参与训练的客户端比例 (1.0 = 100%)
    config.iid = True  # IID数据分布

    # ==================== 优化器参数 ====================
    config.optim = 'adam'  # 优化器: 'sgd', 'adam'
    config.lr = 0.001  # 学习率
    config.wd = 0.0001  # 权重衰减 (L2正则化)
    config.use_lr_scheduler = True  # 使用余弦退火学习率调度器
    config.dropout_rate = 0.5  # Dropout率

    # ==================== 差分隐私参数 ====================
    config.dp = False  # 启用差分隐私
    config.sigma = 0.1  # 高斯噪声标准差

    # ==================== 损失函数参数 ====================
    config.class_weights = False  # 不使用类别权重
    config.pos_weight_factor = 1.0  # 正样本权重因子（仅在class_weights=True时使用）
    config.use_multiloss = False  # 基准模式不使用多重损失
    config.use_focal_loss = False  # 基准模式不使用Focal Loss

    # ==================== 水印相关参数（基准模式禁用）====================
    config.enable_watermark = False  # 基准模式禁用水印
    config.watermark_mode = 'baseline'
    config.use_key_matrix = False

    # ==================== 保存路径参数 ====================
    config.save_model_dir = 'save'  # 模型保存目录
    config.save_excel_dir = 'save/excel'  # Excel保存目录
    config.log_file = './logs/console_baseline.logs'  # 日志文件路径
    config.data_root = './data'  # 数据集根目录

    # ==================== 其他参数 ====================
    config.log_interval = 1  # 评估间隔
    config.baseline_mode = True  # 基准模式标志
    config.patience = 10  # Early stopping耐心值（如果验证指标连续N轮未提升则停止训练，设置为0禁用）

    # ---- 先应用外部覆盖（允许覆盖上面任何字段）----
    if overrides:
        for key, value in overrides.items():
            if value is None:
                continue
            setattr(config, key, value)

    # ---- 数据集特定参数（根据**最终**的 dataset 自动设置）----
    if config.dataset not in DATASET_PRESETS:
        raise ValueError(
            f"不支持的数据集: {config.dataset} "
            f"(可选: {list(DATASET_PRESETS.keys())})")
    preset = DATASET_PRESETS[config.dataset]
    config.num_classes = preset['num_classes']
    config.in_channels = preset['in_channels']
    config.input_size = preset['input_size']
    config.task_type = preset['task_type']

    # ---- 校验模型类型 ----
    if config.model_name not in ('alexnet', 'resnet', 'resnet18'):
        raise ValueError(
            f"不支持的模型: {config.model_name} (可选: alexnet, resnet)")

    return config


# ========================= 环境准备 ========================
def prepare_environment(config):
    """在**任何 CUDA 初始化之前**设置 GPU 可见性，并设置随机种子。

    注意: config.globals.set_seed() 会调用 torch.cuda.manual_seed()，那会建立
    CUDA context；此后 os.environ['CUDA_VISIBLE_DEVICES'] 就不再生效了。
    因此这里必须先设环境变量、再 set_seed()。
    """
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu
    set_seed()



# ========================= 配置日志系统 ========================
def setup_logging(log_file):
    """配置日志系统"""
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H-%M-%S',
        handlers=[
            logging.StreamHandler(sys.stdout),  # 输出到控制台
            logging.FileHandler(log_file, mode='a', encoding='utf-8')  # 追加模式
        ]
    )


class BaselineFederatedLearning(Experiment):
    """基准联邦学习训练类 - 不包含任何水印功能"""
    
    def __init__(self, args):
        super().__init__(args)
        
        self.args = args
        self.dp = args.dp
        self.sigma = args.sigma
        
        # 强制设置为基准模式
        self.args.enable_watermark = False
        self.args.watermark_mode = 'baseline'
        
        logging.info("=" * 60)
        logging.info("🚀 启动基准联邦学习训练")
        logging.info(f"📊 数据集: {args.dataset}")
        logging.info(f"🏗️ 模型: {args.model_name}")
        logging.info(f"👥 客户端数量: {args.client_num}")
        logging.info(f"📈 训练轮次: {args.epochs}")
        logging.info(f"🔒 差分隐私: {'启用' if args.dp else '禁用'}")
        if args.dp:
            logging.info(f"📊 噪声参数: {args.sigma}")
        logging.info("=" * 60)

    def get_model(self):
        """获取模型"""
        if self.args.model_name == 'alexnet':
            dropout_rate = getattr(self.args, 'dropout_rate', 0.5)
            model = AlexNet(self.args.in_channels, self.args.num_classes, 
                           input_size=self.args.input_size, dropout_rate=dropout_rate)
        elif self.args.model_name in ['resnet', 'resnet18']:
            model = resnet18(num_classes=self.args.num_classes, 
                           in_channels=self.args.in_channels, 
                           input_size=self.args.input_size)
        else:
            raise ValueError(f"不支持的模型: {self.args.model_name}")
        
        logging.info(f"✅ 模型 {self.args.model_name} 初始化完成")
        return model

    def get_trainer(self, model, device):
        """获取训练器 - 使用基础训练器，不包含水印功能"""
        trainer = TrainerPrivate(model, device, self.dp, self.sigma, None, args=self.args)
        logging.info("✅ 基准训练器初始化完成")
        return trainer

    def train(self):
        """执行联邦学习训练（除水印外，与 main.py 的训练流程保持一致）"""
        logging.info("🎯 开始基准联邦学习训练...")

        # 获取数据（与 main.py 一致：只取 train / test 两个划分）
        train_data, test_data, user_groups = get_data(self.args.dataset, self.data_root, self.iid, self.client_num)
        logging.info(f"📊 数据加载完成: 训练集 {len(train_data)} 样本, 测试集 {len(test_data)} 样本")

        # 全局模型
        global_model = self.get_model()

        # 初始化训练器（trainer.model 与 global_model 是同一个对象）
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        trainer = self.get_trainer(global_model, device)

        # ---- 与 main.py 一致：评估用 dataloader 与本地训练 dataloader ----
        # val_ldr 用 test_set，与 main.py 口径一致
        train_ldr = DataLoader(train_data, batch_size=self.args.batch_size,
                               shuffle=False, num_workers=0, pin_memory=False)
        val_ldr = DataLoader(test_data, batch_size=self.args.batch_size * 2,
                             shuffle=False, num_workers=0, pin_memory=False)

        # 本地训练 dataloader（每个客户端一个，shuffle=True）
        local_train_loader = []
        for i in range(self.client_num):
            local_train_loader.append(
                DataLoader(DatasetSplit(train_data, user_groups[i]),
                           batch_size=self.args.batch_size, shuffle=True,
                           num_workers=0, pin_memory=False)
            )

        # 全局模型权重（对应 main.py 的 self.w_t）
        w_t = copy.deepcopy(global_model.state_dict())

        # 训练历史记录
        train_losses = []
        train_accs = []
        train_sample_accs = []
        train_aucs = []
        val_losses = []
        val_accs = []
        val_sample_accs = []
        val_aucs = []

        # 用于保存最佳模型
        best_model_state = None
        best_auc = -np.inf
        best_acc = -np.inf
        best_epoch = 0
        highest_acc_ever = -np.inf
        highest_auc_ever = -np.inf

        # Early Stopping 专用追踪量（与 main.py 一致：与"最佳模型"分开维护，
        # 否则用已被本轮更新的 best_auc 判断会永远判定为"没有提升"）
        patience = getattr(self.args, 'patience', 10)
        use_early_stopping = patience > 0
        early_stop_counter = 0
        best_val_acc = -np.inf
        best_val_auc = -np.inf

        # 决定模型选择依据：ChestMNIST 按 AUC，其他（如 CIFAR-10/100）按准确率
        dataset_key = (self.args.dataset or '').lower()
        select_by_auc = (dataset_key == 'chestmnist')

        # 联邦学习主循环
        for epoch in range(self.args.epochs):
            logging.info(f"\n🔄 轮次 {epoch + 1}/{self.args.epochs}")

            # 均匀采样参与训练的客户端（与 main.py 一致）
            m = max(int(self.args.frac * self.client_num), 1)
            idxs_users = np.random.choice(range(self.client_num), m, replace=False)

            # 客户端本地训练
            local_ws, local_losses = [], []

            for idx in tqdm(idxs_users, desc='Progress: %d / %d' % (epoch + 1, self.args.epochs)):
                # ★ 关键对齐点：每个客户端都从**本轮下发的全局模型 w_t** 出发。
                # trainer.local_update 是就地训练 self.model（与 global_model 同对象），
                # 若不重置，后面的客户端会从上一个客户端的权重继续训练（顺序训练，
                # 而非并行 FedAvg），实测客户端起点偏差可达 24%。
                global_model.load_state_dict(w_t)

                w, loss, acc = trainer.local_update(
                    local_train_loader[idx],
                    self.args.local_ep,
                    self.args.lr,
                    idx,
                    current_epoch=epoch,
                    total_epochs=self.args.epochs
                )
                # 必须深拷贝：local_update 返回的 state_dict 与 self.model 共享存储
                local_ws.append(copy.deepcopy(w))
                local_losses.append(loss)

            # 清理临时变量
            del w, loss, acc

            # 聚合前：计算参与训练的客户端的权重（相对于总数据集），与 main.py 一致
            client_weights = []
            for idx in idxs_users:
                client_weight = len(DatasetSplit(train_data, user_groups[idx])) / len(train_data)
                client_weights.append(client_weight)

            # 联邦平均（按数据量加权，与 main.py 的 _fed_avg 一致）
            w_t = self.federated_averaging(w_t, local_ws, client_weights)
            global_model.load_state_dict(w_t)

            # 清理优化器状态，避免梯度累积（与 main.py 一致）
            if hasattr(trainer, 'optimizer') and trainer.optimizer is not None:
                trainer.optimizer.zero_grad()

            # 平均训练损失
            avg_train_loss = np.mean(local_losses)
            train_losses.append(avg_train_loss)

            # 评估：与 main.py 一致，使用固定的 train_ldr / val_ldr（不再每轮重采样）
            train_metrics = trainer.test(train_ldr)
            val_metrics = trainer.test(val_ldr)

            # (loss, acc_label, auc, acc_sample)
            loss_train_mean, acc_train_label_mean, auc_train, acc_train_sample_mean = train_metrics
            loss_val_mean, acc_val_label_mean, auc_val, acc_val_sample_mean = val_metrics

            train_accs.append(acc_train_label_mean)
            train_sample_accs.append(acc_train_sample_mean)
            train_aucs.append(auc_train)
            val_losses.append(loss_val_mean)
            val_accs.append(acc_val_label_mean)          # 标签级准确率
            val_sample_accs.append(acc_val_sample_mean)  # 样本级准确率
            val_aucs.append(auc_val)

            # 更新历史最高值跟踪（与 main.py 一致）
            if highest_acc_ever < acc_val_label_mean:
                highest_acc_ever = acc_val_label_mean
            if highest_auc_ever < auc_val:
                highest_auc_ever = auc_val

            # 保存最佳模型：使用**当前 FedAvg 聚合模型**，与评估所用权重完全一致
            save_state = global_model.state_dict()
            if select_by_auc:
                if auc_val > best_auc:
                    best_auc = auc_val
                    best_acc = acc_val_label_mean
                    best_epoch = epoch
                    best_model_state = {k: v.detach().cpu().clone()
                                        for k, v in save_state.items()}
                    logging.info(f"⭐ 新的最佳模型! AUC: {best_auc:.4f}")
            else:
                if acc_val_label_mean > best_acc:
                    best_acc = acc_val_label_mean
                    best_auc = auc_val
                    best_epoch = epoch
                    best_model_state = {k: v.detach().cpu().clone()
                                        for k, v in save_state.items()}
                    logging.info(f"⭐ 新的最佳模型! 准确率: {best_acc:.4f}%")

            # 记录训练进度（与 main.py 日志格式一致）
            logging.info(
                f"轮次{epoch + 1} | Train Loss:{avg_train_loss:.4f} Acc:{acc_train_label_mean:.4f} "
                f"AUC:{auc_train:.4f} | Val Loss:{loss_val_mean:.4f} Acc:{acc_val_label_mean:.4f} "
                f"AUC:{auc_val:.4f} | Best Acc:{highest_acc_ever:.4f} Best AUC:{highest_auc_ever:.4f}"
            )

            # Early Stopping检查（与 main.py 一致：使用独立的 best_val_* 追踪量）
            if use_early_stopping:
                if select_by_auc:
                    if auc_val > best_val_auc:
                        best_val_auc = auc_val
                        early_stop_counter = 0
                    else:
                        early_stop_counter += 1
                        if early_stop_counter >= patience:
                            logging.info(f"🛑 Early stopping 触发于轮次 {epoch + 1}。最佳验证AUC: {best_val_auc:.4f}")
                            break
                else:
                    if acc_val_label_mean > best_val_acc:
                        best_val_acc = acc_val_label_mean
                        early_stop_counter = 0
                    else:
                        early_stop_counter += 1
                        if early_stop_counter >= patience:
                            logging.info(f"🛑 Early stopping 触发于轮次 {epoch + 1}。最佳验证准确率: {best_val_acc:.4f}%")
                            break

            # 清理内存
            del local_ws, local_losses
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 保存训练结果
        self.save_results(train_losses, train_accs, train_sample_accs, train_aucs,
                          val_losses, val_accs, val_sample_accs, val_aucs,
                          best_model_state, best_epoch, best_auc, best_acc)

        logging.info("🎉 基准联邦学习训练完成!")
        return global_model

    def federated_averaging(self, global_weights, local_weights, client_weights=None):
        """联邦平均算法（与 main.py 的 _fed_avg 对齐）

        - 按客户端数据量加权（client_weights），而不是简单平均
        - 保留整型 buffer 的 dtype（如 BN 的 num_batches_tracked），
          避免 int64 被 zeros_like + 除法转成 float32 而失真
        """
        if client_weights is None:
            client_weights = [1.0] * len(local_weights)

        total_weight = sum(client_weights)
        normalized_weights = [w / total_weight for w in client_weights]

        weight_sum = sum(normalized_weights)
        if abs(weight_sum - 1.0) > 1e-6:
            logging.warning(f"Weight sum is {weight_sum:.6f}, not 1.0. Normalizing...")
            normalized_weights = [w / weight_sum for w in normalized_weights]

        # 确定目标设备（使用全局权重的设备）
        device = next(iter(global_weights.values())).device

        avg_weights = {}
        for key in global_weights.keys():
            ref = global_weights[key]
            # 整型 buffer（如 BN 的 num_batches_tracked）直接取均值并保持整型，
            # 不能用 zeros_like + 浮点乘加（会因 dtype 不匹配报错）。
            if ref.dtype in (torch.int64, torch.int32, torch.int16, torch.uint8,
                             torch.bool):
                stacked = torch.stack(
                    [w[key].to(device).float() for w in local_weights])
                avg_weights[key] = stacked.mean(dim=0).round().to(ref.dtype)
            else:
                acc = torch.zeros_like(ref)
                for w, coef in zip(local_weights, normalized_weights):
                    acc += w[key].to(device) * coef
                avg_weights[key] = acc.to(ref.dtype)

        return avg_weights

    def save_results(self, train_losses, train_accs, train_sample_accs, train_aucs,
                     val_losses, val_accs, val_sample_accs, val_aucs,
                     best_model_state, best_epoch, best_auc, best_acc):
        """保存训练结果（Excel）与最佳模型（pkl，格式与 main.py 一致）"""
        # 创建结果目录
        save_dir = os.path.join(self.args.save_model_dir, self.args.model_name, self.args.dataset)
        os.makedirs(save_dir, exist_ok=True)

        # 构建结果数据（与 main.py 的 stats_rows 字段对齐）
        results = {
            'round': list(range(1, len(train_losses) + 1)),
            'lr': [self.args.lr] * len(train_losses),
            'local_loss': train_losses,
            'train_loss': train_losses,
            'train_acc_label': train_accs,
            'train_acc_sample': train_sample_accs,
            'train_auc': train_aucs,
            'val_loss': val_losses,
            'val_acc_label': val_accs,
            'val_acc_sample': val_sample_accs,
            'val_auc': val_aucs,
        }

        timestamp = datetime.now().strftime("%Y%m%d%H%M")

        # ---- 保存 Excel 指标（与 main.py 相同的目录与命名风格）----
        try:
            excel_dir = self.args.save_excel_dir
            os.makedirs(excel_dir, exist_ok=True)
            df = pd.DataFrame(results)
            excel_path = os.path.join(
                excel_dir, f'metrics_{self.args.model_name}_{self.args.dataset}_{timestamp}.xlsx')
            df.to_excel(excel_path, index=False, engine='openpyxl')
            logging.info(f"📊 Excel metrics saved to: {excel_path}")
        except Exception as e:
            logging.warning(f"Failed to export Excel metrics: {e}")

        # ---- 保存最佳模型（.pkl，结构与 main.py 完全一致）----
        # 采用 main.py 的 checkpoint 结构:
        #   {'net_info': {...'best_model': [state_dict]...},
        #    'arguments': {...}, 'test_auc': {...}}
        # 这样下游脚本（finetune_attack.py 等）可以直接 load 并读取
        #   checkpoint['net_info']['best_model'][0]
        if best_model_state is not None:
            select_by_auc = (self.args.dataset or '').lower() == 'chestmnist'
            best_metric_name = 'auc' if select_by_auc else 'acc'
            best_metric_value = best_auc if select_by_auc else best_acc

            net_info = {
                'best_train_acc': max(train_accs) if train_accs else -np.inf,
                'best_train_loss': min(train_losses) if train_losses else np.inf,
                'val_acc': val_accs,
                'val_loss': val_losses,
                'val_auc': val_aucs,
                'local_loss': train_losses,
                'best_model_acc': best_acc,
                'best_model_auc': best_auc,
                'best_model': [best_model_state],
                'highest_acc_ever': max(val_accs) if val_accs else -np.inf,
                'highest_auc_ever': max(val_aucs) if val_aucs else -np.inf,
            }

            checkpoint = {
                'net_info': net_info,
                'arguments': {
                    'frac': self.args.frac,
                    'local_ep': self.args.local_ep,
                    'local_bs': self.args.batch_size,
                    'lr_inner': self.args.lr,
                    'iid': self.args.iid,
                    'wd': self.args.wd,
                    'optim': self.args.optim,
                    'model_name': self.args.model_name,
                    'dataset': self.args.dataset,
                    'log_interval': self.args.log_interval,
                    'num_classes': self.args.num_classes,
                    'in_channels': self.args.in_channels,
                    'input_size': self.args.input_size,
                    'epochs': self.args.epochs,
                    'client_num': self.args.client_num,
                    'sigma': self.args.sigma,
                    'dp': self.args.dp,
                    'use_lr_scheduler': self.args.use_lr_scheduler,
                    'save_full_weights': True,
                    'compress_model': False,
                },
                'test_auc': {'value': best_auc},
            }
            if best_metric_name == 'acc':
                checkpoint['test_acc'] = {'value': best_acc}
            checkpoint['bp_local'] = {'value': False}

            model_filename = (
                f'{timestamp}_Dp_{self.args.sigma}_iid_{self.args.iid}'
                f'_wm_baseline_ep_{self.args.epochs}_le_{self.args.local_ep}'
                f'_cn_{self.args.client_num}_fra_{self.args.frac:.4f}'
                f'_{best_metric_name}_{best_metric_value:.4f}.pkl'
            )
            model_path = os.path.join(save_dir, model_filename)
            torch.save(checkpoint, model_path)

            logging.info(f"🏆 最佳模型已保存 ({best_metric_name.upper()}: {best_metric_value:.4f}, 轮次: {best_epoch + 1})")
            logging.info(f"📁 模型路径: {model_path}")
        else:
            logging.warning("⚠️ 没有找到最佳模型状态，跳过模型保存")


def parse_args(argv=None):
    """解析命令行参数。

    所有参数都是**可选**的；不传时用 get_baseline_config() 里的默认值，
    因此直接 `python baseline_training.py` 的行为与改动前一致。
    """
    import argparse

    parser = argparse.ArgumentParser(
        description='基准联邦学习实验（不含水印）',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # ---- 批量实验的主要三个维度 ----
    parser.add_argument('--dataset', type=str, default=None,
                        choices=list(DATASET_PRESETS.keys()),
                        help='数据集')
    parser.add_argument('--model_name', type=str, default=None,
                        choices=['alexnet', 'resnet'],
                        help='模型架构')
    parser.add_argument('--client_num', type=int, default=None,
                        help='客户端数量')

    # ---- 其余常用参数（可选覆盖）----
    parser.add_argument('--epochs', type=int, default=None, help='全局训练轮次')
    parser.add_argument('--local_ep', type=int, default=None, help='本地训练轮次')
    parser.add_argument('--batch_size', type=int, default=None, help='批次大小')
    parser.add_argument('--frac', type=float, default=None, help='客户端参与比例')
    parser.add_argument('--lr', type=float, default=None, help='学习率')
    parser.add_argument('--wd', type=float, default=None, help='权重衰减')
    parser.add_argument('--optim', type=str, default=None,
                        choices=['sgd', 'adam'], help='优化器')
    parser.add_argument('--iid', dest='iid', action='store_true', default=None,
                        help='使用 IID 数据分布')
    parser.add_argument('--non_iid', dest='iid', action='store_false',
                        help='使用 Non-IID 数据分布')
    parser.add_argument('--dp', dest='dp', action='store_true', default=None,
                        help='启用差分隐私噪声')
    parser.add_argument('--sigma', type=float, default=None, help='高斯噪声标准差')
    parser.add_argument('--patience', type=int, default=None,
                        help='Early stopping 耐心值（0 = 禁用）')
    parser.add_argument('--no_lr_scheduler', dest='use_lr_scheduler',
                        action='store_false', default=None,
                        help='禁用余弦退火学习率调度器')
    parser.add_argument('--gpu', type=str, default=None, help='GPU设备ID')

    # ---- 输出路径 ----
    parser.add_argument('--save_model_dir', type=str, default=None,
                        help='模型保存根目录')
    parser.add_argument('--save_excel_dir', type=str, default=None,
                        help='Excel 保存目录')
    parser.add_argument('--log_file', type=str, default=None, help='日志文件路径')

    return parser.parse_args(argv)


def main(argv=None):
    """主函数"""
    cli = parse_args(argv)

    # 把命令行里显式给出的参数转成覆盖字典（None 表示未指定，保留默认值）
    overrides = {k: v for k, v in vars(cli).items() if v is not None}

    # 获取基准测试配置（默认值 + 命令行覆盖）
    args = get_baseline_config(overrides)

    # ★ 设置 GPU 可见性 + 随机种子（必须在 CUDA 初始化之前）
    prepare_environment(args)

    # 配置日志系统
    setup_logging(args.log_file)

    logging.info("=" * 80)
    logging.info("🚀 启动基准联邦学习训练脚本 (Baseline Mode)")
    logging.info("=" * 80)
    logging.info("")
    logging.info("📋 实验配置参数:")
    logging.info("-" * 80)
    logging.info(f"  🔹 数据集配置:")
    logging.info(f"     - 数据集: {args.dataset}")
    logging.info(f"     - 类别数: {args.num_classes}")
    logging.info(f"     - 输入通道: {args.in_channels}")
    logging.info(f"     - 数据根目录: {args.data_root}")
    logging.info("")
    logging.info(f"  🔹 模型配置:")
    logging.info(f"     - 模型架构: {args.model_name}")
    logging.info(f"     - Dropout率: {args.dropout_rate}")
    logging.info("")
    logging.info(f"  🔹 联邦学习参数:")
    logging.info(f"     - 全局训练轮次: {args.epochs}")
    logging.info(f"     - 本地训练轮次: {args.local_ep}")
    logging.info(f"     - 客户端数量: {args.client_num}")
    logging.info(f"     - 参与比例: {args.frac * 100:.0f}%")
    logging.info(f"     - 数据分布: {'IID' if args.iid else 'Non-IID'}")
    logging.info(f"     - Early Stopping耐心值: {args.patience} {'(已启用)' if args.patience > 0 else '(已禁用)'}")
    logging.info("")
    logging.info(f"  🔹 优化器参数:")
    logging.info(f"     - 优化器: {args.optim.upper()}")
    logging.info(f"     - 学习率: {args.lr}")
    logging.info(f"     - 权重衰减: {args.wd}")
    logging.info(f"     - 批次大小: {args.batch_size}")
    logging.info(f"     - 学习率调度器: {'启用' if args.use_lr_scheduler else '禁用'}")
    logging.info("")
    logging.info(f"  🔹 隐私保护:")
    logging.info(f"     - 差分隐私: {'✅ 启用' if args.dp else '❌ 禁用'}")
    if args.dp:
        logging.info(f"     - 噪声参数 σ: {args.sigma}")
    logging.info("")
    logging.info(f"  🔹 水印状态:")
    logging.info(f"     - 水印嵌入: {'启用' if args.enable_watermark else '❌ 禁用 (基准模式)'}")
    logging.info("")
    logging.info(f"  🔹 保存路径:")
    logging.info(f"     - 模型保存: {args.save_model_dir}")
    logging.info(f"     - 日志文件: {args.log_file}")
    logging.info("-" * 80)
    logging.info("")
    
    # 创建实验实例
    experiment = BaselineFederatedLearning(args)
    
    # 开始训练
    start_time = time.time()
    try:
        logging.info("🏁 开始训练...")
        logging.info("")
        model = experiment.train()
        end_time = time.time()
        
        # 计算训练时间
        total_seconds = end_time - start_time
        hours = int(total_seconds // 3600)
        minutes = int((total_seconds % 3600) // 60)
        seconds = int(total_seconds % 60)
        
        logging.info("")
        logging.info("=" * 80)
        logging.info("🎉 基准联邦学习训练成功完成!")
        logging.info(f"⏱️  总训练时间: {hours}小时 {minutes}分钟 {seconds}秒 ({total_seconds:.2f}秒)")
        logging.info("=" * 80)
        
    except KeyboardInterrupt:
        logging.warning("\n⚠️  训练被用户中断")
        raise
    except Exception as e:
        logging.error(f"\n❌ 训练过程中发生错误: {e}")
        import traceback
        logging.error(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()

