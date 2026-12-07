import numpy as np
import torch
import torch.nn.functional as F
from torch import optim
from models.light_autoencoder import LightAutoencoder
from utils.key_matrix_utils import KeyMatrixManager
from utils.attack_phase import run_aligned_attack_phase
try:
    from sklearn.metrics import roc_auc_score
except Exception:
    roc_auc_score = None


def accuracy(output, target, top_k=(1,)):
    with torch.no_grad():
        # 使用sigmoid和阈值
        pred_prob = torch.sigmoid(output)
        pred_binary = pred_prob > 0.5
        
        # 标签级准确率
        label_correct = (pred_binary == target).float().mean()
        
        # 样本级准确率
        sample_correct = torch.all(pred_binary == target, dim=1).float().mean()
        
        # 返回标签级准确率作为主要指标
        return [label_correct * 100.0, sample_correct * 100.0]

class TesterPrivate(object):
    def __init__(self, model, device, verbose=False, args=None):
        self.model = model
        self.device = device
        self.verbose = verbose
        self.args = args

    def test(self, dataloader):
        self.model.to(self.device)
        self.model.eval()

        loss_meter = 0
        acc_meter = 0  # 标签级准确率
        sample_acc_meter = 0  # 样本级准确率
        run_count = 0
        
        # 用于AUC计算的累积数据
        all_y_true = []
        all_y_score = []

        with torch.no_grad():
            for load in dataloader:
                data, target = load[:2]
                data = data.to(self.device)
                target = target.to(self.device)

                pred = self.model(data)

                if self.args is not None and getattr(self.args, 'task_type', 'multiclass') == 'multiclass':
                    # 多分类
                    loss_meter += F.cross_entropy(pred, target, reduction='sum').item()
                    preds_top1 = pred.argmax(dim=1)
                    label_acc = (preds_top1 == target).float().mean() * 100.0
                    sample_acc = label_acc
                    acc_meter += label_acc.item() * data.size(0) / 100.0
                    sample_acc_meter += sample_acc.item() * data.size(0) / 100.0
                    probs = torch.softmax(pred, dim=1)
                    if self.verbose and run_count == 0:
                        correct_first = (preds_top1 == target).sum().item()
                        print(f"First batch - Top1 Acc: {label_acc:.4f}% ({correct_first}/{data.size(0)})")
                    all_y_true.append(target.detach().cpu().numpy())
                    all_y_score.append(probs.detach().cpu().numpy())
                else:
                    # 多标签/二分类
                    loss_meter += F.binary_cross_entropy_with_logits(pred, target.float(), reduction='sum').item()
                    acc_results = accuracy(pred, target)
                    label_acc = acc_results[0]
                    sample_acc = acc_results[1]
                    acc_meter += label_acc.item() * data.size(0) / 100.0
                    sample_acc_meter += sample_acc.item() * data.size(0) / 100.0
                    pred_prob = torch.sigmoid(pred)
                    if self.verbose and run_count == 0:
                        pred_normal = torch.all(pred_prob < 0.5, dim=1).sum().item()
                        print(f"First batch - Label-level accuracy: {label_acc:.4f}%, Sample-level accuracy: {sample_acc:.4f}%, Predicted normal samples: {pred_normal}/{data.size(0)}")
                    all_y_true.append(target.detach().cpu().numpy())
                    all_y_score.append(pred_prob.detach().cpu().numpy())

                run_count += data.size(0)

        loss_meter /= run_count
        acc_meter /= run_count
        sample_acc_meter /= run_count

        # 确保acc_meter是标量
        if hasattr(acc_meter, 'item'):
            acc_meter = acc_meter.item()

        # 计算整体AUC
        auc_val = 0.0
        if len(all_y_true) > 0 and roc_auc_score is not None:
            try:
                # 合并所有batch的数据
                y_true_all = np.concatenate(all_y_true, axis=0)
                y_score_all = np.concatenate(all_y_score, axis=0)
                if self.args is not None and getattr(self.args, 'task_type', 'multiclass') == 'multiclass':
                    try:
                        auc_val = roc_auc_score(y_true_all, y_score_all, multi_class='ovr', average='macro')
                    except Exception:
                        auc_val = 0.0
                else:
                    # 多标签宏平均
                    valid_classes = []
                    for i in range(y_true_all.shape[1]):
                        if len(np.unique(y_true_all[:, i])) > 1:  # 确保有0和1两种标签
                            valid_classes.append(i)
                    if len(valid_classes) > 0:
                        auc_scores = []
                        for i in valid_classes:
                            try:
                                auc_i = roc_auc_score(y_true_all[:, i], y_score_all[:, i])
                                auc_scores.append(auc_i)
                            except Exception:
                                continue
                        if len(auc_scores) > 0:
                            auc_val = np.mean(auc_scores)  # 宏平均
            except Exception as e:
                print(f"AUC计算错误: {e}")
                auc_val = 0.0

        # 为保持接口一致性并扩展多指标，返回 (loss, acc_label, auc, acc_sample)
        return loss_meter, acc_meter, float(auc_val), sample_acc_meter

class TrainerPrivate(object):
    def __init__(self, model, device, dp, sigma, random_positions, args=None):
        self.optimizer = None
        self.model = model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tester = TesterPrivate(model, device, args=args)
        self.dp = dp
        self.sigma = sigma
        self.random_positions = random_positions  # 加入随机位置列表
        self.args = args  # 添加参数对象
        self._key_manager = None
        self.position_dict = random_positions  # 为了兼容性，添加这个属性

    def get_loss_function(self, pred, target):
        """根据任务类型计算损失：multiclass 用 CrossEntropy；其他用 BCEWithLogits。"""
        if self.args is not None and getattr(self.args, 'task_type', 'multiclass') == 'multiclass':
            return F.cross_entropy(pred, target)
        if self.args is None or not self.args.class_weights:
            return F.binary_cross_entropy_with_logits(pred, target.float())
        
        # 计算类别权重
        pos_counts = target.sum(dim=0)
        neg_counts = target.shape[0] - pos_counts
        pos_weights = torch.zeros_like(pos_counts, dtype=torch.float32, device=pred.device)
        for i in range(len(pos_counts)):
            if pos_counts[i] > 0 and neg_counts[i] > 0:
                pos_weights[i] = (neg_counts[i] / pos_counts[i]) * self.args.pos_weight_factor
            else:
                pos_weights[i] = 1.0
        pos_weights = torch.clamp(pos_weights, min=0.1, max=10.0)
        
        return F.binary_cross_entropy_with_logits(pred, target.float(), pos_weight=pos_weights)

    def _compute_accuracy(self, pred, target):
        """根据任务类型计算准确率（百分比）。"""
        if self.args is not None and getattr(self.args, 'task_type', 'multiclass') == 'multiclass':
            preds_top1 = pred.argmax(dim=1)
            return (preds_top1 == target).float().mean() * 100.0
        return accuracy(pred, target)[0]

    # ----------------------------------------------------------------- #
    # 联邦段 (FedAvg 的贡献)
    # ----------------------------------------------------------------- #
    def local_update(self, dataloader, local_ep, lr, client_id, **kwargs):
        """本地更新 —— **只做联邦段** (local_ep 轮)。

        攻击段已拆分到 :meth:`attack_finetune`, 由 main.py 在联邦段之后
        显式调用。这样做是为了保证 **攻击与主任务训练严格隔离**:

        - 联邦段对所有客户端 (含恶意客户端) 完全一致: 照常写回权威水印。
          恶意客户端在联邦段与诚实客户端**逐位等价**。
        - 攻击段的产物**不进入 FedAvg 聚合** (main.py 只把联邦段结果放进
          local_ws), 也不会扰动全局随机数流 (见 utils/rng_utils.isolated_rng)。

        因此, 在不同的 --malicious_ft_epochs 下, 联邦训练轨迹与最终全局
        模型应当**完全一致** —— 攻击强度只影响"被泄露的那个模型"。

        Returns:
            (state_dict, mean_loss, mean_acc) —— 联邦段的结果。
        """
        self.model.to(self.device)  # 确保模型在正确的设备上
        self.model.train()

        # 提取 current_epoch 和 total_epochs（用于全局学习率调度）
        current_epoch = kwargs.get('current_epoch', 0)
        total_epochs = kwargs.get('total_epochs', 100)

        # 联邦段**始终**写回权威水印 —— 恶意客户端在联邦段与诚实客户端
        # 完全一致, 这样它的聚合贡献才与诚实客户端可比。
        # （攻击段不写回, 那部分语义在 attack_finetune 里。）
        skip_watermark_restore = bool(kwargs.get('skip_watermark_restore', False))

        adjusted_lr = self._resolve_lr(lr, current_epoch, total_epochs)
        self.optimizer = self._build_optimizer(adjusted_lr)

        epoch_loss, epoch_acc = self._run_training_phase(
            dataloader=dataloader,
            n_epochs=local_ep,
            phase_tag='FL',
            client_id=client_id,
            adjusted_lr=adjusted_lr,
        )

        # ---- 联邦段结束后写回权威水印 ----
        # 恶意客户端在联邦段也要写回: 攻击段随后再把它冲淡, 这才是
        # "下发模型带着权威水印 -> 攻击者微调冲淡" 的完整语义。
        if not skip_watermark_restore:
            self._write_back_watermark(client_id)

        # 如果启用差分隐私（DP），为每个参数添加噪声
        self._apply_dp_noise()

        return self.model.state_dict(), np.mean(epoch_loss), np.mean(epoch_acc)

    # ----------------------------------------------------------------- #
    # 攻击段 (恶意客户端的额外本地微调) —— 严格隔离在联邦训练之外
    # ----------------------------------------------------------------- #
    def attack_finetune(self, dataloader, attack_epochs, lr, client_id,
                        current_epoch=0, total_epochs=100):
        """恶意客户端的额外"清洗式"微调 (Mode B 攻击)。

        语义: 在联邦段结果之上**追加** N 轮本地微调, 目的是把下发模型中
        写入的权威水印冲淡, 模拟"拿到模型后反复本地微调以规避水印检测"
        的攻击者行为。

        攻击者约束:
          - 与联邦本地训练**一致**的学习率 (lr) 与批量大小 (同一个 dataloader)
          - 使用该客户端的**本地数据**
          - **不执行**参数恢复 (不把权威水印写回)

        隔离保证 (需要 main.py 配合):
          - 本方法**只**产出"被泄露的那个模型", 该结果不进入 FedAvg 聚合;
          - 调用方用 utils.rng_utils.isolated_rng 包住本方法, 因此攻击段
            消耗的随机数 (dataloader shuffle / dropout) 不会泄漏到主任务
            训练轨迹上。

        Returns:
            攻击后模型的 state_dict (深拷贝, 与 self.model 解耦);
            attack_epochs <= 0 时返回 None。
        """
        if not attack_epochs or attack_epochs <= 0:
            return None

        self.model.to(self.device)
        self.model.train()

        adjusted_lr = self._resolve_lr(lr, current_epoch, total_epochs)

        # 攻击段与 finetune_attack.py 严格对齐:
        #   - 独立的优化器 (SGD momentum=0.9, wd=1e-4)
        #   - 纯主任务损失 (BCEWithLogits / CrossEntropy)
        #   - 不做梯度裁剪
        #   - 攻击段结束后**不**写回权威水印, 也**不**加 DP 噪声
        # 这样 main.py 里算出的 ΔPCC 才能与独立攻击脚本直接对比。
        run_aligned_attack_phase(
            model=self.model,
            dataloader=dataloader,
            attack_epochs=attack_epochs,
            lr=adjusted_lr,
            task_type=getattr(self.args, 'task_type', 'multilabel'),
            optim_type=getattr(self.args, 'attack_optim', 'sgd'),
            weight_decay=getattr(self.args, 'attack_weight_decay', 1e-4),
            device=self.device,
            phase_tag='ATK',
            client_id=client_id,
        )

        # 深拷贝: 返回值必须与 self.model 解耦, 否则调用方后续再训练
        # self.model 会把这个"快照"一起改掉。
        return {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    # ----------------------------------------------------------------- #
    # 内部工具
    # ----------------------------------------------------------------- #
    def _resolve_lr(self, lr, current_epoch, total_epochs):
        """按全局轮次计算当前学习率 (联邦段与攻击段必须一致)。"""
        if self.args and getattr(self.args, 'use_lr_scheduler', False):
            import math
            progress = current_epoch / total_epochs  # 0 到 1
            lr_min = lr * 0.01
            return lr_min + (lr - lr_min) * (1 + math.cos(math.pi * progress)) / 2
        return lr

    def _build_optimizer(self, adjusted_lr):
        """按 args.optim 构建优化器。"""
        if self.args and hasattr(self.args, 'optim'):
            if self.args.optim.lower() == 'adam':
                return torch.optim.Adam(
                    self.model.parameters(), lr=adjusted_lr,
                    weight_decay=getattr(self.args, 'wd', 0.0))
            return torch.optim.SGD(
                self.model.parameters(), lr=adjusted_lr, momentum=0.9,
                weight_decay=getattr(self.args, 'wd', 0.0))
        return torch.optim.SGD(self.model.parameters(), lr=adjusted_lr, momentum=0.9)

    def _apply_dp_noise(self):
        """差分隐私噪声 (若启用)。"""
        if self.dp:
            for param in self.model.parameters():
                param.data = param.data + torch.normal(
                    torch.zeros(param.size()), self.sigma).to(self.device)

    def _write_back_watermark(self, client_id):
        """把该客户端的权威水印写回模型。

        联邦段结束后调用 —— 恶意客户端在联邦段**也要**写回 (与诚实客户端
        一致), 这样它的聚合贡献才与诚实客户端可比; 攻击段再把它冲淡。
        """
        if self.args is None or not getattr(self.args, 'use_key_matrix', False):
            return

        try:
            # 获取该客户端的水印位置：优先使用保存的密钥矩阵；否则回退到随机位置
            if self._key_manager is None:
                try:
                    # 初始化KeyMatrixManager，支持水印缩放
                    self._key_manager = KeyMatrixManager(
                        self.args.key_matrix_path,
                        args=self.args
                    )
                except Exception as e:
                    print(f"[Watermark Warning] Failed to load KeyMatrixManager: {e}. Fallback to random positions.")
                    self._key_manager = None

            if self._key_manager is not None:
                try:
                    position_dict = self._key_manager.load_positions(client_id)
                except Exception as e:
                    print(f"[Watermark Warning] Failed to load positions for client {client_id}: {e}. Fallback to random positions.")
                    position_dict = self.random_positions[client_id]
            else:
                position_dict = self.random_positions[client_id]

            # 加载编码器
            encoder = LightAutoencoder().encoder.to(self.device)
            encoder_path = getattr(self.args, 'encoder_path', None)
            if not encoder_path:
                encoder_path = os.path.join('./save/autoencoder', 'encoder.pth')
            if torch.cuda.is_available():
                encoder.load_state_dict(torch.load(encoder_path, weights_only=False))
            else:
                encoder.load_state_dict(torch.load(encoder_path, map_location=self.device, weights_only=False))

            with torch.no_grad():
                encoder_flat = torch.cat([param.view(-1) for param in encoder.parameters()])

                # ========== 计算该客户端在 encoder_flat 中的专属切片 ==========
                # 水印值来自 encoder_flat，各客户端连续存储（按 client_id 顺序）
                # 客户端 k 的水印值 = encoder_flat[offset_k : offset_k + len(positions_k)]
                position_dict = self._key_manager.load_positions(client_id)
                encoder_offset = 0
                for cid in range(client_id):
                    try:
                        cid_positions = self._key_manager.load_positions(cid)
                        encoder_offset += len(cid_positions)
                    except Exception:
                        pass
                enc_slice_start = encoder_offset
                enc_slice_end = enc_slice_start + len(position_dict)
                client_encoder_slice = encoder_flat[enc_slice_start:enc_slice_end]

                # 使用KeyMatrixManager的embed_watermark方法，自动处理缩放
                # 必须传递 self.model 以确保参数顺序与密钥矩阵生成时一致
                model_params = dict(self.model.named_parameters())
                watermarked_params = self._key_manager.embed_watermark(
                    model_params, client_id, client_encoder_slice, model=self.model
                )

            # 将水印参数更新到模型中
            for name, param in self.model.named_parameters():
                if name in watermarked_params:
                    param.data.copy_(watermarked_params[name])

        except Exception as e:
            print(f"[Watermark Warning] Failed to embed watermark for client {client_id}: {e}")

    def _run_training_phase(self, dataloader, n_epochs, phase_tag, client_id, adjusted_lr):
        """跑 n_epochs 轮本地训练, 返回 (epoch_loss 列表, epoch_acc 列表)。"""
        epoch_loss, epoch_acc = [], []

        for epoch in range(n_epochs):
            loss_meter = 0.0
            acc_meter = 0.0
            run_count = 0  # 统计总样本数

            for batch_idx, (x, y) in enumerate(dataloader):
                x, y = x.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()

                # 前向传播
                pred = self.model(x)

                # 计算损失
                loss = self.get_loss_function(pred, y)

                # 计算准确率（按样本加权）
                batch_acc = self._compute_accuracy(pred, y)
                acc_meter += batch_acc.item() * x.size(0) / 100.0

                # 反向传播
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                # 记录损失（按样本加权）
                loss_meter += loss.item() * x.size(0)
                run_count += x.size(0)

            # 样本平均
            loss_meter /= run_count
            acc_meter /= run_count

            epoch_loss.append(loss_meter)
            epoch_acc.append(acc_meter)

            # 简洁输出：只在最后epoch打印
            if epoch + 1 == n_epochs:
                from tqdm import tqdm
                tqdm.write(f"C{client_id} {phase_tag} E{epoch+1}/{n_epochs}: "
                           f"L={loss_meter:.4f} A={acc_meter:.4f} LR={adjusted_lr:.6f}")

        return epoch_loss, epoch_acc

    def local_update_with_no_fl(self, dataloader, local_ep, lr):
        self.model.train()
        
        # 根据args.optim参数选择优化器
        if self.args and hasattr(self.args, 'optim'):
            if self.args.optim.lower() == 'adam':
                self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=getattr(self.args, 'wd', 0.0))
            else:  # 默认使用SGD
                self.optimizer = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=0.9, weight_decay=getattr(self.args, 'wd', 0.0))
        else:
            # 向后兼容：如果没有args或optim参数，使用SGD
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=0.9)

        epoch_loss, epoch_acc = [], []

        for epoch in range(local_ep):
            loss_meter = 0.0
            acc_meter = 0.0
            run_count = 0  # 统计总样本数

            for batch_idx, (x, y) in enumerate(dataloader):
                x, y = x.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()

                # 前向传播
                pred = self.model(x)

                # 计算损失
                loss = self.get_loss_function(pred, y)

                # 计算准确率（按样本加权）
                batch_acc = self._compute_accuracy(pred, y)
                acc_meter += batch_acc.item() * x.size(0) / 100.0

                # 反向传播
                loss.backward()
                self.optimizer.step()

                # 记录损失（按样本加权）
                loss_meter += loss.item() * x.size(0)
                run_count += x.size(0)

            # 样本平均
            loss_meter /= run_count
            acc_meter /= run_count

            epoch_loss.append(loss_meter)
            epoch_acc.append(acc_meter)

        return self.model.state_dict(), np.mean(epoch_loss), np.mean(epoch_acc)


    def test(self, dataloader):
        return self.tester.test(dataloader)
