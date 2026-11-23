import argparse
from typing import Dict, Any


def parser_args():
    parser = argparse.ArgumentParser()

    # ========================= 基础配置参数 ========================
    parser.add_argument('--gpu', default='0', type=str, help='GPU device ID')

    # ========================= 数据集和模型参数 ========================
    parser.add_argument('--dataset', type=str, default='cifar100', choices=['chestmnist', 'cifar10', 'cifar100'], help='name of dataset')
    parser.add_argument('--model_name', type=str, default='alexnet', choices=['alexnet', 'resnet'], help='model architecture name')
    parser.add_argument('--num_classes', default=None, type=int, help='number of classes')
    parser.add_argument('--in_channels', type=int, default=None, help='input channels')
    parser.add_argument('--preset', type=str, default=None, help='experiment preset name for one-click config')
    parser.add_argument('--override', type=str, default=None, help='comma-separated key=value overrides')

    # ========================= 联邦学习核心参数 ========================
    parser.add_argument('--epochs', type=int, default=1, help='total communication rounds')
    parser.add_argument('--local_ep', type=int, default=2, help='local epochs per client: E')
    parser.add_argument('--batch_size', type=int, default=128, help='local batch size: B')
    parser.add_argument('--client_num', type=int, default=5, help='number of clients: K')
    parser.add_argument('--frac', type=float, default=1, help='fraction of participating clients: C')
    parser.add_argument('--iid', action='store_true', default=True, help='IID data distribution')

    # ========================= 优化器参数 ========================
    parser.add_argument('--optim', type=str, default='adam', choices=['sgd', 'adam'], help='optimizer type')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate for local updates')
    parser.add_argument('--wd', type=float, default=1e-5, help='weight decay (L2 regularization)')
    parser.add_argument('--use_lr_scheduler', action='store_true', default=False, help='use cosine annealing learning rate scheduler')
    parser.add_argument('--dropout_rate', type=float, default=0.5, help='dropout rate for AlexNet classifier')

    # ========================= 训练控制参数 ========================
    parser.add_argument('--log_interval', default=1, type=int, help='evaluation interval')
    parser.add_argument('--patience', type=int, default=0, help='early stopping patience (number of rounds without improvement)')
    parser.add_argument('--baseline_mode', action='store_true', default=False, help='run baseline training without watermark')

    # ========================= 损失函数参数 ========================
    parser.add_argument('--class_weights', action='store_true', default=False, help='use class weights for imbalanced dataset')

    # ========================= 多重损失函数参数 (MultiLoss) ========================
    parser.add_argument('--use_drift_reg', action='store_true', default=True, help='enable drift penalty in watermark regularization ablation')
    parser.add_argument('--no_drift_reg', action='store_false', dest='use_drift_reg', help='disable drift penalty in watermark regularization ablation')
    parser.add_argument('--use_margin_reg', action='store_true', default=True, help='enable margin penalty in watermark regularization ablation')
    parser.add_argument('--no_margin_reg', action='store_false', dest='use_margin_reg', help='disable margin penalty in watermark regularization ablation')
    parser.add_argument('--margin_ratio', type=float, default=0.001, help='margin threshold ratio relative to non-watermark gradients')
    parser.add_argument('--drift_lambda', type=float, default=1.0, help='weight for drift penalty term')
    parser.add_argument('--margin_lambda', type=float, default=1.0, help='weight for margin penalty term')
    parser.add_argument('--multiloss_alpha_early', type=float, default=5e-5, help='alpha value for early training phase')
    parser.add_argument('--multiloss_alpha_late', type=float, default=1e-4, help='alpha value for late training phase')
    parser.add_argument('--watermark_grad_target_ratio', type=float, default=0.3, help='target ratio of watermark gradient to non-watermark gradient; set to 0 to disable watermark gradient capping')
    parser.add_argument('--watermark_grad_min_scale_factor', type=float, default=None,
                        help='lower bound of the watermark gradient scaling factor; '
                             'caps how far the watermark region gradient can be suppressed '
                             '(e.g. 0.01 = at most 1%% of the original). '
                             'When the natural wm/non_wm ratio R is far above '
                             'target_ratio, the achieved ratio becomes '
                             'min_scale_factor * R instead of the strict target. '
                             'Default: models.losses.multi_loss.MultiLoss.DEFAULT_MIN_SCALE_FACTOR')

    # ========================= 水印与密钥矩阵配置 ========================
    parser.add_argument('--enable_watermark', action='store_true', default=True, help='enable watermark embedding')
    parser.add_argument('--watermark_mode', type=str, default='enhanced', choices=['enhanced', 'normal'], help='watermark embedding mode')
    parser.add_argument('--use_key_matrix', action='store_true', default=True, help='use saved key matrices to embed watermark after local training')
    parser.add_argument('--key_matrix_dir', type=str, default='save/key_matrix', help='directory containing generated key matrices')

    # ========================= 模型泄漏追踪配置 ========================
    parser.add_argument('--enable_leakage_tracking', action='store_true', default=False, help='enable model leakage tracking simulation and detection')
    parser.add_argument('--no_source_tracing', action='store_false', dest='enable_source_tracing', help='disable leakage source tracing while keeping customized model distribution')
    parser.add_argument('--leak_interval', type=int, default=1, help='leak simulation interval (every N rounds), set to 0 to disable')
    parser.add_argument('--leak_attack_mode', type=str, default='gaussian_noise', choices=['none', 'gaussian_noise'], help='attack mode after model leakage')
    parser.add_argument('--leak_noise_weak', type=float, default=0.01, help='weak noise scale for level 1 (ratio of mean watermark value)')
    parser.add_argument('--leak_noise_medium', type=float, default=0.05, help='medium noise scale for level 2 (ratio of mean watermark value)')
    parser.add_argument('--leak_noise_strong', type=float, default=0.1, help='strong noise scale for level 3 (ratio of mean watermark value)')

    # -------- 检测开关 (只关"检测", 保留"攻击") --------
    # 这两个开关把「恶意客户端的攻击行为」与「泄漏追踪/相似度检测」解耦。
    #
    # 背景: main.py 里"本轮谁是恶意客户端"由泄漏模拟阶段决定, 而恶意客户端
    # 的 --malicious_ft_epochs 清洗式微调正是 Mode B 攻击的核心。因此如果
    # 直接用 --leak_interval 0 关掉检测, 会连恶意客户端一起取消, 训练动态
    # 随之改变 (相当于换成"没有攻击"的对照实验), 而不只是省时间。
    #
    # 下面两个开关让你可以只关闭昂贵的检测/追踪计算, 保持训练行为不变:
    #   --no_leak_tracing   关闭 Mode A: 模型泄漏模拟 + 泄漏源追踪
    #                      (省下 3 档噪声 x K 客户端的余弦相似度计算)
    #   --no_wm_detection   关闭 Mode B: 训练后泄漏模拟 + 水印相似度检测
    #                      (省下每轮 K 客户端的水印区域提取与相似度计算)
    #
    # 两者都关闭时, 恶意客户端的微调攻击也一并取消:
    #   检测全部关闭 = 这批实验不再评估任何攻击检测能力, 那就没有必要再让
    #   恶意客户端多跑 10 轮清洗式微调 (实测约占单轮训练时间的 45%)。
    #   除非显式指定 --keep_malicious_attack, 否则自动把恶意客户端微调轮数置 0,
    #   训练退化为"所有客户端都正常训练"的干净基线, 大幅节省时间。
    parser.add_argument('--no_leak_tracing', action='store_false',
                        dest='enable_leak_tracing', default=True,
                        help='disable Mode A (pre-training leakage simulation + '
                             'source tracing). Saves 3 noise levels x K clients '
                             'cosine similarities per round.')
    parser.add_argument('--no_wm_detection', action='store_false',
                        dest='enable_wm_detection', default=True,
                        help='disable Mode B (post-training leakage simulation + '
                             'watermark similarity detection). Saves K clients '
                             'watermark extraction + similarity per round.')
    parser.add_argument('--keep_malicious_attack', action='store_true',
                        default=False,
                        help='keep the malicious client\'s extra fine-tuning even '
                             'when both detections are disabled. By default, '
                             'disabling both detections also sets '
                             '--malicious_ft_epochs to 0 (no malicious client), '
                             'because the experiment no longer evaluates attack '
                             'detection and the extra fine-tuning is pure overhead.')

    # -------- 本地微调攻击 (Mode B) 的额外微调步长 --------
    # 恶意客户端在完成正常的联邦本地训练之后, 再追加 N 轮"清洗式"微调,
    # 目的是把下发模型中写入的权威水印进一步冲淡, 模拟真实的"拿到模型后
    # 反复本地微调以规避水印检测"的攻击者行为。
    #
    # 这 N 轮微调严格遵循攻击者约束:
    #   - 使用与联邦本地训练**一致**的学习率 (args.lr)
    #   - 使用与联邦本地训练**一致**的批量大小 (args.batch_size)
    #   - 使用该客户端的**本地数据** (与联邦本地训练同一个 dataloader)
    #   - **不执行**水印梯度缩放 (skip_gradient_scaling=True)
    #   - **不执行**参数恢复 (不把权威水印写回模型)
    #
    # 注意: 该值**不影响**正常客户端的联邦训练步长, 与 --local_ep 相互独立。
    parser.add_argument('--malicious_ft_epochs', type=int, default=10,
                        help='extra fine-tuning epochs performed by the malicious client '
                             'after its normal local training (Mode B: local fine-tuning attack). '
                             '0 disables the extra fine-tuning. '
                             'Does not affect honest clients.')

    # ========================= 差分隐私参数 ========================
    parser.add_argument('--dp', action='store_true', default=False, help='enable differential privacy')
    parser.add_argument('--sigma', type=float, default=0.1, help='Gaussian noise standard deviation')

    # ========================= 保存路径参数 ========================
    parser.add_argument('--save_excel_dir', type=str, default='save/excel', help='directory to save Excel metrics')
    parser.add_argument('--save_model_dir', type=str, default='save', help='directory to save model files')
    parser.add_argument('--log_file', type=str, default='./logs/console.logs', help='log file path')
    parser.add_argument('--data_root', type=str, default='./data', help='dataset root directory for downloads and cache')

    # ========================= 模型存档格式参数 ========================
    parser.add_argument('--save_full_weights', action='store_true', default=True,
                        help='save full network weights in the checkpoint (required by pruning/finetune attacks)')
    parser.add_argument('--no_save_full_weights', action='store_false', dest='save_full_weights',
                        help='save only watermark-region params in the checkpoint (much smaller, NOT loadable by attacks)')
    parser.add_argument('--compress_model', action='store_true', default=False,
                        help='compress saved weights to float16 (saves space, but pruning attacks need exact 0/non-zero values)')
    parser.add_argument('--no_compress_model', action='store_false', dest='compress_model',
                        help='save weights in float32 without compression')

    args = parser.parse_args()

    from .key_matrix_utils import get_key_matrix_path
    import os

    args.key_matrix_path = get_key_matrix_path(args.key_matrix_dir, args.model_name, args.client_num)

    if not os.path.exists(args.key_matrix_path):
        print(f'⚠️  警告: 密钥矩阵目录不存在: {args.key_matrix_path}')
        print(f'   请先运行: python train_key_matrix.py --model_type {args.model_name} --client_num {args.client_num}')
        args.key_matrix_path = args.key_matrix_dir
    else:
        print(f'✅ 找到密钥矩阵目录: {args.key_matrix_path}')

    DATASET_PRESETS: Dict[str, Dict[str, Any]] = {
        'chestmnist': {
            'task_type': 'multilabel',
            'num_classes': 14,
            'in_channels': 1,
            'input_size': 28,
            'normalize_mean': [0.5],
            'normalize_std': [0.5],
            'default_batch_size': 128,
            'metrics': ['loss', 'acc_label', 'acc_sample', 'auc'],
        },
        'cifar10': {
            'task_type': 'multiclass',
            'num_classes': 10,
            'in_channels': 3,
            'input_size': 32,
            'normalize_mean': [0.4914, 0.4822, 0.4465],
            'normalize_std': [0.2470, 0.2435, 0.2616],
            'default_batch_size': 128,
            'metrics': ['loss', 'top1'],
        },
        'cifar100': {
            'task_type': 'multiclass',
            'num_classes': 100,
            'in_channels': 3,
            'input_size': 32,
            'normalize_mean': [0.5071, 0.4867, 0.4408],
            'normalize_std': [0.2675, 0.2565, 0.2761],
            'default_batch_size': 128,
            'metrics': ['loss', 'top1'],
        },
        'imagenet': {
            'task_type': 'multiclass',
            'num_classes': 1000,
            'in_channels': 3,
            'input_size': 224,
            'normalize_mean': [0.485, 0.456, 0.406],
            'normalize_std': [0.229, 0.224, 0.225],
            'default_batch_size': 256,
            'metrics': ['loss', 'top1'],
        },
    }

    MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
        'resnet': {'default_variant': 'cifar'},
        'alexnet': {'default_variant': 'imagenet'},
    }

    EXPERIMENT_PRESETS: Dict[str, Dict[str, Any]] = {
        'cifar10_resnet18_baseline': {'dataset': 'cifar10', 'model_name': 'resnet', 'optim': 'sgd', 'lr': 0.1, 'epochs': 200, 'batch_size': 128},
        'cifar100_resnet_baseline': {'dataset': 'cifar100', 'model_name': 'resnet', 'optim': 'sgd', 'lr': 0.1, 'epochs': 200, 'batch_size': 128},
        'imagenet_resnet18_baseline': {'dataset': 'imagenet', 'model_name': 'resnet', 'optim': 'sgd', 'lr': 0.1, 'epochs': 90, 'batch_size': 256},
    }

    def _apply_simple_overrides(namespace: argparse.Namespace, overrides: str):
        if not overrides:
            return
        for pair in [p.strip() for p in overrides.split(',') if p.strip()]:
            if '=' not in pair:
                continue
            key, value = pair.split('=', 1)
            key = key.strip()
            value = value.strip()
            if not hasattr(namespace, key):
                continue
            current = getattr(namespace, key)
            if isinstance(current, bool):
                value = value.lower() in ('1', 'true', 'yes', 'y', 'on')
            elif isinstance(current, int):
                value = int(value)
            elif isinstance(current, float):
                value = float(value)
            setattr(namespace, key, value)

    if args.preset and args.preset in EXPERIMENT_PRESETS:
        for key, value in EXPERIMENT_PRESETS[args.preset].items():
            setattr(args, key, value)

    ds_key = (args.dataset or '').lower()
    if ds_key in DATASET_PRESETS:
        ds_cfg = DATASET_PRESETS[ds_key]
        if args.num_classes is None:
            args.num_classes = ds_cfg['num_classes']
        if args.in_channels is None:
            args.in_channels = ds_cfg['in_channels']
        if getattr(args, 'task_type', None) is None:
            args.task_type = ds_cfg['task_type']
        if args.batch_size == 128 and 'default_batch_size' in ds_cfg:
            args.batch_size = ds_cfg['default_batch_size']
        args.input_size = ds_cfg['input_size']
        args.normalize_mean = ds_cfg['normalize_mean']
        args.normalize_std = ds_cfg['normalize_std']
        args.metrics = ds_cfg['metrics']

    if args.model_name in MODEL_PRESETS:
        args.model_variant = MODEL_PRESETS[args.model_name]['default_variant']

    if not hasattr(args, 'task_type'):
        args.task_type = 'multiclass'
    if not hasattr(args, 'input_size'):
        args.input_size = 224
    if not hasattr(args, 'normalize_mean'):
        args.normalize_mean = [0.5]
    if not hasattr(args, 'normalize_std'):
        args.normalize_std = [0.5]
    if not hasattr(args, 'metrics'):
        args.metrics = ['loss']

    _apply_simple_overrides(args, args.override)

    if args.baseline_mode:
        args.enable_watermark = False
        args.use_key_matrix = False
        args.enable_leakage_tracking = False

    # ----------------------------------------------------------------- #
    # 检测开关联动: 两个检测都关闭时, 一并取消恶意客户端的清洗式微调。
    #
    # 理由: 这批实验已经不再评估任何攻击检测能力 (不产出 trace/detection
    # 结果), 恶意客户端再额外跑 N 轮微调就纯属浪费。实测恶意客户端的
    # --malicious_ft_epochs 微调约占单轮训练时间的 45%。
    #
    # --keep_malicious_attack 可以保留攻击 (用于"关了检测但仍想训练带攻击的
    # 模型"这类特殊需求)。
    #
    # 同时把 leak_interval 置 0, 让"本轮谁是恶意客户端"的判定也一并关闭。
    # ----------------------------------------------------------------- #
    if (not getattr(args, 'enable_leak_tracing', True)
            and not getattr(args, 'enable_wm_detection', True)
            and not getattr(args, 'keep_malicious_attack', False)):
        if args.malicious_ft_epochs > 0:
            print('[INFO] 检测 (Mode A/B) 已全部关闭 → 自动取消恶意客户端的 '
                  f'清洗式微调 (malicious_ft_epochs {args.malicious_ft_epochs} → 0), '
                  '训练退化为干净基线以节省时间。'
                  '如需保留攻击, 加 --keep_malicious_attack。')
        args.malicious_ft_epochs = 0
        args.leak_interval = 0

    args.leak_noise_configs = {
        1: args.leak_noise_weak,
        2: args.leak_noise_medium,
        3: args.leak_noise_strong,
    }

    return args
