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
    parser.add_argument('--epochs', type=int, default=150, help='total communication rounds')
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
    parser.add_argument('--leak_interval', type=int, default=10,
                        help='攻击与 ΔPCC 评估的执行间隔 (每 N 轮执行一次), '
                             'set to 0 to disable. '
                             '该参数**统一控制**以下全部环节, 它们的触发条件都是 '
                             '(epoch+1) %% leak_interval == 0: '
                             '(1) Mode A 训练前泄漏模拟 + 三档高斯噪声攻击 + '
                             '泄漏源追踪 + Mode A 的 ΔPCC; '
                             '(2) Mode B 恶意客户端的选取 (即是否执行 '
                             'malicious_ft_epochs 轮微调攻击) + 训练后泄漏模拟 + '
                             '水印偏差检测 + Mode B 的 ΔPCC. '
                             '调大该值可显著减少攻击与 ΔPCC 的计算开销 '
                             '(每轮要跑 4 次自编码器重建评估). '
                             '注意: 该间隔同时决定了攻击的发生频率, 不只是采样频率.')
    parser.add_argument('--leak_attack_mode', type=str, default='gaussian_noise', choices=['none', 'gaussian_noise'], help='attack mode after model leakage')
    parser.add_argument('--leak_noise_weak', type=float, default=0.01, help='weak noise scale for level 1 (ratio of mean watermark value)')
    parser.add_argument('--leak_noise_medium', type=float, default=0.05, help='medium noise scale for level 2 (ratio of mean watermark value)')
    parser.add_argument('--leak_noise_strong', type=float, default=0.1, help='strong noise scale for level 3 (ratio of mean watermark value)')

    # -------- 攻击/检测开关 (以攻击为主开关) --------
    #
    # 整个项目只有两种实验场景, 没有中间态:
    #
    #   场景① 鲁棒性 (robustness): 恶意攻击 + 追踪检测全开
    #          回答 "ratio 对水印抗攻击能力的影响"
    #   场景② 保真度 (fidelity):   无恶意攻击, 追踪检测全关
    #          回答 "ratio 对水印保真度本身的影响"
    #
    # 恶意客户端的存在意义就是被检测 —— 攻击存在而没人检测是逻辑上不成立的
    # 中间态, 因此这里用**单一主开关** --no_malicious_attack 来切换场景:
    #   开  (默认)      -> 攻击开, 追踪与检测自动全开
    #   关              -> 攻击关 (malicious_ft_epochs=0, leak_interval=0),
    #                      追踪与检测自动全关
    #
    # 下面对应的两个 --no_xxx 已被移除: 检测从属于主开关, 不再提供
    # "攻击在但没人检测" 的中间态 (那是逻辑上不成立的组合)。
    # 需要精细控制某一种模式时, 请直接改 main.py 里对应的守卫条件。
    parser.add_argument('--no_malicious_attack', action='store_true',
                        default=False,
                        help='switch to the "fidelity" scenario: no malicious '
                             'client at all (malicious_ft_epochs=0, '
                             'leak_interval=0), and leakage tracing + watermark '
                             'similarity detection are disabled automatically. '
                             'Use this when evaluating watermark fidelity only, '
                             'not attack robustness.')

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
    # 这 N 轮是**追加**在联邦本地训练之后的, 不是替换掉它:
    #   恶意客户端每轮 = 联邦段 local_ep 轮 (与诚实客户端一致)
    #                 + 攻击段 malicious_ft_epochs 轮 (不保护水印)
    # 攻击段在"写回权威水印"之后执行, 才能把刚写进去的水印冲淡掉。
    #
    # 注意: 该值**不影响**正常客户端的联邦训练步长, 与 --local_ep 相互独立。
    # 取值 0 时恶意客户端与诚实客户端完全等价 (攻击强度为 0 的干净对照点)。
    parser.add_argument('--malicious_ft_epochs', type=int, default=50,
                        help='extra fine-tuning epochs performed by the malicious client '
                             'AFTER its normal local training (Mode B: local fine-tuning '
                             'attack). This is APPENDED to, not replacing, the normal '
                             'local_ep rounds. 0 disables the extra fine-tuning, making '
                             'the malicious client behave exactly like an honest one. '
                             'Does not affect honest clients. '
                             'Default 50 to match finetune_attack.py --finetune_epochs.')

    # -------- 攻击段的"对齐"参数 (与 finetune_attack.py 保持一致) --------
    #
    # Mode B 的攻击段要与独立攻击脚本 (finetune_attack.py) 语义一致,
    # 这样 main.py 里算出的 ΔPCC 才能与历史攻击实验直接横向对比。
    # 差异点: 优化器类型 / 权重衰减 / 学习率 / 微调数据源。
    parser.add_argument('--attack_optim', type=str, default='sgd',
                        choices=['sgd', 'adam'],
                        help='optimizer used by the Mode B attack phase. '
                             'Matches finetune_attack.py (default sgd, momentum=0.9).')
    parser.add_argument('--attack_weight_decay', type=float, default=1e-4,
                        help='weight decay of the Mode B attack phase optimizer. '
                             'Matches finetune_attack.py (1e-4).')
    parser.add_argument('--attack_lr', type=float, default=None,
                        help='learning rate of the Mode B attack phase. '
                             'None = reuse --lr (default 0.001, same as '
                             'finetune_attack.py --learning_rate).')
    parser.add_argument('--attack_split_ratio', type=float, default=0.8,
                        help='ratio of the test set used as the attack fine-tuning '
                             'data (the rest is the held-out eval split). '
                             'Matches finetune_attack.py --finetune_split_ratio.')
    parser.add_argument('--attack_split_seed', type=int, default=42,
                        help='seed for the attack fine-tuning data split '
                             '(reproducibility). Matches finetune_attack.py --split_seed.')

    # ========================= ΔPCC 评估参数 ========================
    #
    # 用于 Mode A (噪声对水印的影响) 与 Mode B (微调对水印的影响) 的
    # ΔPCC 计算。默认值与 finetune_attack.py / pruning_attack.py 保持一致,
    # 以保证 main.py 与独立攻击脚本的 ΔPCC 处于同一标尺。
    parser.add_argument('--perf_fail_ratio', type=float, default=0.5,
                        help='watermark detection tolerance: the relative ratio of '
                             'autoencoder reconstruction degradation that is still '
                             'tolerated. tau = max(perf_before * this, --tau_abs). '
                             'Matches finetune_attack.py / pruning_attack.py (0.5).')
    parser.add_argument('--tau_abs', type=float, default=0.01,
                        help='absolute floor of the threshold tau (MSE). Prevents tau '
                             'from collapsing when perf_before is tiny, so that ΔPCC is '
                             'comparable across datasets / machines. '
                             'Matches finetune_attack.py / pruning_attack.py (0.01).')
    parser.add_argument('--no_delta_pcc', action='store_true', default=False,
                        help='disable ΔPCC evaluation in Mode A / Mode B. '
                             'Use this to save the ~2.4s per-evaluation overhead '
                             'when only the similarity-based detection is needed.')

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
    # ----------------------------------------------------------------- #
    # 场景联动: 以"恶意攻击"为单一主开关。
    #
    #   场景① 鲁棒性 (默认)      攻击开 + 追踪检测全开
    #   场景② 保真度 (--no_malicious_attack)  攻击关 + 追踪检测全关
    #
    # 攻击存在而没人检测是逻辑上不成立的中间态, 所以这里不提供
    # "半开"组合作为常规用法; --no_leak_tracing / --no_wm_detection 仅作为
    # 精细控制的逃生舱 (例如只跑 Mode A 的追踪曲线)。
    #
    # ----------------------------------------------------------------- #
    # 关于"两个场景能不能混用":
    #
    # 攻击与主任务训练是**严格隔离**的 (见 utils/rng_utils.py 与
    # main.py::_run_malicious_attack):
    #   - 攻击段不进 FedAvg 聚合;
    #   - 攻击段跑在 isolated_rng 里, 不消耗主任务的随机数流。
    # 因此全局模型的训练轨迹与最终准确率在两种场景下**一致**,
    # "有攻击"与"无攻击"的实验结果可以放在一起对比。
    #
    # 但**水印相关**的指标 (wm_cos_to_auth 等) 仍然不同 —— 那正是
    # 攻击要考察的对象, 不是污染。所以两个场景的 wm_* 列不能互相替代。
    # ----------------------------------------------------------------- #
    if getattr(args, 'no_malicious_attack', False):
        if args.malicious_ft_epochs > 0 or args.leak_interval > 0:
            print('[INFO] 场景② 保真度模式: 取消恶意客户端 '
                  f'(malicious_ft_epochs {args.malicious_ft_epochs} → 0, '
                  f'leak_interval {args.leak_interval} → 0), '
                  '泄漏追踪与水印相似度检测同时关闭。')
        args.malicious_ft_epochs = 0
        args.leak_interval = 0
        args.enable_leak_tracing = False
        args.enable_wm_detection = False
    else:
        # 场景①: 攻击必须开着, 追踪与检测全部开启
        args.enable_leak_tracing = True
        args.enable_wm_detection = True

    args.leak_noise_configs = {
        1: args.leak_noise_weak,
        2: args.leak_noise_medium,
        3: args.leak_noise_strong,
    }

    return args
