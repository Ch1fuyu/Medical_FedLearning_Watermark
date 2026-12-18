# Medical Federated Learning with Watermarking

基于联邦学习的医学图像分类项目，集成可溯源水印（密钥矩阵 + 见证点），
支持单客户端泄漏追踪、抗合谋归因，以及微调 / 剪枝 / 加噪等攻击实验。

## 🚀 快速开始

### 环境准备
```bash
pip install torch torchvision numpy pandas scikit-learn tqdm matplotlib openpyxl
```

### 1. 训练自编码器（水印编码器）
```bash
python train_autoencoder.py
```

### 2. 生成密钥矩阵
```bash
# 单套（默认分支 / 传统水印基线）
python train_key_matrix.py --model_type resnet --client_num 10 --dataset chestmnist

# 抗合谋分支：按配置表一次性铺好全部 (数据集, 模型, 客户端数) 组合
python generate_all_key_matrices.py
```

### 3. 联邦学习训练
```bash
# 直接改 utils/args.py 顶部的 EXPERIMENT_CONFIG，然后：
python main.py

# 或临时用命令行覆盖某一项
python main.py --model_name resnet --dataset chestmnist --client_num 10 --epochs 100
```

### 4. 抗合谋评测（K=2/3，多种攻击并排）
```bash
python main.py --no_config_center \
    --dataset chestmnist --model_name alexnet \
    --epochs 150 --local_ep 2 --batch_size 128 \
    --optim adam --lr 0.001 --watermark_grad_target_ratio 0.3 \
    --collusion_only --collusion_sizes 2,3 \
    --collusion_attack_mode all --collusion_leak_stage post_training
```
复现细节（环境版本、密钥矩阵、预期输出）见
[docs/REPRODUCE_COLLUSION.md](docs/REPRODUCE_COLLUSION.md)。

### 5. 批量实验
```bash
python utils/run_sweep.py            # 按脚本里的 MODE / 遍历维度顺序跑
python utils/run_sweep.py --dry_run  # 只打印将执行的命令
```

### 6. 攻击实验
```bash
# 微调攻击
python finetune_attack.py --model_path ./save/resnet/chestmnist/<model>.pkl

# 剪枝攻击
python pruning_attack.py --model_path ./save/resnet/chestmnist/<model>.pkl
```

## 📊 支持的数据集

| 数据集 | 类型 | 类别数 | 任务 |
|--------|------|--------|------|
| ChestMNIST | 医学图像 | 14 | 多标签分类 |
| CIFAR-10 | 自然图像 | 10 | 多分类 |
| CIFAR-100 | 自然图像 | 100 | 多分类 |

## 🏗️ 项目结构

```
├── main.py                       # 联邦学习主程序（训练 + 泄漏评测 + 汇总）
├── generate_all_key_matrices.py  # 批量生成密钥矩阵（抗合谋分支，新机器首选）
├── train_key_matrix.py           # 单套密钥矩阵生成
├── train_autoencoder.py          # 自编码器训练
├── finetune_attack.py            # 微调攻击实验
├── pruning_attack.py             # 剪枝攻击实验
├── demo_collusion_attribution.py  # 抗合谋归因演示（可读性优先）
├── models/                       # 模型定义
│   ├── resnet.py                 # ResNet18
│   ├── alexnet.py                # AlexNet
│   └── light_autoencoder.py
├── config/
│   ├── globals.py                # 全局路径与随机种子
│   └── collusion_presets*.json   # 抗合谋配置表（K -> 客户端数 / design_K）
├── utils/                        # 工具模块
│   ├── args.py                   # 参数中心 + 实验配置中心 EXPERIMENT_CONFIG
│   ├── collusion_resistant.py    # 见证点设计 / 嵌入 / 解码
│   ├── collusion_presets.py      # 抗合谋配置表解析与校验
│   ├── witness_secret.py         # 见证点密钥持久化
│   ├── watermark_reconstruction.py # 水印重建
│   ├── delta_pcc_utils.py        # ΔPCC 侵权评估
│   ├── main_delta_pcc.py         # ΔPCC 评估器
│   ├── dataset.py                # 数据处理
│   ├── trainer_private.py        # 训练器
│   ├── trainer_private_enhanced.py # 增强水印训练器
│   ├── run_sweep.py              # 批量实验脚本
│   └── plot_sweep_similarity_delta_pcc.py # sweep 结果绘图
├── docs/
│   └── REPRODUCE_COLLUSION.md    # 抗合谋实验复现文档
├── tests/                        # 单元测试
└── save/                         # 结果保存
    ├── autoencoder/              # 自编码器权重
    ├── key_matrix/               # 默认分支密钥矩阵
    ├── key_matrix_collusion/     # 抗合谋分支密钥矩阵
    ├── collusion/                # 合谋归因结果 JSON
    ├── trace/                    # 泄漏追踪结果 JSON
    └── excel/                    # 实验结果表格
```

## 🔧 核心功能

### 水印系统
- **密钥矩阵生成**：为每个客户端分配唯一的水印位置（Singer 差集 / BIBD）
- **水印嵌入**：训练过程中把水印写入模型参数
- **见证点（抗合谋）**：任意两个客户端的见证点交集不超过 1，多客户端平均后仍可归因
- **水印验证**：支持水印提取和完整性验证
- **ΔPCC 评估**：量化水印完整性变化并判定是否侵权（ΔPCC < 1.0 判定侵权）

### 联邦学习
- **多客户端训练**：支持 IID / 非 IID 数据分布
- **模型聚合**：FedAvg
- **隐私保护**：可选差分隐私噪声（`--dp`）
- **梯度缩放**：用 `watermark_grad_target_ratio` 控制水印区梯度占比

### 攻击实验
- **单客户端泄漏追踪**：相似度排序定位泄漏源
- **抗合谋归因**：纯参数平均 / 私有微调 / 水印区加噪，计数解码 + 简约性规模估计
- **微调 / 剪枝攻击**：评估水印鲁棒性
- **完整性评估**：量化攻击对水印的破坏程度

## ⚙️ 主要参数

参数优先级：**命令行 > utils/args.py 的 EXPERIMENT_CONFIG > argparse 默认值**。
批量脚本请加 `--no_config_center` 关闭配置中心。

```bash
# 基础配置
--model_name resnet              # 模型类型 (resnet / alexnet)
--dataset chestmnist             # chestmnist / cifar10 / cifar100
--client_num 10                  # 客户端数量（抗合谋模式下配置表默认值，显式给出则优先）
--epochs 150                     # 通信轮数
--local_ep 2                     # 客户端本地训练轮数
--batch_size 128
--frac 1.0                       # 每轮参与比例
--iid                            # IID 数据划分
--optim adam                     # adam / sgd
--lr 0.001
--wd 1e-5

# 水印配置
--watermark_mode enhanced        # enhanced / normal
--use_key_matrix                 # 使用密钥矩阵（默认开启）
--watermark_grad_target_ratio 0.3 # 水印梯度 / 非水印梯度目标比例，0 关闭 capping

# 抗合谋评测
--collusion_only                 # 一键切换：关单客户端泄漏、开合谋检测
--collusion_sizes 2,3            # 同时评测的合谋规模
--collusion_interval 10          # 每 N 轮模拟一次合谋
--collusion_attack_mode all      # none / finetune / gaussian_noise / all
--collusion_leak_stage post_training  # pre_training / post_training

# 隐私保护
--dp                             # 启用差分隐私噪声
--sigma 0.1                      # 噪声强度

# 配置中心
--no_config_center               # 不应用 EXPERIMENT_CONFIG（批量脚本用）
```

## 📈 实验结果

项目支持多种评估指标：
- **准确率 / AUC**：模型分类性能
- **水印完整性**：水印提取成功率
- **ΔPCC 值**：水印参数相关性变化（ΔPCC < 1.0 判定侵权）
- **合谋归因准确率**：按合谋规模 K 与攻击档位分组统计

每次实验结束会在终端打印汇总（训练结果、合谋归因、最佳模型、训练耗时），
并导出 Excel 到 `save/excel/`。

## 📝 注意事项

- 确保 GPU 内存充足（建议 8GB+）
- 数据文件需放在 `data/` 目录
- 训练结果保存在 `save/` 目录
- 支持 Windows 多进程兼容
- 抗合谋模式下密钥矩阵目录必须与 `(模型, 客户端数, 数据集)` 配套，
  不匹配时程序会直接退出并给出修复命令

## 📄 许可证

本项目仅供学术研究使用。
