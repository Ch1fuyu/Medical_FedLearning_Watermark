"""
自动化运行脚本 - 手动配置参数运行 main.py

使用方法:
    python utils/run_sweep.py

只需在下面的遍历维度里定义你要变化的参数，其他使用 args.py 的默认值

遍历维度
--------
每个维度（DATASETS / MODELS / CLIENT_NUMS / GRAD_TARGET_RATIOS /
MALICIOUS_FT_EPOCHS）都会与其他维度**笛卡尔积**组合，生成全部实验。
要临时关掉某个维度，把对应列表设为 ``None``。

    DATASETS      = ['chestmnist', 'cifar10', 'cifar100'] -> None 表示不遍历
    MODELS        = ['alexnet', 'resnet']                 -> None 表示不遍历
    CLIENT_NUMS   = ['5', '10', '20']                     -> None 表示不遍历
    GRAD_TARGET_RATIOS = [...]                            -> None 表示不遍历
    MALICIOUS_FT_EPOCHS = [...]                           -> None 表示不遍历

当前配置 (18 个实验)
---------------------
    3 数据集 × 2 模型 × 3 客户端数 × 1 攻击强度(ft=50) = 18

``GRAD_TARGET_RATIOS`` 固定为 ``None`` (沿用默认值 0.3),
``MALICIOUS_FT_EPOCHS`` 固定为 ``[50]``。

watermark_grad_target_ratio 遍历
--------------------------------
``--watermark_grad_target_ratio`` 控制**水印区梯度被压制到什么程度**：

- ``target_ratio = 0``：**完全关闭梯度缩放**。``models/losses/multi_loss.py``
  里判断 ``target_ratio > 0`` 不成立，capping 整段被跳过，水印区梯度
  原样保留（只受优化器本身影响）。
- ``target_ratio > 0``：当水印区/非水印区梯度比例超过该阈值时，把水印区
  梯度等比缩放，压到 ``target_ratio`` 倍（缩放系数下限见 ``multi_loss.py``
  的 ``MultiLoss.DEFAULT_MIN_SCALE_FACTOR``，默认 0.01，
  可用 ``--watermark_grad_min_scale_factor`` 覆盖）。

因此 ratio 越大 = 水印区被压得越少 = 水印信号保留越多，但主任务精度
受任务梯度推动得也越多。这个维度扫的就是这条**精度-鲁棒性权衡曲线**。

注意 clamp 下限
--------------
缩放系数被 ``clamp(min=min_scale_factor, max=1.0)`` 限制，因此：

- 所需系数 >= 下限时：能精确达成目标比例；
- 所需系数 < 下限时：被截断到下限，实际达成比例 = 下限 × 原始比例
  （略高于 target_ratio）。

实测训练中的原始比例 R ≈ 0.87~1.0，因此 ``target_ratio >= 0.1`` 时
下限**不会生效**，目标都能精确达成。解读结果时请对照 Excel 里的
``wm_grad_ratio_mean``（capping 前）与 ``wm_grad_ratio_after_cap_mean``
（capping 后）两列。

输出目录
--------
每个实验写到**自己的目录**，互不覆盖，事后可直接按目录名区分 ratio：

    save/excel/sweep/<实验名>/metrics_<model>_<dataset>_<时间戳>.xlsx
    logs/sweep_<实验名>.logs

其中 ``<实验名>`` 形如 ``ratio_off_cifar10_alexnet_5clients_rob``
（``ratio_off`` 表示 ratio=0，即完全关闭梯度缩放；``rob`` 表示鲁棒性场景）。

扫描恶意客户端微调轮数时还会加上 ``ft<N>`` 标签，例如
``ratio_off_chestmnist_alexnet_20clients_ft10_rob``。

（Excel 文件名本身只含 model/dataset/时间戳，**不含 ratio 与场景**，
所以必须靠独立目录来区分。）

实验场景
--------
整个项目只有两种实验场景，由 ``EXPERIMENT_MODE`` 单一开关切换：

    EXPERIMENT_MODE = 'robustness'   (默认, 目录后缀 rob)
        恶意攻击 + 泄漏追踪 + 水印相似度检测 全部开启。
        回答 "ratio 对水印**抗攻击能力**的影响"。

    EXPERIMENT_MODE = 'fidelity'     (目录后缀 fid)
        无恶意攻击 (malicious_ft_epochs=0)，追踪与检测同时关闭。
        回答 "ratio 对水印**保真度**的影响"。

恶意客户端的存在意义就是被检测，"攻击在但没人检测"是逻辑上不成立的
中间态，因此不提供半开组合。

**重要**：攻击与主任务训练是**严格隔离**的 —— 攻击段不进 FedAvg 聚合，
也不消耗主任务的随机数流（见 ``utils/rng_utils.py``）。因此两种场景下
全局模型的训练轨迹与最终准确率**一致**，结果可以放在一起对比；
但水印相关指标（``wm_cos_to_auth`` 等）仍然不同，那正是攻击要考察的对象。

命令行也可以临时切换：
    python utils/run_sweep.py --mode fidelity
"""

import argparse
import itertools
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# 获取项目根目录（run_sweep.py 的父目录）
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
MAIN_PY_PATH = PROJECT_ROOT / 'main.py'

# ========================= 在这里定义你的实验配置 =========================
# 每个字典代表一次实验，按顺序执行
# 只需填写需要变化的参数，其他自动使用 args.py 的默认值
#
# 当前调查: watermark_grad_target_ratio 对水印鲁棒性的影响
# 固定 optim=adam / lr=0.001，遍历 水印梯度比例 × 数据集 × 模型 × 客户端数

# ---- 所有实验共享的固定配置 ----
BASE_CONFIG = {
    '--optim': 'adam',
    '--lr': '0.001',
    # 通信轮数 / 本地步长 / 批大小 —— 与 utils/run_baseline_sweep.py 的
    # BASE_CONFIG 保持一致, 保证水印实验与无水印基线可直接对照。
    '--epochs': '150',
    '--local_ep': '2',
    '--batch_size': '128',
    '--frac': '1.0',
    '--patience': '10',
    # 攻击与 ΔPCC 的执行间隔 (每 N 轮一次)。
    # 该参数统一控制 Mode A (噪声追踪 + ΔPCC) 与 Mode B (微调攻击 + ΔPCC),
    # 设为 10 表示每 10 轮做一次攻击与 ΔPCC, 相比每轮都做可大幅减少
    # 自编码器重建评估的开销 (每轮 4 次)。
    '--leak_interval': '10',
}

# ---- 实验场景开关 (以恶意攻击为主开关) ----
# 整个项目只有两种实验场景, 没有中间态:
#
#   场景① 鲁棒性 (robustness)  EXPERIMENT_MODE = 'robustness'
#          恶意攻击开 + 追踪检测全开
#          回答 "ratio 对水印抗攻击能力的影响"
#
#   场景② 保真度 (fidelity)    EXPERIMENT_MODE = 'fidelity'
#          无恶意攻击 + 追踪检测全关
#          回答 "ratio 对水印保真度本身的影响"
#
# 恶意客户端的存在意义就是被检测 —— "攻击在但没人检测"是逻辑上不成立的
# 中间态, 所以这里只用一个主开关切换场景, 不提供半开组合。
#
# 实测 (chestmnist / alexnet / K=5, 单轮):
#   场景① 攻击+检测全开 : 约 91 秒/轮
#   场景② 无攻击       : 约 50 秒/轮
#   -> 恶意客户端那 10 轮清洗式微调吃掉约 45% 的训练时间
#
# 重要: 攻击与主任务训练是**严格隔离**的 (攻击段不进 FedAvg 聚合, 也不消耗
# 主任务的随机数流, 见 utils/rng_utils.py)。因此两个场景下全局模型的训练
# 轨迹与最终准确率**一致**, 可以放在一起对比; 但水印相关指标 (wm_cos_to_auth
# 等) 仍然不同 —— 那正是攻击要考察的对象, 不是污染。
#
# 实验目录名会带上场景标签 (rob / fid), 避免两批结果混在一起。
#
# ★ 本轮实验必须用 'robustness' (场景①)。
#   'fidelity' 会传 --no_malicious_attack, 而 args.py 里该开关会把
#   malicious_ft_epochs 强制归 0 并关闭 leak_interval —— 那样 ft=50 的
#   攻击与全部检测都不会发生, 本轮实验就失去意义了。
EXPERIMENT_MODE = 'robustness'   # 'robustness' (场景①) 或 'fidelity' (场景②)

# ---- 遍历维度: 水印梯度比例 × 数据集 × 模型 × 客户端数量 ----
# 注意: BASE_CONFIG 里不再写 '--watermark_grad_target_ratio'，
# 该参数由下面的 GRAD_TARGET_RATIOS 维度统一控制。
#
# GRAD_TARGET_RATIOS 的取值含义:
#   '0'   -> 完全关闭梯度缩放（capping 整段跳过）
#   '0.1' -> 强压制（水印区梯度压到非水印区的 10%）
#   '0.3' -> 默认值
#   '0.5' -> 弱压制
#   '0.8' -> 极弱压制（几乎只压制超出部分）
#
# 本轮实验固定 ratio = 0.3 (默认值), 因此该维度不参与遍历:
# 设为 None -> 沿用 args.py 的默认值 0.3, 实验数 = 3 数据集 × 2 模型
# × 3 客户端数 × 1 攻击强度 = 18 个实验。
GRAD_TARGET_RATIOS = None

DATASETS = ['chestmnist', 'cifar10', 'cifar100']
MODELS = ['alexnet', 'resnet']
CLIENT_NUMS = ['5', '10', '20']

# ---- 遍历维度: 恶意客户端本地微调轮数 (Mode B 攻击强度) ----
#
# MALICIOUS_FT_EPOCHS 控制恶意客户端的**攻击段**额外微调轮数
# (--malicious_ft_epochs), 也就是 Mode B 攻击的**强度**。
#
# 语义 (见 main.py 第四步 + 两个 trainer 的两段式训练):
#   恶意客户端每轮分两段:
#     ① 联邦段  local_ep 轮   —— 联邦学习的一部分。恶意客户端在这一段与
#                                诚实客户端**完全一致** (照常做水印梯度缩放;
#                                normal 模式还会照常写回权威水印)。
#     ② 攻击段  malicious_ft_epochs 轮 —— **独立于联邦训练之外**的额外
#                                微调, 专门用来破坏水印: 不执行水印梯度缩放,
#                                也不把权威水印写回。
#   攻击段是在联邦段结果之上**追加**的, 不是替换掉联邦段。
#   诚实客户端始终只有联邦段, **不受本维度影响**, 保证基线可比。
#
# ★ 隔离保证 (这一维能作为"干净的一维扫描"的前提):
#   攻击段**不进 FedAvg 聚合**, 且跑在 isolated_rng 里 (不消耗主任务的
#   随机数流)。因此不同 ft 下全局模型的训练轨迹与最终准确率**完全一致**,
#   逐轮对比 val_acc/val_auc 是公平的 —— 变化的只有"被泄露模型"的水印偏移。
#
# 攻击强度越高, 下发模型里写入的权威水印被冲淡得越彻底, 水印偏差越大,
# 检测越容易 —— 这一维扫的正是 "攻击强度 与 检测难度" 的关系。
#
# 攻击段现在与 finetune_attack.py **严格对齐** (见 utils/attack_phase.py):
#   - 独立的优化器 (SGD momentum=0.9, wd=1e-4, 由 --attack_optim 控制)
#   - 纯主任务损失 (BCEWithLogits / CrossEntropy), 不用 FocalLoss
#   - 不做梯度裁剪, 不走 MultiLoss (既不缩放水印梯度也不写回权威水印)
#   - 攻击段结束后不加 DP 噪声
#   - 数据源 = 测试集 8:2 划分的训练部分 (与 finetune_attack.py 一致)
# 这样 main.py 里算出的 ΔPCC 才能与独立攻击脚本的历史结果直接横向对比。
#
# 取值 0 的含义: 恶意客户端**不做任何额外微调**, 行为与诚实客户端完全
# 等价 —— 即攻击强度为 0 的干净对照点。
# (注意: 这与 --no_malicious_attack 不同, 后者会连泄漏模拟和检测一起关掉,
#  变成场景②保真度模式; 本维度下 ft=0 仍然是场景①, 检测照常运行。)
#
# 设为 None 表示不遍历该维度 (沿用 args.py 的默认值 50, 与
# finetune_attack.py 的 --finetune_epochs 默认值一致)。
#
# ★ 本轮实验: **只做 ft=50** 这一档。
#   50 轮是 finetune_attack.py 的默认微调轮数, 也是"攻击者拿到模型后
#   反复本地微调以规避水印检测"这一威胁模型的代表强度。
#   由于攻击强度是本轮要考察的**固定**条件, 该维度不参与遍历,
#   实验数 = 3 数据集 × 2 模型 × 3 客户端数 = 18 个。
MALICIOUS_FT_EPOCHS = [50]


def _ratio_tag(ratio: str) -> str:
    """把 ratio 转成适合放进目录名/文件名的短标签。

    ``'0'`` -> ``off``（完全关闭梯度缩放，便于一眼识别）
    ``'0.1'`` -> ``r0.1``
    """
    if float(ratio) == 0.0:
        return 'off'
    return f'r{ratio}'


def build_experiments():
    """按各遍历维度的笛卡尔积生成实验列表。

    维度列表为 None 时，该维度不参与遍历（只取唯一值）。

    Returns:
        实验字典列表（每个含 'name' 与命令行参数）。
    """
    def _expand(dim, fallback):
        """None -> 单元素列表（不遍历）；否则原样返回。"""
        return fallback if dim is None else list(dim)

    ratios = _expand(GRAD_TARGET_RATIOS, [None])
    datasets = _expand(DATASETS, [None])
    models = _expand(MODELS, [None])
    client_nums = _expand(CLIENT_NUMS, [None])
    ft_epochs = _expand(MALICIOUS_FT_EPOCHS, [None])

    experiments = []
    for ratio, ds, model, cn, ft in itertools.product(
            ratios, datasets, models, client_nums, ft_epochs):
        name_parts = []
        params = {}

        if ratio is not None:
            params['--watermark_grad_target_ratio'] = str(ratio)
            name_parts.append(f'ratio_{_ratio_tag(ratio)}')
        if ds is not None:
            params['--dataset'] = str(ds)
            name_parts.append(str(ds))
        if model is not None:
            params['--model_name'] = str(model)
            name_parts.append(str(model))
        if cn is not None:
            params['--client_num'] = str(cn)
            name_parts.append(f'{cn}clients')
        if ft is not None:
            params['--malicious_ft_epochs'] = str(ft)
            name_parts.append(f'ft{ft}')

        name = '_'.join(name_parts) or 'exp'

        # 场景切换: 单一主开关。
        #   'robustness' -> 攻击+检测全开 (默认)
        #   'fidelity'   -> --no_malicious_attack, 攻击与检测一起取消
        # 目录名带上场景标签 (rob / fid), 避免两批结果混在一起。
        if EXPERIMENT_MODE == 'fidelity':
            params['--no_malicious_attack'] = True
            name_parts.append('fid')
        else:
            name_parts.append('rob')
        name = '_'.join(name_parts) or 'exp'

        # 每个实验写到自己的目录，避免多轮 ratio 扫描的结果互相覆盖，
        # 也让事后能一眼看出某个 Excel 属于哪个 ratio。
        # （Excel 文件名本身只含 model/dataset/时间戳，不含 ratio。）
        params['--save_excel_dir'] = f'save/excel/sweep/{name}'
        params['--log_file'] = f'logs/sweep_{name}.logs'

        experiments.append({
            'name': name,
            **BASE_CONFIG,
            **params,
        })

    return experiments


#: 这些参数在 main.py 里是 argparse 的 store_true / store_false 开关,
#: **不接值**。构建命令行时必须只输出参数名本身, 否则 argparse 会把
#: 后面的 "True" 当成多余的位置参数而报 unrecognized arguments。
FLAG_ARGS = {
    '--no_malicious_attack',
}


#: 兼容旧写法：模块级直接暴露实验列表
EXPERIMENTS = build_experiments()
# =======================================================================

# GPU 配置
GPU = '0'

# 日志输出目录
LOG_DIR = PROJECT_ROOT / 'logs'
os.makedirs(LOG_DIR, exist_ok=True)


def build_command(exp_config):
    """
    构建命令行参数列表

    Args:
        exp_config: 实验配置字典（只包含变化的参数）

    Returns:
        cmd: 命令列表
    """
    cmd = [sys.executable, str(MAIN_PY_PATH)]

    # 添加实验特定参数
    for key, value in exp_config.items():
        if key == 'name':  # 跳过名称字段
            continue
        cmd.append(key)
        if key in FLAG_ARGS:
            # 布尔开关不接值 (argparse 的 store_true / store_false),
            # 直接把 "True" 当位置参数传过去会报 unrecognized arguments。
            continue
        cmd.append(str(value))

    return cmd


def run_experiment(cmd, exp_config, experiment_idx, total, log_file):
    """
    运行单个实验
    """
    exp_name = exp_config.get('name', f'实验 {experiment_idx}')

    print("\n" + "=" * 70)
    print(f"[{exp_name}] ({experiment_idx}/{total})")
    print(f"命令: {' '.join(cmd)}")
    print("=" * 70)

    try:
        # 打开日志文件记录输出
        with open(str(log_file), 'a', encoding='utf-8') as f:
            f.write(f"\n{'='*70}\n")
            f.write(f"[{exp_name}] ({experiment_idx}/{total}) - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"命令: {' '.join(cmd)}\n")
            f.write("=" * 70 + "\n")

        # 运行命令（在项目根目录执行）
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            encoding='utf-8',
            errors='replace',
            cwd=str(PROJECT_ROOT)
        )

        # 实时输出并写入日志
        for line in process.stdout:
            print(line, end='')
            with open(str(log_file), 'a', encoding='utf-8') as f:
                f.write(line)

        process.wait()

        success = process.returncode == 0

        with open(str(log_file), 'a', encoding='utf-8') as f:
            f.write(f"\n[{exp_name}] 完成 - 返回码: {process.returncode}\n")

        return success

    except Exception as e:
        print(f"运行出错: {e}")
        with open(str(log_file), 'a', encoding='utf-8') as f:
            f.write(f"\n[{exp_name}] 错误: {e}\n")
        return False


def main():
    cli = argparse.ArgumentParser(
        description='批量实验脚本')
    cli.add_argument('--dry_run', action='store_true',
                     help='只打印将要执行的命令，不实际运行')
    cli.add_argument('--yes', '-y', action='store_true',
                     help='跳过确认，直接开始运行')
    cli.add_argument('--mode', type=str, default=None,
                     choices=['robustness', 'fidelity'],
                     help='实验场景: robustness (默认, 攻击+检测全开, '
                          '评估 ratio 对抗攻击能力的影响) | '
                          'fidelity (无恶意攻击, 检测全关, '
                          '评估 ratio 对水印保真度的影响)')
    cli_args = cli.parse_args()

    # 命令行开关优先于文件顶部的模块级常量
    global EXPERIMENT_MODE
    if cli_args.mode:
        EXPERIMENT_MODE = cli_args.mode

    print("=" * 70)
    print("联邦学习自动化实验工具")
    print("=" * 70)
    if EXPERIMENT_MODE == 'fidelity':
        print("实验场景: ② 保真度 (fidelity) — 无恶意攻击, 追踪与检测全关")
        print("          评估 'ratio 对水印保真度的影响'")
    else:
        print("实验场景: ① 鲁棒性 (robustness) — 恶意攻击 + 追踪检测全开")
        print("          评估 'ratio 对水印抗攻击能力的影响'")

    experiments = build_experiments()

    # 检查是否有实验配置
    if not experiments:
        print("\n错误: 请在脚本中定义至少一个实验配置")
        return

    total = len(experiments)

    print(f"\n将运行 {total} 个实验:")
    print("-" * 50)
    for i, exp in enumerate(experiments, 1):
        exp_name = exp.get('name', f'实验 {i}')
        params = {k: v for k, v in exp.items() if k != 'name'}
        print(f"  {i}. [{exp_name}]")
        for k, v in params.items():
            if k in FLAG_ARGS:
                # 布尔开关不接值, 展示时也不带 "True", 免得误以为要传值
                print(f"       {k}")
            else:
                print(f"       {k} {v}")
    print("-" * 50)
    print(f"其他参数将使用 utils/args.py 的默认值")
    print("-" * 50)

    if cli_args.dry_run:
        print("\n--dry_run: 只显示命令，不执行。")
        for i, exp in enumerate(experiments, 1):
            cmd = build_command(exp)
            print(f"  {i}. {' '.join(cmd)}")
        return

    # 创建日志文件
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = LOG_DIR / f'sweep_{timestamp}.log'

    # 确认是否继续
    if not cli_args.yes:
        response = input(f"\n确认开始运行? (y/n): ").strip().lower()
        if response != 'y':
            print("已取消")
            return

    print(f"\n日志将保存到: {log_file}")
    print("开始运行...\n")

    # 统计结果
    success_count = 0
    fail_count = 0

    for i, exp in enumerate(experiments, 1):
        cmd = build_command(exp)
        success = run_experiment(cmd, exp, i, total, log_file)

        if success:
            success_count += 1
        else:
            fail_count += 1

        print(f"\n进度: {i}/{total} | 成功: {success_count} | 失败: {fail_count}")

    # 总结
    print("\n" + "=" * 70)
    print("实验完成!")
    print(f"总计: {total} | 成功: {success_count} | 失败: {fail_count}")
    print(f"日志文件: {log_file}")
    print("=" * 70)


if __name__ == '__main__':
    main()
