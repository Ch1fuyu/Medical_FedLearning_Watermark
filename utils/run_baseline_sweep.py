"""
批量运行基线联邦学习实验（baseline_training.py）。

与 utils/run_sweep.py（跑 main.py 水印实验）配套，用于跑**无水印基线**，
从而与水印实验形成对照。

遍历维度
--------
    DATASETS    = ['chestmnist']      -> None 表示不遍历
    MODELS      = ['alexnet', 'resnet'] -> None 表示不遍历
    CLIENT_NUMS = ['5', '10', '20']    -> None 表示不遍历

三个维度做**笛卡尔积**，每个组合跑一次 `baseline_training.py`。

固定配置
--------
``BASE_CONFIG`` 里放所有实验共享的参数（lr / epochs / batch_size 等），
不参与遍历。想改某个实验的某个参数，直接在 ``BASE_CONFIG`` 里改。

输出目录
--------
每个实验写到**自己的目录**，互不覆盖：

    save/baseline/<实验名>/<model>/<dataset>/xxx.pkl     模型
    save/baseline/<实验名>/excel/metrics_*.xlsx           指标
    logs/baseline_sweep/<实验名>.logs                     日志

其中 ``<实验名>`` 形如 ``chestmnist_alexnet_20clients``。

用法
----
    # 先看看会跑哪些实验（不实际执行）
    python utils/run_baseline_sweep.py --dry_run

    # 确认后正式运行
    python utils/run_baseline_sweep.py --yes

    # 只跑部分组合（命令行临时覆盖遍历维度）
    python utils/run_baseline_sweep.py --client_num 20 --model_name resnet

    # 只看某个数据集
    python utils/run_baseline_sweep.py --dataset chestmnist
"""

import argparse
import itertools
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# 项目根目录（本文件位于 <root>/utils/）
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
BASELINE_PY_PATH = PROJECT_ROOT / 'baseline_training.py'

# ========================= 在这里定义你的实验配置 =========================

# ---- 遍历维度（主要就是这三个）----
# 设为 None 表示该维度不遍历（沿用 baseline_training.py 的默认值）
DATASETS = ['chestmnist']
MODELS = ['alexnet', 'resnet']
CLIENT_NUMS = ['5', '10', '20']

# ---- 所有实验共享的固定配置 ----
# 想改这些参数直接改这里；它们不参与遍历。
BASE_CONFIG = {
    '--epochs': '150',
    '--local_ep': '2',
    '--batch_size': '128',
    '--lr': '0.001',
    '--optim': 'adam',
    '--frac': '1.0',
    '--patience': '10',
}

# ---- 输出根目录 ----
SAVE_ROOT = 'save/baseline'
LOG_DIR = 'logs/baseline_sweep'

# ---- GPU ----
GPU = '0'

# =======================================================================


def build_experiments(datasets=None, models=None, client_nums=None,
                       base_config=None):
    """按各遍历维度的笛卡尔积生成实验列表。

    Args:
        datasets / models / client_nums: 命令行覆盖（None 表示用模块级配置）
        base_config: 固定配置覆盖（None 表示用模块级 BASE_CONFIG）

    Returns:
        实验字典列表，每个含 'name' 与命令行参数。
    """
    base = dict(BASE_CONFIG if base_config is None else base_config)

    ds_list = DATASETS if datasets is None else datasets
    model_list = MODELS if models is None else models
    cn_list = CLIENT_NUMS if client_nums is None else client_nums

    # None -> 单元素列表（不遍历）
    ds_list = [None] if ds_list is None else list(ds_list)
    model_list = [None] if model_list is None else list(model_list)
    cn_list = [None] if cn_list is None else list(cn_list)

    experiments = []
    for ds, model, cn in itertools.product(ds_list, model_list, cn_list):
        name_parts = []
        params = {}

        if ds is not None:
            params['--dataset'] = str(ds)
            name_parts.append(str(ds))
        if model is not None:
            params['--model_name'] = str(model)
            name_parts.append(str(model))
        if cn is not None:
            params['--client_num'] = str(cn)
            name_parts.append(f'{cn}clients')

        name = '_'.join(name_parts) or 'exp'

        # 每个实验写到自己的目录，避免结果互相覆盖
        params['--save_model_dir'] = f'{SAVE_ROOT}/{name}'
        params['--save_excel_dir'] = f'{SAVE_ROOT}/{name}/excel'
        params['--log_file'] = f'{LOG_DIR}/{name}.logs'

        experiments.append({
            'name': name,
            **base,
            **params,
        })

    return experiments


def build_command(exp_config):
    """构建命令行参数列表。"""
    cmd = [sys.executable, str(BASELINE_PY_PATH)]
    for key, value in exp_config.items():
        if key == 'name':
            continue
        cmd.append(key)
        cmd.append(str(value))
    return cmd


def run_experiment(cmd, exp_config, experiment_idx, total, log_file):
    """运行单个实验，实时输出并写入日志。"""
    exp_name = exp_config.get('name', f'实验 {experiment_idx}')

    print("\n" + "=" * 70)
    print(f"[{exp_name}] ({experiment_idx}/{total})")
    print(f"命令: {' '.join(cmd)}")
    print("=" * 70)

    try:
        with open(str(log_file), 'a', encoding='utf-8') as f:
            f.write(f"\n{'=' * 70}\n")
            f.write(f"[{exp_name}] ({experiment_idx}/{total}) - "
                    f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"命令: {' '.join(cmd)}\n")
            f.write("=" * 70 + "\n")

        # 在项目根目录执行（保证相对路径一致）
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
        description='批量运行基线联邦学习实验')
    cli.add_argument('--dry_run', action='store_true',
                     help='只打印将要执行的命令，不实际运行')
    cli.add_argument('--yes', '-y', action='store_true',
                     help='跳过确认，直接开始运行')
    cli.add_argument('--dataset', type=str, default=None,
                     help='只跑指定数据集（覆盖 DATASETS）')
    cli.add_argument('--model_name', type=str, default=None,
                     help='只跑指定模型（覆盖 MODELS）')
    cli.add_argument('--client_num', type=int, default=None,
                     help='只跑指定客户端数量（覆盖 CLIENT_NUMS）')
    cli.add_argument('--epochs', type=int, default=None,
                     help='覆盖全局训练轮次')
    cli_args = cli.parse_args()

    # 命令行覆盖遍历维度
    datasets = [cli_args.dataset] if cli_args.dataset else None
    models = [cli_args.model_name] if cli_args.model_name else None
    client_nums = ([str(cli_args.client_num)]
                   if cli_args.client_num else None)

    base_config = dict(BASE_CONFIG)
    if cli_args.epochs is not None:
        base_config['--epochs'] = str(cli_args.epochs)

    print("=" * 70)
    print("基线联邦学习批量实验工具 (baseline_training.py)")
    print("=" * 70)

    experiments = build_experiments(datasets, models, client_nums, base_config)

    if not experiments:
        print("\n错误: 没有可运行的实验配置")
        return

    total = len(experiments)
    print(f"\n将运行 {total} 个实验:")
    print("-" * 60)
    for i, exp in enumerate(experiments, 1):
        print(f"  {i}. [{exp['name']}]")
        for k, v in exp.items():
            if k == 'name':
                continue
            print(f"       {k} {v}")
    print("-" * 60)
    print(f"输出根目录: {SAVE_ROOT}/<实验名>/")
    print("-" * 60)

    if cli_args.dry_run:
        print("\n--dry_run: 只显示命令，不执行。")
        for i, exp in enumerate(experiments, 1):
            print(f"  {i}. {' '.join(build_command(exp))}")
        return

    # 创建输出目录
    os.makedirs(str(PROJECT_ROOT / LOG_DIR), exist_ok=True)
    os.makedirs(str(PROJECT_ROOT / SAVE_ROOT), exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = PROJECT_ROOT / LOG_DIR / f'sweep_{timestamp}.log'

    if not cli_args.yes:
        response = input(f"\n确认开始运行 {total} 个实验? (y/n): ").strip().lower()
        if response != 'y':
            print("已取消")
            return

    print(f"\n总日志: {log_file}")
    print("开始运行...\n")

    success_count = 0
    fail_count = 0
    failed_names = []

    for i, exp in enumerate(experiments, 1):
        cmd = build_command(exp)
        success = run_experiment(cmd, exp, i, total, log_file)

        if success:
            success_count += 1
        else:
            fail_count += 1
            failed_names.append(exp['name'])

        print(f"\n进度: {i}/{total} | 成功: {success_count} | 失败: {fail_count}")

    print("\n" + "=" * 70)
    print("实验完成!")
    print(f"总计: {total} | 成功: {success_count} | 失败: {fail_count}")
    if failed_names:
        print(f"失败的实验: {', '.join(failed_names)}")
    print(f"总日志: {log_file}")
    print(f"结果目录: {PROJECT_ROOT / SAVE_ROOT}/")
    print("=" * 70)


if __name__ == '__main__':
    main()
