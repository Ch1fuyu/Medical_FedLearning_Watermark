# -*- coding: utf-8 -*-
"""绘制合谋实验的 margin 与 ΔPCC 图（沿用 plot_sweep_similarity_delta_pcc.py 的风格）。

数据直接读取 collusion_attribution_*.json 的每轮记录：
    margin           左轴（替代原图的 top-1 / top-2 相似度与 gap）
    delta_pcc        右轴（虚线 + 圆点）
    attack_variant   none / noise1 / noise2 / noise3 / finetune
    collusion_size   K

输出两张图（风格与原图一致）：
    collusion_noise_margin_delta_pcc.png     K x 噪声档位
    collusion_finetune_margin_delta_pcc.png  数据集 x (模型 x K)

用法:
    python utils/plot_collusion_margin_delta_pcc.py
    python utils/plot_collusion_margin_delta_pcc.py --data-dir <目录> --out-dir save/figures
"""
import argparse
import glob
import json
import os

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
os.environ.setdefault('MKL_ENABLE_INSTRUCTIONS', 'SSE4_2')

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

DEFAULT_DATA = r'D:\Document\学习\大论文\实验数据\12.20完整实验\collusion'
DEFAULT_OUT = os.path.join('save', 'figures')

PRE = '#5BA79C'
PRE_LIGHT = '#9CCFC5'
PRE_DARK = '#2F7369'
SECOND = '#9AA3AE'
DELTA = '#4C6FA8'
GAP_BLUE = '#7C9BC4'
NOISE_STYLE = {
    'noise1': ('Weak', 0.01, PRE_LIGHT),
    'noise2': ('Medium', 0.05, PRE),
    'noise3': ('Strong', 0.10, PRE_DARK),
}
DATASETS = [('chestmnist', 'ChestMNIST'), ('cifar10', 'CIFAR-10'),
            ('cifar100', 'CIFAR-100')]
MODELS = [('alexnet', 'AlexNet'), ('resnet', 'ResNet18')]


def setup_style():
    matplotlib.rcParams.update({
        # 数字/英文用 Times New Roman, 汉字逐字符回退到宋体
        # (必须直接赋给 font.family 列表; font.family='serif' + font.serif
        #  列表时 matplotlib 只取首个字体, 不会逐字符回退)
        'font.family': ['Times New Roman', 'SimSun'],
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'Times New Roman',
        'mathtext.it': 'Times New Roman:italic',
        'mathtext.bf': 'Times New Roman:bold',
        'font.size': 12,
        'axes.labelsize': 12,
        'axes.titlesize': 12,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12,
        'axes.unicode_minus': False,
        'figure.dpi': 160,
        'savefig.dpi': 500,
        'savefig.bbox': 'tight',
        'savefig.facecolor': 'white',
        'axes.grid': False,
        'grid.alpha': 0.22,
        'grid.linestyle': '--',
        'axes.spines.top': True,
        'axes.spines.right': True,
    })


def load_records(data_dir):
    """读取全部合谋 JSON，返回逐轮记录的列表。"""
    records = []
    for path in sorted(glob.glob(
            os.path.join(data_dir, 'collusion_attribution_*.json'))):
        with open(path, encoding='utf-8') as f:
            exp = json.load(f)
        info = exp['experiment_info']
        for r in exp['rounds']:
            dp = (r.get('delta_pcc') or {}).get('delta_pcc')
            records.append({
                'model': info['model'],
                'dataset': info['dataset'],
                'client_num': int(info['client_num']),
                'round': float(r['round']),
                'K': int(r['collusion_size']),
                'variant': r['attack_variant'],
                'margin': float(r['margin']) if r['margin'] is not None else np.nan,
                'best_err': float(r['error']),
                'runner_err': (float(r['error'] + r['margin'])
                               if r['margin'] is not None else np.nan),
                'delta_pcc': float(dp) if dp is not None else np.nan,
            })
    if not records:
        raise SystemExit(f'在 {data_dir} 下没有找到 collusion_attribution_*.json')
    return records


def select(records, **cond):
    """按字段筛选记录。"""
    out = []
    for r in records:
        if all(r[k] == v for k, v in cond.items()):
            out.append(r)
    return out


def series(records, variant):
    """取某个攻击档位的逐轮序列，按轮排序。

    调用方需先用 ``select`` 限定到单个 (客户端数, 合谋规模) 组合。
    返回 (round, best_err, runner_err, margin, delta_pcc)。
    最优残差 best_err 对应原图的 top-1 曲线；
    次优残差 runner_err = best_err + margin 对应 top-2 曲线；
    两者之间的填充即 margin。
    """
    sub = sorted([r for r in records if r['variant'] == variant],
                 key=lambda r: r['round'])
    return (np.array([r['round'] for r in sub], dtype=float),
            np.array([r['best_err'] for r in sub], dtype=float),
            np.array([r['runner_err'] for r in sub], dtype=float),
            np.array([r['margin'] for r in sub], dtype=float),
            np.array([r['delta_pcc'] for r in sub], dtype=float))


def nice_step(max_value, target_ticks=5):
    """取 1/2/2.5/5 x 10^n 的刻度步长。"""
    raw = max(float(max_value), 1e-12) / target_ticks
    mag = 10 ** np.floor(np.log10(raw))
    for mult in (1, 2, 2.5, 5, 10):
        if raw <= mult * mag:
            return mult * mag
    return 10 * mag


def log_ylim(values, pad_frac=0.05):
    """对数坐标下的 y 轴范围 (下限压到 1e-17, 使 0 附近的长尾不撑破版面)。"""
    vals = np.asarray([v for v in values if np.isfinite(v) and v > 0],
                      dtype=float)
    if vals.size == 0:
        return 1e-17, 1.0
    lo, hi = float(vals.min()), float(vals.max())
    lo = max(lo, 1e-17)
    span = np.log10(hi) - np.log10(lo)
    pad = max(span * pad_frac, 0.15)
    return 10 ** (np.log10(lo) - pad), 10 ** (np.log10(hi) + pad)


def row_delta_scale(values):
    vmax = float(np.nanmax(np.abs(np.asarray(values, dtype=float))))
    step = nice_step(vmax)
    ylim = max(float(np.ceil(vmax / step) * step), step)
    return ylim, step


def draw_delta_axis(ax, x, values, ylim, step, show_axis=False, color=DELTA):
    ax2 = ax.twinx()
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    if valid.any():
        ax2.plot(np.asarray(x)[valid], values[valid], color=color,
                 linewidth=1.25, linestyle='--', marker='o', markersize=2.8,
                 alpha=0.9, zorder=5)
    ax2.set_ylim(0, ylim)
    ticks = np.arange(0, ylim + step * 0.5, step)
    ax2.set_yticks(ticks)
    if show_axis:
        ax2.set_yticklabels([f'{t:g}' for t in ticks])
        ax2.tick_params(axis='y', colors='black', labelsize=12, length=3,
                        direction='out', width=0.8)
        ax2.set_ylabel(r'$\Delta\mathrm{PCC}$', color='black', fontsize=12)
    else:
        ax2.set_yticklabels([])
        ax2.tick_params(axis='y', length=3, direction='out', width=0.8)
    ax2.spines['right'].set_visible(True)
    ax2.spines['right'].set_color('black')
    ax2.grid(False)
    return ax2


def style_ax(ax, x_min=10, x_max=150):
    ax.set_xlim(x_min, x_max)
    step = 10
    ax.set_xticks(np.arange(x_min, x_max + 1, step))
    ax.tick_params(labelsize=12, axis='y')
    ax.tick_params(labelsize=12, axis='x', rotation=45)


def margin_ylim(records):
    vals = []
    for r in records:
        vals += [r['best_err'], r['runner_err']]
    return log_ylim(vals)


def draw_best_runner(ax, x, best, runner, color, fill_color):
    """画最优/次优残差两条曲线并填充它们之间的区域（即 margin）。

    符号与论文保持一致：
        best   = E(S_hat)      所选候选集合的残差
        runner = E_other       比较候选（次优）的残差
        填充    = E_other - E(S_hat)  即 margin 判定项
    """
    ax.set_yscale('log')
    ax.plot(x, runner, color=SECOND, linewidth=1.2,
            label=r'$E_{\mathrm{other}}$')
    ax.plot(x, best, color=color, linewidth=1.6,
            label=r'$E(\hat{S})$')
    ax.fill_between(x, best, runner, color=fill_color, alpha=0.16)
    ax.tick_params(axis='y', which='both', labelsize=12)


def plot_noise(records, out_path, model='alexnet', dataset='chestmnist',
               colluders=3):
    """3 行 (客户端数 7/13/21) x 3 列 (噪声档位)，合谋者数固定为 3。"""
    sub_all = [r for r in records
               if r['model'] == model and r['dataset'] == dataset
               and r['K'] == colluders]
    client_nums = sorted({r['client_num'] for r in sub_all})
    y0, y1 = margin_ylim(sub_all)

    fig, axs = plt.subplots(len(client_nums), 3,
                            figsize=(16, 10 / 3 * len(client_nums)),
                            sharex=True, sharey=True, constrained_layout=True,
                            squeeze=False)
    for ri, cn in enumerate(client_nums):
        row = [r for r in sub_all if r['client_num'] == cn]
        ylim, dstep = row_delta_scale([r['delta_pcc'] for r in row])
        for ci, variant in enumerate(['noise1', 'noise2', 'noise3']):
            ax = axs[ri, ci]
            x, best, runner, m, d = series(row, variant)
            if x.size == 0:
                ax.set_visible(False)
                continue
            label, sigma, color = NOISE_STYLE[variant]
            draw_best_runner(ax, x, best, runner, color, color)
            ax.set_ylim(y0, y1)
            style_ax(ax)
            if ri == 0:
                ax.set_title(f'{label} noise (σ = {sigma})', color=color,
                             fontweight='bold')
            if ci == 0:
                ax.set_ylabel(rf'$K = {cn}$' + '\n' + r'$E(\hat{S})$')
            if ri == len(client_nums) - 1:
                ax.set_xlabel(r'$\mathit{r}$')
            draw_delta_axis(ax, x, d, ylim, dstep, show_axis=(ci == 2))

    handles = [
        Line2D([0], [0], color=PRE, linewidth=1.6,
               label=r'$E(\hat{S})$'),
        Line2D([0], [0], color=SECOND, linewidth=1.2,
               label=r'$E_{\mathrm{other}}$'),
        Patch(facecolor=PRE, alpha=0.16,
              label=r'$E_{\mathrm{other}}-E(\hat{S})$'),
        Line2D([0], [0], color=DELTA, linewidth=1.25, linestyle='--',
               marker='o', markersize=3, label=r'$\Delta\mathrm{PCC}$'),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=True,
               edgecolor='black', facecolor='white', framealpha=1.0,
               bbox_to_anchor=(0.5, 1.055), borderaxespad=0.4,
               columnspacing=2.4, handletextpad=0.6, handlelength=1.8)
    fig.savefig(out_path)
    plt.close(fig)
    print(f'[OK] {out_path}')


def plot_finetune(records, out_path, colluders=3):
    """3 行 (数据集) x 6 列 (模型 x 客户端数 7/13/21)，合谋者数固定为 3。"""
    client_nums = sorted({r['client_num'] for r in records})
    ncol = len(MODELS) * len(client_nums)
    sub_all = [r for r in records if r['K'] == colluders]
    y0, y1 = margin_ylim(sub_all)

    fig, axs = plt.subplots(3, ncol, figsize=(4 * ncol, 12),
                           sharex=True, sharey=True,
                           constrained_layout=True, squeeze=False)
    for ri, (dataset, dataset_label) in enumerate(DATASETS):
        row = [r for r in sub_all if r['dataset'] == dataset]
        ylim, dstep = row_delta_scale([r['delta_pcc'] for r in row])
        ci = 0
        for model, model_label in MODELS:
            for cn in client_nums:
                ax = axs[ri, ci]
                cell = [r for r in row
                        if r['model'] == model and r['client_num'] == cn]
                x, best, runner, m, d = series(cell, 'finetune')
                if x.size == 0:
                    ax.set_visible(False)
                    ci += 1
                    continue
                draw_best_runner(ax, x, best, runner, PRE_DARK, GAP_BLUE)
                ax.set_ylim(y0, y1)
                style_ax(ax)
                if ri == 0:
                    ax.set_title(rf'{model_label} · $K={cn}$',
                                 fontweight='bold')
                if ci == 0:
                    ax.set_ylabel(f'{dataset_label}\n' + r'$E(\hat{S})$')
                if ri == 2:
                    ax.set_xlabel(r'$\mathit{r}$')
                draw_delta_axis(ax, x, d, ylim, dstep,
                                show_axis=(ci == ncol - 1))
                ci += 1

    handles = [
        Line2D([0], [0], color=PRE_DARK, linewidth=1.55,
               label=r'$E(\hat{S})$'),
        Line2D([0], [0], color=SECOND, linewidth=1.2,
               label=r'$E_{\mathrm{other}}$'),
        Patch(facecolor=GAP_BLUE, alpha=0.18,
              label=r'$E_{\mathrm{other}}-E(\hat{S})$'),
        Line2D([0], [0], color=DELTA, linewidth=1.25, linestyle='--',
               marker='o', markersize=3, label=r'$\Delta\mathrm{PCC}$'),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=True,
               edgecolor='black', facecolor='white', framealpha=1.0,
               bbox_to_anchor=(0.5, 1.05), borderaxespad=0.4,
               columnspacing=2.4, handletextpad=0.6, handlelength=1.8)
    fig.savefig(out_path)
    plt.close(fig)
    print(f'[OK] {out_path}')


def main(argv=None):
    parser = argparse.ArgumentParser(description='绘制合谋实验 margin / ΔPCC 图。')
    parser.add_argument('--data-dir', default=DEFAULT_DATA,
                        help='collusion_attribution_*.json 所在目录')
    parser.add_argument('--out-dir', default=DEFAULT_OUT, help='PNG 输出目录')
    parser.add_argument('--model', default='alexnet', help='噪声图使用的模型')
    parser.add_argument('--dataset', default='chestmnist',
                        help='噪声图使用的数据集')
    args = parser.parse_args(argv)

    setup_style()
    records = load_records(args.data_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    plot_noise(records, os.path.join(
        args.out_dir, 'collusion_noise_margin_delta_pcc.png'),
        model=args.model, dataset=args.dataset)
    plot_finetune(records, os.path.join(
        args.out_dir, 'collusion_finetune_margin_delta_pcc.png'))


if __name__ == '__main__':
    main()
