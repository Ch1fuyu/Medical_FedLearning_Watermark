# -*- coding: utf-8 -*-
"""Plot the latest 10-round experiment summary (noise and fine-tuning separately)."""
import argparse
import os

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
os.environ.setdefault('MKL_ENABLE_INSTRUCTIONS', 'SSE4_2')

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

DEFAULT_XLSX = os.path.join('save', 'excel', 'sweep', '实验数据汇总_每10轮.xlsx')
DEFAULT_OUT = os.path.join('save', 'figures')

PRE = '#5BA79C'
PRE_LIGHT = '#9CCFC5'
PRE_DARK = '#2F7369'
POST = '#C98C87'
SECOND = '#9AA3AE'
DELTA = '#4C6FA8'
GAP_BLUE = '#7C9BC4'
NOISE_STYLE = {
    'Weak': (0.01, '#9CCFC5'),
    'Medium': (0.05, PRE),
    'Strong': (0.10, PRE_DARK),
}
DATASETS = [('chestmnist', 'ChestMNIST'), ('cifar10', 'CIFAR-10'), ('cifar100', 'CIFAR-100')]
MODELS = [('alexnet', 'AlexNet'), ('resnet', 'ResNet18')]
CLIENTS = [5, 10, 20]


def setup_style():
    matplotlib.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman'],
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


def validate_data(noise, fine):
    required_noise = {'client_num', 'noise_level', 'round', 'delta_pcc',
                      'top1_similarity', 'top2_similarity', 'gap'}
    required_fine = {'model', 'dataset', 'client_num', 'round', 'watermark_delta_pcc',
                     'leaker_similarity', 'second_highest_similarity', 'margin'}
    if not required_noise.issubset(noise.columns):
        raise ValueError(f'噪声 sheet 缺少列: {sorted(required_noise - set(noise.columns))}')
    if not required_fine.issubset(fine.columns):
        raise ValueError(f'微调 sheet 缺少列: {sorted(required_fine - set(fine.columns))}')
    if noise.empty or fine.empty:
        raise ValueError('输入数据表为空。')


def nice_step(max_value, target_ticks=5):
    """Pick a round tick step (1/2/2.5/5 x 10^n) so ticks are 'nice' numbers."""
    raw = max(float(max_value), 1e-12) / target_ticks
    mag = 10 ** np.floor(np.log10(raw))
    for mult in (1, 2, 2.5, 5, 10):
        if raw <= mult * mag:
            return mult * mag
    return 10 * mag


def row_delta_scale(values):
    """Per-row ΔPCC scale: return (ylim, step) for one row's pooled values."""
    vmax = float(np.nanmax(np.abs(np.asarray(values, dtype=float))))
    step = nice_step(vmax)
    ylim = max(float(np.ceil(vmax / step) * step), step)
    return ylim, step


def draw_delta_axis(ax, x, values, ylim, step, show_axis=False, color=DELTA):
    """Plot ΔPCC on a shared right-axis scale; label the right axis only once."""
    ax2 = ax.twinx()
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    if valid.any():
        ax2.plot(np.asarray(x)[valid], values[valid], color=color, linewidth=1.25,
                 linestyle='--', marker='o', markersize=2.8, alpha=0.9, zorder=5)
    ax2.set_ylim(0, ylim)
    ticks = np.arange(0, ylim + step * 0.5, step)
    # 右轴始终画出小刻度标尺; 只有最右列显示刻度数字与轴标题
    if show_axis:
        ax2.set_yticks(ticks)
        ax2.set_yticklabels([f'{t:g}' for t in ticks])
        ax2.tick_params(axis='y', colors='black', labelsize=12, length=3,
                        direction='out', width=0.8)
        ax2.set_ylabel(r'$\Delta\mathrm{PCC}$', color='black', fontsize=12)
    else:
        ax2.set_yticks(ticks)
        ax2.set_yticklabels([])
        ax2.tick_params(axis='y', length=3, direction='out', width=0.8)
    ax2.spines['right'].set_visible(True)
    ax2.spines['right'].set_color('black')
    ax2.grid(False)
    return ax2


def save_figure(fig, out_path):
    """保存 PNG，并同时输出同名矢量 PDF。"""
    fig.savefig(out_path)
    pdf_path = os.path.splitext(out_path)[0] + '.pdf'
    fig.savefig(pdf_path)
    print(f'[OK] {out_path}')
    print(f'[OK] {pdf_path}')


def plot_noise(noise, out_path):
    """3 rows (K) x 3 columns (noise), AlexNet / ChestMNIST only."""
    fig, axs = plt.subplots(3, 3, figsize=(16, 10), sharex=True, sharey=True,
                            constrained_layout=True)
    for ri, k in enumerate(CLIENTS):
        row_vals = noise.loc[noise['client_num'].astype(int) == k, 'delta_pcc']
        delta_ylim, delta_step = row_delta_scale(row_vals)
        for ci, level in enumerate(['Weak', 'Medium', 'Strong']):
            ax = axs[ri, ci]
            sub = noise[(noise['client_num'].astype(int) == k)
                        & (noise['noise_level'].astype(str).str.title() == level)].sort_values('round')
            if sub.empty:
                ax.set_visible(False)
                continue
            x = sub['round'].to_numpy(dtype=float)
            top1 = sub['top1_similarity'].to_numpy(dtype=float)
            top2 = sub['top2_similarity'].to_numpy(dtype=float)
            sigma, color = NOISE_STYLE[level]
            ax.plot(x, top1, color=color, linewidth=1.6, label='Leaker similarity')
            ax.plot(x, top2, color=SECOND, linewidth=1.2, label='Second-highest similarity')
            ax.fill_between(x, top2, top1, color=color, alpha=0.16)
            ax.set_ylim(-0.05, 1.05)
            ax.set_xlim(10, 150)
            ax.set_xticks(np.arange(10, 151, 10))
            if ri == 0:
                ax.set_title(f'{level} noise (σ = {sigma})', color=color, fontweight='bold')
            if ci == 0:
                ax.set_ylabel(rf'$K = {k}$' + '\n' + r'$\mathrm{Sim}(k)$')
            if ri == 2:
                ax.set_xlabel(r'$r$')
            ax.tick_params(labelsize=12, axis='y')
            ax.tick_params(labelsize=9, axis='x', rotation=45)
            draw_delta_axis(ax, x, sub['delta_pcc'].to_numpy(dtype=float),
                            delta_ylim, delta_step, show_axis=(ci == 2))
    handles = [
        Line2D([0], [0], color=PRE, linewidth=1.6,
               label=r'$\mathrm{Sim}_r(\mathrm{leaker})$'),
        Line2D([0], [0], color=SECOND, linewidth=1.2,
               label=r'$\max_{k\neq \mathrm{leaker}}\mathrm{Sim}_r(k)$'),
        Patch(facecolor=PRE, alpha=0.16, label=r'$\mathrm{Gap}_r$'),
        Line2D([0], [0], color=DELTA, linewidth=1.25, linestyle='--', marker='o',
               markersize=3, label=r'$\Delta\mathrm{PCC}$'),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=True,
               edgecolor='black', facecolor='white', framealpha=1.0,
               bbox_to_anchor=(0.5, 1.055), borderaxespad=0.4,
               columnspacing=2.4, handletextpad=0.6, handlelength=1.8)
    save_figure(fig, out_path)
    plt.close(fig)


def plot_finetune(fine, out_path):
    """3 rows (dataset) x 6 columns (model x K), all 18 configs."""
    fig, axs = plt.subplots(3, 6, figsize=(24, 12), sharex=True, sharey=True,
                            constrained_layout=True)
    for ri, (dataset, dataset_label) in enumerate(DATASETS):
        row_vals = fine.loc[fine['dataset'] == dataset, 'watermark_delta_pcc']
        delta_ylim, delta_step = row_delta_scale(row_vals)
        for ci, (model, model_label, k) in enumerate(
                (m, label, k) for m, label in MODELS for k in CLIENTS):
            ax = axs[ri, ci]
            sub = fine[(fine['dataset'] == dataset) & (fine['model'] == model)
                       & (fine['client_num'].astype(int) == k)].sort_values('round')
            if sub.empty:
                ax.set_visible(False)
                continue
            x = sub['round'].to_numpy(dtype=float)
            leaker = sub['leaker_similarity'].to_numpy(dtype=float)
            second = sub['second_highest_similarity'].to_numpy(dtype=float)
            ax.plot(x, leaker, color=PRE_DARK, linewidth=1.55, label='Leaker similarity')
            ax.plot(x, second, color=PRE_DARK, linewidth=1.1, label='Second-highest similarity')
            ax.fill_between(x, second, leaker, color=GAP_BLUE, alpha=0.18)
            ax.set_ylim(-0.05, 1.05)
            ax.set_xlim(10, 150)
            ax.set_xticks(np.arange(10, 151, 10))
            if ri == 0:
                ax.set_title(rf'{model_label} · $K={k}$', fontweight='bold')
            if ci == 0:
                ax.set_ylabel(f'{dataset_label}\n' + r'$\mathrm{Sim}(k)$')
            if ri == 2:
                ax.set_xlabel(r'$r$')
            ax.tick_params(labelsize=12, axis='y')
            ax.tick_params(labelsize=9, axis='x', rotation=45)
            draw_delta_axis(ax, x, sub['watermark_delta_pcc'].to_numpy(dtype=float),
                            delta_ylim, delta_step, show_axis=(ci == 5))
    handles = [
        Line2D([0], [0], color=PRE_DARK, linewidth=1.55,
               label=r'$\mathrm{Sim}_r(\mathrm{leaker})$'),
        Line2D([0], [0], color=PRE_DARK, linewidth=1.1,
               label=r'$\max_{k\neq \mathrm{leaker}}\mathrm{Sim}_r(k)$'),
        Patch(facecolor=GAP_BLUE, alpha=0.18, label=r'$\mathrm{Gap}_r$'),
        Line2D([0], [0], color=DELTA, linewidth=1.25, linestyle='--', marker='o',
               markersize=3, label=r'$\Delta\mathrm{PCC}$'),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=True,
               edgecolor='black', facecolor='white', framealpha=1.0,
               bbox_to_anchor=(0.5, 1.055), borderaxespad=0.4,
               columnspacing=2.4, handletextpad=0.6, handlelength=1.8)
    save_figure(fig, out_path)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description='绘制噪声扰动与本地微调实验相似度/ΔPCC图。')
    parser.add_argument('--xlsx', default=DEFAULT_XLSX, help='每10轮汇总 Excel 路径')
    parser.add_argument('--out-dir', default=DEFAULT_OUT, help='PNG 输出目录')
    args = parser.parse_args(argv)
    setup_style()
    noise = pd.read_excel(args.xlsx, sheet_name='噪声扰动_9组')
    fine = pd.read_excel(args.xlsx, sheet_name='本地微调_18组')
    validate_data(noise, fine)
    os.makedirs(args.out_dir, exist_ok=True)
    plot_noise(noise, os.path.join(args.out_dir, 'noise_similarity_delta_pcc.png'))
    plot_finetune(fine, os.path.join(args.out_dir, 'finetune_similarity_delta_pcc.png'))


if __name__ == '__main__':
    main()
