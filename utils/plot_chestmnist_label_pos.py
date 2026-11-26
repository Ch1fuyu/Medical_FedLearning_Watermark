"""
统计 ChestMNIST (data/chestmnist.npz) 中 14 类标签的正样本数量，并绘制柱状图。

ChestMNIST 为 NIH ChestX-ray14 的 14 类多标签数据集：
    1  Atelectasis         肺不张
    2  Cardiomegaly        心脏增大
    3  Effusion            胸腔积液
    4  Infiltration        浸润
    5  Mass                肿块
    6  Nodule              结节
    7  Pneumonia           肺炎
    8  Pneumothorax        气胸
    9  Consolidation       实变
    10 Edema               水肿
    11 Emphysema           肺气肿
    12 Fibrosis            纤维化
    13 Pleural_Thickening  胸膜增厚
    14 Hernia              疝气

柱子的颜色按出现频率分三档（高/中/低频）着色，并在右上角给出图例。
X 轴每个病灶标签前带序号（1~14，按柱子的排序位置编号）。

用法:
    python utils/plot_chestmnist_label_pos.py
    python utils/plot_chestmnist_label_pos.py --split all \
        --out save/image/chestmnist_label_pos.png
"""

import argparse
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

CHEST_LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural_Thickening", "Hernia",
]

# ColorBrewer RdYlBu 风格的三档配色：高频(红) / 中频(橙) / 低频(蓝)
COLOR_HIGH = "#D73027"
COLOR_MID = "#FC8D59"
COLOR_LOW = "#4575B4"

# 项目根目录（本文件位于 <root>/utils/），用于解析默认的相对路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def setup_font():
    """注册 Times New Roman 字体并设为默认。"""
    candidates = [
        r"C:\Windows\Fonts\times.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
            name = font_manager.FontProperties(fname=path).get_name()
            plt.rcParams["font.family"] = "Times New Roman"
            plt.rcParams["font.serif"] = [name]
            return name
    plt.rcParams["font.family"] = "serif"
    return None


def resolve_path(path):
    """把相对路径解析为相对于项目根目录的绝对路径（绝对路径原样返回）。"""
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_ROOT, path)


def count_positives(npz_path, split="all"):
    """统计各标签的正样本数量。split: train / val / test / all"""
    npz_path = resolve_path(npz_path)
    if not os.path.exists(npz_path):
        raise FileNotFoundError(
            f"找不到数据集文件: {npz_path}\n"
            f"请用 --data 指定 chestmnist.npz 的路径。")
    data = np.load(npz_path)
    if split == "all":
        labels = np.concatenate([
            data["train_labels"], data["val_labels"], data["test_labels"]
        ], axis=0)
    else:
        labels = data[f"{split}_labels"]
    return labels.sum(axis=0).astype(int)


def assign_colors(counts):
    """按频次分成高/中/低三档着色：数值越大越偏红（高频），越小越偏蓝（低频）。

    阈值直接由数值分位数给出，保证每个标签按自己的计数落在正确档位。
    """
    counts = np.asarray(counts, dtype=float)
    n = len(counts)
    # 高频档：取前 30%（至少 4 个），中频档：再取 35%，其余为低频档
    n_high = max(4, int(round(n * 0.30)))
    n_high_mid = max(n_high + 3, int(round(n * 0.65)))
    ordered = np.sort(counts)[::-1]
    high_thr = ordered[n_high - 1]
    mid_thr = ordered[n_high_mid - 1]

    colors = []
    for v in counts:
        if v >= high_thr:
            colors.append(COLOR_HIGH)
        elif v >= mid_thr:
            colors.append(COLOR_MID)
        else:
            colors.append(COLOR_LOW)
    return colors


def plot(counts, out_path, split="all", sort_by_count=True):
    setup_font()

    counts = np.asarray(counts, dtype=int)
    labels = list(CHEST_LABELS)
    # 可选的原始标签编号（排序前），用于打印对照
    orig_index = list(range(1, len(counts) + 1))

    if sort_by_count:
        # 按数量从多到少排序
        order = np.argsort(-counts, kind="stable")
        counts = counts[order]
        labels = [labels[i] for i in order]
        orig_index = [orig_index[i] for i in order]

    colors = assign_colors(counts)

    x = np.arange(1, len(counts) + 1)  # label_index 从 1 开始
    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)

    bars = ax.bar(x, counts, width=0.68, color=colors,
                  edgecolor="none", zorder=3)

    # 柱子顶端的数值标注
    for bar, v in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(counts) * 0.012,
                f"{v}", ha="center", va="bottom", fontsize=10,
                color="black", zorder=4)

    ax.set_xticks(x)
    # X 轴标签: 在每个病灶名称前加上序号（1~14，按柱子的排序位置编号）
    tick_labels = [f"{i}. {name}" for i, name in enumerate(labels, start=1)]
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=12)
    ax.set_xlabel("Label", fontsize=13)
    ax.set_ylabel("Number of positive samples", fontsize=13)
    ax.set_ylim(0, max(counts) * 1.12)
    ax.tick_params(axis="both", labelsize=11)

    # 仅保留左、下边框
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.8, zorder=0)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLOR_HIGH),
        plt.Rectangle((0, 0), 1, 1, color=COLOR_MID),
        plt.Rectangle((0, 0), 1, 1, color=COLOR_LOW),
    ]
    ax.legend(handles, ["High frequency", "Medium frequency", "Low frequency"],
              loc="upper right", frameon=False, fontsize=12)

    out_path = resolve_path(out_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"split={split}")
    for i, (name, c, oi) in enumerate(zip(labels, counts, orig_index), start=1):
        print(f"  {i:2d} {name:<20s} {c:>7d}   (label_index={oi})")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="ChestMNIST 标签正样本数量统计图")
    parser.add_argument("--data", default="data/chestmnist.npz", help="npz 数据路径")
    parser.add_argument("--split", default="train",
                        choices=["train", "val", "test", "all"], help="使用哪个划分")
    parser.add_argument("--out", default="save/image/chestmnist_label_pos.png",
                        help="输出图片路径")
    parser.add_argument("--no-sort", action="store_true",
                        help="不按数量排序（保持原始标签顺序）")
    args = parser.parse_args()

    counts = count_positives(args.data, args.split)
    out_path = plot(counts, args.out, args.split,
                    sort_by_count=not args.no_sort)
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
