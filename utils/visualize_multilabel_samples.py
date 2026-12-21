"""
从 ChestMNIST (data/chestmnist.npz) 中挑选多标签图像样本，
把图像与其实际标签（英文类名，红色，叠加在图片左下角）一起可视化输出，并打印文字清单。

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

默认从第 1 张图开始依次展示「3 标签、4 标签、5 标签」的样本各一张。

用法:
    python utils/visualize_multilabel_samples.py
    python utils/visualize_multilabel_samples.py --num 3 --split train --seed 0 \
        --out save/image/chestmnist_multilabel.png
    # 输出高清 PDF（按 --out 的扩展名自动判断格式）
    python utils/visualize_multilabel_samples.py --num 3 --tile_size 512 \
        --pdf_scale 4 --dpi 600 --out save/image/chestmnist_multilabel.pdf
"""

import argparse
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ChestX-ray14 的 14 个标签
CHEST_LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural_Thickening", "Hernia",
]

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_NPZ = os.path.join(_SCRIPT_DIR, "..", "data", "chestmnist.npz")

# Times New Roman 字体候选（Windows 优先）
_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\times.ttf",
    r"C:\Windows\Fonts\timesbd.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/Library/Fonts/Times New Roman.ttf",
]

# 标签文字颜色（红色）
TEXT_COLOR = (255, 0, 0)


def _load_font(size):
    """加载一个可用的 TTF 字体（找不到时退回 PIL 内置字体）。"""
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def load_split(npz_path, split):
    """读取指定 split 的图像与标签。"""
    data = np.load(npz_path)
    img_key = f"{split}_images"
    lab_key = f"{split}_labels"
    if img_key not in data.files:
        raise KeyError(f"{npz_path} 中没有 {img_key}，可用: {data.files}")
    return data[img_key], data[lab_key]


def select_samples(labels, min_tags, max_tags, num, seed):
    """按标签数递增的顺序抽取样本。

    第 1 张取 min_tags 个标签的样本，第 2 张取 min_tags+1 个标签的样本，依此类推，
    超过 max_tags 后循环回到 min_tags。

    返回 (索引数组, 每个样本的标签数列表, {标签数: 可用样本数})。
    """
    counts = labels.sum(axis=1)
    rng = np.random.RandomState(seed)

    n_levels = max_tags - min_tags + 1
    picked, picked_counts = [], []
    stats = {}

    for k in range(num):
        n_tags = min_tags + (k % n_levels)
        valid = np.where(counts == n_tags)[0]
        stats[n_tags] = int(valid.size)
        if valid.size == 0:
            raise ValueError(f"没有恰好 {n_tags} 个标签的样本")
        idx = int(rng.choice(valid))
        picked.append(idx)
        picked_counts.append(n_tags)

    return picked, picked_counts, stats


def describe(idx, labels):
    """返回 (标签下标列表, 英文名列表)。"""
    pos = np.where(labels[idx] > 0)[0]
    return list(pos), [CHEST_LABELS[i] for i in pos]


def to_pil(img):
    """np.uint8 灰度/彩色图 -> PIL RGB 图像。"""
    if img.ndim == 3 and img.shape[-1] == 1:
        img = img[..., 0]
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.dtype != np.uint8:
        arr = img.astype(np.float32)
        mn, mx = arr.min(), arr.max()
        arr = (arr - mn) / (mx - mn) if mx - mn > 0 else np.zeros_like(arr)
        img = (arr * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(img)


def draw_labels_on_image(img, label_names, font, line_h=22, margin=6):
    """在图像左下角叠加红色标签文字（无背景底衬）。"""
    if not label_names:
        return img

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    texts = [f"{j + 1}. {name}" for j, name in enumerate(label_names)]
    widths = [odraw.textlength(t, font=font) for t in texts]
    box_w = int(max(widths)) + margin * 2
    box_h = line_h * len(texts) + margin * 2

    x0 = 0
    y0 = img.size[1] - box_h
    for j, t in enumerate(texts):
        odraw.text((x0 + margin, y0 + margin + j * line_h), t,
                   fill=(TEXT_COLOR[0], TEXT_COLOR[1], TEXT_COLOR[2], 255), font=font)

    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def build_figure(picked, images, labels, tile_size=256, padding=16, font=None,
                 scale=1, font_size=18):
    """把样本横向拼成一行，每张图左下角叠加红色标签文字。

    scale > 1 时按倍数放大画布并用 LANCZOS 重采样，用于输出高清 PDF。
    """
    n = len(picked)
    cell_w = tile_size * scale
    cell_h = tile_size * scale
    pad = padding * scale

    W = n * cell_w + (n + 1) * pad
    H = cell_h + 2 * pad

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    if scale != 1:
        font = _load_font(font_size * scale)
    line_h = 22 * scale
    margin = 6 * scale

    for k, idx in enumerate(picked):
        x = pad + k * (cell_w + pad)
        y = pad

        pil = to_pil(images[idx]).resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        _, en = describe(idx, labels)
        pil = draw_labels_on_image(pil, en, font, line_h=line_h, margin=margin)
        canvas.paste(pil, (x, y))

    return canvas


def main():
    parser = argparse.ArgumentParser(description="展示 ChestMNIST 多标签样本，标签红色叠加于图片左下角")
    parser.add_argument("--npz", type=str, default=DEFAULT_NPZ, help="chestmnist.npz 路径")
    parser.add_argument("--split", type=str, default="train",
                        choices=["train", "val", "test"], help="使用哪个数据划分")
    parser.add_argument("--num", type=int, default=3, help="展示的样本数量")
    parser.add_argument("--min_tags", type=int, default=3, help="起始标签数")
    parser.add_argument("--max_tags", type=int, default=5, help="最大标签数（超过后循环）")
    parser.add_argument("--tile_size", type=int, default=256, help="单张图显示尺寸")
    parser.add_argument("--font_size", type=int, default=18, help="标签字体大小")
    parser.add_argument("--seed", type=int, default=1, help="随机种子")
    parser.add_argument("--out", type=str, default=None,
                        help="输出路径；扩展名为 .pdf 时保存高清 PDF，否则保存 PNG")
    parser.add_argument("--pdf_scale", type=int, default=4,
                        help="输出 PDF 时的画布放大倍数（越大越清晰，默认 4）")
    parser.add_argument("--dpi", type=int, default=600, help="PDF 内嵌图像的 DPI（默认 600）")
    args = parser.parse_args()

    images, labels = load_split(args.npz, args.split)
    print(f"[info] {args.split}: images={images.shape}, labels={labels.shape}")

    picked, picked_counts, stats = select_samples(labels, args.min_tags, args.max_tags,
                                                  args.num, args.seed)
    print(f"[info] 各标签数的可用样本数: {stats}")
    print(f"[info] 本次抽取 {len(picked)} 个样本，标签数依次为: {picked_counts}")

    print("\n===== 样本实际标签 =====")
    for k, idx in enumerate(picked):
        pos, en = describe(idx, labels)
        print(f"[{k + 1:02d}] split={args.split} index={idx}  标签数={len(pos)}")
        for j, e in enumerate(en):
            print(f"     - {j + 1}. {e}")

    out_path = args.out or os.path.join(_SCRIPT_DIR, "..", "save", "image",
                                        f"chestmnist_multilabel_{args.split}.png")
    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    is_pdf = out_path.lower().endswith(".pdf")
    scale = max(1, args.pdf_scale) if is_pdf else 1
    font = _load_font(args.font_size)
    canvas = build_figure(picked, images, labels, tile_size=args.tile_size,
                          font=font, scale=scale, font_size=args.font_size)

    if is_pdf:
        # 以 DPI 换算物理尺寸，保证打印时清晰且尺寸合理
        dpi = max(72, args.dpi)
        canvas.save(out_path, format="PDF", resolution=float(dpi))
    else:
        canvas.save(out_path, format="PNG", optimize=False)
    print(f"\n[done] 文件已保存到: {out_path} ({canvas.size[0]}x{canvas.size[1]})")


if __name__ == "__main__":
    main()
