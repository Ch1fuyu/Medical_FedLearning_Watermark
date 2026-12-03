"""
ChestMNIST 样本抽样脚本
从 data/chestmnist.npz 中随机挑选若干张 28x28 胸部X光图分别保存，
按 14 个病理标签分类存放，并额外生成"无异常"与总览拼图。

标签顺序遵循 MedMNIST ChestMNIST 标准 14 类:
    0 atelectasis  1 cardiomegaly  2 effusion  3 infiltration
    4 mass         5 nodule      6 pneumonia 7 pneumothorax
    8 consolidation 9 edema      10 emphysema 11 fibrosis
    12 pleural     13 hernia

用法示例:
    python extract_chestmnist_samples.py
    python extract_chestmnist_samples.py --num-per-label 8 --split test
    python extract_chestmnist_samples.py --seed 42 --scale 12 --outdir save/chestmnist_samples
"""

import argparse
import os

import numpy as np
from PIL import Image

DEFAULT_NPZ = os.path.join('data', 'chestmnist.npz')

# MedMNIST ChestMNIST 官方 14 类病理标签顺序
LABEL_NAMES = [
    'atelectasis',      # 0 肺不张
    'cardiomegaly',     # 1 心脏扩大
    'effusion',         # 2 积液
    'infiltration',     # 3 浸润
    'mass',             # 4 肿块
    'nodule',           # 5 结节
    'pneumonia',        # 6 肺炎
    'pneumothorax',     # 7 气胸
    'consolidation',    # 8 实变
    'edema',            # 9 水肿
    'emphysema',        # 10 肺气肿
    'fibrosis',         # 11 纤维化
    'pleural_thickening',  # 12 胸膜增厚
    'hernia',           # 13 疝气
]


def load_split(npz_path, split):
    """加载指定 split 的图像与多标签"""
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f'数据集不存在: {npz_path}')
    data = np.load(npz_path)
    images = data[f'{split}_images']
    labels = data[f'{split}_labels']
    print(f'{split}: {images.shape[0]} 张图像, 标签 {labels.shape}')
    return images, labels


def build_overview(rows, cell, gap=8, pad=12):
    """把多行样例拼成一张总览图, 每行一个类别"""
    per_row = max((len(r) for r in rows), default=0)
    if per_row == 0:
        return np.full((pad * 2, pad * 2), 255, dtype=np.uint8)
    width = pad * 2 + per_row * cell + (per_row - 1) * gap
    height = pad * 2 + len(rows) * cell + (len(rows) - 1) * gap
    canvas = np.full((height, width), 255, dtype=np.uint8)
    for r, imgs in enumerate(rows):
        for c, img in enumerate(imgs):
            y = pad + r * (cell + gap)
            x = pad + c * (cell + gap)
            canvas[y:y + cell, x:x + cell] = img
    return canvas


def main():
    parser = argparse.ArgumentParser(description='从 ChestMNIST (npz) 中随机抽取样本图片')
    parser.add_argument('--npz', default=DEFAULT_NPZ, help='数据集路径 (默认: data/chestmnist.npz)')
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='test', help='使用哪个划分')
    parser.add_argument('--num-per-label', type=int, default=5, help='每个病理标签抽取数量')
    parser.add_argument('--num-normal', type=int, default=5, help='无异常样本抽取数量')
    parser.add_argument('--scale', type=int, default=10, help='放大倍数 (原始 28x28)')
    parser.add_argument('--seed', type=int, default=None, help='随机种子')
    parser.add_argument('--outdir', default=os.path.join('save', 'chestmnist_samples'), help='输出目录')
    parser.add_argument('--no-overview', action='store_true', help='不生成总览拼图')
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    images, labels = load_split(args.npz, args.split)
    num_labels = labels.shape[1]

    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)
    scale = max(1, args.scale)
    cell = 28 * scale

    manifest = []
    overview_rows = []
    overview_names = []

    def save_group(name, idxs):
        """保存一组图片, 返回放大后的图像列表"""
        enlarged = []
        group_dir = os.path.join(outdir, name)
        os.makedirs(group_dir, exist_ok=True)
        for j, idx in enumerate(idxs):
            img = Image.fromarray(images[idx]).resize((cell, cell), Image.Resampling.NEAREST)
            path = os.path.join(group_dir, f'{name}_{idx}.png')
            img.save(path)
            enlarged.append(np.array(img))
            manifest.append((name, int(idx), path))
        print(f'{name}: 抽取 {len(enlarged)} 张 -> {group_dir}')
        return enlarged

    # 1) 无异常样本 (14 个标签全为 0)
    normal_mask = labels.sum(axis=1) == 0
    normal_idxs = np.flatnonzero(normal_mask)
    if normal_idxs.size:
        k = min(args.num_normal, normal_idxs.size)
        chosen = rng.choice(normal_idxs, size=k, replace=False)
        overview_rows.append(save_group('normal', chosen))
        overview_names.append('normal')

    # 2) 每个病理标签各抽若干张
    for i in range(num_labels):
        name = LABEL_NAMES[i] if i < len(LABEL_NAMES) else f'label_{i}'
        idxs = np.flatnonzero(labels[:, i] == 1)
        if idxs.size == 0:
            print(f'标签 {i} ({name}): 该划分中不存在, 跳过')
            continue
        k = min(args.num_per_label, idxs.size)
        chosen = rng.choice(idxs, size=k, replace=False)
        overview_rows.append(save_group(name, chosen))
        overview_names.append(name)

    if not args.no_overview and overview_rows:
        ov = os.path.join(outdir, f'overview_{args.split}.png')
        Image.fromarray(build_overview(overview_rows, cell)).save(ov, dpi=(200, 200))
        print(f'总览图已保存: {ov} (每行: {", ".join(overview_names)})')

    index_path = os.path.join(outdir, f'index_{args.split}.txt')
    with open(index_path, 'w', encoding='utf-8') as f:
        for name, idx, path in manifest:
            f.write(f'{name}\t{idx}\t{path}\n')
    print(f'索引文件已保存: {index_path}')
    print(f'共保存 {len(manifest)} 张图片, 输出目录: {outdir}')


if __name__ == '__main__':
    main()
