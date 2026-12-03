"""
MNIST 按数字类别抽样脚本
从 MNIST 数据集(默认训练集)中，为 0-9 每个数字随机抽取若干张图片，
单独保存为 PNG 文件，并额外生成一张 10 列的总览拼图。

用法示例:
    python extract_mnist_by_digit.py                     # 每类 5 张, 用训练集
    python extract_mnist_by_digit.py --num-per-digit 10  # 每类 10 张
    python extract_mnist_by_digit.py --split test        # 用测试集
    python extract_mnist_by_digit.py --seed 42 --outdir save/mnist_samples
"""

import argparse
import os
import struct

import numpy as np
from PIL import Image

DEFAULT_RAW_DIR = os.path.join('data', 'MNIST', 'raw')


def read_idx_images(filepath):
    """读取 MNIST idx3 图片文件, 返回 (num, rows, cols) 的 uint8 数组"""
    print(f"正在读取: {filepath}")
    with open(filepath, 'rb') as f:
        magic, num_images, rows, cols = struct.unpack('>IIII', f.read(16))
        if magic != 2051:
            raise ValueError(f'{filepath} 不是有效的 MNIST 图片文件 (magic={magic})')
        print(f"  图片数: {num_images}, 尺寸: {rows}x{cols}")
        images = np.frombuffer(f.read(), dtype=np.uint8)
        expected = num_images * rows * cols
        if images.size < expected:
            raise ValueError(f'{filepath} 数据不完整: 期望 {expected} 字节, 实际 {images.size} 字节')
        return images[:expected].reshape(num_images, rows, cols)


def read_idx_labels(filepath):
    """读取 MNIST idx1 标签文件, 返回 (num,) 的 uint8 数组"""
    print(f"正在读取: {filepath}")
    with open(filepath, 'rb') as f:
        magic, num_labels = struct.unpack('>II', f.read(8))
        if magic != 2049:
            raise ValueError(f'{filepath} 不是有效的 MNIST 标签文件 (magic={magic})')
        print(f"  标签数: {num_labels}")
        labels = np.frombuffer(f.read(), dtype=np.uint8)
        if labels.size < num_labels:
            raise ValueError(f'{filepath} 数据不完整')
        return labels[:num_labels]


def find_raw_file(raw_dir, prefix):
    """在 raw 目录下查找 idx 文件, 优先未压缩版本, 否则用 .gz"""
    plain = os.path.join(raw_dir, prefix)
    if os.path.exists(plain):
        return plain
    gz = plain + '.gz'
    if os.path.exists(gz):
        import gzip
        # 解压到同目录的临时文件再读取
        with gzip.open(gz, 'rb') as src, open(plain, 'wb') as dst:
            dst.write(src.read())
        print(f'  已解压 {gz} -> {plain}')
        return plain
    raise FileNotFoundError(f'未找到 {prefix} (或其 .gz 版本), 目录: {raw_dir}')


def build_overview(samples, digits, cell_size, gap=8, pad=12):
    """把每个数字的样例拼成一张总览图 (每行一个数字)"""
    num_digits = len(digits)
    per_row = max(len(s) for s in samples)
    width = pad * 2 + per_row * cell_size + (per_row - 1) * gap
    height = pad * 2 + num_digits * cell_size + (num_digits - 1) * gap
    canvas = np.full((height, width), 255, dtype=np.uint8)

    for r, digit in enumerate(digits):
        for c, img in enumerate(samples[r]):
            y = pad + r * (cell_size + gap)
            x = pad + c * (cell_size + gap)
            canvas[y:y + cell_size, x:x + cell_size] = img
    return canvas


def main():
    parser = argparse.ArgumentParser(description='从 MNIST 数据集中按数字类别随机抽取样本图片')
    parser.add_argument('--data-dir', default=DEFAULT_RAW_DIR, help='MNIST raw 目录 (默认: data/MNIST/raw)')
    parser.add_argument('--split', choices=['train', 'test'], default='train', help='使用训练集或测试集')
    parser.add_argument('--num-per-digit', type=int, default=5, help='每个数字抽取的图片数量')
    parser.add_argument('--scale', type=int, default=10, help='图片放大倍数 (原始 28x28)')
    parser.add_argument('--seed', type=int, default=None, help='随机种子')
    parser.add_argument('--outdir', default=os.path.join('save', 'mnist_samples'), help='输出目录 (默认: save/mnist_samples)')
    parser.add_argument('--no-overview', action='store_true', help='不生成总览拼图')
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    images_path = find_raw_file(args.data_dir, f'{args.split}-images-idx3-ubyte')
    labels_path = find_raw_file(args.data_dir, f'{args.split}-labels-idx1-ubyte')
    images = read_idx_images(images_path)
    labels = read_idx_labels(labels_path)

    num = min(len(images), len(labels))
    images, labels = images[:num], labels[:num]

    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)

    scale = max(1, args.scale)
    cell = 28 * scale
    digits = list(range(10))
    per_digit_samples = []
    manifest = []

    for digit in digits:
        idxs = np.flatnonzero(labels == digit)
        if idxs.size == 0:
            print(f'数字 {digit}: 数据集中不存在, 跳过')
            per_digit_samples.append([])
            continue
        k = min(args.num_per_digit, idxs.size)
        chosen = rng.choice(idxs, size=k, replace=False)
        digit_dir = os.path.join(outdir, f'digit_{digit}')
        os.makedirs(digit_dir, exist_ok=True)

        enlarged = []
        for j, idx in enumerate(chosen):
            img = Image.fromarray(images[idx]).resize((cell, cell), Image.Resampling.NEAREST)
            path = os.path.join(digit_dir, f'{digit}_{idx}.png')
            img.save(path)
            enlarged.append(np.array(img))
            manifest.append((digit, int(idx), path))
        per_digit_samples.append(enlarged)
        print(f'数字 {digit}: 抽取 {k} 张 -> {digit_dir}')

    if not args.no_overview:
        overview_path = os.path.join(outdir, 'overview_all_digits.png')
        Image.fromarray(build_overview(per_digit_samples, digits, cell)).save(overview_path, dpi=(200, 200))
        print(f'总览图已保存: {overview_path}')

    index_path = os.path.join(outdir, 'index.txt')
    with open(index_path, 'w', encoding='utf-8') as f:
        for digit, idx, path in manifest:
            f.write(f'{digit}\t{idx}\t{path}\n')
    print(f'索引文件已保存: {index_path}')
    print(f'共保存 {len(manifest)} 张图片, 输出目录: {outdir}')


if __name__ == '__main__':
    main()
