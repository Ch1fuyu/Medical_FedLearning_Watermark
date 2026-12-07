# -*- coding: utf-8 -*-
"""
微调攻击数据加载 (与 finetune_attack.py 完全一致)
================================================

用途
----
Mode B 的攻击段要用与 ``finetune_attack.py`` **完全相同** 的数据做微调,
这样 main.py 里算出的 ΔPCC 才能与独立攻击脚本的结果直接横向对比。

``finetune_attack.py`` 的做法是: **只使用测试集**, 再按 8:2 划分为
"微调训练集"与"微调评估集", 保证微调阶段完全不接触原训练集数据。

    22433 (chestmnist test)  --8:2-->  17946 训练 +  4487 评估

各数据集的预处理与 ``finetune_attack.py`` 的 ``load_*_data`` 完全一致:

- chestmnist: ``RandomHorizontalFlip + ToTensor + Normalize(0.5, 0.5)``
- cifar10:    ``RandomCrop(32,4) + RandomHorizontalFlip + ToTensor + Normalize``
- cifar100:   ``RandomCrop(32,4) + RandomHorizontalFlip + ToTensor + Normalize``
"""

import os

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from utils.dataset import LocalChestMNISTDataset


def split_dataset_indices(num_samples: int, train_ratio: float = 0.8,
                          seed: int = 42):
    """
    按比例随机划分数据集索引 (与 finetune_attack.py 的实现一致)。

    Args:
        num_samples: 数据集样本总数
        train_ratio: 训练集占比 (默认 0.8, 即 8:2 划分)
        seed: 随机种子, 保证可复现

    Returns:
        (train_indices, eval_indices)
    """
    import random
    indices = list(range(num_samples))
    random.Random(seed).shuffle(indices)
    n_train = int(num_samples * train_ratio)
    return indices[:n_train], indices[n_train:]


def _safe_dataloader(dataset, batch_size, shuffle=False):
    """创建 dataloader (Windows 上强制单进程, 与 finetune_attack.py 一致)."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, pin_memory=False)


def load_finetune_attack_loader(dataset_name: str,
                                batch_size: int = 128,
                                data_root: str = './data',
                                seed: int = 42,
                                train_ratio: float = 0.8):
    """
    加载微调攻击用的训练加载器 (测试集 8:2 划分的训练部分)。

    Args:
        dataset_name: 数据集名 ('chestmnist' / 'cifar10' / 'cifar100')
        batch_size: 批大小
        data_root: 数据根目录
        seed: 划分随机种子
        train_ratio: 训练集占比

    Returns:
        DataLoader: 微调训练数据加载器
    """
    name = (dataset_name or '').lower()

    if name == 'chestmnist':
        normalize = transforms.Normalize(mean=[0.5], std=[0.5])
        transform_train = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
        dataset_path = os.path.join(data_root, 'chestmnist.npz')
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"ChestMNIST数据集文件不存在: {dataset_path}")

        dataset = LocalChestMNISTDataset(dataset_path, split='test',
                                         transform=transform_train)
        train_indices, _ = split_dataset_indices(len(dataset), train_ratio, seed)
        subset = Subset(dataset, train_indices)

    elif name == 'cifar10':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                                 std=[0.2470, 0.2435, 0.2616]),
        ])
        dataset = datasets.CIFAR10(root=data_root, train=False, download=True,
                                   transform=transform_train)
        train_indices, _ = split_dataset_indices(len(dataset), train_ratio, seed)
        subset = Subset(dataset, train_indices)

    elif name == 'cifar100':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5071, 0.4867, 0.4408],
                                 std=[0.2675, 0.2565, 0.2761]),
        ])
        dataset = datasets.CIFAR100(root=data_root, train=False, download=True,
                                    transform=transform_train)
        train_indices, _ = split_dataset_indices(len(dataset), train_ratio, seed)
        subset = Subset(dataset, train_indices)

    else:
        raise ValueError(f"不支持的数据集: {dataset_name}")

    loader = _safe_dataloader(subset, batch_size=batch_size, shuffle=True)
    print(f"✓ 微调攻击数据已加载: {dataset_name} 测试集 8:2 划分的训练部分 "
          f"({len(subset)} 样本)")
    return loader
