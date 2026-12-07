# -*- coding: utf-8 -*-
"""
微调攻击阶段 (与 finetune_attack.py 严格对齐)
=============================================

用途
----
Mode B 的攻击段要在**语义上**与 ``finetune_attack.py`` 的独立微调攻击
实验保持一致, 这样 main.py 里算出的 ΔPCC 才能与历史攻击实验的结果
直接横向对比。

对齐了哪些细节
--------------
============  ==========================  ==========================
维度           finetune_attack.py          本模块
============  ==========================  ==========================
优化器         SGD(momentum=0.9, wd=1e-4)  同左 (可用 --attack_optim 切 Adam)
权重衰减       1e-4                        同左
学习率         0.001 (固定)                ``args.lr`` (默认 0.001, 与其一致)
损失函数       BCEWithLogits / CrossEntropy 同左 (**不**用 FocalLoss / 加权 BCE)
梯度裁剪       无                          同左
DP 噪声        无                          同左 (攻击段结束后不加)
水印保护       无                          同左 (不走 MultiLoss, 不缩放梯度,
                                            不写回权威水印)
数据源         测试集 8:2 划分的训练部分    同左
============  ==========================  ==========================

隔离保证
--------
本模块**只**产出"被泄露的那个模型", 该结果不进入 FedAvg 聚合;
调用方 (main.py) 用 ``utils.rng_utils.isolated_rng`` 包住本模块, 因此
攻击段消耗的随机数 (dataloader shuffle / dropout) 不会泄漏到主任务
训练轨迹上。

实现说明
--------
这里刻意**不复用** trainer 的 ``_run_training_phase``, 因为那条路径
带着 MultiLoss 水印梯度缩放、FocalLoss、加权 BCE、梯度裁剪与 DP 噪声,
与 ``finetune_attack.py`` 的攻击语义不同。攻击段是一个**独立**的、
纯粹为了"冲淡水印"的训练过程。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_attack_optimizer(model, lr: float, optim_type: str = 'sgd',
                            weight_decay: float = 1e-4):
    """
    构建攻击段的优化器 (与 finetune_attack.py 的 ``finetune_model`` 一致)。

    Args:
        model: 待微调的模型
        lr: 学习率
        optim_type: 'sgd' 或 'adam'
        weight_decay: 权重衰减 (固定 1e-4, 与 finetune_attack.py 一致)

    Returns:
        torch.optim.Optimizer
    """
    if (optim_type or 'sgd').lower() == 'adam':
        return torch.optim.Adam(model.parameters(), lr=lr,
                                weight_decay=weight_decay)
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                            weight_decay=weight_decay)


def build_attack_criterion(task_type: str = 'multilabel'):
    """
    构建攻击段的损失函数 (与 finetune_attack.py 一致)。

    finetune_attack.py 的规则是: chestmnist -> BCEWithLogitsLoss,
    其余 (cifar10/100 等多分类) -> CrossEntropyLoss。

    Args:
        task_type: 数据集任务类型 ('multilabel' / 'multiclass')

    Returns:
        损失函数
    """
    if (task_type or 'multilabel').lower() == 'multiclass':
        return nn.CrossEntropyLoss()
    return nn.BCEWithLogitsLoss()


def run_aligned_attack_phase(model, dataloader, attack_epochs: int,
                              lr: float, task_type: str = 'multilabel',
                              optim_type: str = 'sgd',
                              weight_decay: float = 1e-4,
                              device=None,
                              phase_tag: str = 'ATK',
                              client_id: int = -1):
    """
    在模型上就地执行 N 轮"清洗式"微调 (攻击段)。

    与 ``finetune_attack.py`` 的 ``finetune_model`` 的训练循环等价:
    纯主任务损失、无梯度裁剪、无水印保护、无 DP 噪声。

    注意: 本函数**就地修改** ``model`` 的参数。调用方必须已经深拷贝好
    联邦段的聚合贡献 (main.py 的 ``fl_state``), 否则会污染聚合结果。

    Args:
        model: 待微调的模型 (会被就地修改)
        dataloader: 微调数据加载器
        attack_epochs: 微调轮数
        lr: 学习率
        task_type: 任务类型 ('multilabel' / 'multiclass')
        optim_type: 优化器类型 ('sgd' / 'adam')
        weight_decay: 权重衰减
        device: 设备 (None 表示沿用模型当前设备)
        phase_tag: 日志标签
        client_id: 客户端 ID (仅用于日志)

    Returns:
        (mean_loss, mean_acc): 每轮平均损失与准确率
    """
    if not attack_epochs or attack_epochs <= 0:
        return [], []

    if device is not None:
        model.to(device)
    model.train()

    criterion = build_attack_criterion(task_type)
    optimizer = build_attack_optimizer(model, lr, optim_type, weight_decay)
    is_multilabel = (task_type or 'multilabel').lower() != 'multiclass'

    epoch_loss, epoch_acc = [], []

    for epoch in range(attack_epochs):
        loss_meter = 0.0
        acc_meter = 0.0
        run_count = 0

        for x, y in dataloader:
            x = x.to(next(model.parameters()).device)
            y = y.to(next(model.parameters()).device)

            optimizer.zero_grad()
            pred = model(x)

            if is_multilabel:
                loss = criterion(pred, y.float())
            else:
                loss = criterion(pred, y.long())

            loss.backward()
            optimizer.step()

            batch_size = x.size(0)
            loss_meter += loss.item() * batch_size
            if is_multilabel:
                pred_binary = (torch.sigmoid(pred) > 0.5).float()
                acc_meter += (pred_binary == y.float()).float().mean().item() * batch_size
            else:
                pred_classes = pred.argmax(dim=1)
                acc_meter += (pred_classes == y.long()).float().mean().item() * batch_size
            run_count += batch_size

        avg_loss = loss_meter / run_count if run_count else 0.0
        avg_acc = acc_meter / run_count if run_count else 0.0
        epoch_loss.append(avg_loss)
        epoch_acc.append(avg_acc)

        if epoch + 1 == attack_epochs:
            print(f"C{client_id} {phase_tag} E{epoch + 1}/{attack_epochs}: "
                  f"L={avg_loss:.4f} A={avg_acc:.4f} LR={lr:.6f}")

    return epoch_loss, epoch_acc
