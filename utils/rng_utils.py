"""
随机数状态隔离工具
==================

用途: 让"攻击段"(恶意客户端的额外本地微调)**完全不影响**主任务训练。

背景
----
联邦学习的主任务训练轨迹由全局随机数流决定 (dataloader 的 shuffle、
dropout 等)。如果攻击段在客户端的本地训练里多跑了 N 轮, 它会:

1. 多消耗 N 轮 dataloader 的 shuffle 随机数;
2. 多消耗 N 轮 dropout 的随机数 (AlexNet 的 dropout_rate 默认 0.5);

于是**同一轮里排在它后面的客户端、以及之后所有轮次**,拿到的随机数流
全部错位 —— 最终全局模型的准确率会随攻击强度 N 漂移, 看起来像
"攻击影响了主任务训练", 实际上只是随机流被推着走了。

解决
----
在攻击段执行前后**快照并恢复**全局随机数状态:

    with isolated_rng():
        ...攻击段...

这样攻击段仍然能正常使用随机数 (它自己内部是自洽的), 但它对外部
世界的影响被完全抹掉 —— 攻击结束后, 随机数流与"从未发生过攻击"
时逐位相同。

因此: 联邦段的训练轨迹与攻击强度**完全无关**, 全局模型的准确率、
损失曲线在不同的 ``--malicious_ft_epochs`` 下应当完全一致。
"""

import random

import numpy as np
import torch


def capture_rng_state():
    """快照当前全局随机数状态 (python / numpy / torch cpu / torch cuda)。

    Returns:
        可直接传给 :func:`restore_rng_state` 的状态字典。
    """
    state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.random.get_rng_state(),
    }
    if torch.cuda.is_available():
        try:
            state['torch_cuda'] = torch.cuda.get_rng_state_all()
        except Exception:  # noqa: BLE001  (CUDA 未初始化时忽略)
            state['torch_cuda'] = None
    else:
        state['torch_cuda'] = None
    return state


def restore_rng_state(state):
    """把全局随机数状态恢复成 :func:`capture_rng_state` 抓到的样子。"""
    if not state:
        return
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.random.set_rng_state(state['torch'])
    cuda_state = state.get('torch_cuda')
    if cuda_state is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(cuda_state)
        except Exception:  # noqa: BLE001
            pass


class isolated_rng:
    """上下文管理器: 在 ``with`` 块内执行的随机操作不会泄漏到块外。

    用法::

        with isolated_rng():
            trainer.attack_finetune(...)

    块内结束后, 全局随机数流与进入块之前**逐位相同**。
    """

    def __init__(self):
        self._state = None

    def __enter__(self):
        self._state = capture_rng_state()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        restore_rng_state(self._state)
        self._state = None
        # 不吞异常
        return False
