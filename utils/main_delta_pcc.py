# -*- coding: utf-8 -*-
"""
联邦学习主流程内的 ΔPCC 评估模块
================================

用途
----
在 ``main.py`` 的两种泄漏模式里就地计算 ΔPCC:

- **Mode A (训练前泄漏 / 源追踪)**: 基准 = 该轮下发��定制模型
  ``M_custom,k`` (未加噪); 目标 = 加噪后的 ``M_custom,k``。
  衡量"高斯噪声对水印完整性的破坏程度"。

- **Mode B (训练后泄漏 / 偏差检测)**: 基准 = **同轮联邦段**的模型
  ``fl_state`` (攻击前快照); 目标 = 恶意客户端微调后的模型
  ``attacked_state``。衡量"恶意本地微调对水印的破坏程度"。

一致性
------
MSE 评估所用的数据加载器与阈值参数, 与现有的攻击实验脚本
(``finetune_attack.py`` / ``pruning_attack.py``) **完全一致**:

- 自编码器性能评估数据集: **MNIST 测试集**, 预处理为
  ``ToTensor() + Normalize((0.1307,), (0.3081,))``
  (与 ``train_autoencoder.py`` 训练时的预处理一致)。
- 容忍度 ``perf_fail_ratio = 0.5``、绝对下限 ``tau_abs = 0.01``
  (与 ``finetune_attack.py`` / ``pruning_attack.py`` 的默认值一致)。

这样, main.py 里算出的 ΔPCC 与独立攻击脚本算出的 ΔPCC 处于**同一标尺**,
可以直接横向对比。
"""

import os

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from utils.delta_pcc_utils import evaluate_delta_pcc


# 与 finetune_attack.py / pruning_attack.py 一致的默认参数
DEFAULT_PERF_FAIL_RATIO = 0.5
DEFAULT_TAU_ABS = 0.01

# 自编码器性能评估所用的 MNIST 测试集 batch size
# (与 finetune_attack.py 的 load_mnist_test_data 一致)
MNIST_EVAL_BATCH_SIZE = 128


def load_mnist_eval_loader(batch_size: int = MNIST_EVAL_BATCH_SIZE,
                          data_dir: str = './data') -> DataLoader:
    """
    加载用于自编码器性能评估的 MNIST 测试集加载器。

    预处理与 ``train_autoencoder.py`` (自编码器训练) 以及
    ``finetune_attack.py`` (攻击实验) **完全一致**:

        transforms.ToTensor()
        transforms.Normalize((0.1307,), (0.3081,))

    注意: 这里刻意**不做** ``shuffle``, 以保证每次评估的样本集合相同,
    这样不同轮次 / 不同攻击强度之间的 ΔPCC 具备可比性。

    Args:
        batch_size: 批大小
        data_dir: 数据根目录 (MNIST 的存放位置)

    Returns:
        DataLoader
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    test_dataset = datasets.MNIST(data_dir, train=False, download=True,
                                  transform=transform)

    # shuffle=False: 保证评估样本集合固定, 跨实验可比
    return DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                      num_workers=0, pin_memory=False)


class DeltaPCCEvaluator:
    """
    ΔPCC 评估器 (懒初始化)。

    封装 ``WatermarkReconstructor`` + MNIST 评估集 + 统一的阈值参数,
    提供一个统一的 ``evaluate()`` 入口, 供 Mode A / Mode B 复用。

    设计要点:
      - **懒加载**: 只有真正要算 ΔPCC 时才加载重建器与 MNIST, 避免在
        不做 ΔPCC 评估的实验里白白占用内存与下载数据。
      - **失败不抛异常**: 评估失败时返回 ``None``, 由调用方决定如何记录,
        绝不让 ΔPCC 的失败中断联邦训练。
      - **模型引用一致性**: 重建水印时必须传入 ``model``, 以保证参数
        顺序与密钥矩阵生成时一致 (见 ``KeyMatrixManager.extract_watermark``)。

    Attributes:
        perf_fail_ratio: 容忍度 (相对比例), 默认 0.5
        tau_abs: 阈值绝对下限, 默认 0.01
    """

    def __init__(self, key_matrix_path: str,
                 autoencoder_weights_dir: str = './save/autoencoder',
                 model=None,
                 perf_fail_ratio: float = DEFAULT_PERF_FAIL_RATIO,
                 tau_abs: float = DEFAULT_TAU_ABS,
                 data_root: str = './data'):
        self.key_matrix_path = key_matrix_path
        self.autoencoder_weights_dir = autoencoder_weights_dir
        self.model = model
        self.perf_fail_ratio = perf_fail_ratio
        self.tau_abs = tau_abs
        self.data_root = data_root

        self._reconstructor = None
        self._test_loader = None
        self._init_failed = False

    # ------------------------------------------------------------------ #
    # 懒加载
    # ------------------------------------------------------------------ #

    def _ensure_reconstructor(self):
        """按需创建 WatermarkReconstructor。失败时返回 None。"""
        if self._reconstructor is not None or self._init_failed:
            return self._reconstructor

        try:
            from utils.watermark_reconstruction import WatermarkReconstructor

            self._reconstructor = WatermarkReconstructor(
                self.key_matrix_path,
                self.autoencoder_weights_dir,
            )
            # 保证水印提取时的参数顺序与密钥矩阵生成时一致
            if self.model is not None:
                self._reconstructor.set_model(self.model)

            print(f"✓ ΔPCC 重建器已初始化: {self.key_matrix_path}")
        except Exception as e:  # noqa: BLE001
            print(f"⚠️ ΔPCC 重建器初始化失败, ΔPCC 评估将被跳过: {e}")
            self._init_failed = True
            self._reconstructor = None

        return self._reconstructor

    def _ensure_test_loader(self):
        """按需创建 MNIST 评估集加载器。"""
        if self._test_loader is not None or self._init_failed:
            return self._test_loader

        try:
            self._test_loader = load_mnist_eval_loader(
                batch_size=MNIST_EVAL_BATCH_SIZE,
                data_dir=self.data_root,
            )
            print(f"✓ ΔPCC 评估集已加载: MNIST 测试集")
        except Exception as e:  # noqa: BLE001
            print(f"⚠️ ΔPCC 评估集加载失败, ΔPCC 评估将被跳过: {e}")
            self._init_failed = True
            self._test_loader = None

        return self._test_loader

    # ------------------------------------------------------------------ #
    # 评估入口
    # ------------------------------------------------------------------ #

    def evaluate(self, baseline_state, target_state, model=None):
        """
        计算 ΔPCC。

        Args:
            baseline_state: 基准模型 state_dict (重建基准自编码器)
            target_state: 目标模型 state_dict (重建目标自编码器)
            model: 模型对象, 用于确保水印提取时的参数顺序一致

        Returns:
            dict: 含 ``perf_before`` / ``perf_after`` / ``tau`` /
                  ``delta_perf`` / ``delta_pcc`` / ``is_infringement`` /
                  ``result_text``; 失败时返回 None
        """
        if baseline_state is None or target_state is None:
            return None

        reconstructor = self._ensure_reconstructor()
        test_loader = self._ensure_test_loader()
        if reconstructor is None or test_loader is None:
            return None

        use_model = model if model is not None else self.model

        try:
            with torch.no_grad():
                kwargs = dict(
                    device='cuda' if torch.cuda.is_available() else 'cpu',
                    perf_fail_ratio=self.perf_fail_ratio,
                    fixed_tau=None,
                    model=use_model,
                )
                # tau_abs (阈值绝对下限) 只在较新的 delta_pcc_utils 里支持;
                # 抗合谋分支的版本没有该参数, 因此按签名探测后再传,
                # 避免两条分支合并时出现 TypeError。
                import inspect
                if 'tau_abs' in inspect.signature(evaluate_delta_pcc).parameters:
                    kwargs['tau_abs'] = self.tau_abs
                return evaluate_delta_pcc(
                    baseline_state,
                    target_state,
                    reconstructor,
                    test_loader,
                    **kwargs,
                )
        except Exception as e:  # noqa: BLE001
            print(f"⚠️ ΔPCC 评估失败: {e}")
            return None

    @staticmethod
    def summarize(result, label: str = '') -> str:
        """把 ΔPCC 结果格式化成一行日志文本。"""
        if not result:
            return f"{label} ΔPCC: N/A"

        return (f"{label} ΔPCC={result['delta_pcc']:.6f} "
                f"(perf {result['perf_before']:.4f} -> {result['perf_after']:.4f}, "
                f"τ={result['tau']:.4f}) -> {result['result_text']}")
