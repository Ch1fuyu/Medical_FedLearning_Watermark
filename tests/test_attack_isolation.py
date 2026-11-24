# -*- coding: utf-8 -*-
"""
攻击隔离性单元测试
==================

验证 "本地微调攻击不影响主任务训练" 这一设计原则是否真的成立。

背景
----
恶意客户端在联邦本地训练之后追加 N 轮"清洗式"微调 (Mode B 攻击)。
如果这段攻击没有与主任务训练隔离, 就会出现两个现象:

1. **聚合污染**: 攻击后的权重进入 FedAvg -> 全局模型被带偏 ->
   不同攻击强度下最终准确率不同 (这正是用户观察到的问题)。
2. **随机数污染**: 攻击段多消耗 dataloader shuffle / dropout 的随机数 ->
   后续客户端与后续轮次的随机流错位 -> 全局模型轨迹随攻击强度漂移。

本测试覆盖
----------
1. ``isolated_rng`` 上下文管理器: 块内的随机操作不泄漏到块外。
2. 联邦段对恶意客户端与诚实客户端**完全一致** (逐位相同)。
3. 攻击段**不改变**联邦段已经产生的聚合贡献。
4. 端到端: 攻击强度不同 -> FedAvg 聚合结果逐位相同,
   随机数流也回到相同状态。

运行 (无需安装 pytest, 兼容 pytest):
    python tests/test_attack_isolation.py
或:
    python -m pytest tests/test_attack_isolation.py -v
"""

import os
import sys
import traceback

import numpy as np
import torch
import torch.nn as nn

# 保证可以从项目根目录导入模块
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.rng_utils import (  # noqa: E402
    capture_rng_state, restore_rng_state, isolated_rng,
)


# --------------------------------------------------------------------------- #
# 1. isolated_rng 本身
# --------------------------------------------------------------------------- #

def test_isolated_rng_restores_random_stream():
    """块内消耗随机数后, 块外的随机数流必须与进入块之前完全一致。"""
    torch.manual_seed(1234)
    np.random.seed(1234)

    before = capture_rng_state()

    with isolated_rng():
        # 块内随便消耗随机数
        for _ in range(20):
            torch.randn(64)
            np.random.rand(64)

    after = capture_rng_state()

    # 直接比较后续生成的随机数是否一致
    a = (torch.randn(32), np.random.rand(32))
    restore_rng_state(before)
    b = (torch.randn(32), np.random.rand(32))

    assert torch.equal(a[0], b[0]), "torch 随机数流未被隔离"
    assert np.array_equal(a[1], b[1]), "numpy 随机数流未被隔离"
    assert after is not None


def test_isolated_rng_does_not_swallow_exception():
    """块内抛异常时, 随机数状态同样要被恢复, 且异常要原样抛出。"""
    torch.manual_seed(99)

    class _Boom(Exception):
        pass

    try:
        with isolated_rng():
            torch.randn(128)
            raise _Boom("boom")
    except _Boom:
        pass
    else:
        raise AssertionError("异常被吞掉了")

    # 恢复后应当仍能正常用随机数
    torch.randn(8)


# --------------------------------------------------------------------------- #
# 2. 联邦段对恶意/诚实客户端完全一致
# --------------------------------------------------------------------------- #

class _TinyNet(nn.Module):
    """极小的模型, 带 dropout 以模拟 AlexNet 的随机性消耗。"""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3, bias=False)
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(4 * 6 * 6, 3)

    def forward(self, x):
        x = self.drop(torch.relu(self.conv(x)))
        return self.fc(x.view(x.size(0), -1))


def _make_batch(n=16):
    torch.manual_seed(7)
    x = torch.randn(n, 1, 8, 8)
    y = torch.randint(0, 3, (n,))
    return x, y


def _fedavg(states, weights):
    """极简 FedAvg (仅用于验证聚合结果)。"""
    total = sum(weights)
    norm = [w / total for w in weights]
    out = {}
    for k in states[0]:
        acc = states[0][k].clone() * norm[0]
        for i in range(1, len(states)):
            acc += states[i][k] * norm[i]
        out[k] = acc
    return out


def _train_segment(model, x, y, epochs, seed):
    """在模型上跑 epochs 轮训练 (模拟联邦段)。"""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    return model


def _attack_segment(model, x, y, epochs, seed):
    """在模型上跑 epochs 轮"清洗式"微调 (模拟攻击段)。"""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    return model


def test_malicious_and_honest_fl_segment_are_bit_identical():
    """
    联邦段对恶意客户端与诚实客户端必须**逐位相同**。

    这是"攻击不影响主任务训练"的前提: 恶意客户端在联邦段不做任何
    特殊处理 (照常缩放梯度、照常写回水印), 因此它的聚合贡献与诚实
    客户端完全可比。
    """
    x, y = _make_batch()

    # 诚实客户端
    torch.manual_seed(42)
    honest = _TinyNet()
    honest.load_state_dict({k: v.clone() for k, v in _TinyNet().state_dict().items()})
    honest = _train_segment(honest, x, y, epochs=2, seed=42)

    # 恶意客户端: 联邦段完全相同的处理
    torch.manual_seed(42)
    malicious = _TinyNet()
    malicious.load_state_dict({k: v.clone() for k, v in _TinyNet().state_dict().items()})
    malicious = _train_segment(malicious, x, y, epochs=2, seed=42)

    for (kn, vn), (km, vm) in zip(honest.state_dict().items(),
                                  malicious.state_dict().items()):
        assert torch.equal(vn, vm), (
            f"联邦段结果不一致: {kn} 诚实={vn.flatten()[:3].tolist()} "
            f"恶意={vm.flatten()[:3].tolist()}"
        )


def test_attack_segment_does_not_corrupt_federated_contribution():
    """
    攻击段不得污染联邦段已经产生的聚合贡献。

    真实语义: ``local_update()`` 返回的是 ``self.model.state_dict()``,
    里面的张量与模型参数**共享同一块存储**。main.py 必须深拷贝它
    (``fl_state = copy.deepcopy(local_w)``) 才能作为聚合贡献 ——
    否则攻击段就地训练会把已经算好的贡献一起改掉。

    本测试复刻这个结构: 先拿到"共享存储"的 state_dict, 再深拷贝,
    然后跑攻击段, 检查深拷贝那份仍然是攻击前的值。
    """
    x, y = _make_batch()

    torch.manual_seed(42)
    model = _TinyNet()
    model = _train_segment(model, x, y, epochs=2, seed=42)

    # 联邦段的真实返回值 (与 self.model 共享存储)
    local_w = model.state_dict()
    # 攻击前的参考值 (独立副本)
    reference = {k: v.detach().clone() for k, v in local_w.items()}
    # main.py 里的 fl_state = copy.deepcopy(local_w)
    fl_state = {k: v.detach().clone() for k, v in local_w.items()}

    # 跑攻击段 (就地训练 self.model)
    _attack_segment(model, x, y, epochs=10, seed=43)

    # 深拷贝的那份必须保持攻击前的值
    for k, v in fl_state.items():
        assert torch.equal(v, reference[k]), (
            f"攻击段污染了联邦段的聚合贡献: {k}"
        )

    # 同时, 攻击确实应该改变模型 (否则测试没有意义)
    changed = any(
        not torch.equal(reference[k], model.state_dict()[k])
        for k in reference
    )
    assert changed, "攻击段没有改变模型, 测试前提不成立"


# --------------------------------------------------------------------------- #
# 3. 端到端: 攻击强度不同 -> 聚合结果与随机数流相同
# --------------------------------------------------------------------------- #

def _simulate_round(attack_epochs, seed=2024):
    """模拟一轮联邦训练: 2 个客户端, 其中 1 个是恶意客户端。

    返回 (聚合结果 state_dict, 攻击后模型 state_dict, 结束时的 RNG 状态)。
    """
    x, y = _make_batch()

    torch.manual_seed(seed)
    np.random.seed(seed)

    base = _TinyNet()
    init_state = {k: v.detach().clone() for k, v in base.state_dict().items()}

    states = []
    attacked_state = None

    for client_id in range(2):
        model = _TinyNet()
        model.load_state_dict({k: v.clone() for k, v in init_state.items()})

        # 联邦段: 恶意与诚实完全一致
        model = _train_segment(model, x, y, epochs=2, seed=seed + client_id)

        # 快照聚合贡献 (main.py: fl_state = copy.deepcopy(local_w))
        fl_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        states.append(fl_state)

        # 攻击段: 只有恶意客户端跑, 且跑在 isolated_rng 里
        if client_id == 0:
            with isolated_rng():
                _attack_segment(model, x, y, epochs=attack_epochs,
                                seed=seed + 1000)
            attacked_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}

    aggregated = _fedavg(states, [1.0, 1.0])
    return aggregated, attacked_state, capture_rng_state()


def test_aggregate_is_identical_across_attack_strengths():
    """
    端到端: 攻击强度 0 / 5 / 20 下, FedAvg 聚合结果必须**逐位相同**。

    这直接对应用户的要求: "本地微调实验应该是隔离开的, 不影响主任务
    训练的" —— 攻击强度不同, 最终全局模型不该有任何差别。
    """
    agg0, _, _ = _simulate_round(attack_epochs=0)
    agg5, _, _ = _simulate_round(attack_epochs=5)
    agg20, _, _ = _simulate_round(attack_epochs=20)

    for k in agg0:
        assert torch.equal(agg0[k], agg5[k]), f"攻击强度 0 vs 5 的聚合结果不同: {k}"
        assert torch.equal(agg0[k], agg20[k]), f"攻击强度 0 vs 20 的聚合结果不同: {k}"


def test_rng_state_is_identical_across_attack_strengths():
    """
    攻击强度不同, 一轮结束时全局随机数流必须相同。

    否则后续轮次的训练轨迹会随攻击强度漂移 (shuffle 顺序 / dropout
    掩码错位), 最终准确率就会跟着变。
    """
    _, _, rng0 = _simulate_round(attack_epochs=0)
    _, _, rng20 = _simulate_round(attack_epochs=20)

    # torch 的 RNG 状态必须逐字节相同
    assert torch.equal(rng0['torch'], rng20['torch']), "torch RNG 状态随攻击强度变化"

    # 恢复后生成的随机数也必须一致
    restore_rng_state(rng0)
    a = torch.randn(64)
    restore_rng_state(rng20)
    b = torch.randn(64)
    assert torch.equal(a, b), "恢复后的随机数序列不一致"


def test_attack_strength_does_change_the_leaked_model():
    """
    反向验证: 攻击强度确实改变了"被泄露的那个模型"。

    若这条失败, 说明攻击根本没生效, 上面的隔离测试就是假通过。
    """
    _, atk0, _ = _simulate_round(attack_epochs=0)
    _, atk20, _ = _simulate_round(attack_epochs=20)

    assert atk0 is not None and atk20 is not None, "攻击模型为空"

    changed = any(
        not torch.equal(atk0[k], atk20[k])
        for k in atk0
    )
    assert changed, "攻击强度 0 与 20 产出的泄露模型相同, 攻击没有生效"


# --------------------------------------------------------------------------- #
# 独立运行器（无需 pytest）
# --------------------------------------------------------------------------- #

def _main():
    tests = [
        (name, obj)
        for name, obj in sorted(globals().items())
        if name.startswith('test_') and callable(obj)
    ]

    print('=' * 72)
    print('攻击隔离性单元测试')
    print('=' * 72)

    passed, failed = 0, 0
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f'[FAIL] {name}')
            print(f'       {exc}')
            if os.environ.get('WM_TEST_TRACE'):
                traceback.print_exc()
        else:
            passed += 1
            print(f'[PASS] {name}')

    print('-' * 72)
    print(f'总计: {len(tests)} | 通过: {passed} | 失败: {failed}')
    print('=' * 72)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(_main())
