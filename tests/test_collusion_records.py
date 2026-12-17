"""验证 P0/P1 记录逻辑的最小单元测试 (无需完整训练)。"""
import sys
import types

import torch

sys.path.insert(0, r"D:\CODE\Medical_FedLearning_Watermark")

from main import FederatedLearningOnChestMNIST as FLServer


def make_server():
    srv = FLServer.__new__(FLServer)
    srv.args = types.SimpleNamespace()
    srv.client_num = 4
    srv._witness_layout = None
    srv.customized_models = {}
    srv.collusion_detection_results = []
    srv._delta_pcc_enabled = False
    srv._delta_pcc_evaluator = None
    return srv


def test_average_models():
    srv = make_server()
    a = {'w': torch.zeros(3), 'b': torch.ones(2)}
    b = {'w': torch.full((3,), 2.0), 'b': torch.full((2,), 3.0)}
    avg = srv._average_models({0: a, 1: b})
    assert torch.allclose(avg['w'], torch.full((3,), 1.0))
    assert torch.allclose(avg['b'], torch.full((2,), 2.0))
    # 空输入 -> None
    assert srv._average_models({}) is None
    print("  [OK] _average_models 等权平均正确, 空输入返回 None")


def test_average_models_ignores_non_tensor():
    srv = make_server()
    m = {'w': torch.ones(2), 'meta': 'not-a-tensor'}
    avg = srv._average_models({0: m})
    assert 'meta' not in avg, "非 tensor 字段不应进入平均结果"
    assert torch.allclose(avg['w'], torch.ones(2))
    print("  [OK] 非 tensor 字段被跳过")


def test_delta_pcc_disabled_is_noop():
    srv = make_server()
    assert srv._evaluate_delta_pcc({'w': torch.zeros(1)},
                                  {'w': torch.ones(1)}) is None, \
        "关闭时 ΔPCC 必须返回 None 而不是抛异常"
    print("  [OK] ΔPCC 关闭时安全返回 None")


def test_delta_pcc_stats_empty_and_partial():
    srv = make_server()
    assert srv._delta_pcc_stats() is None, "无数据时应返回 None 而非 nan"
    srv.collusion_detection_results = [
        {'delta_pcc': {'delta_pcc': 0.5, 'is_infringement': True}},
        {'delta_pcc': {'delta_pcc': 1.5, 'is_infringement': False}},
        {'delta_pcc': None},
    ]
    s = srv._delta_pcc_stats()
    assert s['mean'] == 1.0 and s['min'] == 0.5 and s['max'] == 1.5
    assert s['infringement_rate'] == 0.5
    print(f"  [OK] ΔPCC 汇总正确: {s}")


if __name__ == '__main__':
    test_average_models()
    test_average_models_ignores_non_tensor()
    test_delta_pcc_disabled_is_noop()
    test_delta_pcc_stats_empty_and_partial()
    print("\nP0/P1 记录逻辑单元测试全部通过 ✅")
