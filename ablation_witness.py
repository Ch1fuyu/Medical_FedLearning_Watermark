"""见证点消融实验（A1 与 A2），只考虑 K 客户端合谋泄漏。

场景固定为 **K 客户端合谋、纯参数平均**：
    L = (1/K) * sum_{c in S} M_c
不做单客户端泄漏对比，也不叠加噪声 / 微调等其它攻击。

A1  见证点 开 / 关
    每个客户端定制模型 M_c = w_t + Δ_c + 见证点，其中
      w_t  所有客户端共有的训练权重（合谋平均后不会被削弱）
      Δ_c  独占切片上的水印载荷（只有 c 自己能拿到）
    合谋平均后 L[P_c] ≈ w_t[P_c] + Δ_c / K：
      见证点关：只能拿 L[P_c] 与 Δ_c 求相关，信号被稀释 1/K 且被 w_t 淹没；
      见证点开：计数匹配 m_p / K 直接给出整个子集的联合签名。
    纯解码层模拟，不需要训练。

A2  BIBD 结构 vs 随机共享结构
    保持 (v, k, G, 位置, 权威值) 不变，只换关联矩阵 A：
      random         完全随机（每列仍恰好 k 个 1）
      random_packing 随机 packing（每列 k 个 1，且两两交 <= 1）
    比较"计数向量码本"的结构指标（两两交叠、最小距离、点度数均衡）
    与带扰动时的集合级归因准确率。

用法
----
    python ablation_witness.py                     # 默认 K=3, A1 + A2
    python ablation_witness.py --K 2                # 换合谋规模
    python ablation_witness.py --a2-seeds 10        # A2 多取随机种子
    python ablation_witness.py --out-csv save/ablation.csv
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.collusion_resistant import (  # noqa: E402
    WitnessLayout,
    decode_colluders_by_count,
    load_witness_layout,
)

DEFAULT_LAYOUT = os.path.join(
    ROOT, "save", "key_matrix_collusion", "resnet", "client10",
    "witness_layout.json")


# ====================================================================
#  结构工具
# ====================================================================
def max_pairwise_overlap(A: np.ndarray) -> int:
    """任意两列的最大交集大小。"""
    n = A.shape[1]
    return max(int(np.sum((A[:, i] > 0) & (A[:, j] > 0)))
               for i in range(n) for j in range(i + 1, n))


def min_count_distance(A: np.ndarray, K: int) -> Tuple[float, int]:
    """K 元子集的计数向量两两之间的最小距离，以及达到该距离的对数。"""
    n = A.shape[1]
    subs = list(combinations(range(n), K))
    M = np.stack([A[:, list(S)].sum(axis=1) for S in subs]).astype(float)
    best, pairs = np.inf, 0
    for i in range(len(subs)):
        d = np.linalg.norm(M - M[i], axis=1)
        d[i] = np.inf
        m = d.min()
        if m < best - 1e-12:
            best, pairs = m, int(np.sum(np.isclose(d, m)))
        elif abs(m - best) <= 1e-12:
            pairs += int(np.sum(np.isclose(d, m)))
    return float(best), pairs // 2


def point_degree_stats(A: np.ndarray) -> Tuple[float, int]:
    """每个见证点被多少客户端标记：返回 (均值, 最大-最小)。"""
    deg = A.sum(axis=1)
    return float(deg.mean()), int(deg.max() - deg.min())


def random_incidence(A: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """与 A 同尺寸、每列同样多 1 的随机关联矩阵。"""
    v, n = A.shape
    k = int(A[:, 0].sum())
    out = np.zeros_like(A)
    for c in range(n):
        out[rng.choice(v, size=k, replace=False), c] = 1.0
    return out


def random_packing_incidence(A: np.ndarray, rng: np.random.Generator,
                             max_attempts: int = 200) -> np.ndarray:
    """随机 (v,k,1)-packing：每列 k 个 1，且任意两列交至多 1。"""
    v, n = A.shape
    k = int(A[:, 0].sum())
    for _ in range(max_attempts):
        out = np.zeros_like(A)
        for c in range(n):
            for _try in range(200):
                rows = rng.choice(v, size=k, replace=False)
                if c == 0 or np.all(np.sum(out[rows, :c], axis=0) <= 1):
                    out[rows, c] = 1.0
                    break
            else:
                break
        else:
            return out
    raise RuntimeError("无法构造随机 (v,k,1)-packing")


# ====================================================================
#  模型构造工具
# ====================================================================
def param_sizes(layout: WitnessLayout,
                positions: Optional[Sequence[Sequence[Tuple[str, int]]]] = None,
                ) -> Dict[str, int]:
    sizes: Dict[str, int] = {}
    for p in range(layout.v):
        for pn, li in layout.point_positions(p):
            sizes[pn] = max(sizes.get(pn, 0), li + 1)
    for pos in positions or []:
        for pn, li in pos:
            sizes[pn] = max(sizes.get(pn, 0), li + 1)
    return sizes


def witness_values(layout: WitnessLayout, client_id: int,
                   A: Optional[np.ndarray] = None) -> Dict[Tuple[str, int], float]:
    """客户端 client_id 在见证点上的取值。"""
    A_use = layout.A if A is None else A
    e = layout.extract_point_values(np.zeros(1))
    b = layout.extract_base_values()
    out: Dict[Tuple[str, int], float] = {}
    for p in range(layout.v):
        vals = e[p] if A_use[p, client_id] > 0 else b[p]
        for j, key in enumerate(layout.point_positions(p)):
            out[key] = float(vals[j])
    return out


def to_arrays(model: Dict[Tuple[str, int], float],
              sizes: Dict[str, int]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for (pn, li), val in model.items():
        arr = out.setdefault(pn, np.zeros(sizes[pn]))
        arr[li] = val
    return out


def average(models: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for m in models:
        for pn, arr in m.items():
            out[pn] = arr.copy() if pn not in out else out[pn] + arr
    for pn in out:
        out[pn] /= len(models)
    return out


def load_positions(layout_path: str, n: int) -> List[List[Tuple[str, int]]]:
    base = os.path.dirname(layout_path)
    out = []
    for c in range(n):
        with open(os.path.join(base, f"client_{c}", "positions.json"),
                  "r", encoding="utf-8") as f:
            out.append([(p[0], p[1]) for p in json.load(f)])
    return out


def cosine(x: np.ndarray, y: np.ndarray) -> float:
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / denom) if denom > 0 else 0.0


# ====================================================================
#  A1：见证点 开 / 关（K 客户端合谋）
# ====================================================================
def run_a1(layout_path: str, K: int = 3,
           amps: Sequence[float] = (0.037, 0.1, 0.3),
           weight_scale: float = 1.0,
           verbose: bool = True) -> List[Dict]:
    """固定 K 客户端合谋，比较"见证点关"与"见证点开"的集合级归因。

    ``amps`` 是独占切片水印载荷的标准差。默认 0.037 与见证点权威值
    |e_p| 的平均量级相同（都来自同一个 PRF），``weight_scale`` 是共有训练
    权重的量级。amp 越小，传统切片水印越被 w_t 淹没。
    """
    layout = load_witness_layout(layout_path)
    n = layout.n_clients
    positions = load_positions(layout_path, n)
    sizes = param_sizes(layout, positions)

    rng = np.random.default_rng(0)
    # 所有客户端共有的训练权重（合谋平均不会削弱它）
    w_t = {pn: rng.normal(0.0, weight_scale, s) for pn, s in sizes.items()}
    # 见证点区域在真实方案里被冻结、基线为 0，因此共有权重不落在这些位置上
    for p in range(layout.v):
        for pn, li in layout.point_positions(p):
            w_t[pn][li] = 0.0
    # 每个客户端的切片载荷方向（固定，便于对比不同 amp）
    delta_dir = [rng.normal(0.0, 1.0, len(positions[c])) for c in range(n)]

    subsets = list(combinations(range(n), K))
    rows: List[Dict] = []

    for amp in amps:
        base_set_acc = oracle_set_acc = 0
        coll_sims, non_sims = [], []
        on_ok = 0

        for S in subsets:
            models = []
            for c in range(n):
                m = {pn: arr.copy() for pn, arr in w_t.items()}
                for i, (pn, li) in enumerate(positions[c]):
                    m[pn][li] += amp * delta_dir[c][i]
                for (pn, li), val in witness_values(layout, c).items():
                    m[pn][li] += val
                models.append(m)

            leaked = average([models[c] for c in S])

            # ---- 见证点关：只能逐客户端比对独占切片 ----
            scores = {}
            for c in range(n):
                a = np.array([leaked[pn][li] for pn, li in positions[c]])
                b = np.array([amp * delta_dir[c][i]
                              for i, (pn, li) in enumerate(positions[c])])
                scores[c] = cosine(a, b)
            for c in range(n):
                (coll_sims if c in S else non_sims).append(scores[c])

            ranking = sorted(scores, key=lambda c: -scores[c])
            # 给基线最有利的条件：已知 K，直接取前 K 名
            oracle_set_acc += int(set(ranking[:K]) == set(S))
            # 实际部署的规则：均值 + 3σ 阈值
            vals = np.array(list(scores.values()))
            thr = vals.mean() + 3 * vals.std()
            detected = {c for c, s in scores.items() if s > thr}
            base_set_acc += int(detected == set(S))

            # ---- 见证点开：计数匹配 ----
            found, diag = decode_colluders_by_count(
                leaked, {c: models[c] for c in range(n)}, layout,
                max_colluders=K, verbose=False)
            on_ok += int((not diag.get("abstained")) and set(found) == set(S))

        total = max(len(subsets), 1)
        rows.append({
            "K": K, "slice_amp": amp, "n_subsets": len(subsets),
            "base_sim_colluder": float(np.mean(coll_sims)),
            "base_sim_noncolluder": float(np.mean(non_sims)),
            "base_acc_oracleK": oracle_set_acc / total,
            "base_acc_3sigma": base_set_acc / total,
            "witness_on_acc": on_ok / total,
        })

    if verbose:
        print(f"K={K} 合谋, 纯参数平均（不叠加其它攻击）")
        print(f"{'切片幅度':>8} {'合谋者相似度':>12} {'无关者相似度':>12} "
              f"{'基线(已知K)':>11} {'基线(3σ)':>9} {'见证点开':>8}")
        print("-" * 66)
        for r in rows:
            print(f"{r['slice_amp']:>8.3f} {r['base_sim_colluder']:>12.3f} "
                  f"{r['base_sim_noncolluder']:>12.3f} "
                  f"{r['base_acc_oracleK']:>11.3f} {r['base_acc_3sigma']:>9.3f} "
                  f"{r['witness_on_acc']:>8.3f}")
    return rows


# ====================================================================
#  A2：BIBD 结构 vs 随机共享结构
# ====================================================================
def _eval_subsets(layout: WitnessLayout, models: List[Dict[str, np.ndarray]],
                  subsets: List[Tuple[int, ...]], K: int,
                  A: np.ndarray, noise: float,
                  rng: np.random.Generator) -> float:
    """给定关联矩阵 A，统计集合级归因准确率。"""
    lay = copy.copy(layout)
    lay.design = copy.copy(layout.design)
    lay.design.A = A

    ok = 0
    for S in subsets:
        leaked = average([models[c] for c in S])
        if noise > 0:
            leaked = {pn: arr + noise * rng.normal(size=arr.shape)
                      for pn, arr in leaked.items()}
        found, diag = decode_colluders_by_count(
            leaked, {c: models[c] for c in range(len(models))}, lay,
            max_colluders=K, verbose=False)
        ok += int((not diag.get("abstained")) and set(found) == set(S))
    return ok / max(len(subsets), 1)


def run_a2(layout_path: str, K: int = 3, seeds: int = 3,
           noises: Sequence[float] = (0.0, 0.02, 0.05),
           max_subsets_noisy: Optional[int] = 40,
           verbose: bool = True) -> List[Dict]:
    layout = load_witness_layout(layout_path)
    n = layout.n_clients
    sizes = param_sizes(layout)

    def models_with(A: np.ndarray) -> List[Dict[str, np.ndarray]]:
        return [to_arrays(witness_values(layout, c, A), sizes) for c in range(n)]

    structures: List[Tuple[str, int, np.ndarray]] = [("BIBD", -1, layout.A)]
    for s in range(seeds):
        rng = np.random.default_rng(1000 + s)
        structures.append((f"random", s, random_incidence(layout.A, rng)))
        structures.append((f"packing", s, random_packing_incidence(layout.A, rng)))

    subsets = list(combinations(range(n), K))
    rows: List[Dict] = []
    for name, seed, A in structures:
        rng = np.random.default_rng(7)
        if max_subsets_noisy and len(subsets) > max_subsets_noisy:
            idx = rng.choice(len(subsets), size=max_subsets_noisy, replace=False)
            noisy_subsets = [subsets[i] for i in sorted(idx)]
        else:
            noisy_subsets = subsets
        models = models_with(A)
        md, md_pairs = min_count_distance(A, K)
        deg_mean, deg_spread = point_degree_stats(A)
        row = {"structure": name, "seed": seed,
               "K": K, "max_pairwise_overlap": max_pairwise_overlap(A),
               "min_count_distance": md, "min_distance_pairs": md_pairs,
               "point_degree_mean": deg_mean, "point_degree_spread": deg_spread}
        for noise in noises:
            use = subsets if noise == 0 else noisy_subsets
            row[f"acc@{noise:g}"] = _eval_subsets(
                layout, models, use, K, A, noise,
                np.random.default_rng(11))
        rows.append(row)

    if verbose:
        noise_cols = [f"acc@{x:g}" for x in noises]
        header = (f"{'结构':>8} {'seed':>4} {'两两交叠':>8} {'最小距离':>8} "
                  f"{'距离对数':>8} {'度数跨度':>8} "
                  + " ".join(f"{c:>8}" for c in noise_cols))
        print(f"K={K} 合谋；acc@x 表示对泄漏模型叠加标准差为 x 的高斯扰动")
        print(header)
        print("-" * len(header))
        for r in rows:
            print(f"{r['structure']:>8} {r['seed']:>4} "
                  f"{r['max_pairwise_overlap']:>8} "
                  f"{r['min_count_distance']:>8.3f} "
                  f"{r['min_distance_pairs']:>8} "
                  f"{r['point_degree_spread']:>8} "
                  + " ".join(f"{r[c]:>8.3f}" for c in noise_cols))
    return rows


# ====================================================================
#  入口
# ====================================================================
def main() -> int:
    ap = argparse.ArgumentParser(
        description="见证点消融（A1: 开/关, A2: BIBD vs 随机共享结构），"
                    "只考虑 K 客户端合谋泄漏",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--layout", type=str, default=DEFAULT_LAYOUT)
    ap.add_argument("--K", type=int, default=3, help="合谋规模 (默认 3)")
    ap.add_argument("--a2-seeds", type=int, default=3,
                    help="A2 随机结构重复的种子数 (默认 3)")
    ap.add_argument("--out-csv", type=str, default=None)
    args = ap.parse_args()

    print("=" * 72)
    print("A1: 见证点 开 / 关")
    print("=" * 72)
    a1_rows = run_a1(args.layout, K=args.K)

    print("\n" + "=" * 72)
    print("A2: BIBD 结构 vs 随机共享结构")
    print("=" * 72)
    a2_rows = run_a2(args.layout, K=args.K, seeds=args.a2_seeds)

    if args.out_csv:
        with open(args.out_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["# A1"])
            w.writerow(list(a1_rows[0].keys()))
            for r in a1_rows:
                w.writerow(list(r.values()))
            w.writerow([])
            w.writerow(["# A2"])
            w.writerow(list(a2_rows[0].keys()))
            for r in a2_rows:
                w.writerow(list(r.values()))
        print(f"\n已写入: {args.out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
