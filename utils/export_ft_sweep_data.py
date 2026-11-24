# -*- coding: utf-8 -*-
"""
本地微调攻击强度扫描 -> 作图数据导出为 Excel
============================================

把 ``watermark_deviation_detection_*.json`` (不同恶意客户端本地微调轮数
``malicious_ft_epochs`` 的实验结果) 整合成一份可直接拖进 Excel 作图的表。

    python -m utils.export_ft_sweep_data \
        --detect-dir "D:/Document/学习/小论文/11.23本地微调攻击/detect" \
        --out-file "D:/Document/学习/小论文/11.23本地微调攻击/ft_sweep_data.xlsx"

输出的 sheet
------------
``说明``          每个 sheet 的含义与作图提示
``Long``          **逐轮长表** (作图主表): 每个 (攻击强度 x 轮次) 一行
``ByStrength``    每个攻击强度一行的汇总 (gap 统计、检测准确率)
``GapMatrix``     热力图数据: **行=联邦轮次 (纵轴), 列=攻击强度 (横轴)**, 值=Gap
``LeakerMatrix``  同上, 值=泄漏者相似度
``MaxOtherMatrix`` 同上, 值=第二高相似度
``GapMatrix_T``   转置方向的备用表 (行=强度, 列=轮次)

热力图在 Excel 里怎么画
------------------------
选中 ``GapMatrix`` 的数据区 (不含第一列的 Round) ->
插入 -> 图表 -> 热力图。Excel 默认行=Y 轴、列=X 轴, 正好就是
"横轴=攻击强度, 纵轴=联邦轮次", 不需要任何转置操作。

``Long`` sheet 的列 (与 ``export_plot_data.py`` 的 Fig4_FinetuneSim 保持一致,
只是多了一个 ``FT_Epochs`` 维度):

    FT_Epochs        恶意客户端本地微调轮数 (攻击强度)
    Model / Dataset / K
    Round            联邦轮次
    Leaker_Similarity    泄漏者 (真实泄漏客户端) 的相似度
    MaxOther_Similarity  其余客户端中最高的相似度
    Gap                  上面两者之差 (判别余量)
    Leaker_Actual / Detected / Is_Correct

作图提示: x 轴 = Round, y 轴 = 相似度, 每个 FT_Epochs 一条曲线
(泄漏者 vs 其余最高), 阴影 = Gap。
"""

import argparse
import glob
import json
import os
import sys

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
os.environ.setdefault('MKL_ENABLE_INSTRUCTIONS', 'SSE4_2')

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_DETECT_DIR = os.path.join(PROJECT_ROOT, 'save', 'detection')
DEFAULT_OUT_FILE = os.path.join(PROJECT_ROOT, 'save', 'figures', 'ft_sweep_data.xlsx')

MODEL_LABEL = {'alexnet': 'AlexNet', 'resnet': 'ResNet18'}
DATASET_LABEL = {'chestmnist': 'ChestMNIST', 'cifar10': 'CIFAR-10',
                 'cifar100': 'CIFAR-100'}

FT_ORDER = [0, 10, 20, 30, 40, 50]


# --------------------------------------------------------------------------- #
# 解析
# --------------------------------------------------------------------------- #

def _safe_float(v):
    """安全转 float; None / NaN / Inf -> None"""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if np.isnan(f) or np.isinf(f):
        return None
    return f


def parse_detection(path):
    """把一个 detection JSON 解析成 (meta, rounds_rows)。

    逐轮提取:
      - 泄漏者 (真实泄漏客户端) 的相似度
      - 其余客户端中最高的相似度
    这与 utils/aggregate_results.py 的 build_detection_margin_rows 口径一致。
    """
    with open(path, encoding='utf-8') as f:
        data = json.load(f)

    info = data.get('experiment_info') or {}
    meta = {
        'model': info.get('model'),
        'dataset': info.get('dataset'),
        'client_num': info.get('client_num'),
        'epochs': info.get('epochs'),
        'local_ep': info.get('local_ep'),
        'malicious_ft_epochs': info.get('malicious_ft_epochs'),
        'leak_interval': info.get('leak_interval'),
        'detection_accuracy': _safe_float(data.get('detection_accuracy')),
        'total_detections': data.get('total_detections'),
        'correct_detections': data.get('correct_detections'),
        'file': os.path.basename(path),
    }

    thr = data.get('threshold_stats') or {}
    meta['threshold_mean'] = _safe_float(thr.get('mean'))
    meta['threshold_std'] = _safe_float(thr.get('std'))
    meta['threshold_3sigma'] = _safe_float(thr.get('threshold_3sigma'))

    rows = []
    for r in data.get('rounds') or []:
        assessments = r.get('client_assessments') or {}
        actual = r.get('actual_leaked_client')
        actual_key = str(actual) if actual is not None else None

        leak_sim, other_max, n_susp, rank = None, None, 0, None
        for cid, v in assessments.items():
            sim = _safe_float(v.get('similarity'))
            if v.get('is_suspicious'):
                n_susp += 1
            if actual_key is not None and str(cid) == actual_key:
                leak_sim = sim
                rank = v.get('similarity_rank')
            elif sim is not None:
                other_max = sim if other_max is None else max(other_max, sim)

        rows.append({
            'round': r.get('round'),
            'actual_leaked_client': actual,
            'detected_malicious_client': r.get('detected_malicious_client'),
            'is_correct': r.get('is_correct'),
            'leaker_similarity': leak_sim,
            'max_other_similarity': other_max,
            'margin': (None if leak_sim is None or other_max is None
                       else round(leak_sim - other_max, 8)),
            'leaker_rank': rank,
            'n_suspicious': n_susp,
        })

    return meta, rows


def build_long(detect_dir):
    """把所有 detection JSON 合并成逐轮长表"""
    files = sorted(glob.glob(os.path.join(detect_dir, '*.json')))
    if not files:
        return None, []

    rows, metas = [], []
    for p in files:
        try:
            meta, rr = parse_detection(p)
        except Exception as e:
            print(f'[WARN] 解析失败 {os.path.basename(p)}: {e}')
            continue
        metas.append(meta)
        for r in rr:
            rows.append({
                'FT_Epochs': meta['malicious_ft_epochs'],
                'Model_Raw': meta['model'],
                'Dataset_Raw': meta['dataset'],
                'K': meta['client_num'],
                'Local_Ep': meta['local_ep'],
                'Model': MODEL_LABEL.get(meta['model'], meta['model']),
                'Dataset': DATASET_LABEL.get(meta['dataset'], meta['dataset']),
                'Round': r['round'],
                'Leaker_Similarity': r['leaker_similarity'],
                'MaxOther_Similarity': r['max_other_similarity'],
                'Gap': r['margin'],
                'Leaker_Actual': r['actual_leaked_client'],
                'Detected': r['detected_malicious_client'],
                'Is_Correct': r['is_correct'],
                'Leaker_Rank': r['leaker_rank'],
                'N_Suspicious': r['n_suspicious'],
                'Source_File': meta['file'],
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df['_ft'] = df['FT_Epochs'].map(
            {v: i for i, v in enumerate(FT_ORDER)}).fillna(99)
        df = (df.sort_values(['_ft', 'Round'])
                .drop(columns=['_ft'])
                .reset_index(drop=True))
    return df, metas


def build_by_strength(long_df, metas):
    """每个攻击强度一行的汇总"""
    if long_df is None or long_df.empty:
        return None
    meta_by_ft = {}
    for m in metas:
        ft = m['malicious_ft_epochs']
        # 同一强度可能有多份 (不同时间戳), 取 rounds 最多的那份
        prev = meta_by_ft.get(ft)
        if prev is None or (m.get('total_detections') or 0) > (prev.get('total_detections') or 0):
            meta_by_ft[ft] = m

    rows = []
    for ft, sub in long_df.groupby('FT_Epochs'):
        gap = pd.to_numeric(sub['Gap'], errors='coerce').dropna()
        leak = pd.to_numeric(sub['Leaker_Similarity'], errors='coerce').dropna()
        other = pd.to_numeric(sub['MaxOther_Similarity'], errors='coerce').dropna()
        m = meta_by_ft.get(ft, {})
        rows.append({
            'FT_Epochs': ft,
            'Model': sub['Model'].iloc[0] if 'Model' in sub else None,
            'Dataset': sub['Dataset'].iloc[0] if 'Dataset' in sub else None,
            'K': sub['K'].iloc[0] if 'K' in sub else None,
            'Local_Ep': m.get('local_ep'),
            'Rounds': len(sub),
            'Detection_Accuracy_Pct': m.get('detection_accuracy'),
            'Correct_Detections': m.get('correct_detections'),
            'Total_Detections': m.get('total_detections'),
            'Leaker_Sim_Mean': float(leak.mean()) if len(leak) else None,
            'Leaker_Sim_Min': float(leak.min()) if len(leak) else None,
            'MaxOther_Sim_Mean': float(other.mean()) if len(other) else None,
            'MaxOther_Sim_Max': float(other.max()) if len(other) else None,
            'Gap_Mean': float(gap.mean()) if len(gap) else None,
            'Gap_Min': float(gap.min()) if len(gap) else None,
            'Gap_Max': float(gap.max()) if len(gap) else None,
            'Rounds_Leaker_Rank1': int((sub['Leaker_Rank'] == 1).sum()),
            'Threshold_Mean': m.get('threshold_mean'),
            'Threshold_Std': m.get('threshold_std'),
            'Threshold_3Sigma': m.get('threshold_3sigma'),
            'Source_File': m.get('file'),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out['_ft'] = out['FT_Epochs'].map(
            {v: i for i, v in enumerate(FT_ORDER)}).fillna(99)
        out = (out.sort_values('_ft').drop(columns=['_ft']).reset_index(drop=True))
    return out


def build_round_matrix(long_df, value='Gap'):
    """透视表: **行=联邦轮次, 列=攻击强度**, 值=gap/leaker 相似度。

    作图约定: 横轴 = 攻击强度 (本地微调轮数), 纵轴 = 联邦轮次 (Round),
    单元格颜色 = 相似度/gap。这样正好是热力图的自然方向:
    Excel 里选中数据区 -> 插入热力图 -> 行作为 Y 轴、列作为 X 轴即可,
    不需要再手动转置。

    (行=强度、列=轮次的旧方向仍保留在 "GapMatrix_T" / "LeakerMatrix_T")
    """
    if long_df is None or long_df.empty:
        return None
    col = {'Gap': 'Gap',
           'Leaker_Similarity': 'Leaker_Similarity',
           'MaxOther_Similarity': 'MaxOther_Similarity'}[value]
    pv = long_df.pivot_table(index='Round', columns='FT_Epochs', values=col,
                              aggfunc='first')
    # 列按攻击强度升序 (10, 20, 30, 40, 50), 行按轮次升序
    pv = pv.reindex(sorted(pv.columns), axis=1)
    pv = pv.reindex(sorted(pv.index), axis=0)
    pv.columns.name = 'FT_Epochs'
    pv.index.name = 'Round'
    return pv.reset_index()


def build_round_matrix_transposed(long_df, value='Gap'):
    """透视表 (旧方向): 行=攻击强度, 列=轮次。"""
    if long_df is None or long_df.empty:
        return None
    col = {'Gap': 'Gap',
           'Leaker_Similarity': 'Leaker_Similarity',
           'MaxOther_Similarity': 'MaxOther_Similarity'}[value]
    pv = long_df.pivot_table(index='FT_Epochs', columns='Round', values=col,
                              aggfunc='first')
    pv = pv.reindex(sorted(pv.index), axis=0)
    pv = pv.reindex(sorted(pv.columns), axis=1)
    pv.index.name = 'FT_Epochs'
    pv.columns.name = 'Round'
    return pv.reset_index()


def build_readme(metas):
    """说明 sheet"""
    fts = sorted({m['malicious_ft_epochs'] for m in metas
                   if m['malicious_ft_epochs'] is not None})
    rows = [
        ['Long', '逐轮长表 (作图主表)',
         f'攻击强度 {fts} x 每档 150 轮',
         'x=Round, y=相似度; 每个 FT_Epochs 一组曲线。'
         'Leaker_Similarity=泄漏者相似度, MaxOther_Similarity=第二高相似度, '
         'Gap=两者之差(阴影)'],
        ['ByStrength', '每个攻击强度一行的汇总',
         f'{len(fts)} 行',
         '对比各攻击强度的 gap 均值/极值与检测准确率, 适合做柱状图或汇总表'],
        ['GapMatrix', 'Gap 热力图数据',
         f'{150} 行(轮次) x {len(fts)} 列(攻击强度)',
         '**行=Round(联邦轮次, 纵轴), 列=FT_Epochs(攻击强度, 横轴), 值=Gap**。'
         '选中数据区直接插入热力图即可, 无需转置'],
        ['LeakerMatrix', '泄漏者相似度热力图数据',
         f'{150} 行(轮次) x {len(fts)} 列(攻击强度)',
         '**行=Round(纵轴), 列=FT_Epochs(横轴), 值=Leaker_Similarity**'],
        ['MaxOtherMatrix', '第二高相似度热力图数据',
         f'{150} 行(轮次) x {len(fts)} 列(攻击强度)',
         '**行=Round(纵轴), 列=FT_Epochs(横轴), 值=MaxOther_Similarity**'],
        ['GapMatrix_T', 'Gap 透视表 (转置方向备用)',
         f'{len(fts)} 行(强度) x 150 列(轮次)',
         '行=FT_Epochs, 列=Round (旧方向), 备用'],
    ]
    return pd.DataFrame(rows, columns=['Sheet', '内容', '覆盖范围', '作图提示'])


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #

def main(argv=None):
    parser = argparse.ArgumentParser(
        description='把不同本地微调轮数的检测结果整合成 Excel (作图用)')
    parser.add_argument('--detect-dir', default=DEFAULT_DETECT_DIR,
                        help='watermark_deviation_detection_*.json 所在目录')
    parser.add_argument('--out-file', default=DEFAULT_OUT_FILE,
                        help='输出的 Excel 文件路径')
    args = parser.parse_args(argv)

    detect_dir = args.detect_dir if os.path.isabs(args.detect_dir) \
        else os.path.join(PROJECT_ROOT, args.detect_dir)
    out_file = args.out_file if os.path.isabs(args.out_file) \
        else os.path.join(PROJECT_ROOT, args.out_file)

    if not os.path.isdir(detect_dir):
        print(f'[ERROR] 目录不存在: {detect_dir}')
        return 1

    print('=' * 66)
    print('  本地微调攻击强度扫描 -> Excel')
    print('=' * 66)
    print(f'[INFO] 输入目录: {detect_dir}')

    long_df, metas = build_long(detect_dir)
    if long_df is None or long_df.empty:
        print('[ERROR] 没有解析到任何数据')
        return 1

    fts = sorted(long_df['FT_Epochs'].dropna().unique().tolist())
    print(f'[INFO] 找到 {len(metas)} 个实验文件, 攻击强度: {fts}')
    print(f'[INFO] 逐轮长表 {len(long_df)} 行')

    out_dir = os.path.dirname(out_file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    by_strength = build_by_strength(long_df, metas)
    # 热力图方向: 行=Round(轮次, 纵轴), 列=FT_Epochs(攻击强度, 横轴)
    gap_matrix = build_round_matrix(long_df, 'Gap')
    leak_matrix = build_round_matrix(long_df, 'Leaker_Similarity')
    other_matrix = build_round_matrix(long_df, 'MaxOther_Similarity')
    gap_matrix_t = build_round_matrix_transposed(long_df, 'Gap')

    with pd.ExcelWriter(out_file, engine='openpyxl') as writer:
        build_readme(metas).to_excel(writer, sheet_name='说明', index=False)

        long_df.to_excel(writer, sheet_name='Long', index=False)
        print(f'[OK] Long              ({len(long_df)} 行)')

        if by_strength is not None:
            by_strength.to_excel(writer, sheet_name='ByStrength', index=False)
            print(f'[OK] ByStrength        ({len(by_strength)} 行)')

        if gap_matrix is not None:
            gap_matrix.to_excel(writer, sheet_name='GapMatrix', index=False)
            print(f'[OK] GapMatrix         ({len(gap_matrix)} 行 x {gap_matrix.shape[1]-1} 列, 行=轮次)')

        if leak_matrix is not None:
            leak_matrix.to_excel(writer, sheet_name='LeakerMatrix', index=False)
            print(f'[OK] LeakerMatrix      ({len(leak_matrix)} 行, 行=轮次)')

        if other_matrix is not None:
            other_matrix.to_excel(writer, sheet_name='MaxOtherMatrix', index=False)
            print(f'[OK] MaxOtherMatrix    ({len(other_matrix)} 行, 行=轮次)')

        if gap_matrix_t is not None:
            gap_matrix_t.to_excel(writer, sheet_name='GapMatrix_T', index=False)
            print(f'[OK] GapMatrix_T       ({len(gap_matrix_t)} 行, 行=强度, 备用)')

    print(f'\n[OK] 输出: {out_file}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
