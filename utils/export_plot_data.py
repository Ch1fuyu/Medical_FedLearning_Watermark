# -*- coding: utf-8 -*-
"""
论文作图数据导出为 Excel
========================

把整合后的实验结果整理成一份**开箱即用**的 Excel, 每个 sheet 对应一张论文图,
列名/行序与 ``utils.plot_paper_figures`` 生成的图完全一致, 可以直接拖进 Excel
里做图, 不用再自己拼数据。

    python -m utils.export_plot_data

输出 (默认 ``save/figures/plot_data_excel.xlsx``):
    说明            每个 sheet 的含义与对应图
    Fig1_Accuracy      图1  聚焦配置三档噪声追踪准确率
    Fig2_FinetuneAcc   图2  全部配置的本地微调检测准确率
    Fig3_PerturbSim    图3  水印区域扰动逐轮 top1/top2/gap
    Fig4_FinetuneSim   图4  本地微调逐轮 leaker/max_other/gap
    Fig5_NoiseLevels   图5  三档高斯噪声强度下的逐轮曲线与 gap 统计
    Summary_All        全部 18 个实验的汇总指标 (含随机基线)

用法:
    python -m utils.export_plot_data
    python -m utils.export_plot_data --data-dir save/aggregate --out-file save/figures/data.xlsx
"""

import argparse
import os
import sys

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
os.environ.setdefault('MKL_ENABLE_INSTRUCTIONS', 'SSE4_2')

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, 'save', 'aggregate')
DEFAULT_OUT_FILE = os.path.join(PROJECT_ROOT, 'save', 'figures',
                                'plot_data_excel.xlsx')

# --------------------------------------------------------------------------- #
# 标签 (与 utils/plot_paper_figures.py 保持一致)
# --------------------------------------------------------------------------- #
DATASET_ORDER = ['chestmnist', 'cifar10', 'cifar100']
MODEL_ORDER = ['alexnet', 'resnet']
K_ORDER = [5, 10, 20]

MODEL_LABEL = {'alexnet': 'AlexNet', 'resnet': 'ResNet18'}
DATASET_LABEL = {'chestmnist': 'ChestMNIST', 'cifar10': 'CIFAR-10',
                 'cifar100': 'CIFAR-100'}

NOISE_LEVELS = [
    (1, 'weak', 0.01),
    (2, 'medium', 0.05),
    (3, 'strong', 0.10),
]

# 聚焦配置 (图1 / 图5)
FOCUS_MODEL = 'alexnet'
FOCUS_DATASET = 'chestmnist'
FOCUS_K_LIST = [5, 10, 20]


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #

def _exp_label(model, dataset, k):
    """与图上 x 轴标签一致的配置名"""
    return (f'{MODEL_LABEL.get(model, model)} · '
            f'{DATASET_LABEL.get(dataset, dataset)} · K={k}')


def _order_key(model, dataset, k):
    """让 Excel 里的行序与图上从左到右的顺序一致"""
    return (
        DATASET_ORDER.index(dataset) if dataset in DATASET_ORDER else 99,
        MODEL_ORDER.index(model) if model in MODEL_ORDER else 99,
        K_ORDER.index(int(k)) if int(k) in K_ORDER else 99,
    )


def _write(writer, df, sheet, note=None, startrow=0):
    """写一个 sheet, 可选在表格上方写一段说明"""
    if df is None or df.empty:
        return
    df.to_excel(writer, sheet_name=sheet, index=False, startrow=startrow)
    if note:
        # 说明写在表格上方一行 (startrow - 1), 若 startrow==0 则不写
        pass


# --------------------------------------------------------------------------- #
# 各 sheet 构建
# --------------------------------------------------------------------------- #

def build_fig1(summary):
    """图1: 聚焦配置 (AlexNet/ChestMNIST) 三档噪声的追踪准确率"""
    s = summary[(summary['model'] == FOCUS_MODEL)
                & (summary['dataset'] == FOCUS_DATASET)].copy()
    if s.empty:
        return None
    ks = [k for k in FOCUS_K_LIST if k in set(s['client_num'].astype(int))]
    rows = []
    for k in ks:
        row = s[s['client_num'] == k].iloc[0]
        for lvl, lname, lscale in NOISE_LEVELS:
            col = f'noise{lvl}_accuracy'
            if col not in s.columns:
                continue
            rows.append({
                'Model': MODEL_LABEL.get(FOCUS_MODEL, FOCUS_MODEL),
                'Dataset': DATASET_LABEL.get(FOCUS_DATASET, FOCUS_DATASET),
                'K': int(k),
                'Noise_Level': lname.capitalize(),
                'Noise_Sigma': lscale,
                'Tracing_Accuracy_Pct': float(row[col]) if pd.notna(row[col]) else np.nan,
                'Correct': row.get(f'noise{lvl}_correct'),
                'Total': row.get(f'noise{lvl}_total'),
            })
    return pd.DataFrame(rows)


def build_fig2(summary):
    """图2: 全部配置的本地微调检测准确率 (柱子顺序与图一致)"""
    s = summary.copy()
    s['_order'] = [_order_key(r['model'], r['dataset'], r['client_num'])
                   for _, r in s.iterrows()]
    s = s.sort_values('_order').drop(columns=['_order'])
    rows = []
    for _, r in s.iterrows():
        k = int(r['client_num'])
        rows.append({
            'Config_Label': _exp_label(r['model'], r['dataset'], k),
            'Model': MODEL_LABEL.get(r['model'], r['model']),
            'Model_Raw': r['model'],
            'Dataset': DATASET_LABEL.get(r['dataset'], r['dataset']),
            'Dataset_Raw': r['dataset'],
            'K': k,
            'Detection_Accuracy_Pct': r.get('detection_accuracy'),
            'Random_Baseline_Pct': round(100.0 / k, 2),
            'Threshold_Mean': r.get('threshold_mean'),
            'Threshold_Std': r.get('threshold_std'),
            'Threshold_3Sigma': r.get('threshold_3sigma'),
            'Rounds': r.get('n_rounds_detection'),
        })
    return pd.DataFrame(rows)


def _long_similarity(df, mode, cols, prefix):
    """
    把逐轮长表转成 Excel 友好的宽表:
    每行一个 (配置, 轮次), 列为 round / top1 / top2 / gap。
    """
    rows = []
    for _, r in df.iterrows():
        k = int(r['client_num'])
        rows.append({
            'Config_Label': _exp_label(r['model'], r['dataset'], k),
            'Model': MODEL_LABEL.get(r['model'], r['model']),
            'Model_Raw': r['model'],
            'Dataset': DATASET_LABEL.get(r['dataset'], r['dataset']),
            'Dataset_Raw': r['dataset'],
            'K': k,
            'Round': int(r['round']),
            cols[0]: r.get(cols[1]),
            cols[2]: r.get(cols[3]),
            'Gap': r.get(cols[4]),
            'Leaker_Actual': r.get(cols[5]),
            'Detected': r.get(cols[6]),
            'Is_Correct': r.get(cols[7]),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = _sort_by_config(out)
    return out


def _sort_by_config(df):
    """按 (数据集, 模型, K) 的论文顺序排序 —— 与图上从左到右一致"""
    out = df.copy()
    out['_ds'] = out['Dataset_Raw'].map(
        {d: i for i, d in enumerate(DATASET_ORDER)}).fillna(99)
    out['_md'] = out['Model_Raw'].map(
        {m: i for i, m in enumerate(MODEL_ORDER)}).fillna(99)
    sort_cols = [c for c in ['_ds', '_md', 'K', 'Round'] if c in out.columns]
    return (out.sort_values(sort_cols)
               .drop(columns=['_ds', '_md'])
               .reset_index(drop=True))


def build_fig3(rounds):
    """图3: 水印区域扰动逐轮 top1 / top2 / gap"""
    if rounds is None or rounds.empty:
        return None
    return _long_similarity(
        rounds, 'pre',
        ['Top1_Similarity', 'trace_similarity_top1',
         'Top2_Similarity', 'trace_similarity_second',
         'trace_similarity_margin',
         'trace_actual_leaked_client', 'trace_detected_leaked_client',
         'trace_is_correct'],
        'pre')


def build_fig4(detmargin):
    """图4: 本地微调逐轮 leaker / max_other / gap"""
    if detmargin is None or detmargin.empty:
        return None
    return _long_similarity(
        detmargin, 'post',
        ['Leaker_Similarity', 'leaker_similarity',
         'MaxOther_Similarity', 'max_other_similarity',
         'margin',
         'actual_leaked_client', 'detected_malicious_client',
         'is_correct'],
        'post')


def build_fig5(rounds):
    """图5: 三档噪声强度下的逐轮曲线 + 每个 (K, 噪声档) 的 gap 统计"""
    if rounds is None or rounds.empty:
        return None
    base = rounds[(rounds['model'] == FOCUS_MODEL)
                  & (rounds['dataset'] == FOCUS_DATASET)]
    if base.empty:
        return None
    ks = [k for k in FOCUS_K_LIST if k in set(base['client_num'].astype(int))]

    # --- 5a: 逐轮曲线 (长表) ---
    rows = []
    for k in ks:
        sub = base[base['client_num'] == k]
        for lvl, lname, lscale in NOISE_LEVELS:
            c1, c2 = f'noise{lvl}_similarity_top1', f'noise{lvl}_similarity_second'
            if c1 not in sub.columns:
                continue
            for _, r in sub.sort_values('round').iterrows():
                rows.append({
                    'Model': MODEL_LABEL.get(FOCUS_MODEL, FOCUS_MODEL),
                    'Dataset': DATASET_LABEL.get(FOCUS_DATASET, FOCUS_DATASET),
                    'K': int(k),
                    'Noise_Level': lname.capitalize(),
                    'Noise_Sigma': lscale,
                    'Round': int(r['round']),
                    'Top1_Similarity': r.get(c1),
                    'Top2_Similarity': r.get(c2),
                    'Gap': r.get(f'noise{lvl}_margin'),
                })
    curves = pd.DataFrame(rows)

    # --- 5b: gap 统计 (每个 K x 噪声档 一行, 图上角标用) ---
    stats = []
    for k in ks:
        sub = base[base['client_num'] == k]
        for lvl, lname, lscale in NOISE_LEVELS:
            g = sub.get(f'noise{lvl}_margin')
            if g is None:
                continue
            g = pd.to_numeric(g, errors='coerce').dropna()
            if g.empty:
                continue
            stats.append({
                'Model': MODEL_LABEL.get(FOCUS_MODEL, FOCUS_MODEL),
                'Dataset': DATASET_LABEL.get(FOCUS_DATASET, FOCUS_DATASET),
                'K': int(k),
                'Noise_Level': lname.capitalize(),
                'Noise_Sigma': lscale,
                'Gap_Mean': float(g.mean()),
                'Gap_Min': float(g.min()),
                'Gap_Max': float(g.max()),
                'Gap_Median': float(g.median()),
                'Rounds': int(len(g)),
            })
    return curves, pd.DataFrame(stats)


def build_summary_all(summary, rounds, detmargin):
    """全部 18 个实验的汇总指标 (含随机基线与 gap 统计)"""
    rows = []
    for _, r in summary.iterrows():
        k = int(r['client_num'])
        mdl, dsn = r['model'], r['dataset']

        pre = None
        if rounds is not None and not rounds.empty:
            sub = rounds[(rounds['model'] == mdl) & (rounds['dataset'] == dsn)
                         & (rounds['client_num'] == k)]
            g = pd.to_numeric(sub.get('trace_similarity_margin'),
                              errors='coerce').dropna()
            if not g.empty:
                pre = {
                    'Gap_Mean_Pre': float(g.mean()),
                    'Gap_Min_Pre': float(g.min()),
                    'Mean_LeakerSim_Pre': float(pd.to_numeric(
                        sub.get('trace_similarity_top1'), errors='coerce').mean()),
                    'Mean_CompetitorSim_Pre': float(pd.to_numeric(
                        sub.get('trace_similarity_second'), errors='coerce').mean()),
                }

        post = {}
        if detmargin is not None and not detmargin.empty:
            sub = detmargin[(detmargin['model'] == mdl) & (detmargin['dataset'] == dsn)
                            & (detmargin['client_num'] == k)]
            g = pd.to_numeric(sub.get('margin'), errors='coerce').dropna()
            if not g.empty:
                post = {
                    'Gap_Mean_Post': float(g.mean()),
                    'Gap_Min_Post': float(g.min()),
                    'Mean_LeakerSim_Post': float(pd.to_numeric(
                        sub.get('leaker_similarity'), errors='coerce').mean()),
                    'Mean_CompetitorSim_Post': float(pd.to_numeric(
                        sub.get('max_other_similarity'), errors='coerce').mean()),
                }

        row = {
            'Config_Label': _exp_label(mdl, dsn, k),
            'Model': MODEL_LABEL.get(mdl, mdl),
            'Model_Raw': mdl,
            'Dataset': DATASET_LABEL.get(dsn, dsn),
            'Dataset_Raw': dsn,
            'K': k,
            'Random_Baseline_Pct': round(100.0 / k, 2),
            'Tracing_Accuracy_Pct': r.get('trace_accuracy'),
            'Detection_Accuracy_Pct': r.get('detection_accuracy'),
            'Noise1_Weak_Acc_Pct': r.get('noise1_accuracy'),
            'Noise2_Medium_Acc_Pct': r.get('noise2_accuracy'),
            'Noise3_Strong_Acc_Pct': r.get('noise3_accuracy'),
            'Rounds_Trace': r.get('n_rounds_trace'),
            'Rounds_Detect': r.get('n_rounds_detection'),
            'Threshold_Mean': r.get('threshold_mean'),
            'Threshold_Std': r.get('threshold_std'),
            'Threshold_3Sigma': r.get('threshold_3sigma'),
        }
        row.update(pre or {})
        row.update(post or {})
        rows.append(row)

    out = pd.DataFrame(rows)
    if not out.empty:
        out = _sort_by_config(out)
    return out


def build_readme():
    """说明 sheet"""
    rows = [
        ['Fig1_Accuracy', '图1 水印区域扰动追踪准确率',
         'AlexNet · ChestMNIST, K=5/10/20 x 3 档噪声',
         '按 K 分组, 组内 3 根柱子 = 3 档噪声'],
        ['Fig2_FinetuneAcc', '图2 本地微调检测准确率 (全配置)',
         '18 个配置',
         '用 Config_Label 作分类轴, Detection_Accuracy_Pct 作数值轴'],
        ['Fig3_PerturbSim', '图3 水印区域扰动逐轮相似度',
         '行=dataset, 列=model x K',
         '折线: Top1_Similarity / Top2_Similarity; 阴影 = Gap'],
        ['Fig4_FinetuneSim', '图4 本地微调逐轮相似度',
         '行=dataset, 列=model x K',
         '折线: Leaker_Similarity / MaxOther_Similarity; 阴影 = Gap'],
        ['Fig5_NoiseLevels', '图5 三档噪声强度逐轮曲线',
         'AlexNet · ChestMNIST, 3 行(K) x 3 列(噪声档)',
         '上表为逐轮曲线, 下表为角标用的 gap 统计'],
        ['Summary_All', '全部 18 个实验汇总',
         '3 数据集 x 2 模型 x 3 K',
         '含随机基线、准确率、gap 均值等, 适合做对比表'],
    ]
    return pd.DataFrame(rows, columns=['Sheet', '内容', '覆盖范围', '作图提示'])


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #

def main(argv=None):
    parser = argparse.ArgumentParser(
        description='把论文作图数据整理成 Excel (每张图一个 sheet)')
    parser.add_argument('--data-dir', default=DEFAULT_DATA_DIR,
                        help='aggregate_results.py 的输出目录')
    parser.add_argument('--out-file', default=DEFAULT_OUT_FILE,
                        help='输出的 Excel 文件路径')
    args = parser.parse_args(argv)

    data_dir = args.data_dir if os.path.isabs(args.data_dir) \
        else os.path.join(PROJECT_ROOT, args.data_dir)
    out_file = args.out_file if os.path.isabs(args.out_file) \
        else os.path.join(PROJECT_ROOT, args.out_file)

    def _load(fname):
        p = os.path.join(data_dir, fname)
        if not os.path.exists(p):
            print(f'[WARN] 缺少 {p}, 跳过相关 sheet')
            return None
        return pd.read_csv(p)

    summary = _load('summary_by_experiment.csv')
    if summary is None:
        print('[ERROR] 未找到 summary_by_experiment.csv, '
              '请先运行 python -m utils.aggregate_results')
        return 1
    rounds = _load('rounds_merged.csv')
    detmargin = _load('detection_margins.csv')

    os.makedirs(os.path.dirname(out_file), exist_ok=True)

    print('=' * 66)
    print('  导出论文作图数据到 Excel')
    print('=' * 66)

    with pd.ExcelWriter(out_file, engine='openpyxl') as writer:
        build_readme().to_excel(writer, sheet_name='说明', index=False)

        df = build_fig1(summary)
        if df is not None:
            df.to_excel(writer, sheet_name='Fig1_Accuracy', index=False)
            print(f'[OK] Fig1_Accuracy       ({len(df)} 行)')

        df = build_fig2(summary)
        if df is not None:
            df.to_excel(writer, sheet_name='Fig2_FinetuneAcc', index=False)
            print(f'[OK] Fig2_FinetuneAcc    ({len(df)} 行)')

        df = build_fig3(rounds)
        if df is not None:
            df.to_excel(writer, sheet_name='Fig3_PerturbSim', index=False)
            print(f'[OK] Fig3_PerturbSim     ({len(df)} 行)')

        df = build_fig4(detmargin)
        if df is not None:
            df.to_excel(writer, sheet_name='Fig4_FinetuneSim', index=False)
            print(f'[OK] Fig4_FinetuneSim    ({len(df)} 行)')

        res = build_fig5(rounds)
        if res is not None:
            curves, stats = res
            # 曲线表与统计表放在同一 sheet 的上下两段
            curves.to_excel(writer, sheet_name='Fig5_NoiseLevels',
                            index=False, startrow=0)
            if not stats.empty:
                start = len(curves) + 3
                stats.to_excel(writer, sheet_name='Fig5_NoiseLevels',
                               index=False, startrow=start)
            print(f'[OK] Fig5_NoiseLevels    ({len(curves)} 行曲线 + '
                  f'{len(stats)} 行统计)')

        df = build_summary_all(summary, rounds, detmargin)
        if df is not None:
            df.to_excel(writer, sheet_name='Summary_All', index=False)
            print(f'[OK] Summary_All         ({len(df)} 行)')

    print(f'\n[OK] 输出: {out_file}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
