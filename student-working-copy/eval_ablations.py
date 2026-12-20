# -*- coding: utf-8 -*-
"""消融评估 v2: RMSE/MAE/R2 的 5 种子均值±std、full 配对差值(配对 t 检验)、校准 rho
主表: full / no_featagg / no_rgcn / no_sim_edges
SI:  no_typeproj / no_feat_rgcn(组合: 同时去 FeatAgg 与 RGCN)
full 行 rho 优先读 preds_s*.npz, 没有则回退 preds_full_new_s*.npz
用法(flame 环境): python ~/AC/eval_ablations.py
输出: ~/AC/models/ablation.json + 控制台汇总
"""
import json
from experiment_paths import results_path
import os

import numpy as np
from scipy.stats import spearmanr, ttest_rel

BASE = results_path()
PROPS = ['abs', 'emi', 'plqy', 'e_log']
JSON_KEY = {'abs': 'abs(nm)', 'emi': 'emi(nm)', 'plqy': 'plqy',
            'e_log': 'e(log10)'}
SEEDS = [0, 1, 2, 3, 4]
MAIN = ['full', 'no_featagg', 'no_rgcn', 'no_sim_edges']
SI = ['no_typeproj', 'no_feat_rgcn']
METRICS = ['rmse', 'mae', 'r2']


def load_variant(tag, labels, eval_mask):
    """返回 {prop: {rmse:[5], mae:[5], r2:[5], rho:float|None}}; 文件不全返回 None"""
    suffix = '' if tag == 'full' else '_' + tag
    res = {}
    for j, prop in enumerate(PROPS):
        k = JSON_KEY[prop]
        rms, maes, r2s = [], [], []
        for sd in SEEDS:
            mp = os.path.join(BASE, 'models', 'metrics%s_s%d.json' % (suffix, sd))
            if not os.path.exists(mp):
                return None
            m = json.load(open(mp))
            rms.append(m['props'][k]['rmse_imp'])
            maes.append(m['props'][k]['mae_imp'])
            r2s.append(m['props'][k]['r2_imp'])
        # rho: 5 种子 eval 掩码预测 -> Pstd vs |误差|
        Ps, rows = [], None
        for sd in SEEDS:
            pp = os.path.join(BASE, 'models', 'preds%s_s%d.npz' % (suffix, sd))
            if not os.path.exists(pp) and tag == 'full':
                pp = os.path.join(BASE, 'models', 'preds_full_new_s%d.npz' % sd)
            if not os.path.exists(pp):
                break
            f = np.load(pp)
            if rows is None:
                rows = f['rows']
            Ps.append(f['P'][:, j])
        rho = None
        if len(Ps) == len(SEEDS) and rows is not None:
            P = np.stack(Ps)
            mc = eval_mask[rows, j]
            if mc.sum() > 10:
                pm = P.mean(0)[mc]
                ps = P.std(0)[mc]
                err = np.abs(pm - labels[rows[mc], j])
                rho = float(spearmanr(ps, err).statistic)
        res[prop] = dict(rmse=rms, mae=maes, r2=r2s, rho=rho)
    return res


def fmt_ms(x):
    return '%.4g±%.3g' % (float(np.mean(x)), float(np.std(x)))


def main():
    g = np.load(os.path.join(BASE, 'graph/graph.npz'))
    labels, eval_mask = g['labels'], g['eval_mask']
    variants = {}
    for tag in MAIN + SI:
        r = load_variant(tag, labels, eval_mask)
        if r is None:
            print('%-13s | 缺文件, 跳过' % tag)
        else:
            variants[tag] = r
    if 'full' not in variants:
        print('full 缺 metrics 文件, 退出')
        return

    for metric in METRICS:
        print('=' * 104)
        print('%s (5 种子均值±std)' % metric.upper())
        print('-' * 104)
        for tag in MAIN + SI:
            if tag not in variants:
                continue
            cells = [fmt_ms(variants[tag][p][metric]) for p in PROPS]
            print('%-13s | %-22s | %-22s | %-22s | %-22s' % (tag, *cells))

    print('=' * 104)
    print('rho (Pstd vs |误差|, 5 种子预测)')
    print('-' * 104)
    for tag in MAIN + SI:
        if tag not in variants:
            continue
        cells = ['%.3f' % variants[tag][p]['rho'] if variants[tag][p]['rho'] is not None
                 else 'n/a' for p in PROPS]
        print('%-13s | %-22s | %-22s | %-22s | %-22s' % (tag, *cells))

    print('=' * 104)
    print('相对 full 的配对差值 (正值=变差; 配对 t 检验 p, 仅指示性)')
    print('-' * 104)
    for tag in MAIN + SI:
        if tag == 'full' or tag not in variants:
            continue
        cells = []
        for p in PROPS:
            d = [variants[tag][p]['rmse'][s] - variants['full'][p]['rmse'][s]
                 for s in range(len(SEEDS))]
            cells.append('%+.4g±%.3g p=%.2f' % (np.mean(d), np.std(d),
                                                ttest_rel(d, [0] * len(d)).pvalue))
        print('%-13s | %-22s | %-22s | %-22s | %-22s' % (tag, *cells))
    print('=' * 104)

    outp = os.path.join(BASE, 'models', 'ablation.json')
    with open(outp, 'w') as fp:
        json.dump(variants, fp, indent=2)
    print('written:', outp)


if __name__ == '__main__':
    main()
