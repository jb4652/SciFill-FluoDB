# -*- coding: utf-8 -*-
"""
AC 实验 第 15 步(评估)：多种子下游对比(s0 现有 + s1/s2 补训)
用法(flame 环境): python ~/AC/eval_flame_seeds.py
"""
import csv
from experiment_paths import results_path
import os

import numpy as np

TASKS = ['abs', 'emi', 'plqy', 'e_log']
VARIANTS = ['base', 'filled', 'auto', 'auto_k10', 'knn', 'mice', 'mf',
            'knn_own', 'mice_own', 'mf_own', 'achen', 'gnn']
BASE = results_path()


def read_csv(path):
    with open(path, encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def pred_path(v, task, sd):
    if sd == 0:
        return os.path.join(BASE, 'flame_preds', v, '%s_test.csv' % task)
    return os.path.join(BASE, 'flame_preds', v, '%s_test_s%d.csv' % (task, sd))


def main():
    print('=' * 118)
    print('多种子下游对比: s0(现有) + s1/s2(补训), 报 MAE 均值±std')
    print('=' * 118)
    for task in TASKS:
        truth = read_csv(os.path.join(BASE, 'flame_data', task, 'test_base.csv'))
        y = np.array([float(r[task]) for r in truth])
        print('%-8s n=%d' % (task, len(y)), flush=True)
        stats = {}
        for v in VARIANTS:
            maes = []
            for sd in [0, 1, 2]:
                path = pred_path(v, task, sd)
                if not os.path.exists(path):
                    continue
                pred = read_csv(path)
                if len(pred) != len(y):
                    continue
                p = np.array([float(r[task]) for r in pred])
                maes.append(float(np.mean(np.abs(p - y))))
            if not maes:
                print('  %-8s 预测缺失, 跳过' % v, flush=True)
                continue
            stats[v] = np.array(maes)
            print('  %-8s MAE %8.4f +- %.4f  (n=%d)  %s' % (
                v, stats[v].mean(), stats[v].std(), len(maes),
                ' '.join('%.4f' % m for m in maes)), flush=True)
        # 与 base 的差值
        if 'base' in stats:
            bm = stats['base'].mean()
            print('  %-8s 相对 base MAE 变化:' % 'delta', flush=True)
            for v in VARIANTS:
                if v == 'base' or v not in stats:
                    continue
                d = 100.0 * (stats[v].mean() - bm) / bm
                print('    %-8s %+6.2f%%' % (v, d), flush=True)
        best = min([v for v in stats if v != 'base'],
                   key=lambda v: stats[v].mean())
        print('  -> MAE 均值最优: %s' % best, flush=True)
    print('=' * 118)
    print('完成', flush=True)


if __name__ == '__main__':
    main()
