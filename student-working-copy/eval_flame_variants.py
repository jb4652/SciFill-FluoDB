# -*- coding: utf-8 -*-
"""
AC 实验 第 12 步：5 变体(base/filled/knn/mice/mf)下游指标对比
用法(flame 环境): python ~/AC/eval_flame_variants.py
"""
import csv
from experiment_paths import results_path
import os

import numpy as np

TASKS = ['abs', 'emi', 'plqy', 'e_log']
VARIANTS = ['base', 'filled', 'knn', 'mice', 'mf', 'auto', 'auto_k10', 'achen', 'gnn']
BASE = results_path()


def read_csv(path):
    with open(path, encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main():
    print('=' * 112)
    print('FLAME(FLSF) 测试集: base / filled(HGNN) / knn / mice / mf 对比')
    print('=' * 112)
    for task in TASKS:
        truth = read_csv(os.path.join(BASE, 'flame_data', task, 'test_base.csv'))
        y = np.array([float(r[task]) for r in truth])
        print('%-8s n=%d' % (task, len(y)), flush=True)
        stats = {}
        for v in VARIANTS:
            path = os.path.join(BASE, 'flame_preds', v, '%s_test.csv' % task)
            if not os.path.exists(path):
                print('  %-6s 预测缺失, 跳过' % v, flush=True)
                continue
            pred = read_csv(path)
            assert len(pred) == len(y), '%s/%s 行数不一致' % (v, task)
            p = np.array([float(r[task]) for r in pred])
            mae = float(np.mean(np.abs(p - y)))
            rmse = float(np.sqrt(np.mean((p - y) ** 2)))
            r2 = 1.0 - float(((p - y) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())
            stats[v] = (mae, rmse, r2)
            print('  %-6s MAE %8.4f   RMSE %8.4f   R2 %7.4f' % (v, mae, rmse, r2),
                  flush=True)
        best = min(VARIANTS, key=lambda v: stats[v][0])
        print('  -> MAE 最优: %s' % best, flush=True)
    print('=' * 112)
    print('完成', flush=True)


if __name__ == '__main__':
    main()
