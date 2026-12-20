# -*- coding: utf-8 -*-
"""
AC 实验 第 5 步：base vs filled 的 FLAME 测试集指标对比
用法(flame 环境): python ~/AC/eval_flame.py
输入:
  ~/AC/flame_preds/{base,filled}/{task}_test.csv  (列 smiles, solvent, {task})
  ~/AC/flame_data/{task}/test_base.csv            (真实标签, 列 smiles, solvent, {task})
输出: MAE/RMSE/R2 对比表 + 每任务结论
"""
import argparse
import csv
from experiment_paths import results_path
import os

import numpy as np

TASKS = ['abs', 'emi', 'plqy', 'e_log']
BASE = results_path()
UNITS = {'abs': 'nm', 'emi': 'nm', 'plqy': '', 'e_log': 'log10'}


def read_csv(path):
    with open(path, encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=TASKS)
    args = parser.parse_args()
    print('=' * 100)
    print('FLAME(FLSF) 测试集对比: base(未补全) vs filled(HGNN 补全)')
    print('=' * 100)
    print('%-8s %6s | %-30s | %-30s | %s' % (
        '任务', 'n', 'base MAE/RMSE/R2', 'filled MAE/RMSE/R2', '结论'))
    for task in args.tasks:
        truth = read_csv(os.path.join(BASE, 'flame_data', task, 'test_base.csv'))
        y = np.array([float(r[task]) for r in truth])
        stats = {}
        for variant in ['base', 'filled']:
            pred = read_csv(os.path.join(
                BASE, 'flame_preds', variant, '%s_test.csv' % task))
            assert len(pred) == len(y), '%s/%s 行数不一致' % (variant, task)
            keys = ('smiles', 'solvent')
            if any(tuple(p[k] for k in keys) != tuple(t[k] for k in keys)
                   for p, t in zip(pred, truth)):
                raise ValueError(f'{variant}/{task}: prediction keys or row order differ from test labels')
            p = np.array([float(r[task]) for r in pred])
            mae = float(np.mean(np.abs(p - y)))
            rmse = float(np.sqrt(np.mean((p - y) ** 2)))
            r2 = 1.0 - float(((p - y) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())
            stats[variant] = (mae, rmse, r2)
        (mae_b, rmse_b, r2_b) = stats['base']
        (mae_f, rmse_f, r2_f) = stats['filled']
        verdict = ('提升 MAE %.3f' % (mae_b - mae_f)) if mae_f < mae_b else \
                  ('下降 MAE %.3f' % (mae_f - mae_b))
        print('%-8s %6d | %7.4f / %7.4f / %7.4f   | %7.4f / %7.4f / %7.4f   | %s' % (
            task, len(y), mae_b, rmse_b, r2_b, mae_f, rmse_f, r2_f, verdict))
    print('=' * 100)
    print('完成', flush=True)


if __name__ == '__main__':
    main()
