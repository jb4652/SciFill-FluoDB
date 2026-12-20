# -*- coding: utf-8 -*-
"""
AC 实验 第 7 步：选择性回填(高置信格) + 观测行过采样 -> 重建 filled CSV
用法(flame 环境): python ~/AC/fill_select.py [--std-q 0.25] [--oversample 2]
输入: ~/AC/graph/{graph.npz, fill_preds.npz}, 重读 FluoDB.csv
输出: 覆盖 ~/AC/flame_data/{task}/train_filled.csv (valid/test 不变)
"""
import argparse
import csv
from experiment_paths import flame_path, results_path
import os

import numpy as np

PROPS = [('absorption/nm', 'abs'), ('emission/nm', 'emi'),
         ('plqy', 'plqy'), ('e/m-1cm-1', 'e_log')]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--std-q', nargs='+', type=float, default=[0.5, 0.5, 0.5, 0.5],
                   help='每性质 std 分位数阈值, 按 abs emi plqy e_log 顺序(可给 1 个用于全部)')
    p.add_argument('--oversample', type=int, default=2,
                   help='观测行复制倍数(压过噪声标签的权重)')
    p.add_argument('--preds', default='graph/fill_preds.npz',
                   help='预测 npz 路径(相对 ~/AC)')
    p.add_argument('--out-name', default='train_filled.csv',
                   help='输出 CSV 文件名')
    p.add_argument('--miss-q', type=float, default=None,
                   help='缺失格自身 std 分位(回填模型最确定的该比例缺失格, 如 0.25); '
                        '默认 None = 用监督格 std 分位(旧协议)')
    p.add_argument('--base', default=results_path())
    p.add_argument('--data', default=flame_path('FLAME/dataprocess/FluoDB.csv'))
    return p.parse_args()


def main():
    args = parse_args()
    g = np.load(os.path.join(args.base, 'graph/graph.npz'))
    f = np.load(os.path.join(args.base, args.preds))
    Pmean, Pstd = f['Pmean'], f['Pstd']
    labels, obs, split = g['labels'], g['obs'], g['split']
    train_sup = g['train_sup']
    is_train = split == 0
    n_rows = labels.shape[0]

    # 每性质阈值 = train 监督格 std 的 q 分位(考试格不参与阈值选择)
    # 或 --miss-q: 缺失格自身 std 分位(缺失格 std 分布右移, 监督格分位只回填极少数)
    qs = args.std_q if len(args.std_q) == 4 else args.std_q * 4
    th = []
    for j in range(4):
        if args.miss_q is not None:
            miss = is_train & ~obs[:, j]
            th.append(float(np.quantile(Pstd[miss, j], args.miss_q)))
        else:
            m = train_sup[:, j]
            th.append(float(np.quantile(Pstd[m, j], qs[j])))
    print('各性质 std 阈值(q=%s): %s' %
          (qs if args.miss_q is None else ['缺失格分位 %.2f' % args.miss_q] * 4,
           ['%.4f' % t for t in th]), flush=True)

    # 物理约束
    Pmean = Pmean.copy()
    Pmean[:, 2] = np.clip(Pmean[:, 2], 0.0, 1.0)
    Pmean[:, 0] = np.clip(Pmean[:, 0], 0.0, None)
    Pmean[:, 1] = np.clip(Pmean[:, 1], 0.0, None)

    filled = labels.copy()
    for j in range(4):
        missing = is_train & ~obs[:, j]
        sel = missing & (Pstd[:, j] < th[j])
        filled[sel, j] = Pmean[sel, j]
        print('%s 回填 %d / 缺失 %d (%.1f%%)' % (
            PROPS[j][1], int(sel.sum()), int(missing.sum()),
            100.0 * sel.sum() / max(1, missing.sum())), flush=True)

    with open(args.data, encoding='utf-8-sig') as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == n_rows

    for j, (_, task) in enumerate(PROPS):
        path = os.path.join(args.base, 'flame_data', task, args.out_name)
        with open(path, 'w', newline='') as fw:
            w = csv.writer(fw)
            w.writerow(['smiles', 'solvent', task])
            n = 0
            for i in range(n_rows):
                if not is_train[i]:
                    continue
                if obs[i, j]:
                    v = labels[i, j]
                    for _ in range(args.oversample):
                        w.writerow([rows[i]['smiles'], rows[i]['solvent'],
                                    '%.6f' % v])
                        n += 1
                elif not np.isnan(filled[i, j]):
                    w.writerow([rows[i]['smiles'], rows[i]['solvent'],
                                '%.6f' % filled[i, j]])
                    n += 1
        print('%s train_filled.csv 共 %d 行(观测 x%d + 回填)' %
              (task, n, args.oversample), flush=True)
    print('完成', flush=True)
    print('重训前先执行: rm -rf ~/AC/flame_model/filled ~/AC/flame_preds/filled',
          flush=True)


if __name__ == '__main__':
    main()
