# -*- coding: utf-8 -*-
"""
AC 实验 第 14 步：校准的不确定性 + 自动回填准则(创新点 B)
校准集 = eval_mask(train 观测中模型从未见过的干净留出格, 标签不参与训练)
拟合 std -> 误差校准曲线, 提出 TC(k) 尾部检测准则(零调参), 与手动最优对比
TC(k): 噪声地板 = 最低 3 桶 MAE 均值; 阈值 = 校准误差首次超过 k*地板 的 std
        (校准曲线普适形状: 长平台 + 尾部飙升, 阈值切在平台末端)
TC-q: 尾部检测在分位空间取阈值(尺度不变, 对任何补全器的置信尺度通用)
用法(flame 环境, CPU):
  python ~/AC/auto_threshold.py                    # 只分析
  python ~/AC/auto_threshold.py --write-csv --k 1.2   # 按 TC(1.2) 写 train_auto.csv
  python ~/AC/auto_threshold.py --write-csv --quantile --preds graph/fill_preds_mnar.npz --out-name train_auto_mnar_q.csv
输出: ~/AC/flame_data/{task}/train_auto*.csv (观测 x3 + TC 准则回填)
"""
import argparse
import csv
from experiment_paths import flame_path, results_path
import os

import numpy as np
from scipy.stats import spearmanr

PROPS = [('absorption/nm', 'abs'), ('emission/nm', 'emi'),
         ('plqy', 'plqy'), ('e/m-1cm-1', 'e_log')]
PROP_NAMES = ['abs(nm)', 'emi(nm)', 'plqy', 'e(log10)']
MANUAL_Q = [0.25, 0.15, 0.5, 0.5]        # 手动调参最优(下游第 5 轮)
K_CANDS = [1.2, 1.4, 2.0]                # TC 准则候选系数
N_BINS = 10
OVER = 3                                 # 观测行过采样倍数(与手动最终配置一致)
BASE = results_path()
DATA = flame_path('FLAME/dataprocess/FluoDB.csv')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--write-csv', action='store_true',
                   help='按 TC(--k) 准则写 train_auto.csv')
    p.add_argument('--k', type=float, default=1.2, help='TC 系数(默认 1.2)')
    p.add_argument('--quantile', action='store_true',
                   help='TC-q: 分位空间尾部检测(尺度不变, 可迁移到任何补全器)')
    p.add_argument('--preds', default='graph/fill_preds.npz',
                   help='预测 npz 路径(相对 ~/AC, 换补全器时指定)')
    p.add_argument('--out-name', default='train_auto.csv',
                   help='输出 CSV 文件名')
    p.add_argument('--miss-q', type=float, default=None,
                   help='缺失格自身 std 分位(覆盖 TC 阈值, 回填模型最确定的该比例缺失格; '
                        'TC 校准曲线仍照常输出作分析)')
    return p.parse_args()


def map_err(std, edges, bin_err):
    """std -> 预期误差: 桶内线性插值(桶中心取桶 MAE, 边界取相邻均值), 端点外推"""
    centers = (edges[:-1] + edges[1:]) / 2.0
    pts = np.concatenate([[edges[0]], centers, [edges[-1]]])
    vals = np.concatenate([[bin_err[0]], bin_err, [bin_err[-1]]])
    return np.interp(std, pts, vals)


def tail_cut(bin_err, edges, k):
    """TC(k): 首个校准误差 > k*噪声地板 的桶, 阈值 = 该桶下界 std"""
    floor = float(np.mean(bin_err[:3]))
    for b in range(len(bin_err)):
        if bin_err[b] > k * floor:
            return float(edges[b]), floor
    return float(edges[-1]), floor


def tail_cut_q(bin_err, k):
    """TC-q: 返回首个校准误差 > k*噪声地板 的桶下标(分位空间, 尺度不变)"""
    floor = float(np.mean(bin_err[:3]))
    for b in range(len(bin_err)):
        if bin_err[b] > k * floor:
            return b, floor
    return len(bin_err), floor


def main():
    args = parse_args()
    g = np.load(os.path.join(BASE, 'graph/graph.npz'))
    f = np.load(os.path.join(BASE, args.preds))
    Pmean, Pstd = f['Pmean'], f['Pstd']
    labels, obs, split = g['labels'], g['obs'], g['split']
    eval_mask = g['eval_mask']
    is_train = split == 0
    n_rows = labels.shape[0]

    with open(DATA, encoding='utf-8-sig') as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == n_rows

    print('=' * 104)
    print('校准曲线 + TC(k) 尾部检测自动准则 (校准集 = eval_mask, 模型从未见过)')
    print('=' * 104)
    th_auto = []
    for j in range(4):
        cal = eval_mask[:, j]
        err = np.abs(Pmean[cal, j] - labels[cal, j])
        std = Pstd[cal, j]
        rho, pv = spearmanr(std, err)
        print('%s: n_cal=%d  斯皮尔曼 rho=%.3f (p=%.2e)'
              % (PROP_NAMES[j], int(cal.sum()), rho, pv), flush=True)

        # 等频分桶校准曲线
        edges = np.unique(np.quantile(std, np.linspace(0, 1, N_BINS + 1)))
        if len(edges) == 1:
            edges = np.array([edges[0] - 1e-6, edges[0] + 1e-6])
        bin_err = np.zeros(len(edges) - 1)
        print('  %-16s %8s %10s' % ('std 桶', 'n', 'MAE'), flush=True)
        for b in range(len(edges) - 1):
            sel = (std >= edges[b]) & (std < edges[b + 1])
            if b == len(edges) - 2:
                sel = (std >= edges[b]) & (std <= edges[b + 1])
            if sel.sum() == 0:
                bin_err[b] = np.nan
                continue
            bin_err[b] = float(err[sel].mean())
            print('  [%8.4f, %8.4f) %8d %10.4f' % (
                edges[b], edges[b + 1], int(sel.sum()), bin_err[b]), flush=True)
        bin_err = np.where(np.isnan(bin_err), np.nanmean(bin_err), bin_err)

        # 手动最优参照(与 fill_select 相同: 观测格 std 分位)
        miss = is_train & ~obs[:, j]
        obs_std = Pstd[is_train & obs[:, j], j]
        th_man = float(np.quantile(obs_std, MANUAL_Q[j]))
        r_man = float((Pstd[miss, j] < th_man).mean())

        print('  %-22s %10s %10s %12s' % ('准则', 'std阈值', '观测分位', '回填率'), flush=True)
        print('  %-22s %10.4f %10.3f %11.1f%%' % (
            '手动(0.25/0.15/0.5/0.5)', th_man,
            float((obs_std < th_man).mean()), 100.0 * r_man), flush=True)
        for k in K_CANDS:
            th_k, floor = tail_cut(bin_err, edges, k)
            r_k = float((Pstd[miss, j] < th_k).mean())
            tag = ' <== 主推荐' if k == args.k else ''
            print('  %-22s %10.4f %10.3f %11.1f%%%s' % (
                'TC(k=%.1f)' % k, th_k, float((obs_std < th_k).mean()),
                100.0 * r_k, tag), flush=True)
        if args.quantile:
            bq, _ = tail_cut_q(bin_err, args.k)
            q_star = min(bq, N_BINS) / float(N_BINS)
            th_q = float(np.quantile(std, q_star))
            r_q = float((Pstd[miss, j] < th_q).mean())
            print('  %-22s %10.4f %10.3f %11.1f%%' % (
                'TC-q(k=%.1f,q*=%.2f)' % (args.k, q_star), th_q,
                q_star, 100.0 * r_q), flush=True)
            th_auto.append(th_q)
        else:
            th_auto.append(tail_cut(bin_err, edges, args.k)[0])
        print(flush=True)

    if not args.write_csv:
        print('未写 CSV。执行 python ~/AC/auto_threshold.py --write-csv --k 1.2 生成 train_auto.csv',
              flush=True)
        return

    # --miss-q: 回填缺失格自身 std 最低的该比例(缺失格 std 分布右移, TC 安全上限只覆盖 1~3%)
    if args.write_csv and args.miss_q is not None:
        th_auto = []
        for j in range(4):
            miss = is_train & ~obs[:, j]
            th_auto.append(float(np.quantile(Pstd[miss, j], args.miss_q)))
        print('回填阈值改为缺失格自身 std 分位 q=%.2f: %s' %
              (args.miss_q, ['%.4f' % t for t in th_auto]), flush=True)

    # 按 TC 阈值回填并写 CSV(与 fill_select 相同结构: 观测 x3 + 回填行)
    Pm = Pmean.copy()
    Pm[:, 2] = np.clip(Pm[:, 2], 0.0, 1.0)
    Pm[:, 0] = np.clip(Pm[:, 0], 0.0, None)
    Pm[:, 1] = np.clip(Pm[:, 1], 0.0, None)
    filled = labels.copy()
    for j in range(4):
        missing = is_train & ~obs[:, j]
        sel = missing & (Pstd[:, j] < th_auto[j])
        filled[sel, j] = Pm[sel, j]
        print('%s 回填 %d / 缺失 %d (%.1f%%)' % (
            PROPS[j][1], int(sel.sum()), int(missing.sum()),
            100.0 * sel.sum() / max(1, missing.sum())), flush=True)

    for j, (_, task) in enumerate(PROPS):
        path = os.path.join(BASE, 'flame_data', task, args.out_name)
        with open(path, 'w', newline='') as fw:
            w = csv.writer(fw)
            w.writerow(['smiles', 'solvent', task])
            n = 0
            for i in range(n_rows):
                if not is_train[i]:
                    continue
                if obs[i, j]:
                    for _ in range(OVER):
                        w.writerow([rows[i]['smiles'], rows[i]['solvent'],
                                    '%.6f' % labels[i, j]])
                        n += 1
                elif not np.isnan(filled[i, j]):
                    w.writerow([rows[i]['smiles'], rows[i]['solvent'],
                                '%.6f' % filled[i, j]])
                    n += 1
        print('%s %s 共 %d 行(观测 x%d + 回填)' % (task, args.out_name, n, OVER), flush=True)
    print('完成 (%s k=%.1f)' % ('TC-q' if args.quantile else 'TC', args.k), flush=True)


if __name__ == '__main__':
    main()
