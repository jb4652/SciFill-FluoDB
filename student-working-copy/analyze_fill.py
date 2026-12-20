# -*- coding: utf-8 -*-
"""
AC 实验 第 6 步(诊断)：集成标准差 vs 补全真实误差 分桶分析
对 train 有真实标签的行, 比较 5 种子集成预测与真值的误差, 按 std 分桶
目的: 为选择性回填选择每性质 std 阈值
用法(flame 环境):
  python ~/AC/analyze_fill.py                                  # v2 补全器
  python ~/AC/analyze_fill.py --prefix impute_mnar --out fill_preds_mnar.npz
输出: ~/AC/graph/fill_preds[_mnar].npz(全表 5 种子均值+标准差), 分桶表
"""
import argparse
from experiment_paths import results_path
import os

import numpy as np
import torch

PROPS = ['abs(nm)', 'emi(nm)', 'plqy', 'e(log10)']
SEEDS = [0, 1, 2, 3, 4]
BASE = results_path()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--prefix', default='impute', help='checkpoint 前缀(impute/impute_mnar)')
    p.add_argument('--out', default='fill_preds.npz', help='输出 npz 名')
    return p.parse_args()


def main():
    args = parse_args()
    if args.prefix == 'impute_mnar':
        from train_impute_mnar import Imputer
    else:
        from train_impute import Imputer
    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    g = np.load(os.path.join(BASE, 'graph/graph.npz'))
    X_dye, X_solv = g['X_dye'], g['X_solv']
    dye_nb, dye_w = g['dye_nb'], g['dye_w']
    solv_nb, solv_w = g['solv_nb'], g['solv_w']
    labels, obs, split = g['labels'], g['obs'], g['split']
    row_dye, row_solv = g['row_dye'], g['row_solv']
    pmean, pstd = g['prop_mean'], g['prop_std']
    n_rows = labels.shape[0]

    Xd = torch.from_numpy(X_dye).to(dev)
    Xs = torch.from_numpy(X_solv).to(dev)
    nb_d = torch.from_numpy(dye_nb.astype(np.int64)).to(dev)
    w_d = torch.from_numpy(dye_w).to(dev)
    nb_s = torch.from_numpy(solv_nb.astype(np.int64)).to(dev)
    w_s = torch.from_numpy(solv_w).to(dev)
    rd = torch.from_numpy(row_dye.astype(np.int64)).to(dev)
    rs = torch.from_numpy(row_solv.astype(np.int64)).to(dev)

    preds = []
    for sd in SEEDS:
        ckpt = os.path.join(BASE, 'models/%s_s%d.pt' % (args.prefix, sd))
        model = Imputer(X_dye.shape[1], X_solv.shape[1], 192, 3).to(dev)
        model.load_state_dict(torch.load(ckpt, map_location=dev))
        model.eval()
        P = []
        with torch.no_grad():
            for i in range(0, n_rows, 8192):
                rows = np.arange(i, min(i + 8192, n_rows))
                out = model(Xd, Xs, rd[rows], rs[rows],
                            nb_d, w_d, nb_s, w_s)
                if isinstance(out, tuple):        # v3 返回 (回归, mask logits)
                    out = out[0]
                P.append(out.cpu().numpy())
        preds.append(np.concatenate(P) * pstd + pmean)
    P = np.stack(preds)
    Pmean = P.mean(0)
    Pstd = P.std(0)
    np.savez_compressed(os.path.join(BASE, 'graph', args.out),
                        Pmean=Pmean, Pstd=Pstd)
    print('已保存全表预测 -> ~/AC/graph/%s' % args.out, flush=True)

    is_train = split == 0
    train_sup = g['train_sup']
    print()
    print('=' * 100)
    print('按集成标准差分桶的补全误差(train 监督格, 模型见过这些标签, 误差偏乐观)')
    print('=' * 100)
    for j in range(4):
        m = train_sup[:, j]     # 只用监督格(考试格不参与阈值选择的诊断)
        err = np.abs(Pmean[m, j] - labels[m, j])
        std = Pstd[m, j]
        qs = np.quantile(std, [0.25, 0.5, 0.75])
        print('%-10s n=%d  整体 MAE=%.4f  RMSE=%.4f' %
              (PROPS[j], int(m.sum()),
               float(err.mean()), float(np.sqrt((err ** 2).mean()))), flush=True)
        print('  std 分位: 25%%=%.4f  50%%=%.4f  75%%=%.4f' % tuple(qs), flush=True)
        print('  %-14s %7s %9s %9s %11s' % ('std 区间', 'n', 'MAE', 'RMSE', '占缺失格%'))
        th = np.array([0] + list(qs) + [np.inf])
        for b in range(4):
            sel = (std >= th[b]) & (std < th[b + 1])
            if sel.sum() == 0:
                continue
            # 对真缺失格: 该 std 阈值以上(含更高)的缺失格占比
            missing_above = 100.0 * (Pstd[is_train & ~obs[:, j], j] >= th[b]).mean()
            print('  [%6.4f,%6.4f) %7d %9.4f %9.4f %9.1f%%' % (
                th[b], th[b + 1], int(sel.sum()),
                float(err[sel].mean()),
                float(np.sqrt((err[sel] ** 2).mean())),
                missing_above), flush=True)
        print(flush=True)
    print('完成', flush=True)


if __name__ == '__main__':
    main()
