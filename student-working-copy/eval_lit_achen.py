# -*- coding: utf-8 -*-
"""
AC-HEN 移植版: 从已训练 ckpt 恢复, 重跑最终掩码恢复评估(无需重训)
(修复 adapt_achen.py 最终评估的 P 索引 bug 后, 用已存最优模型直接评估)
用法(flame 环境, GPU 0):
  CUDA_VISIBLE_DEVICES=0 python ~/AC/eval_lit_achen.py --seed 0
输出: 评估表 + ~/AC/models/metrics_lit_achen_s{seed}.json(覆盖)
"""
import json
import os

import numpy as np
import torch

import adapt_achen as ac


def main():
    args = ac.parse_args()
    dev = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print('设备:', dev, flush=True)

    g = np.load(args.graph)
    X_dye, X_solv = g['X_dye'], g['X_solv']
    labels = g['labels']
    eval_mask = g['eval_mask']
    row_dye, row_solv = g['row_dye'], g['row_solv']
    pmean, pstd = g['prop_mean'], g['prop_std']
    n_rows = labels.shape[0]

    # 行特征 + 行邻接(与 adapt_achen.main 完全一致)
    X_row = np.concatenate([X_dye[row_dye], X_solv[row_solv]],
                           axis=1).astype(np.float32)
    feat_dim = X_row.shape[1]
    Xn = X_row / np.maximum(np.linalg.norm(X_row, axis=1, keepdims=True), 1e-8)
    k = args.context + 1
    row_nb = np.empty((n_rows, k), np.int64)
    for i in range(0, n_rows, 2048):
        s = Xn[i:i + 2048] @ Xn.T
        idx = np.argpartition(-s, k - 1, axis=1)[:, :k]
        srt = np.argsort(-np.take_along_axis(s, idx, axis=1), axis=1)
        row_nb[i:i + s.shape[0]] = np.take_along_axis(idx, srt, axis=1).astype(np.int64)
    i = np.repeat(np.arange(n_rows), k - 1)
    j = row_nb[:, 1:].ravel()
    src = np.concatenate([i, j, np.arange(n_rows)])
    dst = np.concatenate([j, i, np.arange(n_rows)])
    data = np.ones(len(src), np.float32)
    deg = np.bincount(src, minlength=n_rows).astype(np.float32)
    data = data / np.maximum(deg[src], 1e-8)
    A_sp = ac.sparse.csr_matrix((data, (src, dst)), shape=(n_rows, n_rows)).tocoo()
    At = torch.sparse_coo_tensor(
        torch.tensor(np.vstack([A_sp.row, A_sp.col]), dtype=torch.long),
        torch.tensor(A_sp.data, dtype=torch.float32),
        size=(n_rows, n_rows)).coalesce().to(dev)

    Xt = torch.from_numpy(X_row).to(dev)
    nb_t = torch.from_numpy(row_nb).to(dev)

    net = ac.FeatureComplete(feat_dim, args.hid, 4, None, args.topk, None,
                             args.nhead, args.batch, args.context, 0).to(dev)
    ckpt = os.path.join(args.out, 'lit_achen_s%d.pt' % args.seed)
    net.load_state_dict(torch.load(ckpt, map_location=dev))
    net.eval()
    print('已加载:', ckpt, flush=True)

    def forward_batch(rows):
        rows_t = torch.from_numpy(rows).to(dev)
        simi = Xt[nb_t[rows_t][:, 1:1 + args.topk]]
        return net(At, Xt, None, rows_t, simi, At, Xt, nb_t[rows_t], None)

    e_rows = np.where(eval_mask.any(1))[0]
    preds = []
    with torch.no_grad():
        for i in range(0, len(e_rows), 512):
            preds.append(forward_batch(e_rows[i:i + 512]).cpu().numpy())
    P = np.concatenate(preds) * pstd + pmean

    knn_pred, gmean = ac.knn_mean_baselines(g)

    metrics = {'seed': args.seed, 'method': 'AC-HEN(移植)',
               'best_nrmse': float('nan'), 'props': {}}
    print('=' * 96)
    print('掩码恢复评估 (eval 掩码 = train 观测值的留出, 模型从未见过)')
    print('%-12s %6s | %-24s %-24s %-24s' %
          ('性质', 'n', 'RMSE(AC-HEN)', 'RMSE(kNN基线)', 'RMSE(均值基线)'))
    verdicts = []
    for jj in range(4):
        m = eval_mask[e_rows][:, jj]
        y = labels[e_rows[m], jj]
        rmse_i = float(np.sqrt(np.mean((P[m, jj] - y) ** 2)))
        rmse_k = float(np.sqrt(np.mean((knn_pred[e_rows[m], jj] - y) ** 2)))
        rmse_m = float(np.sqrt(np.mean((gmean[jj] - y) ** 2)))
        mae_i = float(np.mean(np.abs(P[m, jj] - y)))
        r2_i = ac.r2_score(y, P[m, jj])
        verdicts.append(rmse_i < rmse_k)
        print('%-12s %6d | %-24s %-24s %-24s' % (
            ac.PROP_NAMES[jj], int(m.sum()),
            '%.4f (MAE %.4f, R2 %.3f)' % (rmse_i, mae_i, r2_i),
            '%.4f' % rmse_k, '%.4f' % rmse_m))
        metrics['props'][ac.PROP_NAMES[jj]] = dict(
            n=int(m.sum()), rmse_imp=rmse_i, mae_imp=mae_i, r2_imp=r2_i,
            rmse_knn=rmse_k, rmse_mean=rmse_m, imp_beats_knn=rmse_i < rmse_k)
    print('-' * 96)
    print('go/no-go: 补全优于 kNN 基线的性质 %d/4 -> %s' % (
        sum(verdicts), '继续' if sum(verdicts) >= 3 else '建议先调优再决定'))
    print('=' * 96)
    with open(os.path.join(args.out, 'metrics_lit_achen_s%d.json' % args.seed),
              'w') as f:
        json.dump(metrics, f, indent=2)
    print('指标已写:', os.path.join(args.out,
                                    'metrics_lit_achen_s%d.json' % args.seed),
          flush=True)


if __name__ == '__main__':
    main()
