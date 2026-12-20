# -*- coding: utf-8 -*-
"""
文献基准下游第 1 步: 5 种子集成预测 + std 分桶诊断(与 analyze_fill.py 同协议)
AC-HEN(lit_achen_s{s}.pt) / GNNACRec(lit_gnn_s{s}.pt) -> graph/fill_preds_{achen,gnn}.npz
后续(同 v2 协议, TC(1.2) 自动准则):
  python ~/AC/auto_threshold.py --write-csv --k 1.2 --preds graph/fill_preds_achen.npz --out-name train_achen.csv
  python ~/AC/auto_threshold.py --write-csv --k 1.2 --preds graph/fill_preds_gnn.npz --out-name train_gnn.csv
用法(flame 环境, GPU):
  CUDA_VISIBLE_DEVICES=1 python ~/AC/analyze_fill_lit.py --method achen
  CUDA_VISIBLE_DEVICES=1 python ~/AC/analyze_fill_lit.py --method gnn
输出: ~/AC/graph/fill_preds_{achen,gnn}.npz(Pmean/Pstd), 分桶表
"""
import argparse
from experiment_paths import results_path
import os

import numpy as np
import torch

import adapt_achen as ac
import adapt_gnnacrec as ag

PROPS = ['abs(nm)', 'emi(nm)', 'plqy', 'e(log10)']
SEEDS = [0, 1, 2, 3, 4]
BASE = results_path()
# 与 adapt_achen/adapt_gnnacrec 默认超参一致(不动命令行)
AC_ARGS = dict(hid=256, nhead=8, topk=4, batch=16, context=4)
GNN_ARGS = dict(dim=64, topk=8, walk_length=4, num_walks=10, K=16)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--method', required=True, choices=['achen', 'gnn'])
    p.add_argument('--device', default='cuda:0')
    return p.parse_args()


def main():
    args = parse_args()
    dev = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print('设备:', dev, '方法:', args.method, flush=True)

    g = np.load(os.path.join(BASE, 'graph/graph.npz'))
    X_dye, X_solv = g['X_dye'], g['X_solv']
    labels, obs, split = g['labels'], g['obs'], g['split']
    train_sup = g['train_sup']
    row_dye, row_solv = g['row_dye'], g['row_solv']
    pmean, pstd = g['prop_mean'], g['prop_std']
    n_rows = labels.shape[0]
    n_d = X_dye.shape[0]
    X_row = np.concatenate([X_dye[row_dye], X_solv[row_solv]],
                           axis=1).astype(np.float32)
    feat_dim = X_row.shape[1]
    Xt = torch.from_numpy(X_row).to(dev)

    # AC-HEN 的邻接/邻居与种子无关, 循环外构建一次
    At = nb_t = None
    if args.method == 'achen':
        Xn = X_row / np.maximum(np.linalg.norm(X_row, axis=1, keepdims=True), 1e-8)
        k = AC_ARGS['context'] + 1
        row_nb = np.empty((n_rows, k), np.int64)
        for i in range(0, n_rows, 2048):
            s = Xn[i:i + 2048] @ Xn.T
            idx = np.argpartition(-s, k - 1, axis=1)[:, :k]
            srt = np.argsort(-np.take_along_axis(s, idx, axis=1), axis=1)
            row_nb[i:i + s.shape[0]] = np.take_along_axis(
                idx, srt, axis=1).astype(np.int64)
        ii = np.repeat(np.arange(n_rows), k - 1)
        jj = row_nb[:, 1:].ravel()
        src = np.concatenate([ii, jj, np.arange(n_rows)])
        dst = np.concatenate([jj, ii, np.arange(n_rows)])
        data = np.ones(len(src), np.float32)
        deg = np.bincount(src, minlength=n_rows).astype(np.float32)
        data = data / np.maximum(deg[src], 1e-8)
        A_sp = ac.sparse.csr_matrix((data, (src, dst)), shape=(n_rows, n_rows)).tocoo()
        At = torch.sparse_coo_tensor(
            torch.tensor(np.vstack([A_sp.row, A_sp.col]), dtype=torch.long),
            torch.tensor(A_sp.data, dtype=torch.float32),
            size=(n_rows, n_rows)).coalesce().to(dev)
        nb_t = torch.from_numpy(row_nb).to(dev)

    preds = []
    for sd in SEEDS:
        ckpt = os.path.join(BASE, 'models/lit_%s_s%d.pt' % (args.method, sd))
        if not os.path.exists(ckpt):
            raise SystemExit('缺少 ckpt: %s(先跑 5 种子训练)' % ckpt)
        if args.method == 'achen':
            net = ac.FeatureComplete(feat_dim, AC_ARGS['hid'], 4, None,
                                     AC_ARGS['topk'], None, AC_ARGS['nhead'],
                                     AC_ARGS['batch'], AC_ARGS['context'], 0).to(dev)
            net.load_state_dict(torch.load(ckpt, map_location=dev))
            net.eval()
            P = []
            with torch.no_grad():
                for i in range(0, n_rows, 512):
                    rows = np.arange(i, min(i + 512, n_rows))
                    rows_t = torch.from_numpy(rows).to(dev)
                    simi = Xt[nb_t[rows_t][:, 1:1 + AC_ARGS['topk']]]
                    out = net(At, Xt, None, rows_t, simi, At, Xt,
                              nb_t[rows_t], None)
                    P.append(out.cpu().numpy())
            P = np.concatenate(P)
        else:
            # 随机游走邻居有随机性: 与训练同 seed 重建, 保证邻居与 ckpt 对应
            np.random.seed(sd)
            n_ent = n_d + X_solv.shape[0]
            ui_edges = np.concatenate([
                np.stack([row_dye, np.arange(n_rows)], 1),
                np.stack([n_d + row_solv, np.arange(n_rows)], 1)]).astype(np.int64)
            adj = ag.build_bipartite_adj(n_ent, n_rows, ui_edges)
            neigh_feat = ag.feat_cosine_neighbors(X_row, topk=GNN_ARGS['topk'])
            neigh_struct = ag.random_walk_item_neighbors(
                adj, n_ent, walk_length=GNN_ARGS['walk_length'],
                num_walks=GNN_ARGS['num_walks'], topk=GNN_ARGS['topk'])
            neigh_idx = ag.merge_neighbors(neigh_feat, neigh_struct, GNN_ARGS['K'])
            net = ag.LitGNN(feat_dim, GNN_ARGS['dim']).to(dev)
            net.load_state_dict(torch.load(ckpt, map_location=dev))
            net.eval()
            with torch.no_grad():
                P = net(Xt, torch.from_numpy(neigh_idx).to(dev)).cpu().numpy()
        preds.append(P * pstd + pmean)
        print('seed %d 完成' % sd, flush=True)

    P = np.stack(preds)
    Pmean = P.mean(0)
    Pstd = P.std(0)
    np.savez_compressed(os.path.join(BASE, 'graph/fill_preds_%s.npz' % args.method),
                        Pmean=Pmean, Pstd=Pstd)
    print('已保存 -> ~/AC/graph/fill_preds_%s.npz' % args.method, flush=True)

    is_train = split == 0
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
