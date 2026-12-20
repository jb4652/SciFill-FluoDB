# -*- coding: utf-8 -*-
"""
AC 实验 文献基准 2: GNNACRec 原版属性补全模块移植
文献: ESWA 306(2026)130866, github.com/tinkal87/GNNACRec
原文: 推荐场景 = AttributeCompletion(邻居注意力补全) + LightGCN 传播 + BPR 排序损失
移植: AttributeCompletion 模块照抄(邻居注意力 + 残差 + W_out), 场景改动(必要, 已注释):
  1) 节点 = FluoDB 行, 特征 = 染料 XOR 溶剂(1444 维);
     特征邻居 = 行特征余弦 top-k(原文 alpha 混合特征/共现相似; 共现信号已由
     结构邻居随机游走提供, 且 4.98 万行的 dense 相似矩阵 9.9GB 不可行 -> 分块余弦),
     结构邻居 = 行-染料/溶剂二部图上随机游走共现 top-k(照抄原文 random_walk_item_neighbors,
     原文 user-item 二部图 -> 我们的实体-行二部图)
  2) 推荐部分(LightGCN/BPR)无法用于化学回归, 去掉; 补全嵌入接 4 维回归头
  3) 原文补全模块无独立监督(靠 BPR 梯度间接训练); 回归场景必须加显式监督:
     逐行 mask MSE 只算 train_sup 观测格(与 v2 补全器同考场)
  4) 原文逐行 for 循环 -> pad 到 K 的等价向量化(4.98 万行逐行循环在 GPU 上不可行)
红线: valid/test 标签绝不参与训练; 早停/考试只用 train 观测留出的 eval_mask
用法(flame 环境, GPU 0):
  CUDA_VISIBLE_DEVICES=0 python ~/AC/adapt_gnnacrec.py --seed 0
输出: ~/AC/models/lit_gnn_s{seed}.pt, ~/AC/models/metrics_lit_gnn_s{seed}.json
"""
import argparse
import json
from experiment_paths import results_path
import os
import random
from collections import defaultdict

import numpy as np
from scipy import sparse

import torch
import torch.nn as nn

PROP_NAMES = ['abs(nm)', 'emi(nm)', 'plqy', 'e(log10)']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--graph', default=results_path('graph/graph.npz'))
    p.add_argument('--out', default=results_path('models'))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=40)        # 原文 10(推荐场景); 回归给足早停空间
    p.add_argument('--lr', type=float, default=1e-3)        # 原文
    p.add_argument('--reg', type=float, default=1e-4)       # 原文 L2
    p.add_argument('--dim', type=int, default=64)           # 原文 --dim 默认 64
    p.add_argument('--topk', type=int, default=8)           # 邻居数(原文 50; 我们图小取 8)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--device', default='cuda:0')
    return p.parse_args()


# ---------------- 照抄 ac-gnn-cf.py 的二部图与随机游走 ----------------
def build_bipartite_adj(n_users, n_items, ui_edges):
    """照抄原文: user 0..n_users-1, item n_users..n_users+n_items-1; 无向对称"""
    rows = np.concatenate([ui_edges[:, 0], ui_edges[:, 1] + n_users])
    cols = np.concatenate([ui_edges[:, 1] + n_users, ui_edges[:, 0]])
    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix(
        (data, (rows, cols)), shape=(n_users + n_items, n_users + n_items))


def random_walk_item_neighbors(adj, n_users, walk_length=4, num_walks=10, topk=8):
    """照抄原文: 二部图上随机游走收集 item-item 共现"""
    n_total = adj.shape[0]
    n_items = n_total - n_users
    indptr, indices = adj.indptr, adj.indices

    def neighbors_of(v):
        return indices[indptr[v]:indptr[v + 1]]

    item_neighbors = []
    for item in range(n_items):
        start = n_users + item
        visits = defaultdict(int)
        for _ in range(num_walks):
            v = start
            for _ in range(walk_length):
                neigh = neighbors_of(v)
                if len(neigh) == 0:
                    break
                v = int(np.random.choice(neigh))
                if v >= n_users:
                    j = v - n_users
                    if j != item:
                        visits[j] += 1
        if visits:
            js, cnts = zip(*visits.items())
            js = np.array(js)
            cnts = np.array(cnts, dtype=np.float32)
            if len(js) > topk:
                top = np.argpartition(cnts, -topk)[-topk:]
                top_js = js[top]
                order = np.argsort(cnts[top])[::-1]
                item_neighbors.append(top_js[order])
            else:
                order = np.argsort(cnts)[::-1]
                item_neighbors.append(js[order])
        else:
            item_neighbors.append(np.array([], dtype=np.int64))
    return item_neighbors


def feat_cosine_neighbors(X_row, topk, chunk=2048):
    """行特征余弦 top-k 邻居(不含自身).
    原文 compute_item_neighbors 的 S_feat 是 n x n dense(alpha=0.5 与共现混合);
    4.98 万行 dense 不可行 -> 分块取 top-k, 共现信号由结构邻居(随机游走)提供"""
    n = X_row.shape[0]
    Xn = X_row / np.maximum(np.linalg.norm(X_row, axis=1, keepdims=True), 1e-8)
    out = np.empty((n, topk), np.int64)
    for i in range(0, n, chunk):
        s = Xn[i:i + chunk] @ Xn.T               # (c, n)
        s[np.arange(s.shape[0]), np.arange(i, i + s.shape[0])] = 1e30   # 去自身(-s 中为 -1e30, 不会入选)
        idx = np.argpartition(-s, topk - 1, axis=1)[:, :topk]
        srt = np.argsort(-np.take_along_axis(s, idx, axis=1), axis=1)
        out[i:i + s.shape[0]] = np.take_along_axis(idx, srt, axis=1).astype(np.int64)
    return out


def merge_neighbors(feat_idx, struct_idx, K):
    """原文 forward 内 set 并集(特征邻居 | 结构邻居)去重; pad -1 到 K"""
    n = feat_idx.shape[0]
    out = np.full((n, K), -1, np.int64)
    for i in range(n):
        nb = set(feat_idx[i].tolist()) | set(struct_idx[i].tolist())
        nb = [x for x in nb if x >= 0][:K]
        out[i, :len(nb)] = nb
    return out


# ---------------- 照抄 ac-gnn-cf.py 的 AttributeCompletion ----------------
class AttributeCompletion(nn.Module):
    """原文: 每行 H0[i] + attention(邻居并集的 K/V) -> W_out
    原文逐行 for 循环 -> pad 到 K 的等价向量化(4.98 万行逐行循环在 GPU 上不可行;
    pad 位 mask 掉并重新归一化 = 原文在有效邻居上的 softmax; 无邻居行 agg=0 = 原文 out[i]=H0[i])"""

    def __init__(self, in_dim, dim):
        super().__init__()
        proj_in = max(1, in_dim)
        self.W_f = nn.Linear(proj_in, dim, bias=False)
        self.W_q = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_out = nn.Linear(dim, dim, bias=False)

    def forward(self, X_feat, neigh_idx):
        H0 = self.W_f(X_feat)
        Q = self.W_q(H0)
        Kn = self.W_k(H0)[neigh_idx]
        Vn = self.W_v(H0)[neigh_idx]
        att = torch.softmax(Q.unsqueeze(1) @ Kn.transpose(-1, -2)
                            / np.sqrt(H0.shape[1]), dim=-1)
        pad = (neigh_idx < 0).unsqueeze(1)
        att = att.masked_fill(pad, 0.0)
        att = att / att.sum(-1, keepdim=True).clamp(min=1e-8)
        agg = (att @ Vn).squeeze(1)
        no_nb = (neigh_idx >= 0).sum(1) == 0
        agg[no_nb] = 0.0
        return self.W_out(H0 + agg)


class LitGNN(nn.Module):
    """原文 AttributeCompletion 接 LightGCN+BPR(推荐);
    化学回归场景去掉推荐部分, 补全嵌入接 4 维回归头"""

    def __init__(self, in_dim, dim):
        super().__init__()
        self.ac = AttributeCompletion(in_dim, dim)
        self.head = nn.Linear(dim, 4)

    def forward(self, X_feat, neigh_idx):
        return self.head(self.ac(X_feat, neigh_idx))


def knn_mean_baselines(g):
    """kNN/均值基线(照抄 v2 train_impute.py): 只用 train_sup 观测值, 考试格对基线不可见"""
    labels, train_sup = g['labels'], g['train_sup']
    row_dye = g['row_dye']
    dye_nb, dye_w = g['dye_nb'], g['dye_w']
    pmean = g['prop_mean']
    n_d = g['X_dye'].shape[0]
    n_rows = labels.shape[0]
    knn_pred = np.full((n_rows, 4), np.nan, np.float32)
    for j in range(4):
        sums = np.zeros(n_d, np.float64)
        cnts = np.zeros(n_d, np.float64)
        mj = train_sup[:, j]
        np.add.at(sums, row_dye[mj], labels[mj, j])
        np.add.at(cnts, row_dye[mj], 1.0)
        dye_val = sums / np.maximum(cnts, 1)
        vmask = (cnts > 0)[dye_nb[:, 1:]]
        vals = dye_val[dye_nb[:, 1:]]
        ww = dye_w[:, 1:]
        denom = np.where(vmask, ww, 0).sum(1)
        pred = (np.where(vmask, vals * ww, 0)).sum(1) / np.maximum(denom, 1e-8)
        pred[denom == 0] = pmean[j]
        knn_pred[:, j] = pred[row_dye]
    gmean = np.array([labels[train_sup[:, j], j].mean() for j in range(4)])
    return knn_pred, gmean


def r2_score(y, p):
    sse = float(((y - p) ** 2).sum())
    sst = float(((y - y.mean()) ** 2).sum())
    return 1.0 - sse / sst if sst > 0 else float('nan')


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    dev = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print('设备:', dev, flush=True)

    # ---- 载入图 ----
    g = np.load(args.graph)
    X_dye, X_solv = g['X_dye'], g['X_solv']
    labels = g['labels']
    train_sup, eval_mask = g['train_sup'], g['eval_mask']
    row_dye, row_solv = g['row_dye'], g['row_solv']
    pmean, pstd = g['prop_mean'], g['prop_std']
    n_rows = labels.shape[0]
    n_d, n_s = X_dye.shape[0], X_solv.shape[0]
    n_ent = n_d + n_s       # "用户"侧 = 实体节点(染料 0..n_d-1, 溶剂 n_d..n_ent-1)
    print('行 %d, 染料 %d, 溶剂 %d' % (n_rows, n_d, n_s), flush=True)

    # ---- 行节点特征 ----
    X_row = np.concatenate([X_dye[row_dye], X_solv[row_solv]],
                           axis=1).astype(np.float32)
    feat_dim = X_row.shape[1]
    print('行特征维度: %d' % feat_dim, flush=True)

    # ---- 二部图(实体-行) + 两套邻居 ----
    ui_edges = np.concatenate([
        np.stack([row_dye, np.arange(n_rows)], 1),
        np.stack([n_d + row_solv, np.arange(n_rows)], 1)]).astype(np.int64)
    adj = build_bipartite_adj(n_ent, n_rows, ui_edges)
    print('特征余弦邻居 ...', flush=True)
    neigh_feat = feat_cosine_neighbors(X_row, topk=args.topk)
    print('随机游走结构邻居 ...', flush=True)
    neigh_struct = random_walk_item_neighbors(adj, n_ent, walk_length=4,
                                              num_walks=10, topk=args.topk)
    neigh_idx = merge_neighbors(neigh_feat, neigh_struct, 2 * args.topk)
    print('邻居并集(每行最多 %d 个)' % neigh_idx.shape[1], flush=True)

    y_std = np.nan_to_num((labels - pmean) / pstd, nan=0.0)
    Xt = torch.from_numpy(X_row).to(dev)
    y_t = torch.from_numpy(y_std).to(dev)
    nb_t = torch.from_numpy(neigh_idx).to(dev)

    model = LitGNN(feat_dim, args.dim).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0)

    train_rows = np.where(train_sup.any(1))[0]
    train_mask = torch.from_numpy(train_sup[train_rows].astype(np.float32)).to(dev)
    e_rows = np.where(eval_mask.any(1))[0]

    def full_forward():
        return model(Xt, nb_t)

    def eval_metric():
        model.eval()
        with torch.no_grad():
            P = full_forward().cpu().numpy() * pstd + pmean
        m = eval_mask[e_rows]
        nrm = []
        for j in range(4):
            mm = m[:, j]
            if mm.sum() == 0:
                continue
            nrm.append(float(np.sqrt(np.mean(
                (P[e_rows[mm], j] - labels[e_rows[mm], j]) ** 2))) / pstd[j])
        model.train()
        return float(np.mean(nrm))

    # ---- 训练(full-batch: 原文每 batch 全图前向, 4.98 万行 x 78 batch/epoch 过慢;
    # 损失 = 全部 train_sup 格平均 MSE, 与原文 mini-batch 平均目标相同, 每 epoch 1 次前向+反传) ----
    best_metric, bad = float('inf'), 0
    rows_t = torch.from_numpy(train_rows).to(dev)
    for ep in range(args.epochs):
        model.train()
        pred = full_forward()
        loss = (((pred[rows_t] - y_t[rows_t]) ** 2) * train_mask).sum() \
            / train_mask.sum()
        l2 = 0.0
        for p_ in model.parameters():
            l2 = l2 + p_.pow(2).sum()
        loss = loss + args.reg * l2
        opt.zero_grad()
        loss.backward()
        opt.step()
        m = eval_metric()
        print('epoch %d 损失 %.4f 评估nRMSE %.4f' % (ep + 1, float(loss), m), flush=True)
        if m < best_metric:
            best_metric, bad = m, 0
            torch.save(model.state_dict(),
                       os.path.join(args.out, 'lit_gnn_s%d.pt' % args.seed))
        else:
            bad += 1
            if bad >= args.patience:
                print('早停 @ epoch %d' % (ep + 1), flush=True)
                break

    # ---- 最终评估(最优模型) + 基线, 照抄 v2 考场 ----
    ckpt = os.path.join(args.out, 'lit_gnn_s%d.pt' % args.seed)
    if not os.path.exists(ckpt):
        torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    model.eval()
    with torch.no_grad():
        P = full_forward().cpu().numpy() * pstd + pmean
    knn_pred, gmean = knn_mean_baselines(g)

    metrics = {'seed': args.seed, 'method': 'GNNACRec(补全模块移植)',
               'best_nrmse': best_metric, 'props': {}}
    print('=' * 96)
    print('掩码恢复评估 (eval 掩码 = train 观测值的留出, 模型从未见过)')
    print('%-12s %6s | %-24s %-24s %-24s' %
          ('性质', 'n', 'RMSE(GNNACRec)', 'RMSE(kNN基线)', 'RMSE(均值基线)'))
    verdicts = []
    for j in range(4):
        m = eval_mask[:, j]
        y = labels[m, j]
        rmse_i = float(np.sqrt(np.mean((P[m, j] - y) ** 2)))
        rmse_k = float(np.sqrt(np.mean((knn_pred[m, j] - y) ** 2)))
        rmse_m = float(np.sqrt(np.mean((gmean[j] - y) ** 2)))
        mae_i = float(np.mean(np.abs(P[m, j] - y)))
        r2_i = r2_score(y, P[m, j])
        verdicts.append(rmse_i < rmse_k)
        print('%-12s %6d | %-24s %-24s %-24s' % (
            PROP_NAMES[j], int(m.sum()),
            '%.4f (MAE %.4f, R2 %.3f)' % (rmse_i, mae_i, r2_i),
            '%.4f' % rmse_k, '%.4f' % rmse_m))
        metrics['props'][PROP_NAMES[j]] = dict(
            n=int(m.sum()), rmse_imp=rmse_i, mae_imp=mae_i, r2_imp=r2_i,
            rmse_knn=rmse_k, rmse_mean=rmse_m, imp_beats_knn=rmse_i < rmse_k)
    print('-' * 96)
    print('go/no-go: 补全优于 kNN 基线的性质 %d/4 -> %s' % (
        sum(verdicts), '继续' if sum(verdicts) >= 3 else '建议先调优再决定'))
    print('=' * 96)
    with open(os.path.join(args.out, 'metrics_lit_gnn_s%d.json' % args.seed),
              'w') as f:
        json.dump(metrics, f, indent=2)
    print('模型:', ckpt, flush=True)


if __name__ == '__main__':
    main()
