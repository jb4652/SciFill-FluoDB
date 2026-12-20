# -*- coding: utf-8 -*-
"""
AC 实验 文献基准 1: AC-HEN 原版架构移植(KBS 251(2022)109171, github.com/Code-husky/AC-HEN)
原文: DBLP/ACM 属性补全. 输入=缺口特征矩阵, 标签=完整特征, MSE 只在全局缺失列(drop_col)
移植: 模块结构照抄 Model/model.py|GCN.py|Attention.py
      (GCN -> 高阶聚合 -> 8 头注意力(位置编码) -> top-4 相似特征可学习加权 -> 三路拼接 -> 线性头),
      场景改动(必要, 已注释):
  1) 节点 = FluoDB 行, 特征 = 染料特征 XOR 溶剂特征(1442 维);
     邻接 = 行余弦 top-5(含自身)对称化(原文邻接由 node2vec 给出, 行图无随机游走语料,
     用行特征余弦等价替代; 行特征=分子描述符, 天然完整, 缺失只在标签)
  2) 原文缺失对象 = 全局特征列, 我们缺失对象 = 逐行标签格:
     监督改为逐行 mask MSE(只算 train_sup 观测格, 与 v2 补全器同考场), loss 移出 forward
  3) 输出头: 128 维特征重建 -> 4 维光物理性质回归
红线: valid/test 标签绝不参与训练; 早停/考试只用 train 观测留出的 eval_mask
用法(flame 环境, GPU 0):
  CUDA_VISIBLE_DEVICES=0 python ~/AC/adapt_achen.py --seed 0
输出: ~/AC/models/lit_achen_s{seed}.pt, ~/AC/models/metrics_lit_achen_s{seed}.json
"""
import argparse
import json
import math
from experiment_paths import results_path
import os

import numpy as np
from scipy import sparse
import torch
import torch.nn as nn
import torch.nn.functional as F

PROP_NAMES = ['abs(nm)', 'emi(nm)', 'plqy', 'e(log10)']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--graph', default=results_path('graph/graph.npz'))
    p.add_argument('--out', default=results_path('models'))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=40)        # 原文 epoch=40
    p.add_argument('--lr', type=float, default=1e-3)        # 原文
    p.add_argument('--weight-decay', type=float, default=1e-3)   # 原文
    p.add_argument('--hid', type=int, default=256)          # 原文 hid_dim=256
    p.add_argument('--nhead', type=int, default=8)          # 原文 num_heads=8
    p.add_argument('--topk', type=int, default=4)           # 原文 top_k=4
    p.add_argument('--context', type=int, default=4)        # 原文 context_node_num=4
    p.add_argument('--batch', type=int, default=16)         # 原文 batch_node_num=16
    p.add_argument('--patience', type=int, default=10)      # 原文 EarlyStopping(10)
    p.add_argument('--device', default='cuda:0')
    return p.parse_args()


# ---------------- 照抄 Model/GCN.py ----------------
class GCN(nn.Module):
    """原文: adj 逐行除以 rowsum 再 X@W(dense mm, DBLP 图小)
    FluoDB 4.98 万行: dense 邻接 9.9GB 不可行 -> 预行归一化的稀疏邻接 + sparse.mm(数值等价)"""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.W = nn.Parameter(torch.rand(in_dim, out_dim, requires_grad=True))

    def forward(self, adj, X):
        return torch.mm(torch.sparse.mm(adj, X), self.W)


class GCNNet(nn.Module):
    """原文: 单层"""

    def __init__(self, nfeat, nout):
        super().__init__()
        self.conv1 = GCN(nfeat, nout)

    def forward(self, A, X):
        return self.conv1(A, X)


# ---------------- 照抄 Model/Attention.py ----------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0., max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0., d_model, 2) *
                             -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class Attention(nn.Module):
    """原文: 位置编码 -> Q/K/V -> 缩放点积 -> dropout 0.5; 输出取各样本 context 序列第 0 位(自身位)"""

    def __init__(self, d_input, d_q, d_k, d_v, feature_dim, exist_col):
        super().__init__()
        self.d_k = d_k
        self.feature_dim = feature_dim
        self.TransToQ = nn.Parameter(nn.init.xavier_normal_(
            torch.Tensor(d_input, self.d_k).type(torch.FloatTensor),
            gain=np.sqrt(2.0)), requires_grad=True)
        self.TransToK = nn.Parameter(nn.init.xavier_normal_(
            torch.Tensor(d_input, self.d_k).type(torch.FloatTensor),
            gain=np.sqrt(2.0)), requires_grad=True)
        self.TransToV = nn.Parameter(nn.init.xavier_normal_(
            torch.Tensor(self.feature_dim, d_v).type(torch.FloatTensor),
            gain=np.sqrt(2.0)), requires_grad=True)
        self.pos_emb = PositionalEncoding(d_model=d_input, dropout=0)
        self.exist_col = exist_col

    def forward(self, emb, feature):
        enc_output = self.pos_emb(emb)
        Q_S = torch.matmul(enc_output, self.TransToQ)
        K_S = torch.matmul(enc_output, self.TransToK)
        V_S = torch.matmul(feature, self.TransToV)
        scores = torch.matmul(Q_S, K_S.transpose(-1, -2)) / np.sqrt(self.d_k)
        atten = nn.Softmax(dim=-1)(scores)
        atten = F.dropout(atten, 0.5, training=self.training)
        context = torch.matmul(atten, V_S)
        # 原文: 逐样本 cat context[i][0](自身位) -> 等价向量化 context[:, 0]
        return context[:, 0]


class Muti_H_Atten(nn.Module):
    """原文: 多头注意力取平均"""

    def __init__(self, in_dim, hidden_dim, feature_dim, activation, num_heads, exist_col):
        super().__init__()
        self.attentions = [Attention(in_dim, hidden_dim, hidden_dim, hidden_dim,
                                     feature_dim, exist_col) for _ in range(num_heads)]
        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)

    def forward(self, emb, feature):
        x = torch.cat([att(emb, feature).unsqueeze(0) for att in self.attentions], dim=0)
        return torch.mean(x, dim=0)


# ---------------- 照抄 Model/model.py ----------------
class FeatureComplete(nn.Module):
    """原文 FeatureComplete. 场景改动:
    - out_dim = 4(原文重建 128 维特征)
    - loss 移出 forward(原文只在全局 drop_col 上算 MSE; 我们缺失格逐行不同, 主循环逐行 mask)
    - 内层循环用实际 batch 大小(原文固定 self.batch_node_num)"""

    def __init__(self, node_dim, hid_dim, out_dim, drop_col, top_k, exist_col,
                 num_heads, batch_node_num, context_node_num, source):
        super().__init__()
        self.node_dim = node_dim
        self.hid_dim = hid_dim
        self.out_dim = out_dim
        self.drop_col = drop_col
        self.exist_col = exist_col
        self.top_k = top_k
        self.context_node_num = context_node_num
        self.batch_node_num = batch_node_num
        self.source = source
        self.gcn = GCNNet(self.node_dim, self.hid_dim)
        self.gcnE = GCNNet(self.node_dim, self.hid_dim)
        self.Muti_H_Atten = Muti_H_Atten(self.hid_dim, self.hid_dim, self.node_dim,
                                         activation=F.elu, num_heads=num_heads,
                                         exist_col=self.exist_col)
        self.linear = nn.Linear(self.hid_dim * 3, self.out_dim)
        self.translate = nn.Linear(self.node_dim, self.hid_dim)
        self.paraForCos = nn.Parameter(nn.init.xavier_normal_(
            torch.Tensor(self.top_k, 1).type(torch.FloatTensor),
            gain=np.sqrt(2.0)), requires_grad=True)

    def forward(self, adj, node_emb_gcn, node_emb_rd, batch_node_idx,
                batch_simi_node_feature, graph, trainfeature, node_rd, feature):
        # 相似节点特征: translate + 可学习权重 paraForCos 加权平均
        # (原文逐 batch 循环 weight_feature[i]=bs[i]*paraForCos -> 等价广播)
        batch_simi_node_feature = self.translate(batch_simi_node_feature)
        simi_feature = (batch_simi_node_feature * self.paraForCos).mean(1)
        # 邻域聚合(GCN 全图传播)
        emb_gcn = self.gcn(adj, node_emb_gcn)
        # 高阶聚合(第二套 GCN 在输入特征上传播, 再取 context 邻居嵌入)
        emb_gcnE = self.gcnE(graph, trainfeature)
        # 原文双循环填充 node_emb_rd/feature(j=0 自身+source, 其余邻居;
        # source=0 时与直接索引 node_rd 等价, 向量化)
        node_emb_rd = emb_gcnE[node_rd]
        feature = trainfeature[node_rd]
        emb_gcn = emb_gcn[batch_node_idx]
        emb_attention = self.Muti_H_Atten(node_emb_rd, feature)
        # 三路融合
        emb = torch.cat([emb_gcn, emb_attention], dim=1)
        final_emb = torch.cat([emb, simi_feature], dim=1)
        return self.linear(final_emb)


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
    dev = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print('设备:', dev, flush=True)

    # ---- 载入图 ----
    g = np.load(args.graph)
    X_dye, X_solv = g['X_dye'], g['X_solv']
    labels, obs = g['labels'], g['obs']
    train_sup, eval_mask = g['train_sup'], g['eval_mask']
    row_dye, row_solv = g['row_dye'], g['row_solv']
    pmean, pstd = g['prop_mean'], g['prop_std']
    n_rows = labels.shape[0]
    print('行数: %d' % n_rows, flush=True)

    # ---- 行节点特征: 染料 XOR 溶剂(与 v2 相同的分子描述符) ----
    X_row = np.concatenate([X_dye[row_dye], X_solv[row_solv]],
                           axis=1).astype(np.float32)
    feat_dim = X_row.shape[1]
    print('行特征维度: %d' % feat_dim, flush=True)

    # ---- 行邻接: 余弦 top-(context+1) 邻居(第 0 列自身), 对称化 + 自环, 行归一化稀疏 ----
    # (4.98 万行的 dense 相似矩阵/邻接 9.9GB 不可行, 分块计算 top-k + 稀疏邻接)
    Xn = X_row / np.maximum(np.linalg.norm(X_row, axis=1, keepdims=True), 1e-8)
    k = args.context + 1
    row_nb = np.empty((n_rows, k), np.int64)
    for i in range(0, n_rows, 2048):
        s = Xn[i:i + 2048] @ Xn.T               # (c, n)
        idx = np.argpartition(-s, k - 1, axis=1)[:, :k]
        srt = np.argsort(-np.take_along_axis(s, idx, axis=1), axis=1)
        row_nb[i:i + s.shape[0]] = np.take_along_axis(idx, srt, axis=1).astype(np.int64)
    # 对称化 + 自环 + 行归一化(D^-1 A, 等价原文 dense 版逐行除以 rowsum)
    i = np.repeat(np.arange(n_rows), k - 1)
    j = row_nb[:, 1:].ravel()
    src = np.concatenate([i, j, np.arange(n_rows)])
    dst = np.concatenate([j, i, np.arange(n_rows)])
    data = np.ones(len(src), np.float32)
    deg = np.bincount(src, minlength=n_rows).astype(np.float32)
    data = data / np.maximum(deg[src], 1e-8)
    A_sp = sparse.csr_matrix((data, (src, dst)), shape=(n_rows, n_rows)).tocoo()
    At = torch.sparse_coo_tensor(
        torch.tensor(np.vstack([A_sp.row, A_sp.col]), dtype=torch.long),
        torch.tensor(A_sp.data, dtype=torch.float32),
        size=(n_rows, n_rows)).coalesce().to(dev)
    print('邻接边数: %d' % len(src), flush=True)

    y_std = np.nan_to_num((labels - pmean) / pstd, nan=0.0)

    Xt = torch.from_numpy(X_row).to(dev)
    y_t = torch.from_numpy(y_std).to(dev)
    nb_t = torch.from_numpy(row_nb).to(dev)

    net = FeatureComplete(feat_dim, args.hid, 4, None, args.topk, None,
                          args.nhead, args.batch, args.context, 0).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)

    train_rows = np.where(train_sup.any(1))[0]
    train_mask = torch.from_numpy(train_sup[train_rows].astype(np.float32)).to(dev)
    e_rows = np.where(eval_mask.any(1))[0]

    def forward_batch(rows):
        """原文 batch 前向: 全图传播后取 batch 行(照抄 main.py 的 net(...) 调用)"""
        rows_t = torch.from_numpy(rows).to(dev)
        simi = Xt[nb_t[rows_t][:, 1:1 + args.topk]]      # top_k 个相似邻居的行特征
        return net(At, Xt, None, rows_t, simi, At, Xt, nb_t[rows_t], None)

    EVAL_BATCH = 512

    def eval_metric():
        net.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(e_rows), EVAL_BATCH):
                preds.append(forward_batch(e_rows[i:i + EVAL_BATCH]).cpu().numpy())
        P = np.concatenate(preds) * pstd + pmean
        m = eval_mask[e_rows]
        nrm = []
        for j in range(4):
            mm = m[:, j]
            if mm.sum() == 0:
                continue
            nrm.append(float(np.sqrt(np.mean(
                (P[mm, j] - labels[e_rows[mm], j]) ** 2))) / pstd[j])
        net.train()
        return float(np.mean(nrm))

    # ---- 训练(原文: 每 epoch 全量 batch 16 采样 + 早停) ----
    best_metric, bad = float('inf'), 0
    n_iter = len(train_rows) // args.batch
    for ep in range(args.epochs):
        net.train()
        # 行与 mask 同步打乱(修复 v2 的错位隐患)
        perm = np.random.permutation(len(train_rows))
        rows_ep = train_rows[perm]
        mask_ep = train_mask[perm]
        tot = 0.0
        for i in range(n_iter):
            rows = rows_ep[i * args.batch:(i + 1) * args.batch]
            pred = forward_batch(rows)
            mask = mask_ep[i * args.batch:(i + 1) * args.batch]
            loss = (((pred - y_t[rows]) ** 2) * mask).sum() / mask.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
        m = eval_metric()
        print('epoch %d 损失 %.4f 评估nRMSE %.4f' % (ep + 1, tot / n_iter, m), flush=True)
        if m < best_metric:
            best_metric, bad = m, 0
            torch.save(net.state_dict(),
                       os.path.join(args.out, 'lit_achen_s%d.pt' % args.seed))
        else:
            bad += 1
            if bad >= args.patience:
                print('早停 @ epoch %d' % (ep + 1), flush=True)
                break

    # ---- 最终评估(最优模型) + 基线, 照抄 v2 考场 ----
    ckpt = os.path.join(args.out, 'lit_achen_s%d.pt' % args.seed)
    if not os.path.exists(ckpt):
        torch.save(net.state_dict(), ckpt)
    net.load_state_dict(torch.load(ckpt, map_location=dev))
    net.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(e_rows), EVAL_BATCH):
            preds.append(forward_batch(e_rows[i:i + EVAL_BATCH]).cpu().numpy())
    P = np.concatenate(preds) * pstd + pmean
    knn_pred, gmean = knn_mean_baselines(g)

    metrics = {'seed': args.seed, 'method': 'AC-HEN(移植)',
               'best_nrmse': best_metric, 'props': {}}
    print('=' * 96)
    print('掩码恢复评估 (eval 掩码 = train 观测值的留出, 模型从未见过)')
    print('%-12s %6s | %-24s %-24s %-24s' %
          ('性质', 'n', 'RMSE(AC-HEN)', 'RMSE(kNN基线)', 'RMSE(均值基线)'))
    verdicts = []
    for j in range(4):
        m = eval_mask[e_rows][:, j]      # P 只含 e_rows 行, 用子掩码对齐
        y = labels[e_rows[m], j]
        rmse_i = float(np.sqrt(np.mean((P[m, j] - y) ** 2)))
        rmse_k = float(np.sqrt(np.mean((knn_pred[e_rows[m], j] - y) ** 2)))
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
    with open(os.path.join(args.out, 'metrics_lit_achen_s%d.json' % args.seed),
              'w') as f:
        json.dump(metrics, f, indent=2)
    print('模型:', ckpt, flush=True)


if __name__ == '__main__':
    main()
