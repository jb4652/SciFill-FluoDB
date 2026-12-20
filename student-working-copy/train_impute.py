# -*- coding: utf-8 -*-
"""
AC 实验 第 2 步：组合 HGNN 补全器训练 + 掩码恢复评估(含 kNN/均值基线, go/no-go 门)
架构(5 篇文献融合):
  RA-HGNN   类型转换矩阵(染料/溶剂 -> 共享隐空间)
  GNNACRec  特征空间聚合: k 相似邻居 + Transformer 多头自注意力 + 残差
  HeGAE-AC  结构空间传播: 按边类型加权消息传递 2 层(obs 边 / 相似边 / 自身)
  AC-HEN    mask-drop 监督(只监督观测标签, 掩码恢复评估)
  nablaColors 多任务 4 头(e 用 log10)
用法(flame 环境, GPU 0):
  CUDA_VISIBLE_DEVICES=0 python ~/AC/train_impute.py --seed 0
输出: ~/AC/models/impute_s{seed}.pt, ~/AC/models/metrics_s{seed}.json
"""
import argparse
import json
from experiment_paths import results_path
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROP_NAMES = ['abs(nm)', 'emi(nm)', 'plqy', 'e(log10)']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--graph', default=results_path('graph/graph.npz'))
    p.add_argument('--out', default=results_path('models'))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=400)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--hidden', type=int, default=192)
    p.add_argument('--nlayers', type=int, default=3)
    p.add_argument('--nhead', type=int, default=4)
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--eval-every', type=int, default=5)
    p.add_argument('--patience', type=int, default=20)
    # ---- 消融开关 ----
    p.add_argument('--tag', default='',
                   help='输出文件后缀(消融变体名), 默认空=完整模型')
    p.add_argument('--no_typeproj', action='store_true',
                   help='类型专属投影 -> 单一共享投影(溶剂特征零填充对齐)')
    p.add_argument('--no_featagg', action='store_true',
                   help='删除特征空间聚合(FeatAgg), 只留 RGCN 路径')
    p.add_argument('--no_rgcn', action='store_true',
                   help='删除关系图卷积(RGCN), 只留 TypeProj+FeatAgg')
    p.add_argument('--no_sim_edges', action='store_true',
                   help='删除染料/溶剂相似边(RGCN 相似消息与 FeatAgg 邻居均去掉)')
    return p.parse_args()


def scatter_mean(src, idx, dim_size, device):
    """torch scatter 按索引求均值, src/idx 均在 device 上"""
    out = torch.zeros(dim_size, src.shape[1], device=device)
    out.index_add_(0, idx, src)
    cnt = torch.bincount(idx, minlength=dim_size).clamp(min=1).float()
    return out / cnt.unsqueeze(1)


class TypeProj(nn.Module):
    """RA-HGNN: 异质节点类型转换到共享隐空间
    shared=True: 消融(单一共享投影, 溶剂特征零填充到染料维度)"""

    def __init__(self, d_dye, d_solv, H, shared=False):
        super().__init__()
        self.shared = shared
        if shared:
            self.w = nn.Linear(max(d_dye, d_solv), H)
        else:
            self.dye = nn.Linear(d_dye, H)
            self.solv = nn.Linear(d_solv, H)

    def forward(self, Xd, Xs):
        if self.shared:
            dmax = self.w.in_features
            return self.w(Xd.float()), self.w(F.pad(Xs.float(), (0, dmax - Xs.shape[1])))
        return self.dye(Xd.float()), self.solv(Xs)


class FeatAgg(nn.Module):
    """GNNACRec: 特征空间聚合 = k 相似邻居 + 多头自注意力 + 残差(RA-HGNN)"""

    def __init__(self, H, nhead=4, dropout=0.1):
        super().__init__()
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            d_model=H, nhead=nhead, dim_feedforward=2 * H, dropout=dropout,
            batch_first=True, norm_first=True), num_layers=1)

    def forward(self, h, nb, w):
        """h:(n,H), nb:(n,k) 邻居索引(第 0 列自身), w:(n,k) 相似度"""
        outs = []
        for i in range(0, h.shape[0], 4096):
            hi = h[i:i + 4096]
            xi = torch.cat([
                hi.unsqueeze(1),
                h[nb[i:i + 4096]] * w[i:i + 4096].unsqueeze(-1)], dim=1)
            outs.append(hi + self.tf(xi)[:, 0])     # 残差连接
        return torch.cat(outs, dim=0)


class RGCNLayer(nn.Module):
    """HeGAE-AC/AC-HEN: 结构空间传播, 按边类型加权
    染料 <- obs 边(溶剂邻居) + 相似边(染料邻居) + 自身; 溶剂对称
    use_sim=False: 消融(去掉相似边消息, 只留 obs 边 + 自身)"""

    def __init__(self, H, use_sim=True):
        super().__init__()
        self.use_sim = use_sim
        self.w_d_obs = nn.Linear(H, H, bias=False)
        self.w_s_obs = nn.Linear(H, H, bias=False)
        if use_sim:
            self.w_d_kn = nn.Linear(H, H, bias=False)
            self.w_s_kn = nn.Linear(H, H, bias=False)
        self.w_d_self = nn.Linear(H, H, bias=False)
        self.w_s_self = nn.Linear(H, H, bias=False)
        self.ln_d = nn.LayerNorm(H)
        self.ln_s = nn.LayerNorm(H)

    def forward(self, hd, hs, row_dye, row_solv, dye_nb, dye_w, solv_nb, solv_w, n_d, n_s):
        msg_s2d = scatter_mean(self.w_d_obs(hs[row_solv]), row_dye, n_d, hd.device)
        msg_d2s = scatter_mean(self.w_s_obs(hd[row_dye]), row_solv, n_s, hd.device)
        if self.use_sim:
            msg_d_kn = (self.w_d_kn(hd[dye_nb[:, 1:]]) * dye_w[:, 1:].unsqueeze(-1)).mean(1)
            msg_s_kn = (self.w_s_kn(hs[solv_nb[:, 1:]]) * solv_w[:, 1:].unsqueeze(-1)).mean(1)
        else:
            msg_d_kn = 0.0
            msg_s_kn = 0.0
        hd = self.ln_d(F.relu(self.w_d_self(hd) + msg_s2d + msg_d_kn))
        hs = self.ln_s(F.relu(self.w_s_self(hs) + msg_d2s + msg_s_kn))
        return hd, hs


class Imputer(nn.Module):
    """组合补全器: 类型投影 -> 特征空间聚合 -> 结构传播 xL -> 4 性质头
    use_typeproj/use_featagg/use_rgcn/use_sim: 消融开关"""

    def __init__(self, d_dye, d_solv, H=128, nlayers=2, nhead=4,
                 use_typeproj=True, use_featagg=True, use_rgcn=True,
                 use_sim=True):
        super().__init__()
        self.proj = TypeProj(d_dye, d_solv, H, shared=not use_typeproj)
        self.use_featagg = use_featagg
        if use_featagg:
            self.agg_d = FeatAgg(H, nhead)
            self.agg_s = FeatAgg(H, nhead)
        self.use_rgcn = use_rgcn
        if use_rgcn:
            self.rgcns = nn.ModuleList(
                [RGCNLayer(H, use_sim=use_sim) for _ in range(nlayers)])
        self.head = nn.Sequential(
            nn.Linear(3 * H, 256), nn.ReLU(), nn.Linear(256, 4))

    def forward(self, Xd, Xs, row_dye, row_solv, dye_nb, dye_w, solv_nb, solv_w):
        n_d, n_s = Xd.shape[0], Xs.shape[0]
        hd, hs = self.proj(Xd, Xs)
        if self.use_featagg:
            hd = self.agg_d(hd, dye_nb, dye_w)
            hs = self.agg_s(hs, solv_nb, solv_w)
        if self.use_rgcn:
            for l in self.rgcns:
                hd, hs = l(hd, hs, row_dye, row_solv, dye_nb, dye_w,
                           solv_nb, solv_w, n_d, n_s)
        z = torch.cat([hd[row_dye], hs[row_solv], hd[row_dye] * hs[row_solv]], dim=-1)
        return self.head(z)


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
    tag = ('_' + args.tag) if args.tag else ''
    ckpt_fname = 'impute%s_s%d.pt' % (tag, args.seed)
    metrics_fname = 'metrics%s_s%d.json' % (tag, args.seed)
    preds_fname = 'preds%s_s%d.npz' % (tag, args.seed)
    if args.tag:
        print('消融变体:', args.tag, flush=True)

    # ---- 载入图 ----
    g = np.load(args.graph)
    X_dye, X_solv = g['X_dye'], g['X_solv']
    dye_nb, dye_w = g['dye_nb'], g['dye_w']
    solv_nb, solv_w = g['solv_nb'], g['solv_w']
    labels, obs = g['labels'], g['obs']
    train_sup, eval_mask = g['train_sup'], g['eval_mask']
    row_dye, row_solv = g['row_dye'], g['row_solv']
    pmean, pstd = g['prop_mean'], g['prop_std']
    n_rows, n_d, n_s = labels.shape[0], X_dye.shape[0], X_solv.shape[0]
    print('图规模: 染料 %d, 溶剂 %d, 行 %d' % (n_d, n_s, n_rows), flush=True)

    # ---- 消融: 删除相似边(两通道均只留自身) ----
    if args.no_sim_edges:
        dye_nb, dye_w = dye_nb[:, :1], dye_w[:, :1]
        solv_nb, solv_w = solv_nb[:, :1], solv_w[:, :1]
        print('已删除相似边(仅自身)', flush=True)

    # ---- 标准化标签(NaN 置 0, 避免 0*NaN 污染损失) ----
    y_std = np.nan_to_num((labels - pmean) / pstd, nan=0.0)

    # ---- 张量 ----
    Xd = torch.from_numpy(X_dye).to(dev)
    Xs = torch.from_numpy(X_solv).to(dev)
    nb_d = torch.from_numpy(dye_nb.astype(np.int64)).to(dev)
    w_d = torch.from_numpy(dye_w).to(dev)
    nb_s = torch.from_numpy(solv_nb.astype(np.int64)).to(dev)
    w_s = torch.from_numpy(solv_w).to(dev)
    rd = torch.from_numpy(row_dye.astype(np.int64)).to(dev)
    rs = torch.from_numpy(row_solv.astype(np.int64)).to(dev)
    y_t = torch.from_numpy(y_std).to(dev)

    model = Imputer(X_dye.shape[1], X_solv.shape[1], args.hidden, args.nlayers,
                    args.nhead, use_typeproj=not args.no_typeproj,
                    use_featagg=not args.no_featagg, use_rgcn=not args.no_rgcn,
                    use_sim=not args.no_sim_edges).to(dev)
    print('参数量: %.3f M' % (
        sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='min', factor=0.5, patience=8)

    train_rows = np.where(train_sup.any(1))[0]
    tmask = torch.from_numpy(train_sup[train_rows].astype(np.float32)).to(dev)
    e_rows = np.where(eval_mask.any(1))[0]

    def eval_metric():
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(e_rows), 8192):
                rows = e_rows[i:i + 8192]
                preds.append(model(Xd, Xs, rd[rows], rs[rows],
                                   nb_d, w_d, nb_s, w_s).cpu().numpy())
        P = np.concatenate(preds) * pstd + pmean          # 还原单位
        m = eval_mask[e_rows]
        nrm = []
        for j in range(4):
            mm = m[:, j]
            if mm.sum() == 0:
                continue
            rmse = float(np.sqrt(np.mean((P[mm, j] - labels[e_rows[mm], j]) ** 2)))
            nrm.append(rmse / pstd[j])
        model.train()
        return float(np.mean(nrm))

    best_metric, bad = float('inf'), 0
    for ep in range(args.epochs):
        model.train()
        # 行与监督 mask 同步打乱(修复: 原实现只打乱行、mask 未同步,
        # 错位 mask 会把 eval_mask 考试格标签泄漏进训练监督)
        perm = np.random.permutation(len(train_rows))
        rows_ep = train_rows[perm]
        mask_ep = tmask[perm]
        tot = 0.0
        for i in range(0, len(rows_ep), args.batch):
            rows = rows_ep[i:i + args.batch]
            pred = model(Xd, Xs, rd[rows], rs[rows], nb_d, w_d, nb_s, w_s)
            mask = mask_ep[i:i + len(rows)]
            loss = (((pred - y_t[rows]) ** 2) * mask).sum() / mask.sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss)
        if (ep + 1) % args.eval_every == 0:
            m = eval_metric()
            sched.step(m)
            print('epoch %d 损失 %.4f 评估nRMSE %.4f' % (ep + 1, tot, m), flush=True)
            if m < best_metric:
                best_metric, bad = m, 0
                torch.save(model.state_dict(),
                           os.path.join(args.out, ckpt_fname))
            else:
                bad += 1
                if bad >= args.patience:
                    print('早停 @ epoch %d' % (ep + 1), flush=True)
                    break

    # ---- 最终评估(最优模型) + 基线 ----
    ckpt = os.path.join(args.out, ckpt_fname)
    if not os.path.exists(ckpt):       # 兜底: 从未刷新最优时保存末态
        torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    model.eval()
    P = []
    with torch.no_grad():
        for i in range(0, n_rows, 8192):
            rows = np.arange(i, min(i + 8192, n_rows))
            P.append(model(Xd, Xs, rd[rows], rs[rows],
                           nb_d, w_d, nb_s, w_s).cpu().numpy())
    P = np.concatenate(P) * pstd + pmean

    # kNN 基线: 染料级聚合(只含 train_sup 观测值) + 相似邻居加权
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

    metrics = {'seed': args.seed, 'best_nrmse': best_metric,
               'tag': args.tag, 'props': {}}
    print('=' * 96)
    print('掩码恢复评估 (eval 掩码 = train 观测值的 %d%%, 模型从未见过)'
          % int(100 * eval_mask.sum() / max(1, int(obs.sum()))))
    print('%-12s %6s | %-24s %-24s %-24s' %
          ('性质', 'n', 'RMSE(补全)', 'RMSE(kNN基线)', 'RMSE(均值基线)'))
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
        sum(verdicts), '继续(回填)' if sum(verdicts) >= 3 else '建议先调优再决定'))
    print('=' * 96)
    with open(os.path.join(args.out, metrics_fname), 'w') as f:
        json.dump(metrics, f, indent=2)
    # 保存 eval 掩码格子的预测(供校准 ρ 与消融对比计算)
    np.savez(os.path.join(args.out, preds_fname),
             rows=e_rows, P=P[e_rows])
    print('模型:', os.path.join(args.out, ckpt_fname), flush=True)
    print('指标:', os.path.join(args.out, metrics_fname), flush=True)
    print('预测:', os.path.join(args.out, preds_fname), flush=True)


if __name__ == '__main__':
    main()
