# -*- coding: utf-8 -*-
"""掩码考试 R2 计算(图 5 下行): 7 基线同考场重算 RMSE 与 R2 -> models/exam_r2.json
用法(flame 环境, CPU, 约十几分钟): python ~/AC/exam_r2.py
"""
import csv
import json
from experiment_paths import flame_path, results_path
import os

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.neighbors import KNeighborsRegressor

BASE = results_path()
DATA = flame_path('FLAME/dataprocess/FluoDB.csv')
PROPS = ['abs', 'emi', 'plqy', 'e_log']
N_REP = 5


def clip_prop(v, j):
    v = np.asarray(v)
    if j == 2:
        return np.clip(v, 0.0, 1.0)
    if j in (0, 1):
        return np.clip(v, 0.0, None)
    return v


def knn_imp(F, y, obs_idx, missing_idx):
    knn = KNeighborsRegressor(n_neighbors=5, weights='distance')
    knn.fit(F[obs_idx], y[obs_idx])
    p = knn.predict(F[missing_idx])
    _, nb = knn.kneighbors(F[missing_idx])
    std = y[obs_idx][nb].std(1)
    return p, std


def mice_imp(F_tr, y, obs_idx, query_idx, rep):
    M = np.hstack([F_tr, y.reshape(-1, 1)])
    rng = np.random.default_rng(rep)
    boot = rng.choice(np.where(obs_idx)[0],
                      size=int(obs_idx.sum() * 0.8), replace=True)
    Mb = M.copy()
    keep = np.zeros(len(y), bool)
    keep[boot] = True
    Mb[obs_idx & ~keep, -1] = np.nan
    imp = IterativeImputer(max_iter=3, random_state=rep, verbose=0)
    Mf = imp.fit_transform(Mb)
    return Mf[query_idx, -1]


def mf_imp(F, y, obs_idx, missing_idx, rep, n_rounds=5):
    y_imp = y.copy()
    y_imp[missing_idx] = y[obs_idx].mean()
    for _ in range(n_rounds):
        rf = ExtraTreesRegressor(n_estimators=100, n_jobs=-1,
                                 random_state=rep * 100 + _)
        rf.fit(F[obs_idx], y[obs_idx])
        y_imp[missing_idx] = rf.predict(F[missing_idx])
    return y_imp[missing_idx]


def r2_of(p, y):
    return 1.0 - float(((p - y) ** 2).sum() /
                       ((y - y.mean()) ** 2).sum())


def rmse_mae_r2(p, y):
    """统一输出 [rmse, r2, mae]"""
    rmse = float(np.sqrt(np.mean((p - y) ** 2)))
    return [rmse, r2_of(p, y), float(np.mean(np.abs(p - y)))]


def main():
    g = np.load(os.path.join(BASE, 'graph/graph.npz'))
    X_dye, X_solv = g['X_dye'], g['X_solv']
    labels, obs, split = g['labels'], g['obs'], g['split']
    train_sup = g['train_sup']
    eval_mask = g['eval_mask']
    row_dye, row_solv = g['row_dye'], g['row_solv']
    dye_nb, dye_w = g['dye_nb'], g['dye_w']
    n_d = X_dye.shape[0]
    n_rows = labels.shape[0]
    is_train = split == 0
    train_idx = np.where(is_train)[0]
    train_pos = np.full(n_rows, -1, np.int64)
    train_pos[train_idx] = np.arange(len(train_idx))

    F = np.hstack([X_dye[row_dye], X_solv[row_solv]]).astype(np.float32)
    from sklearn.decomposition import PCA
    F = PCA(n_components=128, random_state=42).fit_transform(F).astype(np.float32)
    F_tr = F[train_idx]

    out = {}

    for j, prop in enumerate(PROPS):
        e_idx = np.where(eval_mask[:, j])[0]
        e_idx_pos = train_pos[e_idx]
        y_true = labels[e_idx, j]
        y = labels[train_idx, j].copy()
        y[eval_mask[train_idx, j]] = np.nan
        m_tr = train_sup[train_idx, j]
        out[prop] = {}

        # 1) 染料级 kNN（与 train_impute 的 kNN 基线同实现：
        #    同染料观测跨溶剂平均 + 相似染料加权聚合）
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
        gmean_j = float(labels[train_sup[:, j], j].mean())
        pred[denom == 0] = gmean_j
        p = pred[row_dye][e_idx]
        out[prop]['dye-kNN'] = rmse_mae_r2(p, y_true)

        # 2) 行级 kNN
        p, _ = knn_imp(F_tr, y, m_tr, e_idx_pos)
        p = clip_prop(p, j)
        out[prop]['row-kNN'] = rmse_mae_r2(p, y_true)

        # 3) MICE
        ps = []
        for rep in range(N_REP):
            q_all = np.concatenate([np.zeros(0, int), e_idx_pos])
            p_all = mice_imp(F_tr, y, m_tr, q_all, rep)
            ps.append(p_all[len(q_all) - len(e_idx_pos):])
        p = clip_prop(np.mean(ps, 0), j)
        out[prop]['MICE'] = rmse_mae_r2(p, y_true)

        # 4) MissForest
        ps = []
        for rep in range(N_REP):
            ps.append(mf_imp(F_tr, y, m_tr, e_idx_pos, rep))
        p = clip_prop(np.mean(ps, 0), j)
        out[prop]['MissForest'] = rmse_mae_r2(p, y_true)

        # 5/6) 文献移植(AC-HEN / GNNACRec)
        for name, fn in [('AC-HEN', 'fill_preds_achen.npz'),
                         ('GNNACRec', 'fill_preds_gnn.npz')]:
            pn = os.path.join(BASE, 'graph', fn)
            if os.path.exists(pn):
                f = np.load(pn)
                pm = f['Pmean'][e_idx, j]
                pm = clip_prop(pm, j)
                out[prop][name] = rmse_mae_r2(pm, y_true)

        # ours(HGNN): 直接从 metrics json 读取(与 fig5 上行一致)
        rms, r2s, maes = [], [], []
        for sd in range(5):
            mp = os.path.join(BASE, 'models', 'metrics_s%d.json' % sd)
            if not os.path.exists(mp):
                continue
            m = json.load(open(mp))
            key = {'abs': 'abs(nm)', 'emi': 'emi(nm)', 'plqy': 'plqy',
                   'e_log': 'e(log10)'}[prop]
            rms.append(m['props'][key]['rmse_imp'])
            r2s.append(m['props'][key]['r2_imp'])
            maes.append(m['props'][key]['mae_imp'])
        if rms:
            out[prop]['HGNN'] = [float(np.mean(rms)), float(np.mean(r2s)),
                                 float(np.min(r2s)), float(np.max(r2s)),
                                 float(np.mean(maes)), float(np.min(maes)),
                                 float(np.max(maes))]
        print(prop, out[prop], flush=True)

    outp = os.path.join(BASE, 'models', 'exam_r2.json')
    with open(outp, 'w') as fp:
        json.dump(out, fp, indent=2)
    print('written:', outp, flush=True)


if __name__ == '__main__':
    main()
