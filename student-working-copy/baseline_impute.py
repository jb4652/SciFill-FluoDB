# -*- coding: utf-8 -*-
"""
AC 实验 第 10 步：经典插补基线(MICE / MissForest / KNN) + 与 HGNN 同流程的选择性回填
与 HGNN 公平对比:
  - 同样只用 train 观测标签训练(valid/test 标签不参与)
  - 同样 5 次重复取均值/标准差做不确定性 -> 同样用 HGNN 的 std 阈值(0.25/0.15/0.5/0.5 分位)筛选
  - 同样只回填 train 缺失格 + 观测行 x3 过采样
方法:
  knn : 5 近邻(距离加权), 不确定性 = 邻居标签 std
  mice: IterativeImputer(BayesianRidge, 5 轮), 5 次 random_state 重复
  mf  : MissForest 式迭代随机森林(ExtraTrees, 5 轮), 5 次 random_state 重复
用法(flame 环境, CPU): python ~/AC/baseline_impute.py
输出: ~/AC/flame_data/{task}/train_{knn,mice,mf}.csv (观测 x3 + 选择性回填)
"""
import argparse
import csv
from experiment_paths import flame_path, results_path
import os

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.neighbors import KNeighborsRegressor

PROPS = [('absorption/nm', 'abs'), ('emission/nm', 'emi'),
         ('plqy', 'plqy'), ('e/m-1cm-1', 'e_log')]
QS = [0.25, 0.15, 0.5, 0.5]        # 与 HGNN 最终配置一致
N_REP = 5                          # 不确定性重复次数
BASE = results_path()
DATA = flame_path('FLAME/dataprocess/FluoDB.csv')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--method', default='all', choices=['all', 'knn', 'mice', 'mf'],
                   help='只跑指定方法(便于分段运行)')
    p.add_argument('--miss-q', type=str, default=None,
                   help='独立选择回填率: 缺失格自身 std 分位, 单值广播或逗号分隔 '
                        '4 值(如 0.25,0.15,0.5,0.5, 与 HGNN 最终配置同协议); '
                        '默认 None = 借用 HGNN 阈值(旧协议)')
    p.add_argument('--suffix', default='',
                   help='输出 CSV 文件名后缀(独立版用 _own)')
    return p.parse_args()


def parse_qs(s):
    """'0.25,0.15,0.5,0.5' -> [0.25,0.15,0.5,0.5]; 单值广播; None -> None"""
    if s is None:
        return None
    parts = [float(x) for x in s.split(',')]
    if len(parts) == 1:
        return parts * 4
    assert len(parts) == 4, '--miss-q 需要 1 个值(广播)或逗号分隔 4 个值'
    return parts


def clip_prop(v, j):
    """物理约束: plqy 夹 [0,1], 波长非负"""
    v = np.asarray(v)
    if j == 2:
        return np.clip(v, 0.0, 1.0)
    if j in (0, 1):
        return np.clip(v, 0.0, None)
    return v


def knn_imp(F, y, obs_idx, missing_idx):
    """KNN 插补, 不确定性=5 邻居标签 std"""
    knn = KNeighborsRegressor(n_neighbors=5, weights='distance')
    knn.fit(F[obs_idx], y[obs_idx])
    p = knn.predict(F[missing_idx])
    _, nb = knn.kneighbors(F[missing_idx])
    std = y[obs_idx][nb].std(1)
    return p, std


def mice_imp(F_tr, y, obs_idx, query_idx, rep):
    """MICE: bootstrap 抽样训练观测行 + train 行子集 (F, y) 迭代插补
    (valid/test 行不进入矩阵 = 不泄漏; bootstrap 注入随机性, 5 次重复产生不确定度)
    加速: 只取 train 行(SVD 开销随行数线性), max_iter 3, 缺失+考试格一次查询"""
    M = np.hstack([F_tr, y.reshape(-1, 1)])
    rng = np.random.default_rng(rep)
    boot = rng.choice(np.where(obs_idx)[0], size=int(obs_idx.sum() * 0.8), replace=True)
    Mb = M.copy()
    keep = np.zeros(len(y), bool)
    keep[boot] = True
    Mb[obs_idx & ~keep, -1] = np.nan          # bootstrap 外的观测行标签也置 nan
    imp = IterativeImputer(max_iter=3, random_state=rep, verbose=0)
    Mf = imp.fit_transform(Mb)
    return Mf[query_idx, -1]


def mf_imp(F, y, obs_idx, missing_idx, rep, n_rounds=5):
    """MissForest 式: 迭代随机森林插补标签列"""
    y_imp = y.copy()
    y_imp[missing_idx] = y[obs_idx].mean()
    for _ in range(n_rounds):
        rf = ExtraTreesRegressor(n_estimators=100, n_jobs=-1,
                                 random_state=rep * 100 + _)
        rf.fit(F[obs_idx], y[obs_idx])
        y_imp[missing_idx] = rf.predict(F[missing_idx])
    return y_imp[missing_idx]


def main():
    args = parse_args()
    g = np.load(os.path.join(BASE, 'graph/graph.npz'))
    X_dye, X_solv = g['X_dye'], g['X_solv']
    labels, obs, split = g['labels'], g['obs'], g['split']
    train_sup = g['train_sup']
    eval_mask = g['eval_mask']
    row_dye, row_solv = g['row_dye'], g['row_solv']
    f = np.load(os.path.join(BASE, 'graph/fill_preds.npz'))
    hg_std = f['Pstd']
    n_rows = labels.shape[0]
    is_train = split == 0

    # 回填率: --miss-q = 各方法自身 std 分位(独立版, 与 HGNN 最终配置同协议);
    # 默认 = 借用 HGNN 阈值(旧协议, 回填率由 HGNN 监督格 std 分位决定)
    own_qs = parse_qs(args.miss_q)
    th = []
    fill_frac = []
    for j in range(4):
        m = train_sup[:, j]      # 只用监督格(考试格 eval_mask 对基线也不可见)
        th.append(float(np.quantile(hg_std[m, j], QS[j])))
        miss = is_train & ~obs[:, j]
        if own_qs is not None:
            fill_frac.append(own_qs[j])
        else:
            fill_frac.append(float((hg_std[miss, j] < th[j]).mean()))
    print('每性质回填率:', ['%.1f%%' % (100 * x) for x in fill_frac], flush=True)

    F = np.hstack([X_dye[row_dye], X_solv[row_solv]]).astype(np.float32)
    print('特征矩阵:', F.shape, flush=True)
    # PCA 降维: 去共线、降内存/计算量(无监督, 不泄漏标签)
    from sklearn.decomposition import PCA
    F = PCA(n_components=128, random_state=42).fit_transform(F).astype(np.float32)
    print('PCA 降维后特征:', F.shape, flush=True)

    with open(DATA, encoding='utf-8-sig') as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == n_rows

    methods = {'knn': knn_imp, 'mice': mice_imp, 'mf': mf_imp}
    if args.method != 'all':
        methods = {args.method: methods[args.method]}

    # 插补只需 train 行: 截取子集加速(MICE 的 SVD 开销随行数线性),
    # valid/test 行本就不参与(不进矩阵 = 不泄漏)
    train_idx = np.where(is_train)[0]
    train_pos = np.full(n_rows, -1, np.int64)
    train_pos[train_idx] = np.arange(len(train_idx))
    F_tr = F[train_idx]

    for name, fn in methods.items():
        filled = labels.copy()
        for j in range(4):
            print('%s/%s 开始计算...' % (name, PROPS[j][1]), flush=True)
            m_tr = train_sup[train_idx, j]   # 子集内监督格(考试格不可见)
            missing = np.where(is_train & ~obs[:, j])[0]
            missing_pos = train_pos[missing]
            e_idx = np.where(eval_mask[:, j])[0]
            e_idx_pos = train_pos[e_idx]
            y = labels[train_idx, j].copy()
            y[eval_mask[train_idx, j]] = np.nan   # 考试格标签置 nan(MICE 不得间接看见)
            if name == 'knn':   # 确定性方法: 单次即可, std = 邻居标签 std
                p, s = fn(F_tr, y, m_tr, missing_pos)
                preds, stds = [p], [s]
                e_preds = [fn(F_tr, y, m_tr, e_idx_pos)[0]]
            else:
                preds, stds, e_preds = [], [], []
                for rep in range(N_REP):
                    if name == 'mice':
                        q_all = np.concatenate([missing_pos, e_idx_pos])
                        p_all = fn(F_tr, y, m_tr, q_all, rep)
                        preds.append(p_all[:len(missing_pos)])
                        e_preds.append(p_all[len(missing_pos):])
                    else:
                        preds.append(fn(F_tr, y, m_tr, missing_pos, rep))
                        e_preds.append(fn(F_tr, y, m_tr, e_idx_pos, rep))
                    stds.append(np.zeros_like(preds[-1]))
            Pmean = np.mean(preds, 0)
            Pstd = np.mean(stds, 0) if name == 'knn' else np.std(preds, 0)
            Pmean = clip_prop(Pmean, j)
            # 子集预测映射回全表长度, 再与全表掩码做筛选
            Pmean_full = np.full(n_rows, np.nan)
            Pstd_full = np.full(n_rows, np.nan)
            Pmean_full[missing] = Pmean
            Pstd_full[missing] = Pstd
            # 回填率对齐: 精确取不确定度最低的 top-fill_frac 缺失格(并列值也精确对齐)
            k = int(round(fill_frac[j] * len(missing)))
            order = np.argsort(Pstd_full[missing])
            take = missing[order[:k]]
            sel = np.zeros(n_rows, bool)
            sel[take] = True
            filled[sel, j] = Pmean_full[sel]
            print('%s/%s 回填 %d / 缺失 %d (%.1f%%)' % (
                name, PROPS[j][1], int(sel.sum()), len(missing),
                100.0 * sel.sum() / max(1, len(missing))), flush=True)
            # 掩码考试(与 HGNN 同考场): 经典方法在 eval_mask 留出格上的插补误差
            EP = clip_prop(np.mean(e_preds, 0), j)
            errm = float(np.sqrt(np.mean((EP - labels[e_idx, j]) ** 2)))
            print('%s/%s 掩码考试: n=%d RMSE %.4f' % (
                name, PROPS[j][1], len(e_idx), errm), flush=True)
        # 写 CSV(与 fill_train/fill_select 相同结构: 观测 x3 + 回填行)
        for j, (_, task) in enumerate(PROPS):
            path = os.path.join(BASE, 'flame_data', task,
                                'train_%s%s.csv' % (name, args.suffix))
            with open(path, 'w', newline='') as fw:
                w = csv.writer(fw)
                w.writerow(['smiles', 'solvent', task])
                n = 0
                for i in range(n_rows):
                    if not is_train[i]:
                        continue
                    if obs[i, j]:
                        for _ in range(3):
                            w.writerow([rows[i]['smiles'], rows[i]['solvent'],
                                        '%.6f' % labels[i, j]])
                            n += 1
                    elif not np.isnan(filled[i, j]):
                        w.writerow([rows[i]['smiles'], rows[i]['solvent'],
                                    '%.6f' % filled[i, j]])
                        n += 1
            print('%s/%s train_%s%s.csv 共 %d 行' % (
                name, task, name, args.suffix, n), flush=True)
    print('完成', flush=True)


if __name__ == '__main__':
    main()
