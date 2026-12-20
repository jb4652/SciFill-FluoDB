# -*- coding: utf-8 -*-
"""
AC 实验 第 1 步：FLAME/dataprocess/FluoDB.csv -> 异构图数据
用法(flame 环境): python ~/AC/build_graph.py
默认: 输入 ~/FLAME-main/FLAME/dataprocess/FluoDB.csv, 输出 ~/AC/graph/
生成:
  graph.npz: 节点特征/标签/掩码/相似边(kNN)
  meta.pkl:  节点 SMILES 词表与统计
"""
import argparse
import csv
from experiment_paths import flame_path, results_path
import os
import pickle

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.ML.Descriptors import MoleculeDescriptors

# 四个光物理性质: 原始列名 -> 内部名(补全目标)
PROPS = [('absorption/nm', 'abs'), ('emission/nm', 'emi'),
         ('plqy', 'plqy'), ('e/m-1cm-1', 'e_log')]
N_BITS = 1024          # 染料 Morgan 指纹位数
DNAMES = [x[0] for x in Chem.Descriptors._descList]   # RDKit 208 描述符名
CALC = MoleculeDescriptors.MolecularDescriptorCalculator(DNAMES)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default=flame_path('FLAME/dataprocess/FluoDB.csv'))
    p.add_argument('--out', default=results_path('graph'))
    p.add_argument('--k-dye', type=int, default=9,
                   help='染料 kNN 邻居数(含自身, 相似边)')
    p.add_argument('--k-solv', type=int, default=6,
                   help='溶剂 kNN 邻居数(含自身, 相似边)')
    p.add_argument('--eval-frac', type=float, default=0.2,
                   help='train 观测标签中留出多少做掩码恢复评估')
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def knn_jaccard(X, k):
    """X: (n, d) uint8 0/1, 分块 Jaccard 相似度, 返回 (n, k) 邻居索引/权重, 第 0 列是自身"""
    n = X.shape[0]
    k = min(k, n)
    Xf = X.astype(np.float32)
    nrm = Xf.sum(1)
    nb = np.empty((n, k), np.int32)
    w = np.empty((n, k), np.float32)
    for i in range(0, n, 2048):
        Xc = Xf[i:i + 2048]
        inter = Xc @ Xf.T                      # (c, n)
        denom = nrm[i:i + 2048][:, None] + nrm[None, :] - inter
        sim = np.where(denom > 0, inter / np.maximum(denom, 1e-6), 0.0)
        idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        srt = np.argsort(-np.take_along_axis(sim, idx, axis=1), axis=1)
        idx = np.take_along_axis(idx, srt, axis=1)
        nb[i:i + Xc.shape[0]] = idx.astype(np.int32)
        w[i:i + Xc.shape[0]] = np.take_along_axis(
            sim, idx, axis=1).astype(np.float32)
        if i % 8192 == 0:
            print('  kNN 进度 %d/%d' % (i, n), flush=True)
    return nb, w


def knn_cosine(X, k):
    """X: (n, d) float32, 余弦相似度 kNN"""
    n = X.shape[0]
    k = min(k, n)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    sim = Xn @ Xn.T
    idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    srt = np.argsort(-np.take_along_axis(sim, idx, axis=1), axis=1)
    idx = np.take_along_axis(idx, srt, axis=1)
    return idx.astype(np.int32), np.take_along_axis(sim, idx, axis=1).astype(np.float32)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    # ---- 读 CSV ----
    with open(args.data, encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    print('CSV 行数:', len(rows), flush=True)

    # ---- 解析分子 ----
    dye_idx, solv_idx = {}, {}
    dye_smiles, solv_smiles = [], []
    row_dye, row_solv = [], []
    valid_rows = []
    n_invalid = 0
    for r in rows:
        m = Chem.MolFromSmiles(r['smiles'])
        if m is None:
            n_invalid += 1
            continue
        d = r['smiles']
        s = r['solvent']
        if d not in dye_idx:
            dye_idx[d] = len(dye_smiles)
            dye_smiles.append(d)
        if s not in solv_idx:
            solv_idx[s] = len(solv_smiles)
            solv_smiles.append(s)
        row_dye.append(dye_idx[d])
        row_solv.append(solv_idx[s])
        valid_rows.append(r)
    print('无效 SMILES 行: %d, 有效行: %d' % (n_invalid, len(valid_rows)), flush=True)
    print('唯一染料: %d, 唯一溶剂: %d' % (len(dye_smiles), len(solv_smiles)), flush=True)

    # ---- 染料特征 v2: Morgan r2 N_BITS 位 + RDKit 208 描述符 ----
    print('计算染料指纹 ...', flush=True)
    X_dye_fp = np.zeros((len(dye_smiles), N_BITS), np.uint8)
    X_dye_desc = np.zeros((len(dye_smiles), len(DNAMES)), np.float32)
    for i, s in enumerate(dye_smiles):
        m = Chem.MolFromSmiles(s)
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=N_BITS)
        X_dye_fp[i, np.array(fp.GetOnBits(), np.int32)] = 1
        d = np.nan_to_num(np.array(CALC.CalcDescriptors(m), np.float64),
                          nan=0.0, posinf=0.0, neginf=0.0)
        X_dye_desc[i] = np.clip(d, -1e6, 1e6).astype(np.float32)
        if i % 2048 == 0:
            print('  指纹进度 %d/%d' % (i, len(dye_smiles)), flush=True)
    dmean = X_dye_desc.mean(0, keepdims=True)
    dstd = X_dye_desc.std(0, keepdims=True) + 1e-8
    X_dye = np.concatenate(
        [X_dye_fp.astype(np.float32), (X_dye_desc - dmean) / dstd], axis=1)
    print('染料特征维度:', X_dye.shape, flush=True)

    # ---- 溶剂特征: RDKit 208 描述符 ----
    print('计算溶剂描述符 ...', flush=True)
    X_solv = np.zeros((len(solv_smiles), len(DNAMES)), np.float32)
    for i, s in enumerate(solv_smiles):
        m = Chem.MolFromSmiles(s)
        d = np.nan_to_num(np.array(CALC.CalcDescriptors(m), np.float64),
                          nan=0.0, posinf=0.0, neginf=0.0)
        X_solv[i] = np.clip(d, -1e6, 1e6).astype(np.float32)
    smean = X_solv.mean(0, keepdims=True)
    sstd = X_solv.std(0, keepdims=True) + 1e-8
    X_solv = (X_solv - smean) / sstd

    # ---- 标签: [abs(nm), emi(nm), plqy(0-1), e_log10] ----
    n_rows = len(valid_rows)
    labels = np.full((n_rows, 4), np.nan, np.float32)
    for i, r in enumerate(valid_rows):
        for j, (col, _) in enumerate(PROPS):
            v = r[col].strip()
            if v == '':
                continue
            x = float(v)
            if j == 3:
                x = np.log10(x) if x > 0 else np.nan      # e 取 log10
            labels[i, j] = x
    obs = ~np.isnan(labels)
    print('观测标签数:', obs.sum(0).astype(int), flush=True)

    # ---- 划分与掩码: 只允许 train 观测值参与补全训练/评估 ----
    split_map = {'train': 0, 'valid': 1, 'test': 2}
    split = np.array([split_map[r['split']] for r in valid_rows], np.int8)
    rng = np.random.default_rng(args.seed)
    is_train = split == 0
    eval_mask = np.zeros((n_rows, 4), bool)
    for j in range(4):
        cand = np.where(is_train & obs[:, j])[0]
        pick = rng.choice(cand, int(len(cand) * args.eval_frac), replace=False)
        eval_mask[pick, j] = True
    train_sup = is_train[:, None] & obs & ~eval_mask
    print('train_sup 监督标签数:', train_sup.sum(0).astype(int),
          '| eval 掩码标签数:', eval_mask.sum(0).astype(int), flush=True)
    prop_mean = np.zeros(4, np.float32)
    prop_std = np.zeros(4, np.float32)
    for j in range(4):
        v = labels[train_sup[:, j], j]
        prop_mean[j] = v.mean()
        prop_std[j] = v.std() + 1e-8

    # ---- 相似边: 染料 Jaccard kNN(用二元指纹), 溶剂余弦 kNN ----
    print('染料 kNN(Jaccard) ...', flush=True)
    dye_nb, dye_w = knn_jaccard(X_dye_fp, args.k_dye)
    print('溶剂 kNN(余弦) ...', flush=True)
    solv_nb, solv_w = knn_cosine(X_solv, args.k_solv)

    # ---- 保存 ----
    row_dye = np.array(row_dye, np.int32)
    row_solv = np.array(row_solv, np.int32)
    np.savez_compressed(
        os.path.join(args.out, 'graph.npz'),
        X_dye=X_dye, X_solv=X_solv,
        dye_nb=dye_nb, dye_w=dye_w, solv_nb=solv_nb, solv_w=solv_w,
        labels=labels, obs=obs, train_sup=train_sup, eval_mask=eval_mask,
        split=split, row_dye=row_dye, row_solv=row_solv,
        prop_mean=prop_mean, prop_std=prop_std)
    meta = {'dye_smiles': dye_smiles, 'solv_smiles': solv_smiles,
            'n_invalid_rows': n_invalid, 'n_rows': n_rows,
            'props': [x[1] for x in PROPS], 'eval_frac': args.eval_frac,
            'seed': args.seed}
    with open(os.path.join(args.out, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)
    print('完成 ->', args.out, flush=True)
    print('每性质 train 观测值数:',
          obs[is_train].sum(0).astype(int), '/ train 行数 %d' % is_train.sum(), flush=True)


if __name__ == '__main__':
    main()
