# -*- coding: utf-8 -*-
"""
AC 实验 第 3 步：3 种子集成预测 + 只回填 train 缺失值 -> FLAME 各任务训练 CSV
用法(flame 环境): CUDA_VISIBLE_DEVICES=0 python ~/AC/fill_train.py
前提: 已跑完 seed 0/1/2 的训练(~/.AC/models/impute_s{0,1,2}.pt)
输出: ~/AC/flame_data/{abs,emi,plqy,e_log}/{train,valid,test}_{base,filled}.csv
  base   = 未补全基线(每任务只含观测行, 与 FLAME 官方数据格式一致)
  filled = train 含全部行(观测+补全), valid/test 与 base 完全相同
另存 ~/AC/graph/fill_std.npz(每格 3 种子标准差, 供后续筛选/加权实验)
"""
import argparse
import csv
import os
import pickle

import numpy as np
import torch

from train_impute import Imputer

PROPS = [('absorption/nm', 'abs'), ('emission/nm', 'emi'),
         ('plqy', 'plqy'), ('e/m-1cm-1', 'e_log')]
SEEDS = [0, 1, 2]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--graph', default=os.path.expanduser('~/AC/graph/graph.npz'))
    p.add_argument('--meta', default=os.path.expanduser('~/AC/graph/meta.pkl'))
    p.add_argument('--data', default=os.path.expanduser(
        '~/FLAME-main/FLAME/dataprocess/FluoDB.csv'))
    p.add_argument('--models', default=os.path.expanduser('~/AC/models'))
    p.add_argument('--out', default=os.path.expanduser('~/AC/flame_data'))
    p.add_argument('--hidden', type=int, default=192)
    p.add_argument('--nlayers', type=int, default=3)
    p.add_argument('--nhead', type=int, default=4)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    return p.parse_args()


def main():
    args = parse_args()
    dev = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print('设备:', dev, flush=True)

    g = np.load(args.graph)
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

    # ---- 3 种子集成预测全表 ----
    preds = []
    for sd in args.seeds:
        ckpt = os.path.join(args.models, 'impute_s%d.pt' % sd)
        assert os.path.exists(ckpt), '缺少模型: ' + ckpt
        model = Imputer(X_dye.shape[1], X_solv.shape[1],
                        args.hidden, args.nlayers, args.nhead).to(dev)
        model.load_state_dict(torch.load(ckpt, map_location=dev))
        model.eval()
        P = []
        with torch.no_grad():
            for i in range(0, n_rows, 8192):
                rows = np.arange(i, min(i + 8192, n_rows))
                P.append(model(Xd, Xs, rd[rows], rs[rows],
                               nb_d, w_d, nb_s, w_s).cpu().numpy())
        preds.append(np.concatenate(P) * pstd + pmean)
        print('seed %d 预测完成' % sd, flush=True)
    P = np.stack(preds)                       # (3, n_rows, 4)
    Pmean = P.mean(0)
    Pstd = P.std(0)
    # 物理约束: plqy 夹到 [0,1], abs/emi 非负
    Pmean[:, 2] = np.clip(Pmean[:, 2], 0.0, 1.0)
    Pmean[:, 0] = np.clip(Pmean[:, 0], 0.0, None)
    Pmean[:, 1] = np.clip(Pmean[:, 1], 0.0, None)

    # ---- 只回填 train 缺失格 ----
    is_train = split == 0
    filled = labels.copy()
    fill_mask = is_train[:, None] & ~obs
    filled[fill_mask] = Pmean[fill_mask]
    print('回填格数(每性质):', fill_mask.sum(0).astype(int), flush=True)
    np.savez_compressed(os.path.join(os.path.dirname(args.graph), 'fill_std.npz'),
                        fill_mask=fill_mask, fill_std=Pstd)

    # ---- 行 SMILES(与建图顺序一致, 无效行数此前为 0) ----
    with open(args.data, encoding='utf-8-sig') as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == n_rows
    row_smi = [r['smiles'] for r in csv_rows]
    row_solv = [r['solvent'] for r in csv_rows]

    # ---- 写 CSV ----
    for j, (src_col, task) in enumerate(PROPS):
        d = os.path.join(args.out, task)
        os.makedirs(d, exist_ok=True)
        for name, lbl in [('base', labels), ('filled', filled)]:
            for sp, split_name in [(0, 'train'), (1, 'valid'), (2, 'test')]:
                if name == 'filled' and split_name == 'train':
                    use = (split == sp)          # 全部 train 行(观测+补全)
                else:
                    use = (split == sp) & obs[:, j]
                path = os.path.join(d, '%s_%s.csv' % (split_name, name))
                with open(path, 'w', newline='') as f:
                    w = csv.writer(f)
                    w.writerow(['smiles', 'solvent', task])
                    for i in np.where(use)[0]:
                        w.writerow([row_smi[i], row_solv[i], '%.6f' % lbl[i, j]])
                print('%-12s %-5s %-6s %d 行' % (task, split_name, name, int(use.sum())),
                      flush=True)
    print('完成 ->', args.out, flush=True)


if __name__ == '__main__':
    main()
