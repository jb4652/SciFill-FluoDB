# -*- coding: utf-8 -*-
"""消融实验: 4 变体 x 5 种子顺序训练(与完整模型同一协议/eval mask)
用法(flame 环境, GPU):
  CUDA_VISIBLE_DEVICES=0 python ~/AC/train_ablations.py [--only no_rgcn]
输出: ~/AC/models/{impute,metrics,preds}_{变体}_s{seed}.{pt,json,npz}
"""
import argparse
import os
import subprocess
import sys

VARIANTS = [
    ('no_typeproj', ['--no_typeproj']),
    ('no_featagg', ['--no_featagg']),
    ('no_rgcn', ['--no_rgcn']),
    ('no_sim_edges', ['--no_sim_edges']),
]
SEEDS = [0, 1, 2, 3, 4]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--only', default='', help='只跑指定变体(逗号分隔)')
    p.add_argument('--seeds', default='', help='指定种子(逗号分隔), 默认 0-4')
    p.add_argument('--epochs', type=int, default=400)
    p.add_argument('--eval-every', type=int, default=5)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()

    variants = VARIANTS
    if args.only:
        keep = set(args.only.split(','))
        variants = [(t, f) for t, f in VARIANTS if t in keep]
    seeds = ([int(x) for x in args.seeds.split(',')] if args.seeds else SEEDS)

    script = os.path.join(os.path.dirname(__file__), 'train_impute.py')
    for tag, flags in variants:
        for sd in seeds:
            cmd = [sys.executable, script, '--tag', tag, '--seed', str(sd),
                   '--epochs', str(args.epochs), '--eval-every', str(args.eval_every),
                   '--device', args.device] + flags
            print('>>>', ' '.join(cmd), flush=True)
            r = subprocess.run(cmd)
            if r.returncode != 0:
                print('FAILED:', ' '.join(cmd), flush=True)
                sys.exit(1)
    print('全部消融训练完成', flush=True)


if __name__ == '__main__':
    main()
