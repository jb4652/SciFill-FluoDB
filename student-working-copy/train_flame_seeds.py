# -*- coding: utf-8 -*-
"""
AC 实验 第 15 步：多种子下游统计确认
变体: base/filled/auto/auto_k10/knn/mice/mf x 4 任务 x 种子 0/1/2
  - s0 复用现有训练(flame_model/{v}/{task}, seed 默认 0), 只补训 s1/s2
用法(flame 环境, GPU 0):
  PYTHONPATH=~/FLAME-main CUDA_VISIBLE_DEVICES=0 nohup python ~/AC/train_flame_seeds.py > ~/AC/flame_seeds.log 2>&1 &
输出: ~/AC/flame_model/{v}/{task}/s{s}/, ~/AC/flame_preds/{v}/{task}_test_s{s}.csv
"""
import argparse
import glob
import os
import shutil
import sys

sys.path.insert(0, os.path.expanduser('~/FLAME-main'))
from FLAME.train.flsf.cross_validate import cross_validate  # noqa: E402
from FLAME.train.flsf.run_training import run_training  # noqa: E402
from FLAME.flsf.args import TrainArgs  # noqa: E402
from FLAME import flsf_predict  # noqa: E402

TASKS = ['abs', 'emi', 'plqy', 'e_log']
VARIANTS = ['base', 'filled', 'auto', 'auto_k10', 'knn', 'mice', 'mf',
            'knn_own', 'mice_own', 'mf_own', 'achen', 'gnn']
EPOCHS = 50
BASE = os.path.expanduser('~/AC/flame_data')
MODEL = os.path.expanduser('~/AC/flame_model')
PREDS = os.path.expanduser('~/AC/flame_preds')


def train_with_seed(model_path, train_csv, valid_csv, test_csv, sd):
    train_args = ['--data_path', train_csv, '--dataset_type', 'regression',
                  '--separate_val_path', valid_csv, '--metric', 'mae',
                  '--save_dir', model_path, '--bond_fast_attention', '--atom_attention',
                  '--ensemble_size', '1',
                  '--normalize_matrices', '--no_features_scaling', '--epochs', str(EPOCHS),
                  '--number_of_molecules', '2',
                  '--seed', str(sd), '--pytorch_seed', str(sd)]
    cross_validate(args=TrainArgs().parse_args(train_args), train_func=run_training)


def has_checkpoint(path):
    return bool(glob.glob(os.path.join(path, '**', '*.pt'), recursive=True))


def count_rows(path):
    try:
        with open(path) as f:
            return sum(1 for _ in f)
    except Exception:
        return -1


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--variants', default=None,
                   help='逗号分隔变体列表(默认全部, 已训练/已预测的自动跳过)')
    return p.parse_args()


args = parse_args()
if args.variants:
    VARIANTS = [v.strip() for v in args.variants.split(',')]

for variant in VARIANTS:
    for task in TASKS:
        train_csv = os.path.join(BASE, task, 'train_%s.csv' % variant)
        if not os.path.exists(train_csv):
            print('train CSV 缺失, 跳过 %s/%s' % (variant, task), flush=True)
            continue
        valid_csv = os.path.join(BASE, task, 'valid_base.csv')
        test_csv = os.path.join(BASE, task, 'test_base.csv')
        n_test = count_rows(test_csv)
        # s0 产物已存在 -> 只补训 s1/s2; 否则(新变体)训 s0/s1/s2
        s0_out = os.path.join(PREDS, variant, '%s_test.csv' % task)
        seeds = [1, 2] if os.path.exists(s0_out) else [0, 1, 2]
        for sd in seeds:
            model_path = os.path.join(MODEL, variant, task, 's%d' % sd)
            print('=' * 90, flush=True)
            print('训练 %s/%s/s%d: train=%s' % (variant, task, sd, train_csv), flush=True)
            if has_checkpoint(model_path):
                print('checkpoint 已存在, 跳过训练', flush=True)
            else:
                if os.path.exists(model_path):
                    print('残目录无 checkpoint, 清除后重训', flush=True)
                    shutil.rmtree(model_path)
                train_with_seed(model_path, train_csv, valid_csv, test_csv, sd)
            out = os.path.join(PREDS, variant,
                               '%s_test.csv' % task if sd == 0 else
                               '%s_test_s%d.csv' % (task, sd))
            os.makedirs(os.path.dirname(out), exist_ok=True)
            if count_rows(out) != n_test:
                flsf_predict(model_path, out, test_csv)
                print('测试预测 ->', out, flush=True)
            else:
                print('测试预测已存在, 跳过', flush=True)
print('全部完成', flush=True)
