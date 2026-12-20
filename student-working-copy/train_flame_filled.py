# -*- coding: utf-8 -*-
"""
AC 实验 第 4 步：base(未补全) vs filled(补全后) 分别重训 FLAME(FLSF) 4 任务 + 测试集预测
用法(flame 环境, GPU 0):
  PYTHONPATH=~/FLAME-main CUDA_VISIBLE_DEVICES=0 nohup python ~/AC/train_flame_filled.py > ~/AC/flame_train.log 2>&1 &
输出:
  ~/AC/flame_model/{base,filled}/{abs,emi,plqy,e_log}/        模型(50 epochs, 官方协议)
  ~/AC/flame_preds/{base,filled}/{abs,emi,plqy,e_log}_test.csv 测试集预测
"""
from experiment_paths import flame_path, results_path
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, flame_path())
from FLAME import flsf_train, flsf_predict  # noqa: E402
from FLAME.flsf.args import TrainArgs  # noqa: E402
from FLAME.train.flsf.cross_validate import cross_validate  # noqa: E402
from FLAME.train.flsf.run_training import run_training  # noqa: E402

TASKS = ['abs', 'emi', 'plqy', 'e_log']
BASE = results_path('flame_data')
MODEL = results_path('flame_model')
PREDS = results_path('flame_preds')

parser = argparse.ArgumentParser()
parser.add_argument('--epochs', type=int, default=50)
parser.add_argument('--cpu-smoke', action='store_true', help='Use a smaller CPU model for a pipeline check')
parser.add_argument('--tasks', nargs='+', choices=TASKS, default=TASKS)
args = parser.parse_args()

# FLAME stores argparse and NumPy scaler metadata with its tensor weights.
checkpoint_types = [
    argparse.Namespace, np.ndarray, np.dtype, np.core.multiarray._reconstruct,
    type(np.dtype('float32')), type(np.dtype('float64')),
]

for variant in ['base', 'filled']:
    for task in args.tasks:
        model_path = os.path.join(MODEL, variant, task)
        train_csv = os.path.join(BASE, task, 'train_%s.csv' % variant)
        valid_csv = os.path.join(BASE, task, 'valid_%s.csv' % variant)
        test_csv = os.path.join(BASE, task, 'test_%s.csv' % variant)
        print('=' * 90, flush=True)
        print('训练 %s/%s: train=%s' % (variant, task, train_csv), flush=True)
        if not any(Path(model_path).rglob('model.pt')):
            if args.cpu_smoke:
                train_args = [
                    '--data_path', train_csv, '--separate_val_path', valid_csv,
                    '--dataset_type', 'regression', '--metric', 'mae',
                    '--save_dir', model_path, '--number_of_molecules', '2',
                    '--bond_fast_attention', '--atom_attention', '--normalize_matrices',
                    '--no_features_scaling', '--epochs', str(args.epochs),
                    '--no_cuda', '--num_workers', '0', '--hidden_size', '128',
                    '--depth', '2', '--warmup_epochs', '0',
                ]
                with torch.serialization.safe_globals(checkpoint_types):
                    cross_validate(args=TrainArgs().parse_args(train_args), train_func=run_training)
            else:
                flsf_train(model_path, train_csv, valid_csv, test_csv, args.epochs)
        else:
            print('模型已存在, 跳过训练', flush=True)
        out = os.path.join(PREDS, variant, '%s_test.csv' % task)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if not os.path.exists(out):
            if args.cpu_smoke:
                with torch.serialization.safe_globals(checkpoint_types):
                    flsf_predict(model_path, out, test_csv)
            else:
                flsf_predict(model_path, out, test_csv)
            print('测试预测 ->', out, flush=True)
        else:
            print('测试预测已存在, 跳过', flush=True)
print('全部完成', flush=True)
