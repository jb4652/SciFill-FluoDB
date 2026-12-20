# -*- coding: utf-8 -*-
"""
AC 实验 第 11 步：经典插补基线(knn/mice/mf)的下游 FLSF 重训 + 测试集预测
前提: 已跑 baseline_impute.py 生成 train_{knn,mice,mf}.csv
用法(flame 环境, GPU 0):
  PYTHONPATH=~/FLAME-main CUDA_VISIBLE_DEVICES=0 nohup python ~/AC/train_flame_variants.py > ~/AC/flame_variants.log 2>&1 &
输出: ~/AC/flame_model/{knn,mice,mf}/{task}/, ~/AC/flame_preds/{knn,mice,mf}/{task}_test.csv
"""
import os
import sys

sys.path.insert(0, os.path.expanduser('~/FLAME-main'))
from FLAME import flsf_train, flsf_predict  # noqa: E402

TASKS = ['abs', 'emi', 'plqy', 'e_log']
VARIANTS = ['filled', 'knn', 'mice', 'mf', 'auto', 'auto_k10', 'achen', 'gnn']
EPOCHS = 50
BASE = os.path.expanduser('~/AC/flame_data')
MODEL = os.path.expanduser('~/AC/flame_model')
PREDS = os.path.expanduser('~/AC/flame_preds')

for variant in VARIANTS:
    for task in TASKS:
        model_path = os.path.join(MODEL, variant, task)
        train_csv = os.path.join(BASE, task, 'train_%s.csv' % variant)
        if not os.path.exists(train_csv):
            print('train CSV 缺失, 跳过 %s/%s' % (variant, task), flush=True)
            continue
        valid_csv = os.path.join(BASE, task, 'valid_base.csv')
        test_csv = os.path.join(BASE, task, 'test_base.csv')
        print('=' * 90, flush=True)
        print('训练 %s/%s: train=%s' % (variant, task, train_csv), flush=True)
        if not os.path.exists(model_path):
            flsf_train(model_path, train_csv, valid_csv, test_csv, EPOCHS)
        else:
            print('模型已存在, 跳过训练', flush=True)
        out = os.path.join(PREDS, variant, '%s_test.csv' % task)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if not os.path.exists(out):
            flsf_predict(model_path, out, test_csv)
            print('测试预测 ->', out, flush=True)
        else:
            print('测试预测已存在, 跳过', flush=True)
print('全部完成', flush=True)
