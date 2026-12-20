# -*- coding: utf-8 -*-
"""
AC 实验 第 4 步：base(未补全) vs filled(补全后) 分别重训 FLAME(FLSF) 4 任务 + 测试集预测
用法(flame 环境, GPU 0):
  PYTHONPATH=~/FLAME-main CUDA_VISIBLE_DEVICES=0 nohup python ~/AC/train_flame_filled.py > ~/AC/flame_train.log 2>&1 &
输出:
  ~/AC/flame_model/{base,filled}/{abs,emi,plqy,e_log}/        模型(50 epochs, 官方协议)
  ~/AC/flame_preds/{base,filled}/{abs,emi,plqy,e_log}_test.csv 测试集预测
"""
import os
import sys

sys.path.insert(0, os.path.expanduser('~/FLAME-main'))
from FLAME import flsf_train, flsf_predict  # noqa: E402

TASKS = ['abs', 'emi', 'plqy', 'e_log']
EPOCHS = 50
BASE = os.path.expanduser('~/AC/flame_data')
MODEL = os.path.expanduser('~/AC/flame_model')
PREDS = os.path.expanduser('~/AC/flame_preds')

for variant in ['base', 'filled']:
    for task in TASKS:
        model_path = os.path.join(MODEL, variant, task)
        train_csv = os.path.join(BASE, task, 'train_%s.csv' % variant)
        valid_csv = os.path.join(BASE, task, 'valid_%s.csv' % variant)
        test_csv = os.path.join(BASE, task, 'test_%s.csv' % variant)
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
