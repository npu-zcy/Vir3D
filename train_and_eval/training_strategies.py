import numpy as np
import os, random, pickle
import datetime
from tqdm import tqdm
from sklearn.metrics import auc, roc_auc_score, precision_recall_curve, accuracy_score
from sklearn.model_selection import KFold
from datetime import datetime
import torch
import torch.nn as nn
from torch.utils.data import RandomSampler
import torch_geometric
from torch.optim import Adam, AdamW
from torch_geometric.loader import DataLoader
import pandas as pd
from torch.optim.lr_scheduler import StepLR
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
import copy
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.lr_scheduler import MultiStepLR
from torch_geometric.explain import GNNExplainer, Explainer, ModelConfig, ExplainerConfig

from train_and_eval.single_run import train_single, test_single

def cross_validation(args, model_class = None):
    # args
    cv_num = args.validation['cvs']
    fold_num = args.validation['folds']
    cv_train_loader_list = args.cv_train_loader_list
    cv_val_loader_list = args.cv_val_loader_list
    cv_test_loader_list = args.cv_test_loader_list

    metrics_dict = {'acc': [], 'auc': [], 'auprc': [], 'f1score': [], 'mcc': [], 'rec': [], 'precision': [], 'best_val_acc': [], 'mse':[], 'rmse':[], 'mae':[], 'r2':[]}
    
    current_time = datetime.now()
    print("当前时间:", current_time.strftime("%Y-%m-%d %H:%M:%S"))

    for cv in range(cv_num):
        cv_metrics_dict = {'acc': [], 'auc': [], 'auprc': [], 'f1score': [], 'mcc': [], 'rec': [], 'precision': [], 'best_val_acc': [], 'mse':[], 'rmse':[], 'mae':[], 'r2':[]}
        for fold in range(fold_num):
            fold_metrics_dict = {}
            # train
            best_model, fold_metrics_dict['best_val_acc'] = train_single(args, cv_train_loader_list[cv][fold], cv_val_loader_list[cv][fold], model_class=model_class, fold=fold, cv=cv, split_method='cross_validation', time_range = args.data['h3n2_time_range'], scale=args.model['scale'])
            # test
            fold_metrics_dict['acc'], fold_metrics_dict['auc'], fold_metrics_dict['auprc'], fold_metrics_dict['f1score'], fold_metrics_dict['mcc'], fold_metrics_dict['rec'], fold_metrics_dict['precision'], fold_metrics_dict['mse'], fold_metrics_dict['rmse'], fold_metrics_dict['mae'], fold_metrics_dict['r2']  = test_single(cv_test_loader_list[cv][fold], best_model, device = f"cuda:{args.experiment['gpu']}", args=args)
            print(f"fold:{fold}; cv:{cv}")
            for metric in cv_metrics_dict.keys():
                cv_metrics_dict[metric].append(fold_metrics_dict[metric])
                print(f'{metric}:{fold_metrics_dict[metric]}')

        for metric in metrics_dict.keys():
            metrics_dict[metric].extend(cv_metrics_dict[metric])
            # TODO：看看一次五折交叉验证的结果
            print("🟢 ", metric, ":", round(np.mean(metrics_dict[metric]), 3))
            print("🟩 ", metric, "_all:", [round(metric_single, 3)  for metric_single in metrics_dict[metric]])
        
    print(f"✅ method:myresearch, cross-validation result: ✅")
    for metric in metrics_dict.keys():
        print(metric, ":", round(np.mean(metrics_dict[metric]), 3))
        print(metric, "_all:", [round(metric_single, 3)  for metric_single in metrics_dict[metric]])
    
    # TODO:断点，看看五折交叉验证训练是否正常
    current_time = datetime.now()
    print("当前时间:", current_time.strftime("%Y-%m-%d %H:%M:%S"))

# 回顾性测试
def backtest(args, model_class = None):
    # args
    backtest_train_loader_list = args.backtest_train_loader_list
    backtest_val_loader_list = args.backtest_val_loader_list
    backtest_test_loader_list = args.backtest_test_loader_list

    metrics_dict = {'acc': [], 'auc': [], 'auprc': [], 'f1score': [], 'mcc': [], 'rec': [], 'precision': [], 'best_val_acc': [], 'mse':[], 'rmse':[], 'mae':[], 'r2':[]}
    for cv in range(len(backtest_train_loader_list)):
        print(f"backtest cv:{cv}, test year:{args.backtest_years[cv]}")
        cv_metrics_dict = {}
        best_model, cv_metrics_dict['best_val_acc'] = train_single(args, backtest_train_loader_list[cv], backtest_val_loader_list[cv], model_class=model_class, fold=10, cv=args.backtest_years[cv]-1, split_method='backtest', time_range = args.data['h3n2_time_range'], scale=args.model['scale'])
        cv_metrics_dict['acc'], cv_metrics_dict['auc'], cv_metrics_dict['auprc'], cv_metrics_dict['f1score'], cv_metrics_dict['mcc'], cv_metrics_dict['rec'], cv_metrics_dict['precision'], cv_metrics_dict['mse'], cv_metrics_dict['rmse'], cv_metrics_dict['mae'], cv_metrics_dict['r2'] = test_single(backtest_test_loader_list[cv], best_model, device = f"cuda:{args.experiment['gpu']}", args=args)
        for metric in metrics_dict.keys():
            metrics_dict[metric].append(cv_metrics_dict[metric])
            print(metric, ":", round(np.mean(metrics_dict[metric]), 3))
            print("🟩", metric, "_all:", [round(metric_single, 3)  for metric_single in metrics_dict[metric]])

    print(f"✅ method:myresearch, backtest results: ✅")
    for i, metric in enumerate(metrics_dict.keys()):
        print(metric, ":", round(np.mean(metrics_dict[metric]), 3))
        print(metric, "_all:", [round(metric_single, 3)  for metric_single in metrics_dict[metric]])
        
    return np.mean(metrics_dict['acc'])