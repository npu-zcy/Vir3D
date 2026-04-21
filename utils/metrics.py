import random
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
import torch
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score, f1_score, matthews_corrcoef, recall_score, precision_score, mean_squared_error, mean_absolute_error, r2_score
import re
import os

def get_classify_metrics(preds, labels, pred_thres = 0.5, truth_thres = 0.5):
    pred_labels = (preds >= pred_thres).astype(int)
    labels = (labels >= truth_thres).astype(int) # 这行代码需要有，当labels是距离时，将距离转为标签

    acc = accuracy_score(labels, pred_labels)
    f1score = f1_score(labels, pred_labels)
    mcc = matthews_corrcoef(labels, pred_labels)
    rec = recall_score(labels, pred_labels)
    precision = precision_score(labels, pred_labels)
    if len(np.unique(labels)) >= 2:
        auc = roc_auc_score(labels, preds)
    else:
        auc = 0  # 或 0.5（随机猜测）
        print("Warning: Only one class in y_true, ROC AUC is undefined.")
    # auc = roc_auc_score(labels, preds)
    auprc = average_precision_score(labels, preds)

    return acc, auc, auprc, f1score, mcc, rec, precision

def get_regression_metrics(preds, labels):
    
    mse = mean_squared_error(labels, preds)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(labels, preds)
    r2 = r2_score(labels, preds)
    return mse, rmse, mae, r2