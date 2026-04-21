# python -m data.generate_features
import os
import argparse
import pickle
import torch
from tqdm import tqdm
import numpy as np
import random
import subprocess
import re
import yaml
from argparse import Namespace

from models.feature_extractor.structure_model import get_esmfold
from .data_utils import load_data
from utils.utils import get_args, get_seq_len

def get_fasta_file_for_esm(ID_seq_dict, fasta_path):
    '''
    为 esm-fold 获得输入的 fasta 文件
    '''
    with open(fasta_path, "w") as w1:
        for id in ID_seq_dict.keys():
            w1.write(f"{('>' + id).strip()}\n")
            w1.write(f"{ID_seq_dict[id].strip()}\n")


def get_features(ID_seq_dict, gpu, subtype):
    """
    esmfold提取结构特征、获得ProtTrans嵌入
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    structure_fea_folder = os.path.join(current_dir, 'features', 'Structures', subtype)

    if not os.path.exists(structure_fea_folder):
        os.makedirs(structure_fea_folder) 

    signal_esmfold = 0
    for id in ID_seq_dict.keys():
        if not os.path.exists(f'{structure_fea_folder}/{id}.tensor'):
            signal_esmfold = 1
    
    if signal_esmfold == 1:
        fasta_folder = os.path.join(current_dir, 'features', 'tmp_HA')
        os.makedirs(fasta_folder, exist_ok=True)
        fasta_path = f'{fasta_folder}/esm_HA.fasta'
        get_fasta_file_for_esm(ID_seq_dict, fasta_path)
        get_esmfold(fasta_path, ID_seq_dict, structure_fea_folder)

if __name__ =="__main__":
    args = get_args('default.yaml')

    at_seq, sr_seq, at_name, sr_name, ID_seq_dict, label, distance, at_year, sr_year = load_data(args)
    seq_len = get_seq_len(args.experiment['subtype'])
    print(f'序列长度:{seq_len}')

    get_features(ID_seq_dict, args.experiment['gpu'], args.experiment['subtype'])