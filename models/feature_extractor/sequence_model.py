import torch
from transformers import T5EncoderModel, T5Tokenizer
from tqdm import tqdm
import gc
import os
import multiprocessing
import re
import pandas as pd
import numpy as np
import subprocess

"""
    获得esm-2嵌入:https://github.com/facebookresearch/esm?tab=readme-ov-file#esmfold
"""
# python -m models.feature_extractor.sequence_model
def get_esm_2(ID_seq_dict, output_path, model):
    # 1. 获得fasta文件
    os.makedirs(output_path, exist_ok=True)
    with open(f'{output_path}/tmp_fasta.fasta', 'w') as f:
        for ID, seq in ID_seq_dict.items():
            f.write(f">{ID}\n")
            f.write(f"{seq}\n")

    # 2. 获得嵌入
    command = f'esm-extract {model} {output_path}/tmp_fasta.fasta {output_path} --repr_layers -1 --include per_tok'
    print(command)
    subprocess.run(command, shell=True)

    # 3. 将嵌入放到tensor文件中
    for ID, seq in ID_seq_dict.items():
        data = torch.load(f'{output_path}/{ID}.pt')
        torch.save(data['representations'].get(36), f'{output_path}/{data["label"]}.tensor')

