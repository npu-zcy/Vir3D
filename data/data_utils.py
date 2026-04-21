import random
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
import torch
import re
import os
import numpy as np
import torch
import torch.utils.data as data
import torch.nn.functional as F
import torch_geometric
import re
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
from sklearn.model_selection import train_test_split
import sys
import os 
from sklearn.preprocessing import MinMaxScaler
from utils import *
from torch_geometric.data import Batch
import matplotlib.pyplot as plt
from collections import Counter
from itertools import product
from collections import defaultdict
from utils.utils import Seed_everything
from utils.utils import get_important_sites, letter_to_num, get_gly_sites
from models.feature_extractor.sequence_model import get_esm_2
# 尺度缩放函数
def custom_mean(x):
    return np.mean(x)

def custom_std(x):
    return np.std(x)

def custom_max(x):
    return np.max(x)

def custom_min(x):
    return np.min(x)

def get_file_by_subtype(subtype, data_dir, time_range):
    filenames = {
        'H3N2_full': (["H3_demo_HA.csv"], ["H3_demo_HI.csv"]),
        'H5N1_full':   (["H5_NHT_HA.csv"], ["H5_NHT_HI.csv"]),
        'H3N2_68-03': (["H3_demo_HA.csv"], ["H3_demo_HI.csv"]),
        'H3N2_03-24': (["H3_demo_HA.csv"], ["H3_demo_HI.csv"]),
    }
    subtype = f'{subtype}_{time_range}'
    ha_files, hi_files = filenames.get(subtype, ([], []))
    return ([os.path.join(data_dir, "dataset", 'NAD', f) for f in ha_files],
            [os.path.join(data_dir, "dataset", 'NAD', f) for f in hi_files])

def load_data(args, get_all_info = False, get_raw_name = False, normalization = True, filter_by_loc = None, filter_by_year_gap = None):
    subtype = args.experiment['subtype']
    time_range = args.data['h3n2_time_range']
    HA_files = [args.experiment['HA_path']]
    HI_files = [args.experiment['HI_path']]

    # 获取或设置默认的缩放参数
    custom_mean = args.training['optimizer']['custom_mean']
    custom_std = args.training['optimizer']['custom_std']

    # load files
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, "raw")
    if HA_files[0] is None or HI_files[0] is None:
        print('use demo files')
        HA_files, HI_files = get_file_by_subtype(subtype, data_dir, time_range)
    HA_all = [pd.read_csv(f) for f in HA_files]
    HI_all = [pd.read_csv(f) for f in HI_files]
    
    bad_char_re = re.compile('[BJZX]') # fuzzy amino acid
    clean = lambda s: re.sub(r"[>/]", "", str(s))
    
    # results
    results = []
    ID_seq_dict = {}
    for HA, HI in zip(HA_all, HI_all):
        # exclude fuzzy amino acid
        HA = HA[HA['seq'].astype(str).apply(lambda x: not bad_char_re.search(x))]
        HI.rename(columns={'class': 'label'}, inplace=True)
        HA_dict = {
            row.index: {
                'seq': row.seq,
                'year': row.year,
                'location': row.location,
                'clean_name': clean(row.name),
                'name': row.name
            }
            for row in HA.itertuples(index=False)
        }

        for row in HI.itertuples(index=False):
            at_index, sr_index = row.at_index, row.sr_index
            if at_index in HA_dict and sr_index in HA_dict:
                at_data = HA_dict[at_index]
                sr_data = HA_dict[sr_index]
                ID_seq_dict.setdefault(at_data['clean_name'], at_data['seq'])
                ID_seq_dict.setdefault(sr_data['clean_name'], sr_data['seq'])

                
                if filter_by_year_gap is not None:
                    if not (abs(at_data['year'] - sr_data['year']) <= filter_by_year_gap and (at_data['year'] >= sr_data['year'])):
                        continue
                        
                results.append((
                    at_data['seq'], sr_data['seq'], 
                    at_data['clean_name'], sr_data['clean_name'],
                    row.label, row.distance,
                    at_data['year'], sr_data['year'],
                    at_data['location'], sr_data['location'],
                    at_data['name'], sr_data['name']
                ))
    (at_seq, sr_seq, 
     at_name, sr_name, 
     label, distance, 
     at_year, sr_year, at_loc, sr_loc, at_raw_name, sr_raw_name) = zip(*results) if results else ([], [], [], [], [], [], [], [])
    # print(len(set(list(at_loc) + list(sr_loc))))
    if get_all_info:
        return (
        list(at_seq), list(sr_seq), list(at_name), list(sr_name), ID_seq_dict, 
        list(label), list(distance),
        list(at_year), list(sr_year), list(at_loc), list(sr_loc))
    if get_raw_name:
        return (
        list(at_seq), list(sr_seq), list(at_name), list(sr_name), ID_seq_dict, 
        list(label), list(distance),
        list(at_year), list(sr_year), list(at_raw_name), list(sr_raw_name))
    if normalization:
        distance = np.array(distance, dtype=float)
        distance_scaled = (distance - custom_mean) / custom_std
        return (
        list(at_seq), list(sr_seq), list(at_name), list(sr_name), ID_seq_dict, 
        list(label), list(distance_scaled),
        list(at_year), list(sr_year)
        )
    return (
        list(at_seq), list(sr_seq), list(at_name), list(sr_name), ID_seq_dict, 
        list(label), list(distance),
        list(at_year), list(sr_year)
    )

def load_feature(subtype, name_seq, Xs, seq_features, gly_sites = {}, seq_encode_methods = None):
    # load X and protTrans and seq feature
    current_dir = os.path.dirname(os.path.abspath(__file__))
    structure_fea_folder = os.path.join(current_dir, 'features', 'Structures', subtype)

    for virus_name in name_seq.keys():
        X = torch.load(f'{structure_fea_folder}/{virus_name}.tensor')
        seq_feature = torch.tensor([letter_to_num[aa] for aa in name_seq[virus_name]], dtype=torch.long)
        
        # gap位置置全0
        # 获取 gap 掩码 (bool 类型)
        gap_mask = seq_feature == letter_to_num['-']
        non_gap_indices = torch.where(~gap_mask)[0]
        X_filled = torch.zeros((len(seq_feature), 5, 3), dtype=X.dtype, device=X.device)
        X_filled[non_gap_indices] = X

        Xs[virus_name] = X_filled
        seq_features[virus_name] = seq_feature
        gly_sites[virus_name] = get_gly_sites(seq_feature)
    
    return Xs, seq_features, gly_sites

# 加载交叉验证数据
def get_cv_dataloader(args, cv_ha_coverage_ratio = 1, cv_instance_ratio = 1, seq_encode_methods = None):
    # 加载并统计数据
    subtype = args.experiment['subtype']
    at_seq, sr_seq, at_name, sr_name, name_seq, label, distance, at_year, sr_year = load_data(args)
    distance_np = np.array(distance)
    print(f"正样本个数:{np.sum(distance_np >= 2.0)}；负样本个数:{np.sum(distance_np < 2.0)}")

    # load X and seq feature
    if seq_encode_methods is None:
        Xs, seq_features, gly_sites = load_feature(subtype, name_seq, {}, {})
    else:
        aa_features, seq_features, gly_sites = load_feature(subtype, name_seq, {}, {}, seq_encode_methods=seq_encode_methods)

    batch_size = args.training['batch_size']['cross_val']
    cv_num = args.validation['cvs']
    fold_num = args.validation['folds']
    
    # 构建交叉验证数据集
    radius = args.model['radius']
    train_loader_list = [[] for _ in range(cv_num)]
    val_loader_list = [[] for _ in range(cv_num)]
    test_loader_list = [[] for _ in range(cv_num)]

    for cv in range(0, cv_num):
        kf = KFold(n_splits=fold_num, random_state=cv, shuffle=True)
        for fold, (train_val_idx, test_idx) in enumerate(kf.split(range(len(distance)))):
            train_idx, val_idx, _, _ = train_test_split(train_val_idx, train_val_idx, test_size=1/(fold_num - 1), random_state=cv)
            train_at_name = [at_name[i] for i in train_idx]
            train_sr_name = [sr_name[i] for i in train_idx]
            train_label = [distance[i] for i in train_idx]
            
            if seq_encode_methods is None:
                train_dataset = ProteinGraphDataset(train_at_name, train_sr_name, name_seq, train_label, Xs, seq_features, gly_sites, get_important_sites(subtype), radius=radius)
            train_dataloader = DataLoader(train_dataset, batch_size = batch_size, shuffle=False, drop_last=False, prefetch_factor=2, collate_fn=collate_fn, pin_memory=True, num_workers=args.system['num_workers'])
            train_loader_list[cv].append(train_dataloader)
            
            val_at_name = [at_name[i] for i in val_idx]
            val_sr_name = [sr_name[i] for i in val_idx]
            val_label = [distance[i] for i in val_idx]
            if seq_encode_methods is None:
                val_dataset = ProteinGraphDataset(val_at_name, val_sr_name, name_seq, val_label, Xs, seq_features, gly_sites, get_important_sites(subtype), radius=radius)
            val_dataloader = DataLoader(val_dataset, batch_size = batch_size, shuffle=False, drop_last=False, prefetch_factor=2, collate_fn=collate_fn, pin_memory=True, num_workers=args.system['num_workers'])
            val_loader_list[cv].append(val_dataloader)

            test_at_name = [at_name[i] for i in test_idx]
            test_sr_name = [sr_name[i] for i in test_idx]
            test_label = [distance[i] for i in test_idx]
            if seq_encode_methods is None:
                test_dataset = ProteinGraphDataset(test_at_name, test_sr_name, name_seq, test_label, Xs, seq_features, gly_sites, get_important_sites(subtype), radius=radius)
            test_dataloader = DataLoader(test_dataset, batch_size = batch_size, shuffle=False, drop_last=False, prefetch_factor=2, collate_fn=collate_fn, pin_memory=True, num_workers=args.system['num_workers'])
            test_loader_list[cv].append(test_dataloader)
            
    return train_loader_list, val_loader_list, test_loader_list

# 加载回顾性测试数据
def get_backtest_dataloader(args, backtest_ha_coverage_ratio = 1, backtest_instance_ratio = 1):
    subtype = args.experiment['subtype']
    at_seq, sr_seq, at_name, sr_name, name_seq, label, distance, at_year, sr_year = load_data(args)
    distance_np = np.array(distance)
    print(f"正样本个数:{np.sum(distance_np >= 2.0)}；负样本个数:{np.sum(distance_np < 2.0)}")

    # load X and protTrans and seq feature
    Xs, seq_features, gly_sites = load_feature(subtype, name_seq, {}, {})
    # 加载回顾性测试数据
    backtest_train_loader_list, backtest_val_loader_list, backtest_test_loader_list, test_year_list = load_backtest_data(at_name, sr_name, distance, name_seq, at_year, sr_year, Xs, seq_features, gly_sites, subtype, radius = args.model['radius'], batch_size = args.training['batch_size']['backtest'], train_year_num = args.validation['backtest_window']['train'], val_year_num = args.validation['backtest_window']['val'], test_year_num = args.validation['backtest_window']['test'], backtest_ha_coverage_ratio = backtest_ha_coverage_ratio, backtest_instance_ratio = backtest_instance_ratio)
    # 绘制回顾性测试统计图
    test_years = plot_backtest_sample_distribution(at_year, sr_year, backtest_train_loader_list, backtest_val_loader_list, backtest_test_loader_list, subtype, train_year_num = args.validation['backtest_window']['train'], val_year_num = args.validation['backtest_window']['val'], test_year_num = args.validation['backtest_window']['test'], time_range = args.data['h3n2_time_range'])
    return backtest_train_loader_list, backtest_val_loader_list, backtest_test_loader_list, test_year_list

# 
def load_backtest_data(at_name, sr_name, label, name_seq, at_year, sr_year, Xs, seq_features, gly_sites, subtype, radius, batch_size = 16, train_year_num = 24, val_year_num = 2, test_year_num = 2, backtest_ha_coverage_ratio = 1, backtest_instance_ratio = 1):   
    year_list = sorted(list(set(at_year)))
    print("year_list:", year_list)
    cv_num = len(year_list) - train_year_num - test_year_num + 1
    train_loader_list = []
    val_loader_list = []
    test_loader_list = []

    for cv in range(cv_num):
        # train_year_list = year_list[cv:cv+train_year_num]
        # 累积过去所有的年份用于训练
        train_year_list = year_list[0:cv + train_year_num]
        # val_year_list = year_list[cv+train_year_num:cv+train_year_num+val_year_num]
        test_year_list = year_list[cv+train_year_num:cv+train_year_num+test_year_num]
        test_start_year = year_list[cv + train_year_num]

        train_idx = [idx for idx, year in enumerate(at_year) if year in train_year_list and sr_year[idx] < test_start_year]
        # if subtype == 'H5N1':
        #     val_idx = train_idx
        # else:
        if len(train_idx) <= 1:
            print('训练集样本数不超过1')
            val_idx = train_idx
        else:
            train_idx, val_idx = train_test_split(train_idx, test_size=0.2, random_state=42)
        # val_idx = [idx for idx, year in enumerate(pair_year_large) if year in val_year_list]
        test_idx = [idx for idx, year in enumerate(at_year) if year in test_year_list and sr_year[idx] < test_start_year]

        train_at_name = [at_name[i] for i in train_idx]
        train_sr_name = [sr_name[i] for i in train_idx]
        train_label = [label[i] for i in train_idx]


        train_dataset = ProteinGraphDataset(train_at_name, train_sr_name, name_seq, train_label, Xs, seq_features, gly_sites, get_important_sites(subtype), radius=radius)
        train_dataloader = DataLoader(train_dataset, batch_size = batch_size, shuffle=False, drop_last=False, prefetch_factor=2, collate_fn=collate_fn, num_workers=8)
        train_loader_list.append(train_dataloader)

        val_at_name = [at_name[i] for i in val_idx]
        val_sr_name = [sr_name[i] for i in val_idx]
        val_label = [label[i] for i in val_idx]
        val_dataset = ProteinGraphDataset(val_at_name, val_sr_name, name_seq, val_label, Xs, seq_features, gly_sites, get_important_sites(subtype), radius=radius)
        val_dataloader = DataLoader(val_dataset, batch_size = batch_size, shuffle=False, drop_last=False, prefetch_factor=2, collate_fn=collate_fn, num_workers=8)
        val_loader_list.append(val_dataloader)

        test_at_name = [at_name[i] for i in test_idx]
        test_sr_name = [sr_name[i] for i in test_idx]
        test_label = [label[i] for i in test_idx]
        test_dataset = ProteinGraphDataset(test_at_name, test_sr_name, name_seq, test_label, Xs, seq_features, gly_sites, get_important_sites(subtype), radius=radius)
        test_dataloader = DataLoader(test_dataset, batch_size = batch_size, shuffle=False, drop_last=False, prefetch_factor=2, collate_fn=collate_fn, num_workers=8)
        test_loader_list.append(test_dataloader)
        # print(f"训练集+验证集大小{len(train_at_name)+len(val_at_name)}, 测试集大小{len(test_at_name)}")
    return train_loader_list, val_loader_list, test_loader_list, year_list[train_year_num:]

def plot_backtest_sample_distribution(at_year, sr_year, train_loader_list, val_loader_list, test_loader_list, subtype, train_year_num = 24, val_year_num = 2, test_year_num = 2, time_range = 'full'):
    year_list = sorted(list(set(at_year)))
    cv_num = len(year_list) - train_year_num - test_year_num + 1

    test_years = []
    test_sizes = []
    train_sizes = []
    train_and_val_sizes = []
    train_distances = [[] for i in range(cv_num)]
    test_distances = [[] for i in range(cv_num)]

    for cv in range(cv_num):
        # 获取测试年份（从 year_list 中推算）
        test_year = year_list[cv + train_year_num]
        if test_year != test_year + test_year_num - 1:
            test_year_str = "-".join([str(test_year), str(test_year + test_year_num - 1)])  # 两个年份拼接作为标签
        else:
            test_year_str = str(test_year)  # 
        test_years.append(test_year_str)

        # 获得各个数据集的大小
        test_loader = test_loader_list[cv]
        test_size = sum([len(y) for _, _, y in test_loader])
        test_sizes.append(test_size)

        train_loader = train_loader_list[cv]
        train_size = sum([len(y) for _, _, y in train_loader])
        val_size = sum([len(y) for _, _, y in val_loader_list[cv]])
        train_sizes.append(train_size)
        if train_size <= 1:
            train_and_val_sizes.append(train_size)
        else:
            train_and_val_sizes.append(train_size + val_size)

        # 计算训练集、验证集和测试集中的距离
        for _, _, distance in train_loader:
            train_distances[cv].append(distance.cpu().numpy())
        for _, _, distance in val_loader_list[cv]:
            train_distances[cv].append(distance.cpu().numpy())
        for _, _, distance in test_loader:
            test_distances[cv].append(distance.cpu().numpy())

    train_distances = [np.concatenate(dist) for dist in train_distances if len(dist)>0]
    test_distances = [np.concatenate(dist) for dist in test_distances if len(dist)>0]

    # 1.绘制数据量统计图
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['mathtext.fontset'] = 'stix' 
    if subtype == 'H3N2':
        plt.figure(figsize=(30, 17))
    else:
        plt.figure(figsize=(16, 16.5))
    # 绘制训练集样本数图
    plt.subplot(2, 1, 1)
    plt.title("Train", fontsize = 35)
    bars = plt.bar(test_years, train_and_val_sizes, color='#A6C3DD')
    plt.margins(x=0.01) # 两边的边缘margin
    # plt.title("Training and Validation Set Sample Size per Test Year")
    # plt.xlabel("Test Years")
    plt.ylabel("Number of Samples", fontsize = 30)
    # plt.xticks(rotation=90)
    plt.xticks([])
    plt.yticks(fontsize=30)
    for bar, size in zip(bars, train_and_val_sizes):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(size), 
                 ha='center', va='bottom', fontsize=24)

    # 绘制测试集样本数图
    plt.subplot(2, 1, 2)
    plt.title("Test", fontsize = 35)
    bars = plt.bar(test_years, test_sizes, color='#C9C9C9')
    plt.margins(x=0.01) # 两边的边缘margin
    # plt.title("Test Set Sample Size per Test Year")
    # plt.xlabel("Test Years")
    plt.ylabel("Number of Samples", fontsize = 30)
    plt.xticks(rotation=90, fontsize=30)
    plt.yticks(fontsize=30)
    # 在柱子上加数值
    for bar, size in zip(bars, test_sizes):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(size), 
                 ha='center', va='bottom', fontsize=24)

    plt.tight_layout()
    current_dir = os.path.dirname(os.path.abspath(__file__))
    save_folder = os.path.join(current_dir, '..', 'outputs', 'imgs', 'backtest_data_statistic')
    os.makedirs(save_folder, exist_ok=True)
    plt.savefig(f"{save_folder}/{subtype}_{time_range}.png")
    plt.savefig(f"{save_folder}/{subtype}_{time_range}.pdf")

    # 2. 绘制箱线图：训练集和验证集
    colors = [
    'lightgreen', 'lightblue', 'lightcoral', 'lightpink', 'lightskyblue', 'lightyellow', 
    'lightseagreen', 'lightsteelblue', 'lightgray', 'lightgoldenrodyellow', 'lightcyan', 
    'lavender', 'beige', 'mistyrose', 'peachpuff', 'honeydew', 'snow', 'aliceblue', 
    'lavenderblush', 'oldlace', 'wheat', 'floralwhite', 'seashell', 'ivory', 'cornsilk'
    ]
    plt.figure(figsize=(10, 6))
    box = plt.boxplot(train_distances, positions=range(1, cv_num + 1), widths=0.6, vert=True, patch_artist=True)
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)
    plt.title("Distribution of Distances for Training and Validation Set by Year")
    plt.xlabel("Test Years")
    plt.ylabel("Distance")
    plt.xticks(range(1, cv_num + 1), test_years, rotation=90)
    plt.tight_layout()
    plt.savefig(f"{save_folder}/{subtype}_{time_range}_train_val_distance_distribution.png")

    # 3. 绘制箱线图：测试集
    plt.figure(figsize=(10, 6))
    box = plt.boxplot(test_distances, positions=range(1, cv_num + 1), widths=0.6, vert=True, patch_artist=True)
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)
    plt.title("Distribution of Distances for Test Set by Year")
    plt.xlabel("Test Years")
    plt.ylabel("Distance")
    plt.xticks(range(1, cv_num + 1), test_years, rotation=90)
    plt.tight_layout()
    plt.savefig(f"{save_folder}/{subtype}_{time_range}_test_distance_distribution.png")
    return test_years
    
# 合并固定重要位点和糖基化位点，如果点位重合，label按照糖基化位点的定
def merge_sites_labels(gly_site, important_sites, important_labels):
    all_sites = np.concatenate([important_sites, gly_site])
    all_labels = np.concatenate([important_labels, np.ones_like(gly_site)])
    sort_idx = np.argsort(all_sites)
    sorted_sites = all_sites[sort_idx]
    sorted_labels = all_labels[sort_idx]
    unique_sites, first_indices = np.unique(sorted_sites, return_index=True)
    last_indices = np.empty_like(first_indices)
    last_indices[:-1] = first_indices[1:] - 1
    last_indices[-1] = len(sorted_sites) - 1
    final_labels = sorted_labels[last_indices]
    return unique_sites, final_labels

class ProteinGraphDataset(data.Dataset):
    """
    construct the dataset,radius = 15
    """
    def __init__(self, at_name, sr_name, name_seq, labels, Xs, seq_features, gly_sites, important_info, radius=5):
        super(ProteinGraphDataset, self).__init__()
        self.virus1_names = at_name
        self.virus2_names = sr_name
        # self.sequence1 = [name_seq[virus1] for virus1 in self.virus1_names]
        # self.sequence2 = [name_seq[virus2] for virus2 in self.virus2_names]
        self.labels = labels
        self.radius = radius
        self.Xs = Xs
        self.seq_features = seq_features
        self.important_sites, self.important_labels = important_info
        self.gly_sites = gly_sites
        
    def __len__(self): return len(self.virus1_names) # When the DataLoader is created: test_dataset.__len__() will be called
    
    def __getitem__(self, idx): return self._featurize_graph(idx) # When the DataLoader starts iterating, it calls the __getitem__(idx) method of the ProteinGraphDataset to get a sample. idx is the index of the sample in the current batch.
    
    def _featurize_graph(self, idx):
        virus1_name = self.virus1_names[idx]
        virus2_name = self.virus2_names[idx]

        with torch.no_grad():
            # get the atomic coordinates from ESMFold-predicted structures
            X1 = self.Xs[virus1_name]
            X2 = self.Xs[virus2_name]

            # get the sequence features
            seq1_feature = self.seq_features[virus1_name]
            seq2_feature = self.seq_features[virus2_name]

            # gly_sites
            gly_site_1 = self.gly_sites[virus1_name]
            gly_site_2 = self.gly_sites[virus2_name]
            important_sites_1, important_sites_labels_1 = merge_sites_labels(gly_site_1, self.important_sites, self.important_labels)
            important_sites_2, important_sites_labels_2 = merge_sites_labels(gly_site_2, self.important_sites, self.important_labels)
            
            # 确定一下序列中含gap的位置的index
            gap_indices1_selected = torch.nonzero(seq1_feature == letter_to_num['-'], as_tuple=True)
            gap_indices2_selected = torch.nonzero(seq2_feature == letter_to_num['-'], as_tuple=True)
            if len(gap_indices1_selected) == 0:
                gap_indices1_selected = torch.tensor([], dtype=torch.long)
                print(f'报错了, virus1_name:{virus1_name}\ngap_indices1_selected:{gap_indices1_selected}\nseq1_feature:{seq1_feature}\nletter_to_num{letter_to_num}')
            else:
                gap_indices1_selected = gap_indices1_selected[0]
            if len(gap_indices2_selected) == 0:
                gap_indices2_selected = torch.tensor([], dtype=torch.long)
                print(f'报错了, virus1_name:{virus2_name}\ngap_indices1_selected:{gap_indices2_selected}\nseq1_feature:{seq2_feature}\nletter_to_num{letter_to_num}')
            else:
                gap_indices2_selected = gap_indices2_selected[0]

            X_ca1 = X1[:, 1] # atom CA’s coordinates
            X_ca2 = X2[:, 1]

            # 按照阈值生成边
            edge_index1 = torch_geometric.nn.radius_graph(X_ca1, r=self.radius, loop=True, max_num_neighbors=1000) # Creates a graph structure based on radius neighborhoods, generates the edges (edge_index) of the graph, it checks the distance between each pair of points (nodes) and if the distance is less than the radius r, it creates an edge between them. loop: True means to add self-loop
            edge_index2 = torch_geometric.nn.radius_graph(X_ca2, r=self.radius, loop=True, max_num_neighbors=1000)

            # 生成mask，过滤gap索引的边
            mask1 = ~torch.isin(edge_index1[0], gap_indices1_selected) & ~torch.isin(edge_index1[1], gap_indices1_selected)
            mask2 = ~torch.isin(edge_index2[0], gap_indices2_selected) & ~torch.isin(edge_index2[1], gap_indices2_selected)
            edge_index1_masked = edge_index1[:, mask1]
            edge_index2_masked = edge_index2[:, mask2]

        # 只使用结构且全序列，把序列特征删掉了
        graph_data1 = torch_geometric.data.Data(name=virus1_name, seq=seq1_feature, X=X1, edge_index=edge_index1_masked, num_nodes=X1.shape[0], important_sites = important_sites_1, important_site_labels = important_sites_labels_1) # Construct a torch_geometric.data.Data object to store the graph structure and its associated features for direct use by the graph neural network. X: nodes's coordinates; seq: node num feature, mapping single atom to num; node_feat: nodes's extra feature
        graph_data2 = torch_geometric.data.Data(name=virus2_name, seq=seq2_feature, X=X2, edge_index=edge_index2_masked, num_nodes=X2.shape[0], important_sites = important_sites_2, important_site_labels = important_sites_labels_2)
        
        # Modified by zhouchunyan for model 6: 2025-03-07-18:49:30
        return graph_data1, graph_data2, torch.tensor(self.labels[idx], dtype=torch.float32)

def collate_fn(batch):
    graph_data1_list = [graph_data1 for graph_data1, _, _ in batch]
    graph_data2_list = [graph_data2 for _, graph_data2, _ in batch]
    labels = [label for _, _, label in batch]

    batch_graph_data1 = Batch.from_data_list(graph_data1_list)
    batch_graph_data2 = Batch.from_data_list(graph_data2_list)
    batch_labels = torch.stack(labels) 

    return batch_graph_data1, batch_graph_data2, batch_labels
