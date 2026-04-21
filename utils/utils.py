import random
import os 
import numpy as np
import torch
import yaml
from argparse import Namespace
import pandas as pd

letter_to_num = {'C': 4, 'D': 3, 'S': 15, 'Q': 5, 'K': 11, 'I': 9,
                    'P': 14, 'T': 16, 'F': 13, 'A': 0, 'G': 7, 'H': 8,
                    'E': 6, 'L': 10, 'R': 1, 'W': 17, 'V': 19, 
                    'N': 2, 'Y': 18, 'M': 12, '-': 100}
N_token = letter_to_num['N']
P_token = letter_to_num['P']
S_token = letter_to_num['S']
T_token = letter_to_num['T']

site_categories = {
    'im_sites' : 1,
    'epitopes_A' : 2,
    'epitopes_B' : 3,
    'epitopes_E' : 4,
    'epitopes_C' : 5,
    'epitopes_D' : 6,
    'loop_130' : 7,
    'helix_190' : 8,
    'loop_220' : 9,
}

def get_args(file_name = 'default.yaml'):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    yaml_path = os.path.join(current_dir, '..', 'configs', file_name)
    with open(yaml_path, "r") as f:
        yaml_config = yaml.safe_load(f)
    args = Namespace(**yaml_config)
    return args

def Seed_everything(seed=42):
    """
    define the random Seed
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    
def get_important_sites(subtype):

    # 1.受体结合位点
    # 基于H3的受体结合位点
    loop_130 = np.array(range(133, 138))
    helix_190 = np.array(range(189, 198))
    loop_220 = np.array(range(220, 228))
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if subtype == 'H5N1':
        reflect_path = os.path.join(current_dir, '..', 'data', 'raw', 'node_reflect', 'H3N2_H5.csv')
    elif subtype == 'H1N1':
        reflect_path = os.path.join(current_dir, '..', 'data', 'raw', 'node_reflect', 'H3N2_H1.csv')
    else:
        reflect_path = None
    if reflect_path:
        loop_130 = renew_important_sites(loop_130, subtype, reflect_path)
        helix_190 = renew_important_sites(helix_190, subtype, reflect_path)
        loop_220 = renew_important_sites(loop_220, subtype, reflect_path)

    # 2. 五个抗原表位
    antigenic_epitopes_one = np.array(range(121, 146)) # A
    antigenic_epitopes_two = np.array(list(range(150, 160)) + list(range(185, 198))) # B
    antigenic_epitopes_three = np.array(list(range(61, 65)) + list(range(77, 94)) + list(range(259, 265))) # E
    antigenic_epitopes_four = np.array(list(range(272, 280)) + list(range(43, 54))) # C
    antigenic_epitopes_five = np.array(range(200, 219)) # D
    if subtype == 'H5N1' or subtype == 'H1N1':
        antigenic_epitopes_one = renew_important_sites(antigenic_epitopes_one, subtype, reflect_path)
        antigenic_epitopes_two = renew_important_sites(antigenic_epitopes_two, subtype, reflect_path)
        antigenic_epitopes_three = renew_important_sites(antigenic_epitopes_three, subtype, reflect_path)
        antigenic_epitopes_four = renew_important_sites(antigenic_epitopes_four, subtype, reflect_path)
        antigenic_epitopes_five = renew_important_sites(antigenic_epitopes_five, subtype, reflect_path)
    if subtype == 'H1N1':
        antigenic_epitopes_two = np.concatenate((antigenic_epitopes_two, np.arange(157,170)))

    # 3. 孔老师给的重要位点
    if subtype == 'H5N1':
        im_site = np.array([118, 122, 124, 125, 126, 128, 137, 139, 140, 150, 151, 152, 153, 154, 155, 184, 188])
    elif subtype == 'H1N1':
        im_site = np.array([126, 140, 152, 153, 154, 155])
    elif subtype == 'H3N2':
        im_site = np.array([144, 154, 155, 157, 158, 188, 192])
    else:
        im_site = np.array([])

    sites = {
        # 'im_site': (im_site, site_categories['im_sites']),
        'antigenic_epitopes_one': (antigenic_epitopes_one, site_categories['epitopes_A']),
        'antigenic_epitopes_two': (antigenic_epitopes_two, site_categories['epitopes_B']),
        'antigenic_epitopes_three': (antigenic_epitopes_three, site_categories['epitopes_E']),
        'antigenic_epitopes_four': (antigenic_epitopes_four, site_categories['epitopes_C']),
        'antigenic_epitopes_five': (antigenic_epitopes_five, site_categories['epitopes_D']),
        'loop_130': (loop_130, site_categories['loop_130']),
        'helix_190': (helix_190, site_categories['helix_190']),
        'loop_220': (loop_220, site_categories['loop_220']),
    }

    site_to_label = {}
    for site_name, (site_array, label) in sites.items():
        for s in site_array:
            # 若该位点之前未赋值，或现标签更小则更新
            if s not in site_to_label or label < site_to_label[s]:
                site_to_label[s] = label
    
    from collections import defaultdict
    site_to_labels = defaultdict(set)
    for site_name, (site_array, label) in sites.items():
        for s in site_array:
            site_to_labels[int(s)].add(label)
    
    # 最终的位点索引和标签
    sorted_sites = sorted(site_to_label.items())
    unique_sites = np.array([s for s, _ in sorted_sites], dtype=int)
    site_labels = np.array([label for _, label in sorted_sites], dtype=int)

    return unique_sites, site_labels

# according subtype and node_reflect_file to reflect nodes
def renew_important_sites(old_important_epitopes_np, subtype, node_reflect_file):
    node_reflect = pd.read_csv(node_reflect_file, dtype=str)
    h3_col = 'H3N2'
    subtype_col = subtype

    # H3→H1/5正常映射字典（排除∆）
    h3_to_hx = {
        int(row[h3_col])-1: int(row[subtype_col].split('.')[0])-1
        for _, row in node_reflect.iterrows()
        if isinstance(row[h3_col], str) and row[h3_col].isdigit()
        and pd.notna(row[subtype_col])
        and str(row[subtype_col]).replace('.', '').isdigit()
    }

    # 获取当前H3区间映射到H1/5上的所有值
    mapped = [h3_to_hx.get(i) for i in old_important_epitopes_np]
    mapped = [i for i in mapped if i is not None]
    mapped_set = set(mapped)
    # 查找∆行中是否有H1/5值落入这个H1/5映射范围内
    delta_rows = node_reflect[node_reflect[h3_col] == '∆']
    delta_hx_values = set(
        int(row[subtype_col].split('.')[0])-1
        for _, row in delta_rows.iterrows()
        if pd.notna(row[subtype_col]) and str(row[subtype_col]).replace('.', '').isdigit()
    )

    # ∆映射中是否有H1/5值落在当前连续H3映射值之间    
    if mapped:
        full_set = mapped_set | delta_hx_values
        sorted_vals = sorted(full_set)
        delta_in_range = set()

        start = sorted_vals[0]
        prev = sorted_vals[0]

        for val in sorted_vals[1:] + [None]:
            if val is None or val != prev + 1:
                # 当前连续区间：[start, prev]
                current_range = set(range(start, prev + 1))
                # 条件1：两头必须在 mapped 中
                if start in mapped and prev in mapped:
                    # 条件2：中间有 delta 值就加入
                    delta_inside = current_range & delta_hx_values
                    if delta_inside:
                        delta_in_range.update(delta_inside)
                if val is not None:
                    start = val
            prev = val
    else:
        delta_in_range = set()
        
    # 合并正常映射值和∆中匹配的值
    final_sites = sorted(mapped_set.union(delta_in_range))

    return np.array(final_sites, dtype=int)

def get_seq_len(subtype):
    if subtype == 'H3N2':
        return 328
    elif subtype == 'H5N1':
        return 317
    else:
        return 328

def get_gly_sites(seq_feature):
    seq = np.array(seq_feature)
    # 构造 3-mers: N-X-S/T
    aa1 = seq[:-2]
    aa2 = seq[1:-1]
    aa3 = seq[2:]

    cond = (aa1 == N_token) & (aa2 != P_token) & np.isin(aa3, [S_token, T_token])
    return np.where(cond)[0]
