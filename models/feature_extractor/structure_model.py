import torch
import numpy as np
import subprocess
import re


"""
    获得结构特征
"""
def get_pdb_xyz(pdb_file):
    """
    Get the coordinates. Get the coordinates of the individual atoms (N, CA, C, O, R groups) of each amino acid, averaging them if multiple R groups are present, and using the average of the coordinates of the CA atoms instead if no R groups are present
    core code:
        X.append([current_aa["N"], current_aa["CA"], current_aa["C"], current_aa["O"], R_group])
    """
    current_pos = -1000
    X = []
    current_aa = {} # N, CA, C, O, R
    for line in pdb_file:
        if (line[0:4].strip() == "ATOM" and int(line[22:26].strip()) != current_pos) or line[0:4].strip() == "TER":
            if current_aa != {}:
                R_group = []
                for atom in current_aa:
                    if atom not in ["N", "CA", "C", "O"]:
                        R_group.append(current_aa[atom])
                if R_group == []:
                    R_group = [current_aa["CA"]]
                R_group = np.array(R_group).mean(0)
                X.append([current_aa["N"], current_aa["CA"], current_aa["C"], current_aa["O"], R_group])
                current_aa = {}
            if line[0:4].strip() != "TER":
                current_pos = int(line[22:26].strip())

        if line[0:4].strip() == "ATOM":
            atom = line[13:16].strip()
            if atom != "H":
                xyz = np.array([line[30:38].strip(), line[38:46].strip(), line[46:54].strip()]).astype(np.float32)
                current_aa[atom] = xyz
    return np.array(X)

def get_esmfold(fasta_path, ID_seq_dict, output_path):
    """
    使用ESMFold预测蛋白质的3D结构，并提取各氨基酸的原子坐标。

    通过调用esm-fold命令行工具对蛋白质序列进行结构预测，将预测的3D结构
    保存为PDB文件，同时提取原子坐标信息并保存为Tensor格式文件。

    Args:
        fasta_path: 输入的FASTA格式文件路径，包含待预测的蛋白质序列。
        ID_seq_dict: 蛋白质ID与序列的映射字典，用于遍历处理每个蛋白质。
        output_path: 输出目录路径，用于保存生成的PDB文件和Tensor文件。

    Returns:
        无返回值。函数执行后会在output_path目录下生成对应蛋白质的
        .pdb结构文件和.tensor坐标文件。

    Reference:
        https://github.com/facebookresearch/esm
    """
    command = f"esm-fold --fasta {fasta_path} -o {output_path}"
    subprocess.run(command, shell=True)
    for id in ID_seq_dict.keys():
        with open(output_path + '/' + id + '.pdb','r') as r1:
            pdb_file = r1.readlines()
        coord = get_pdb_xyz(pdb_file)
        torch.save(torch.tensor(coord, dtype = torch.float32), output_path + '/' + id + '.tensor')


    
