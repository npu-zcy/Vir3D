import torch
import re
import numpy as np
from Bio import pairwise2
import subprocess


"""
    获得dssp特征
"""

dssp_path = "dssp-2.0.4/"

def process_dssp(dssp_file):
    '''
    Returns the extracted amino acid sequence and protein secondary structure feature matrix from the dssp file (feature vectors for each amino acid (including rASA and secondary structure unique heat codes))
    '''
    aa_type = "ACDEFGHIKLMNPQRSTVWY"
    SS_type = "HBEGITSC" # secondary structure types, each letter corresponds to a structure
    rASA_std = [115, 135, 150, 190, 210, 75, 195, 175, 200, 170,
                185, 160, 145, 180, 225, 115, 140, 155, 255, 230] # Standard Accessible Surface Area for 20 amino acids. The order corresponds to the order of amino acids in aa_type.

    with open(dssp_file, "r") as f:
        lines = f.readlines()

    seq = ""
    dssp_feature = []

    p = 0
    while lines[p].strip()[0] != "#":
        p += 1
    for i in range(p + 1, len(lines)):
        aa = lines[i][13]
        if aa == "!" or aa == "*":
            continue
        seq += aa
        SS = lines[i][16]
        if SS == " ":
            SS = "C"
        SS_vec = np.zeros(8)
        SS_vec[SS_type.find(SS)] = 1
        ACC = float(lines[i][34:38].strip()) # Accessible Surface Area
        ASA = min(1, ACC / rASA_std[aa_type.find(aa)]) # Relative Accessible Surface Area(rASA)
        dssp_feature.append(np.concatenate((np.array([ASA]), SS_vec)))

    return seq, dssp_feature

def match_dssp(seq, dssp, ref_seq):
    '''
    Sequence alignment was done for the extracted amino acid sequences from the secondary structure and the correct reference sequence. For missing positions in the extracted amino acid sequences, complementary zeros are used as features of the missing amino acids, and for missing positions in the reference sequence, the feature vectors of the amino acids at the corresponding positions are deleted
    '''
    alignments = pairwise2.align.globalxx(ref_seq, seq)
    ref_seq = alignments[0].seqA
    seq = alignments[0].seqB

    padded_item = np.zeros(9)

    new_dssp = []
    for aa in seq:
        if aa == "-":
            new_dssp.append(padded_item)
        else:
            new_dssp.append(dssp.pop(0)) # 取出其中的第一个 

    matched_dssp = []
    for i in range(len(ref_seq)):
        if ref_seq[i] == "-":
            continue
        matched_dssp.append(new_dssp[i])

    return matched_dssp

def get_dssp(IDs, seqs, dssp_path, esmfold_path, dssp_save):
    """
    get dssp features, that is, protein secondary structure feature matrix from the dsp file (feature vectors for each amino acid (including rASA and secondary structure unique heat codes))
    """
    for i in range(len(IDs)):
        id = re.sub(r"[>/]", "", IDs[i])
        dssp_command = f"{dssp_path}mkdssp -i {esmfold_path}{id}.pdb -o {dssp_save}{id}.dssp" # To calculate the secondary structure for the file xxx.pdb and write the result to a file called xxx.dssp
        subprocess.run(dssp_command, shell=True)
        dssp_seq, dssp_matrix = process_dssp(f"{dssp_save}{id}.dssp")
        if dssp_seq != seqs[i]:
            dssp_matrix = match_dssp(dssp_seq, dssp_matrix, seqs[i])
        torch.save(torch.tensor(dssp_matrix, dtype = torch.float32), f"{dssp_save}{id}.tensor")
        subprocess.run(f"rm {dssp_save}{id}.dssp", shell=True)
    

    
