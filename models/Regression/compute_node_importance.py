import torch

def compute_node_importance_per_graph_sum(h_V, edge_index, attn, batch_id):
    """
    h_V: [N, D]  节点特征, N是batch中所有图节点总数
    edge_index: [2, E] 全batch图边
    attn: [E]  每条边注意力权重
    batch_id: [N] 每个节点所属图的id (0~batch_size-1)
    
    返回: 每个节点在各个样本中的平均重要性, 其中重要性通过聚合边权重获得
    """
    node_importance = torch.zeros(h_V.size(0), device=h_V.device)
    src_nodes = edge_index[0]
    dst_nodes = edge_index[1]
    node_importance.index_add_(0, src_nodes, attn)
    node_importance.index_add_(0, dst_nodes, attn)

    batch_size = batch_id.max().item() + 1
    node_importance_per_graph = []

    for g in range(batch_size):
        mask = (batch_id == g)
        node_importance_per_graph.append(node_importance[mask])
    stacked = torch.stack(node_importance_per_graph) 
    mean_per_node = stacked.mean(dim=0)
    return mean_per_node
