import torch
import torch.nn.functional as F
import numpy as np


def contrastive_with_neighbor_loss(z1, z2, edge_index, temperature=0.5, alpha=0.1):
    """
    InfoNCE + 邻居保持损失
    z1, z2: 两个视图的节点表示 [N, d]
    edge_index: 原始图的边 [2, E]
    temperature: 温度系数
    alpha: 邻居保持 loss 的权重
    """
    # ---- InfoNCE 部分 ----
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    N = z1.size(0)
    reps = torch.cat([z1, z2], dim=0)  # 2N x d
    sim = torch.mm(reps, reps.t()) / temperature  # 2N x 2N

    mask = torch.eye(2 * N, device=z1.device).bool()
    sim = sim.masked_fill(mask, -9e15)

    positives = torch.cat([torch.arange(N, 2 * N), torch.arange(0, N)]).to(z1.device)
    pos_sim = sim[torch.arange(2 * N), positives]

    info_nce = (-pos_sim + torch.logsumexp(sim, dim=1)).mean()

    # ---- 邻居保持部分 ----
    row, col = edge_index  # [2, E]
    # 在两个视图都计算
    z_all = torch.cat([z1, z2], dim=0)  # 2N x d
    row_all = torch.cat([row, row + N])
    col_all = torch.cat([col, col + N])

    # 节点与邻居 embedding 的均方误差
    neighbor_loss = F.mse_loss(z_all[row_all], z_all[col_all])

    # ---- 总损失 ----
    loss = info_nce + alpha * neighbor_loss
    return loss


def calculate_structural_entropy(S, adj, node_degrees, epsilon=1e-9):
    total_volume = node_degrees.sum()
    
    # ---------------------------------
    S_copy = S.detach().clone()
    cluster_volumes = torch.matmul(node_degrees, S_copy)
    cut = torch.matmul(S.t(), torch.matmul(adj, (1 - S)))
    # L = torch.diag(adj.sum(1)) - adj      # N x N
    # S = S.float()                          # 确保是浮点
    # cut = S.t() @ L @ S      
    # cut = torch.matmul(S.t(), torch.matmul(torch.diag(adj.sum(1))-adj),S)
    soft_cut = torch.diag(cut)
    cluster_volumes_safe = cluster_volumes + epsilon
    total_volume_safe = total_volume + epsilon
    term1 = (soft_cut / total_volume_safe) * torch.log(cluster_volumes_safe / total_volume_safe)
    log_degrees = torch.log(node_degrees + epsilon).unsqueeze(1)
    log_volumes = torch.log(cluster_volumes_safe).unsqueeze(0)
    log_term = log_degrees - log_volumes
    weighted_log_term = (node_degrees.unsqueeze(1) * S / total_volume_safe) * log_term
    term2 = weighted_log_term.sum(dim=0)
    return - (term1 + term2).sum()

def calculate_collapse_loss(S, node_degrees):
    cluster_volumes = torch.matmul(node_degrees, S)
    N, k_max = S.shape
    return (torch.norm(cluster_volumes) / N) * np.sqrt(k_max) - 1.0
def calculate_cohesion_loss(S, embeddings):
    cluster_volumes = S.sum(dim=0).unsqueeze(1) + 1e-9
    centroids = torch.matmul(S.t(), embeddings) / cluster_volumes
    distances_sq = torch.sum((embeddings.unsqueeze(1) - centroids.unsqueeze(0))**2, dim=2)
    return torch.sum(S * distances_sq) / S.shape[0]