import json
from pathlib import Path
from time import perf_counter
import torch_geometric
from utils import load_computers_data, load_graph_data, set_seed, augment_graph
import warnings
import argparse
from model import GNNClusterer
import torch
import torch.optim as optim
from loss import contrastive_with_neighbor_loss, calculate_structural_entropy, calculate_collapse_loss, calculate_cohesion_loss
from torch_geometric.utils import dense_to_sparse, degree
import torch.nn.functional as F
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

set_seed(42)
warnings.filterwarnings("ignore", category=UserWarning)

# contrastive learning
def pretrain_encoder(model, feat, edge_index, args):
    print("\n--- Starting Stage 1: Contrastive Pre-training ---")
    optimizer = optim.AdamW(model.parameters(), lr=args.pretrain_lr, weight_decay=args.weight_decay)
    for epoch in range(1, args.pretrain_epochs + 1):
        model.train(); optimizer.zero_grad()
        x1, edge_index1, x2, edge_index2 = augment_graph(feat, edge_index, args.drop_edge_rate, args.mask_feature_rate)
        h1 = model.encode(x1, edge_index1) # 经过编码器后得到的节点表示
        h2 = model.encode(x2, edge_index2)
        z1 = model.project(h1)
        z2 = model.project(h2)
        loss = contrastive_with_neighbor_loss(z1, z2, edge_index, args.contrastive_temp)
        loss.backward()
        optimizer.step()
        if epoch % 50 == 0 or epoch == args.pretrain_epochs:
            print(f"Pre-train Epoch {epoch}/{args.pretrain_epochs} | Contrastive Loss: {loss.item():.4f}")
    print("--- Pre-training Finished ---")

# CSM
def cluster_search_module(initial_logits, adj, node_degrees, cfg, temperature):
    current_logits = initial_logits
    for i in range(cfg.csm_steps):
        #S = F.softmax(current_logits / temperature, dim=1)
        S = F.gumbel_softmax(current_logits, tau=temperature, hard=False)
        h2_loss = calculate_structural_entropy(S, adj, node_degrees)
        collapse_loss = calculate_collapse_loss(S, node_degrees)
        cohesion_loss = calculate_cohesion_loss(S, current_logits)
        internal_loss = h2_loss + cfg.lambda_collapse * collapse_loss + cfg.lambda_cohesion * cohesion_loss
        grad = torch.autograd.grad(internal_loss, current_logits, create_graph=True)[0]
        current_logits = current_logits - cfg.csm_lr * grad
        
    final_S = F.gumbel_softmax(current_logits, tau=temperature, hard=False)
    return current_logits, final_S


def train_clusterer(model, feat, adj, edge_index, args):
    node_degrees = node_degrees = degree(edge_index[0], feat.shape[0]).float()
    print("\n--- Starting Stage 2: Clustering Fine-tuning ---")
    # Set up optimizer with different learning rates for encoder and cluster head
    params = [
        {'params': model.encoder_params.parameters()},
        {'params': model.projection_head.parameters()},
        {'params': model.cluster_head.parameters(), 'lr': args.finetune_lr_head}
    ]
    if args.tau_mode == 'learnable':
        params.append({'params': [model.log_tau], 'lr': args.lr_tau}) # 给温度单独一个学习率
    optimizer = optim.AdamW(params, lr=args.finetune_lr_encoder, weight_decay=args.weight_decay)
    for epoch in range(1, args.train_epochs + 1):
        model.train()
        # === 新增：根据模式获取温度 ===
        temperature = model.get_temperature(epoch, args)
        base_embeddings, projected_embeddings, initial_logits = model(feat, edge_index)
        if args.csm_steps > 0:
            _, final_S = cluster_search_module(initial_logits, adj, node_degrees, args, temperature)
        else:
            _, final_S = initial_logits, F.gumbel_softmax(initial_logits, tau=temperature, hard=True)
        h2_loss = calculate_structural_entropy(final_S, adj, node_degrees)
        collapse_loss = calculate_collapse_loss(final_S, node_degrees)
        cohesion_loss = calculate_cohesion_loss(final_S, projected_embeddings)
        unsupervised_loss = h2_loss + args.lambda_collapse * collapse_loss + args.lambda_cohesion * cohesion_loss
        optimizer.zero_grad()
        unsupervised_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip_norm)
        optimizer.step()
        
        if epoch % args.log_interval == 0:
            with torch.no_grad(): 
                k_eff = (torch.matmul(node_degrees, final_S) > args.empty_cluster_threshold).sum().item()
            print(f"Clustering Epoch {epoch}/{args.train_epochs} | H² Loss: {h2_loss.item():.4f} | Cohesion: {cohesion_loss.item():.4f} | K_eff: {k_eff} | Tau: {temperature:.4f}")

def main(args):
    torch.cuda.set_device(torch.device(args.device) if args.device != 'cuda' else 0)
    set_seed(args.seed)
    if args.dataset_name.lower() == 'computers':
        # Ensure first-time download and PyG cache creation precede measurement.
        load_computers_data()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    if args.dataset_name.lower() == 'computers':
        feat, label, edge_index = load_computers_data()
        feat = feat.to(args.device)
        edge_index = edge_index.to(args.device)
        adj = feat.new_zeros((feat.size(0), feat.size(0)))
        adj[edge_index[0], edge_index[1]] = 1
    else:
        name = 'AMAP' if args.dataset_name.lower() == 'photo' else args.dataset_name
        feat, label, adj = load_graph_data(name)
        feat = torch.tensor(feat, dtype=torch.float32, device=args.device)
        adj = torch.tensor(adj, dtype=torch.float32).to(args.device)
        edge_index = dense_to_sparse(adj)[0]
    model = GNNClusterer(args, feat.shape[1]).to(torch.device(args.device))
    pretrain_encoder(model, feat, edge_index, args)
    train_clusterer(model, feat,  adj, edge_index, args)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    result = dict(dataset=args.dataset_name, seed=args.seed, seconds=elapsed,
                  peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
                  peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  cuda=torch.version.cuda, pyg=torch_geometric.__version__,
                  pretrain_epochs=args.pretrain_epochs, train_epochs=args.train_epochs,
                  csm_steps=args.csm_steps)
    print("\n--- Final Evaluation ---")
    model.eval()
    with torch.no_grad():
        _, _, final_logits_eval = model(feat, edge_index)
        node_degrees = node_degrees = degree(edge_index[0], feat.shape[0]).float()
        final_tau = args.min_tau
        final_S_eval = F.softmax(final_logits_eval / final_tau, dim=1); 
        pred_labels = torch.argmax(final_S_eval, dim=1)
        effective_k = (torch.matmul(node_degrees, final_S_eval) > args.empty_cluster_threshold).sum().item()
        print(f"Found K_eff: {effective_k}")
        print(f"NMI: {normalized_mutual_info_score(label, pred_labels.cpu()):.4f}")
        print(f"ARI: {adjusted_rand_score(label, pred_labels.cpu()):.4f}")
        NMI = normalized_mutual_info_score(label, pred_labels.cpu())
        ARI = adjusted_rand_score(label, pred_labels.cpu())
        result.update(NMI=NMI, ARI=ARI)
        print(json.dumps(result))
        if args.result:
            args.result.write_text(json.dumps(result), encoding='utf-8')
        if args.save_checkpoint:
            torch.save(model.state_dict(), "model_{}.pth".format(args.dataset_name))
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser = argparse.ArgumentParser(description="Graph Clustering Configuration")
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use: cuda or cpu')

    parser.add_argument('--k_max', type=int, default=20,
                        help='Maximum number of clusters')
    parser.add_argument('--log_interval', type=int, default=100,
                        help='Logging interval')
    parser.add_argument('--empty_cluster_threshold', type=float, default=0.001,
                        help='Threshold to detect empty clusters')
    parser.add_argument('--grad_clip_norm', type=float, default=1.0,
                        help='Gradient clipping norm')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--result', type=Path)
    parser.add_argument('--pretrain_epochs', type=int, default=800,
                        help='Number of pretraining epochs (Cora:800, Citeseer:1000)')
    parser.add_argument('--pretrain_lr', type=float, default=0.001,
                        help='Learning rate for pretraining')
    parser.add_argument('--drop_edge_rate', type=float, default=0.4,
                        help='Edge dropout rate')
    parser.add_argument('--mask_feature_rate', type=float, default=0.3,
                        help='Feature masking rate')
    parser.add_argument('--contrastive_temp', type=float, default=0.5,
                        help='Temperature for contrastive learning')
    parser.add_argument('--gnn_type', type=str, default='GATv2',
                        choices=['GAT', 'SAGE', 'GATv2'],
                        help='Type of GNN encoder')
    parser.add_argument('--gnn_hidden_dim', type=int, default=64,
                        help='Hidden dimension of GNN')
    parser.add_argument('--gat_heads', type=int, default=4,
                        help='Number of attention heads for GAT/GATv2')
    parser.add_argument('--projection_head_dim', type=int, default=64,
                        help='Projection head dimension')
    parser.add_argument('--train_epochs', type=int, default=6000,
                        help='Number of fine-tuning epochs')
    parser.add_argument('--finetune_lr_head', type=float, default=0.001,
                        help='Learning rate for clustering head')
    parser.add_argument('--finetune_lr_encoder', type=float, default=1.382e-5,
                        help='Learning rate for GNN encoder')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay')
    parser.add_argument('--initial_tau', type=float, default=5.0,
                        help='Initial temperature')
    parser.add_argument('--min_tau', type=float, default=0.01,
                        help='Minimum temperature')
    parser.add_argument('--anneal_tau_start_epoch', type=int, default=500,
                        help='Epoch to start tau annealing')
    parser.add_argument('--anneal_tau_end_epoch', type=int, default=3000,
                        help='Epoch to end tau annealing')
    parser.add_argument('--lambda_sparsity_max', type=float, default=0.004,
                        help='Maximum sparsity regularization weight')
    parser.add_argument('--anneal_sparsity_start_epoch', type=int, default=2500,
                        help='Epoch to start sparsity annealing')
    parser.add_argument('--csm_lr', type=float, default=0.39,
                        help='Learning rate for CSM module')
    parser.add_argument('--tau_mode', type=str, default='learnable',
                        choices=['fixed', 'anneal', 'learnable'],
                        help='Tau control mode')
    parser.add_argument('--lr_tau', type=float, default=3e-3,
                        help='Learning rate for learnable tau')
    parser.add_argument('--alpha_neighbor', type=float, default=0.05,
                        help='Neighbor smoothing coefficient')
    parser.add_argument('--save_checkpoint', action='store_true',
                        help='save checkpoint')
    
    parser.add_argument('--lambda_collapse', type=float, default=0.1,
                        help='Weight for collapse loss (AMAP:0.08, Cora:0.09~56.73)')
    parser.add_argument('--lambda_cohesion', type=float, default=0.1,
                        help='Weight for cohesion loss')
    parser.add_argument('--csm_steps', type=int, default=4,
                        help='CSM optimization steps (Cora:4, Citeseer:16)')
    parser.add_argument('--dataset_name', type=str, default='Photo',
                        help='Dataset name: Cora, ACM, DBLP, Pubmed, Citeseer, Amazon')
    args = parser.parse_args()
    
    try:
        main(args)
    except torch.cuda.OutOfMemoryError:
        if args.result:
            args.result.write_text(json.dumps(dict(dataset=args.dataset_name, seed=args.seed,
                                                   status="CUDA OOM")), encoding="utf-8")
        raise

