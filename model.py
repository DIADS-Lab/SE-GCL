import torch
import torch.nn as nn
import torch_geometric.nn as pyg_nn
import torch.nn.functional as F

class GNNClusterer(nn.Module):
    def __init__(self, cfg, in_features):
        super(GNNClusterer, self).__init__()
        self.gnn_type = cfg.gnn_type
        hidden_dim = cfg.gnn_hidden_dim
        k_max = cfg.k_max
        projection_dim = cfg.projection_head_dim

        if self.gnn_type == 'GAT':
            heads = cfg.gat_heads
            self.layer1 = pyg_nn.GATConv(
                in_features, hidden_dim, heads=heads, concat=True, dropout=0.6
            )
            self.layer2 = pyg_nn.GATConv(
                hidden_dim * heads, hidden_dim, heads=heads, concat=False, dropout=0.6
            )
            self.encoder_params = nn.ModuleList([self.layer1, self.layer2])

        elif self.gnn_type == 'GATv2':
            heads = cfg.gat_heads
            self.layer1 = pyg_nn.GATv2Conv(
                in_features, hidden_dim, heads=heads, concat=True, dropout=0.6
            )
            self.layer2 = pyg_nn.GATv2Conv(
                hidden_dim * heads, hidden_dim, heads=1, concat=False, dropout=0.6
            )
            self.encoder_params = nn.ModuleList([self.layer1, self.layer2])

        elif self.gnn_type == 'SAGE':
            # GraphSAGE with mean aggregation + BatchNorm + Dropout
            self.layer1 = pyg_nn.SAGEConv(in_features, hidden_dim, aggr='mean')
            self.bn1 = nn.BatchNorm1d(hidden_dim)
            self.layer2 = pyg_nn.SAGEConv(hidden_dim, hidden_dim, aggr='mean')
            self.bn2 = nn.BatchNorm1d(hidden_dim)
            self.encoder_params = nn.ModuleList([self.layer1, self.layer2, self.bn1, self.bn2])

        else:  # 默认 GCN
            self.layer1 = pyg_nn.GCNConv(in_features, hidden_dim)
            self.layer2 = pyg_nn.GCNConv(hidden_dim, hidden_dim)
            self.encoder_params = nn.ModuleList([self.layer1, self.layer2])

        # 投影头，由两层全连接层组成，中间有 BatchNorm 和 ReLU
        self.projection_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, projection_dim)
        )

        # 聚类头
        self.cluster_head = nn.Linear(hidden_dim, k_max)

        # 可调节温度因子
        if cfg.tau_mode == 'learnable':
            self.log_tau = nn.Parameter(torch.log(torch.tensor(cfg.initial_tau, dtype=torch.float32)))
        else:
            self.register_buffer('log_tau', torch.log(torch.tensor(cfg.initial_tau, dtype=torch.float32)))
        # self.reset_parameters()

    def encode(self, x, edge_index):
        #x = self.cat_layers(x, edge_index)
        if self.gnn_type == 'GAT':
            x = F.dropout(x, p=0.6, training=self.training)
            x = self.layer1(x, edge_index)
            x = F.elu(x)
            x = F.dropout(x, p=0.6, training=self.training)
            base_embeddings = self.layer2(x, edge_index)

        elif self.gnn_type == 'GATv2':
            x = F.dropout(x, p=0.6, training=self.training)
            x = self.layer1(x, edge_index)
            x = F.elu(x)
            x = F.dropout(x, p=0.6, training=self.training)
            base_embeddings = self.layer2(x, edge_index)

        elif self.gnn_type == 'SAGE':
            x = self.layer1(x, edge_index)
            x = self.bn1(x)
            x = F.relu(x)
            x = F.dropout(x, p=0.5, training=self.training)
            base_embeddings = self.layer2(x, edge_index)
            base_embeddings = self.bn2(base_embeddings)
            base_embeddings = F.relu(base_embeddings)

        else:  # GCN
            x = F.relu(self.layer1(x, edge_index))
            base_embeddings = F.relu(self.layer2(x, edge_index))

        return base_embeddings

    def forward(self, x, edge_index):
        base_embeddings = self.encode(x, edge_index)
        projected_embeddings = self.projection_head(base_embeddings)
        logits = self.cluster_head(base_embeddings)
        return base_embeddings, projected_embeddings, logits

    def project(self, embeddings):
        return self.projection_head(embeddings)
    
    def get_temperature(self, epoch=None, cfg=None):
        """
        返回当前温度
        """
        if cfg.tau_mode == 'fixed':
            return cfg.initial_tau
        elif cfg.tau_mode == 'anneal':
            # 原来的退火策略
            if epoch < cfg.anneal_tau_start_epoch:
                return cfg.initial_tau
            elif epoch > cfg.anneal_tau_end_epoch:
                return cfg.min_tau
            else:
                anneal_progress = (epoch - cfg.anneal_tau_start_epoch) / \
                                  (cfg.anneal_tau_end_epoch - cfg.anneal_tau_start_epoch)
                return cfg.initial_tau - anneal_progress * (cfg.initial_tau - cfg.min_tau)
        else:  # learnable
            return self.log_tau.exp().clamp(min=cfg.min_tau, max=cfg.initial_tau*5)
    def reset_parameters(self):
        # ---- GNN 层 ----
        for module in self.encoder_params:
            if hasattr(module, 'reset_parameters'):
                module.reset_parameters()

            # GAT / GATv2 attention 参数初始化
            if hasattr(module, 'att'):
                nn.init.xavier_uniform_(module.att.data)

            # SAGE / GCN 的线性层
            if hasattr(module, 'lin'):
                nn.init.xavier_uniform_(module.lin.weight.data)
                if module.lin.bias is not None:
                    nn.init.zeros_(module.lin.bias.data)

        # ---- Projection Head ----
        for m in self.projection_head:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        # ---- Cluster Head ----
        nn.init.xavier_uniform_(self.cluster_head.weight)
        nn.init.zeros_(self.cluster_head.bias)

        # ---- Embedding ----
        nn.init.xavier_uniform_(self.neigh_embed.weight)

        # ---- Project embedding ----
        nn.init.xavier_uniform_(self.project_embed.weight)
        nn.init.zeros_(self.project_embed.bias)

        # ---- Final norm ----
        if isinstance(self.final_norm, nn.LayerNorm):
            nn.init.ones_(self.final_norm.weight)
            nn.init.zeros_(self.final_norm.bias)

        # ---- Gate ----
        if hasattr(self, 'gate'):
            nn.init.xavier_uniform_(self.gate.weight)
            if self.gate.bias is not None:
                nn.init.zeros_(self.gate.bias)

        # ---- Project Filter ----
        nn.init.xavier_uniform_(self.project_fil.weight)
        nn.init.zeros_(self.project_fil.bias)
