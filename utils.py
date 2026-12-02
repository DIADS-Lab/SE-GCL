import numpy as np
import torch
import os
from torch_geometric.datasets import Amazon
from torch_geometric.utils import dropout_adj

COMPUTERS_ROOT = "/home/zxd/data/SE_GCL"

def load_computers_data(show_details=False):
    """Load Amazon Computers from PyG and return features, labels and sparse edges."""
    graph = Amazon(root=COMPUTERS_ROOT, name="Computers")[0]
    labels = graph.y.reshape(-1).numpy()
    if show_details:
        categories, counts = np.unique(labels, return_counts=True)
        print("Dataset: Computers (PyG Amazon)")
        print(f"Feature shape: {tuple(graph.x.shape)}, label shape: {labels.shape}, "
              f"edge_index shape: {tuple(graph.edge_index.shape)}")
        print(f"Undirected edge count: {graph.num_edges // 2}")
        print(f"Category count: {len(categories)}")
        for category, count in zip(categories, counts):
            print(f"Label {category}: {count}")
    return graph.x.float(), labels, graph.edge_index


def set_seed(seed):
    # NumPy 随机数
    np.random.seed(seed)

    # PyTorch 随机数（CPU）
    torch.manual_seed(seed)

    # PyTorch 随机数（GPU）
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 保证 CUDA 算子确定性（可能稍慢）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 强制 PyTorch 使用确定性算法（PyTorch >= 1.8）
    torch.use_deterministic_algorithms(True)

    # PyTorch Geometric / torch-scatter 等
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def load_graph_data(dataset_name, show_details=False):
    """
    load graph dataset
    :param dataset_name: the name of the dataset
    :param show_details: if show the details of dataset
    - dataset name
    - features' shape
    - labels' shape
    - adj shape
    - edge num
    - category num
    - category distribution
    :return: the features, labels and adj
    """
    load_path = "/home/zxd/data/SE_GCL/" + dataset_name.lower() + "/" + dataset_name.lower()
    feat = np.load(load_path+"_feat.npy", allow_pickle=True)
    label = np.load(load_path+"_label.npy", allow_pickle=True)
    adj = np.load(load_path+"_adj.npy", allow_pickle=True)
    if show_details:
        print("++++++++++++++++++++++++++++++")
        print("---details of graph dataset---")
        print("++++++++++++++++++++++++++++++")
        print("dataset name:   ", dataset_name)
        print("feature shape:  ", feat.shape)
        print("label shape:    ", label.shape)
        print("adj shape:      ", adj.shape)
        print("undirected edge num:   ", int(np.nonzero(adj)[0].shape[0]/2))
        print("category num:          ", max(label)-min(label)+1)
        print("category distribution: ")
        for i in range(max(label)+1):
            print("label", i, end=":")
            print(len(label[np.where(label == i)]))
        print("++++++++++++++++++++++++++++++")

    return feat, label, adj

def augment_graph(feat, edge_index, drop_edge_rate, mask_feature_rate):
    # 对图进行增强，生成两个视图。随机删除边和随机遮盖特征
    edge_index_1 = dropout_adj(edge_index, p=drop_edge_rate, training=True)[0]
    # mask_feature_rate 是每个特征被遮盖的概率，生成一个布尔掩码，决定哪些特征被遮盖
    mask_1 = torch.rand(feat.shape[1], device=feat.device) < mask_feature_rate
    x_1 = feat.clone()
    x_1[:, mask_1] = 0
    edge_index_2 = dropout_adj(edge_index, p=drop_edge_rate, training=True)[0]
    mask_2 = torch.rand(feat.shape[1], device=feat.device) < mask_feature_rate
    x_2 = feat.clone()
    x_2[:, mask_2] = 0
    return x_1, edge_index_1, x_2, edge_index_2


