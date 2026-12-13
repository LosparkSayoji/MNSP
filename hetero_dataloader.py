"""Loading of heterogeneous graph datasets, whose meta-path adjacencies act as views."""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np
import scipy.io as scio
import scipy.sparse as sp
import torch

from dataloader import standardize_features


def _as_dense_adj(adj) -> torch.Tensor:
    """Return one raw meta-path adjacency as FloatTensor[N, N]."""
    if sp.issparse(adj):
        adj = adj.toarray()
    if not isinstance(adj, torch.Tensor):
        return torch.from_numpy(np.asarray(adj)).float()
    return adj.float()


def adj_preprocess(adj) -> torch.Tensor:
    """Symmetrize, add self-loops and normalize one meta-path adjacency.

    A <- (A + A^T) / 2 + I,  A <- D^{-1/2} A D^{-1/2}.

    Shapes:
        adj: [N, N]
        return: FloatTensor [N, N]
    """
    adj = _as_dense_adj(adj)
    if adj.dim() != 2 or adj.size(0) != adj.size(1):
        raise ValueError(f"adjacency must be square [N, N], got {tuple(adj.shape)}")

    adj = (adj + adj.t()) / 2.0
    adj = adj + torch.eye(adj.shape[0], device=adj.device, dtype=adj.dtype)

    row_sum = torch.sum(adj, dim=1)
    d_inv_sqrt = torch.pow(row_sum.clamp_min(1e-12), -0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    return d_inv_sqrt.view(-1, 1) * adj * d_inv_sqrt.view(1, -1)


def _adj_to_edge_index(adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert one preprocessed adjacency to edge_index [2, E] and edge_weight [E]."""
    adj = adj.detach().cpu()
    src, dst = torch.nonzero(adj != 0, as_tuple=True)
    edge_index = torch.stack([src.long(), dst.long()], dim=0)
    edge_weight = adj[src, dst].float()
    return edge_index, edge_weight


def hetero_load_data(
    dataset_name: str,
    data_dir: str,
    standardize: bool = True,
    hetero_knn: int = 0,
) -> Tuple[
    List[np.ndarray], torch.Tensor, List[int], int, int, Optional[List[torch.Tensor]], Optional[List[torch.Tensor]]
]:
    """Load <data_dir>/<dataset_name>.mat in one of two meta-path view modes.

    Expected .mat keys:
        X:   [N, F] node feature matrix
        adj: 1 x V cell array, each A_v is a raw [N, N] meta-path adjacency
        Y:   [N] labels

    hetero_knn=0: features[v] = X and the model projects X with a GCN over the
        preprocessed A_v (returned as edge_index_views / edge_weight_views).
    hetero_knn=1: features[v] = A_v @ X with preprocessed A_v; no graphs are
        returned, so the trainer builds per-view KNN graphs as for multi-view data.

    Returns:
        features, labels, feature_dims, num_views, num_classes, edge_index_views, edge_weight_views
    """
    print(f"loading heterogeneous {dataset_name} data...")
    mat_path = os.path.join(data_dir, f"{dataset_name}.mat")
    if not os.path.exists(mat_path):
        raise FileNotFoundError(f"Heterogeneous dataset file not found: {mat_path}")

    data = scio.loadmat(mat_path)
    feature_np = np.asarray(data["X"]).astype("float32")

    raw_adj = data["adj"].flatten()
    num_views = len(raw_adj)
    adjs = [adj_preprocess(raw_adj[i].astype("float32")) for i in range(num_views)]
    use_hetero_knn = bool(hetero_knn)

    if use_hetero_knn:
        feature = torch.from_numpy(feature_np).float()
        features = []
        feature_dims = []
        for v, adj in enumerate(adjs):
            view_feature = adj @ feature
            view_np = view_feature.detach().cpu().numpy().astype("float32")
            features.append(view_np)
            feature_dims.append(view_np.shape[1])
            print(f"    Meta-path view {v}: preprocessed A_{v} @ X -> shape={view_np.shape}")
        edge_index_views = None
        edge_weight_views = None
    else:
        edge_pairs = [_adj_to_edge_index(adj) for adj in adjs]
        edge_index_views = [edge_index for edge_index, _ in edge_pairs]
        edge_weight_views = [edge_weight for _, edge_weight in edge_pairs]
        features = [feature_np.copy() for _ in range(num_views)]
        feature_dims = [feature_np.shape[1] for _ in range(num_views)]
        for v, edge_index in enumerate(edge_index_views):
            print(f"    Meta-path view {v}: X shape={feature_np.shape} | preprocessed A_{v} edges={edge_index.size(1)}")

    if standardize:
        features = standardize_features(features)

    labels_np = data["Y"].reshape(-1).astype("int64")
    labels_np = labels_np - labels_np.min()
    labels = torch.from_numpy(labels_np).long()
    num_classes = len(np.unique(labels_np))

    print(f"Hetero load complete | Views={num_views} | Dims={feature_dims} | Classes={num_classes}")
    if use_hetero_knn:
        print("Hetero graph mode: hetero_knn=1, KNN graphs will be built from A @ X views.")
    else:
        print("Hetero graph edges:", [edge_index.size(1) for edge_index in edge_index_views])
    return features, labels, feature_dims, num_views, num_classes, edge_index_views, edge_weight_views
