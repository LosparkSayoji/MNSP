"""Multi-view data loading, stratified splitting and per-view KNN graph construction."""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np
import scipy.io as scio
import torch


@dataclass
class MultiViewData:
    """Container of one multi-view dataset with its split and graphs.

    Shapes:
        x_views[v]: [N, d_v]
        y: [N]
        train/val/test_mask: [N]
        edge_index_views[v]: [2, E_v]
        edge_weight_views[v]: [E_v]
    """

    x_views: List[torch.Tensor]
    y: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    edge_index_views: Optional[List[torch.Tensor]] = None
    edge_weight_views: Optional[List[torch.Tensor]] = None
    num_views: Optional[int] = None
    num_classes: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.x_views:
            raise ValueError("x_views must contain at least one view")
        n = self.x_views[0].size(0)
        for v, x in enumerate(self.x_views):
            if x.dim() != 2 or x.size(0) != n:
                raise ValueError(f"x_views[{v}] must be [N, d_v], got {tuple(x.shape)}")
            if not torch.isfinite(x).all():
                raise ValueError(f"x_views[{v}] contains NaN/Inf")
        if self.y.dim() != 1 or self.y.size(0) != n:
            raise ValueError(f"y must be [N], got {tuple(self.y.shape)}")
        for name, mask in (("train_mask", self.train_mask), ("val_mask", self.val_mask), ("test_mask", self.test_mask)):
            if mask.dtype != torch.bool or mask.shape != (n,):
                raise ValueError(f"{name} must be BoolTensor[N], got {tuple(mask.shape)} {mask.dtype}")

        self.num_views = len(self.x_views) if self.num_views is None else int(self.num_views)
        self.num_classes = int(self.y.max().item()) + 1 if self.num_classes is None else int(self.num_classes)
        if self.num_views != len(self.x_views):
            raise ValueError("num_views does not match len(x_views)")

        if self.edge_index_views is not None:
            if len(self.edge_index_views) != self.num_views:
                raise ValueError("edge_index_views length must equal num_views")
            for v, edge_index in enumerate(self.edge_index_views):
                if edge_index.dtype != torch.long or edge_index.dim() != 2 or edge_index.size(0) != 2:
                    raise ValueError(f"edge_index_views[{v}] must be LongTensor[2, E]")
                if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= n):
                    raise ValueError(f"edge_index_views[{v}] contains invalid node ids")
        if self.edge_weight_views is not None:
            if len(self.edge_weight_views) != self.num_views:
                raise ValueError("edge_weight_views length must equal num_views")
            for v, weight in enumerate(self.edge_weight_views):
                if weight.dim() != 1:
                    raise ValueError(f"edge_weight_views[{v}] must be Tensor[E]")
                if self.edge_index_views is not None and weight.size(0) != self.edge_index_views[v].size(1):
                    raise ValueError(f"edge_weight_views[{v}] length does not match edge_index_views[{v}]")

    @property
    def num_nodes(self) -> int:
        return self.y.size(0)

    @property
    def view_dims(self) -> List[int]:
        return [x.size(1) for x in self.x_views]

    def to(self, device: torch.device) -> "MultiViewData":
        return MultiViewData(
            x_views=[x.to(device) for x in self.x_views],
            y=self.y.to(device),
            train_mask=self.train_mask.to(device),
            val_mask=self.val_mask.to(device),
            test_mask=self.test_mask.to(device),
            edge_index_views=(
                [e.to(device) for e in self.edge_index_views] if self.edge_index_views is not None else None
            ),
            edge_weight_views=(
                [w.to(device) for w in self.edge_weight_views] if self.edge_weight_views is not None else None
            ),
            num_views=self.num_views,
            num_classes=self.num_classes,
        )

    def clone_with_graphs(
        self, edge_index_views: List[torch.Tensor], edge_weight_views: List[torch.Tensor]
    ) -> "MultiViewData":
        return MultiViewData(
            x_views=self.x_views,
            y=self.y,
            train_mask=self.train_mask,
            val_mask=self.val_mask,
            test_mask=self.test_mask,
            edge_index_views=edge_index_views,
            edge_weight_views=edge_weight_views,
            num_views=self.num_views,
            num_classes=self.num_classes,
        )


def _as_sample_feature_matrix(feature_set: np.ndarray, num_samples: int, dataset: str) -> np.ndarray:
    """Cast one view to float32 and orient it as [N, d] (some .mat files store [d, N])."""
    feature_set = feature_set.astype("float32")
    if feature_set.shape[0] != num_samples and feature_set.T.shape[0] == num_samples:
        feature_set = feature_set.T
    if feature_set.shape[0] != num_samples:
        raise ValueError(f"{dataset}: feature shape {feature_set.shape} does not match label count {num_samples}")
    return feature_set


def standardize_features(features: List[np.ndarray]) -> List[np.ndarray]:
    """Z-score every view with statistics computed on all samples."""
    scaled = []
    for x in features:
        mean = x.mean(axis=0, keepdims=True)
        std = x.std(axis=0, keepdims=True)
        scaled.append(((x - mean) / np.maximum(std, 1e-6)).astype("float32"))
    return scaled


def _standardize_with_train(features: List[np.ndarray], train_idx: torch.Tensor) -> List[np.ndarray]:
    """Z-score every view with statistics computed on the training samples only."""
    idx = train_idx.cpu().numpy() if torch.is_tensor(train_idx) else np.asarray(train_idx)
    scaled = []
    for x in features:
        mean = x[idx].mean(axis=0, keepdims=True)
        std = x[idx].std(axis=0, keepdims=True)
        scaled.append((x - mean) / np.maximum(std, 1e-6))
    return scaled


def mv_load_data(dataset_name: str, data_dir: str, standardize: bool = True):
    """Load <data_dir>/<dataset_name>.mat with a 1 x V cell array "X" of views and labels "Y"."""
    print(f"==> Loading dataset: {dataset_name}")
    mat_path = os.path.join(data_dir, f"{dataset_name}.mat")
    if not os.path.exists(mat_path):
        raise FileNotFoundError(f"Dataset file not found: {mat_path}")

    data = scio.loadmat(mat_path)
    labels_np = data["Y"].reshape(-1).astype("int64")
    labels_np = labels_np - labels_np.min()
    labels = torch.from_numpy(labels_np).long()
    num_samples = labels.numel()

    features, feature_dims = [], []
    for i, view_data in enumerate(data["X"].flatten()):
        view_data = _as_sample_feature_matrix(view_data, num_samples, dataset_name)
        features.append(view_data)
        feature_dims.append(view_data.shape[1])
        print(f"    View {i}: shape={view_data.shape}")

    if standardize:
        features = standardize_features(features)

    num_views = len(features)
    num_classes = len(np.unique(labels_np))
    print(f"==> Load complete | Views={num_views} | Dims={feature_dims} | Classes={num_classes}")
    return features, labels, feature_dims, num_views, num_classes


def mv_generate_permutation(
    labels: Union[torch.Tensor, np.ndarray], args
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stratified split: per class, round(count * ratio) (at least one) samples go to train and to val."""
    rng = np.random.RandomState(args.seed)
    y = labels.cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)
    unique_labels, counts = np.unique(y, return_counts=True)
    train_quota = {label: max(round(count * args.train_ratio), 1) for label, count in zip(unique_labels, counts)}
    val_quota = {label: max(round(count * args.val_ratio), 1) for label, count in zip(unique_labels, counts)}

    train_idx, val_idx, test_idx = [], [], []
    train_counter, val_counter = defaultdict(int), defaultdict(int)
    for idx in rng.permutation(len(y)):
        label = y[idx]
        if train_counter[label] < train_quota[label]:
            train_counter[label] += 1
            train_idx.append(idx)
        elif val_counter[label] < val_quota[label]:
            val_counter[label] += 1
            val_idx.append(idx)
        else:
            test_idx.append(idx)
    return torch.LongTensor(train_idx), torch.LongTensor(val_idx), torch.LongTensor(test_idx)


def indices_to_masks(num_samples: int, train_idx: torch.Tensor, val_idx: torch.Tensor, test_idx: torch.Tensor):
    train_mask = torch.zeros(num_samples, dtype=torch.bool)
    val_mask = torch.zeros(num_samples, dtype=torch.bool)
    test_mask = torch.zeros(num_samples, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True
    return train_mask, val_mask, test_mask


def build_multiview_data(
    features,
    labels,
    train_idx,
    val_idx,
    test_idx,
    num_views,
    num_classes,
    standardize_with_train: bool = False,
) -> MultiViewData:
    train_mask, val_mask, test_mask = indices_to_masks(labels.numel(), train_idx, val_idx, test_idx)
    if standardize_with_train:
        features = _standardize_with_train(features, train_idx)
    print(f"Split counts | train={train_mask.sum().item()} val={val_mask.sum().item()} test={test_mask.sum().item()}")
    return MultiViewData(
        x_views=[torch.from_numpy(x).float() for x in features],
        y=labels.long(),
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        edge_index_views=None,
        edge_weight_views=None,
        num_views=num_views,
        num_classes=num_classes,
    )


def _make_weights_from_distances(
    distances: torch.Tensor,
    mode: str,
    metric: str,
) -> torch.Tensor:
    if mode == "binary":
        return torch.ones_like(distances)
    if mode == "cosine":
        if metric != "cosine":
            raise ValueError('knn_weight="cosine" requires knn_metric="cosine"')
        sim = (1.0 - distances).clamp(-1.0, 1.0)
        return ((sim + 1.0) * 0.5).clamp_min(1e-12)
    if mode == "rbf":
        positive = distances[distances > 0]
        sigma = (
            positive.median() if positive.numel() else torch.tensor(1.0, device=distances.device, dtype=distances.dtype)
        )
        return torch.exp(-(distances**2) / (2.0 * sigma.clamp_min(1e-6) ** 2)).clamp_min(1e-12)
    raise ValueError(f"unknown knn weight mode: {mode}")


def build_knn_graph(
    x: torch.Tensor,
    k: int = 10,
    metric: str = "cosine",
    symmetric: bool = True,
    weighted: Union[bool, str] = "cosine",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build a per-view KNN graph without self-loops or duplicate edges.

    Shapes:
        x: [N, d]
        edge_index: [2, E]
        edge_weight: [E]
    """
    if x.dim() != 2:
        raise ValueError(f"x must be [N, d], got {tuple(x.shape)}")
    n = x.size(0)
    if n <= 1:
        return torch.empty(2, 0, dtype=torch.long), x.new_empty(0)
    k_eff = min(max(int(k), 1), n - 1)
    weight_mode = "rbf" if weighted is True else "binary" if weighted is False else weighted

    if metric not in ("cosine", "euclidean"):
        raise ValueError("metric must be cosine or euclidean")
    try:
        from sklearn.neighbors import NearestNeighbors
    except ImportError as exc:
        raise ImportError(
            "scikit-learn is required for KNN graph construction. Please install scikit-learn in this environment."
        ) from exc

    x_np = x.detach().cpu().float().numpy()
    nbrs = NearestNeighbors(n_neighbors=k_eff + 1, metric=metric, algorithm="auto")
    distances_np, indices_np = nbrs.fit(x_np).kneighbors(x_np, return_distance=True)

    # The first neighbor returned by sklearn is usually the query node itself.
    nn_idx_np = indices_np[:, 1 : k_eff + 1]
    nn_dist_np = distances_np[:, 1 : k_eff + 1]
    src = torch.arange(n, dtype=torch.long).repeat_interleave(k_eff)
    dst = torch.from_numpy(nn_idx_np.reshape(-1)).long()
    distances = torch.from_numpy(nn_dist_np.reshape(-1)).to(dtype=x.dtype)

    if symmetric:
        src, dst = torch.cat([src, dst], dim=0), torch.cat([dst, src], dim=0)
        distances = torch.cat([distances, distances], dim=0)
    # Drop self-loops, then keep one copy of every directed edge (sorted by src * n + dst).
    mask = src != dst
    src, dst, distances = src[mask], dst[mask], distances[mask]
    if src.numel():
        keys_np = src.numpy() * n + dst.numpy()
        keys_np, keep_np = np.unique(keys_np, return_index=True)
        keep = torch.from_numpy(keep_np).long()
        keys = torch.from_numpy(keys_np).long()
        src = torch.div(keys, n, rounding_mode="floor")
        dst = keys % n
        distances = distances[keep]

    edge_weight = _make_weights_from_distances(distances.to(device=x.device), weight_mode, metric)
    edge_index = torch.stack([src.to(device=x.device).long(), dst.to(device=x.device).long()], dim=0)
    return edge_index, edge_weight
