"""Weighted GCN layers (implemented without torch-geometric) and the ego-net star graph."""

from typing import List, Optional

import torch
from torch import nn

from .mlp import activation_layer, init_linear, norm_layer


def index_sum(index: torch.Tensor, values: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Scatter-add values by index.

    Shapes:
        index: [E]
        values: [E, ...]
        out: [dim_size, ...]
    """
    out = values.new_zeros((dim_size,) + tuple(values.shape[1:]))
    if values.numel():
        out.index_add_(0, index.to(torch.long), values)
    return out


def add_self_loops(edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor], num_nodes: int, dtype: torch.dtype):
    """Append a unit-weight self-loop for every node (unit weights are used if edge_weight is None)."""
    loop = torch.arange(num_nodes, device=edge_index.device, dtype=torch.long)
    loop_index = torch.stack([loop, loop], dim=0)
    loop_weight = torch.ones(num_nodes, device=edge_index.device, dtype=dtype)
    if edge_weight is None:
        edge_weight = torch.ones(edge_index.size(1), device=edge_index.device, dtype=dtype)
    return torch.cat([edge_index, loop_index], dim=1), torch.cat([edge_weight.to(dtype), loop_weight], dim=0)


class GCNLayer(nn.Module):
    """Weighted GCN layer with symmetric degree normalization and an optional residual.

    Shapes:
        x: [N, in_dim]
        edge_index: [2, E] with source -> target edges
        edge_weight: [E]
        out: [N, out_dim]
    """

    def __init__(self, in_dim: int, out_dim: int, dropout_rate: float, activation: str, norm: str, residual: bool):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.norm = norm_layer(norm, out_dim)
        self.activation = activation_layer(activation)
        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.residual_proj = None
        if residual:
            self.residual_proj = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim, bias=False)
            init_linear(self.residual_proj)
        init_linear(self.linear)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        num_nodes = x.size(0)
        edge_index, edge_weight = add_self_loops(edge_index, edge_weight, num_nodes, x.dtype)
        src, dst = edge_index
        weight = edge_weight.clamp_min(1e-12)
        degree = index_sum(dst, weight, num_nodes)
        norm_weight = weight / (degree[src].clamp_min(1e-6).sqrt() * degree[dst].clamp_min(1e-6).sqrt())
        agg = index_sum(dst, x[src] * norm_weight.unsqueeze(-1), num_nodes)
        out = self.linear(agg)
        out = self.norm(out)
        out = self.activation(out)
        out = self.dropout(out)
        if self.residual_proj is not None:
            out = out + self.residual_proj(x)
        return out


class GCNEncoder(nn.Module):
    """A stack of GCN layers with constant width."""

    def __init__(self, hidden_dim: int, layers: int, dropout_rate: float, activation: str, norm: str, residual: bool):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                GCNLayer(hidden_dim, hidden_dim, dropout_rate, activation, norm, residual)
                for _ in range(max(int(layers), 1))
            ]
        )

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, edge_index, edge_weight)
        return x


def build_ego_star_graph(num_samples: int, num_views: int, device: torch.device, dtype: torch.dtype):
    """Build the bidirectional edges z_i <-> x_i^(v) of every sample's ego-net.

    Node order per sample is [view_0, ..., view_{V-1}, z].
    Shapes:
        edge_index: [2, 2 * N * V]
        edge_weight: [2 * N * V]
    """
    tokens = num_views + 1
    base = torch.arange(num_samples, device=device, dtype=torch.long) * tokens
    z = base + num_views
    src_list: List[torch.Tensor] = []
    dst_list: List[torch.Tensor] = []
    for v in range(num_views):
        view_node = base + v
        src_list.extend([view_node, z])
        dst_list.extend([z, view_node])
    edge_index = torch.stack([torch.cat(src_list), torch.cat(dst_list)], dim=0)
    edge_weight = torch.ones(edge_index.size(1), device=device, dtype=dtype)
    return edge_index, edge_weight
