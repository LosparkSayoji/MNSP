"""Fusion of the view representations of a sample into its consensus node.

Every fusion module returns the fused representation and per-sample view weights [N, V].
"""

from typing import List, Tuple

import torch
from torch import nn

from .mlp import MLPBlock, init_linear


class MeanFusion(nn.Module):
    def forward(self, h_views: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.stack(h_views, dim=1)  # [N, V, H]
        weights = h.new_full((h.size(0), h.size(1)), 1.0 / h.size(1))
        return h.mean(dim=1), weights


class SumFusion(nn.Module):
    def forward(self, h_views: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.stack(h_views, dim=1)  # [N, V, H]
        weights = h.new_ones((h.size(0), h.size(1)))
        return h.sum(dim=1), weights


class ConcatFusion(nn.Module):
    def forward(self, h_views: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.stack(h_views, dim=1)  # [N, V, H]
        weights = h.new_full((h.size(0), h.size(1)), 1.0 / h.size(1))
        return torch.cat(h_views, dim=-1), weights


class AdaptiveFusion(nn.Module):
    """Learnable global view weights (softmax over views)."""

    def __init__(self, num_views: int):
        super().__init__()
        self.view_weights = nn.Parameter(torch.ones(num_views))

    def forward(self, h_views: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.stack(h_views, dim=1)  # [N, V, H]
        weights = torch.softmax(self.view_weights, dim=0)
        fused = (h * weights.view(1, -1, 1)).sum(dim=1)
        return fused, weights.view(1, -1).expand(h.size(0), -1)


class AttentionFusion(nn.Module):
    """Per-sample softmax attention over the views, scored by a small MLP."""

    def __init__(self, hidden_dim: int, dropout_rate: float, activation: str, norm: str):
        super().__init__()
        self.scorer = nn.Sequential(
            MLPBlock(hidden_dim, hidden_dim, dropout_rate, activation, norm, residual=True),
            nn.Linear(hidden_dim, 1),
        )
        init_linear(self.scorer[-1])

    def forward(self, h_views: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.stack(h_views, dim=1)  # [N, V, H]
        scores = self.scorer(h.reshape(-1, h.size(-1))).view(h.size(0), h.size(1))
        weights = torch.softmax(scores, dim=1)
        fused = (h * weights.unsqueeze(-1)).sum(dim=1)
        return fused, weights


def build_fusion(
    kind: str, hidden_dim: int, num_views: int, dropout_rate: float, activation: str, norm: str
) -> nn.Module:
    kind = kind.lower()
    if kind == "mean":
        return MeanFusion()
    if kind == "sum":
        return SumFusion()
    if kind == "concat":
        return ConcatFusion()
    if kind == "adaptive":
        return AdaptiveFusion(num_views)
    if kind == "attention":
        return AttentionFusion(hidden_dim, dropout_rate, activation, norm)
    raise ValueError("fusion must be one of mean, sum, adaptive, attention, concat")


def fusion_output_dim(kind: str, hidden_dim: int, num_views: int) -> int:
    """Width of the fused representation (concatenation multiplies it by the number of views)."""
    return hidden_dim * num_views if kind == "concat" else hidden_dim
