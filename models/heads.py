"""Prediction heads for node and edge pseudomarginals."""

import torch
from torch import nn

from .mlp import MLPStack


class PredictionHead(nn.Module):
    """Generic MLP prediction head.

    Shapes:
        x: [M, in_dim]
        logits: [M, out_dim]
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int,
        layers: int,
        dropout_rate: float,
        activation: str,
        norm: str,
        residual: bool,
    ):
        super().__init__()
        self.net = MLPStack(
            in_dim=in_dim,
            out_dim=out_dim,
            hidden_dim=hidden_dim,
            layers=layers,
            dropout_rate=dropout_rate,
            activation=activation,
            norm=norm,
            residual=residual,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class IntraEdgeHead(nn.Module):
    """Predict intra-view edge pseudomarginals from [h_i, h_j, |h_i - h_j|, h_i * h_j, w_ij].

    Shapes:
        h: [N, H]
        edge_index: [2, E]
        edge_weight: [E]
        logits: [E, C * C]
    """

    def __init__(
        self,
        hidden_dim: int,
        num_classes: int,
        head_hidden_dim: int,
        layers: int,
        dropout_rate: float,
        activation: str,
        norm: str,
        residual: bool,
    ):
        super().__init__()
        self.head = PredictionHead(
            hidden_dim * 4 + 1,
            num_classes * num_classes,
            head_hidden_dim,
            layers,
            dropout_rate,
            activation,
            norm,
            residual,
        )

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        hi, hj = h[src], h[dst]
        ew = edge_weight.to(h.dtype).view(-1, 1)
        edge_feat = torch.cat([hi, hj, (hi - hj).abs(), hi * hj, ew], dim=-1)
        return self.head(edge_feat)


class EgoEdgeHead(nn.Module):
    """Predict view-consensus (y_i^(v), z_i) edge pseudomarginals.

    Shapes:
        h_view: [N, H]
        h_z: [N, H]
        logits: [N, C * C]
    """

    def __init__(
        self,
        hidden_dim: int,
        num_classes: int,
        head_hidden_dim: int,
        layers: int,
        dropout_rate: float,
        activation: str,
        norm: str,
        residual: bool,
    ):
        super().__init__()
        self.head = PredictionHead(
            hidden_dim * 4, num_classes * num_classes, head_hidden_dim, layers, dropout_rate, activation, norm, residual
        )

    def forward(self, h_view: torch.Tensor, h_z: torch.Tensor) -> torch.Tensor:
        pair_feat = torch.cat([h_view, h_z, (h_view - h_z).abs(), h_view * h_z], dim=-1)
        return self.head(pair_feat)
