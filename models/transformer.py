"""Transformer encoders over the samples of a view and over the tokens of an ego-net."""

import torch
from torch import nn


def _valid_heads(hidden_dim: int, requested_heads: int) -> int:
    """Largest head count <= requested_heads that divides hidden_dim."""
    requested_heads = max(int(requested_heads), 1)
    for heads in range(min(requested_heads, hidden_dim), 0, -1):
        if hidden_dim % heads == 0:
            return heads
    return 1


class SampleTransformerEncoder(nn.Module):
    """Transformer over samples inside one view.

    Shapes:
        x: [N, hidden_dim]
        out: [N, hidden_dim]
    """

    def __init__(self, hidden_dim: int, layers: int, heads: int, ff_dim: int, dropout_rate: float):
        super().__init__()
        heads = _valid_heads(hidden_dim, heads)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=max(ff_dim, hidden_dim),
            dropout=dropout_rate,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=max(int(layers), 1))

    def forward(self, x: torch.Tensor, edge_index=None, edge_weight=None) -> torch.Tensor:
        del edge_index, edge_weight
        return self.encoder(x.unsqueeze(0)).squeeze(0)


class EgoTransformerEncoder(nn.Module):
    """Transformer over each sample's ego-net tokens.

    Shapes:
        tokens: [N, V + 1, hidden_dim]
        out: [N, V + 1, hidden_dim]
    """

    def __init__(self, hidden_dim: int, layers: int, heads: int, ff_dim: int, dropout_rate: float):
        super().__init__()
        heads = _valid_heads(hidden_dim, heads)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=max(ff_dim, hidden_dim),
            dropout=dropout_rate,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=max(int(layers), 1))

    def forward(self, tokens: torch.Tensor, edge_index=None, edge_weight=None) -> torch.Tensor:
        del edge_index, edge_weight
        return self.encoder(tokens)
