"""Multi-head graph attention layers (implemented without torch-geometric)."""

from typing import Optional

import torch
from torch import nn

from .gcn import add_self_loops, index_sum
from .mlp import activation_layer, init_linear, norm_layer


class GATLayer(nn.Module):
    """Lightweight multi-head GAT layer without torch-geometric.

    Shapes:
        x: [N, in_dim]
        edge_index: [2, E]
        edge_weight: [E]
        out: [N, out_dim]
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        heads: int,
        merge: str,
        dropout_rate: float,
        attn_dropout_rate: float,
        negative_slope: float,
        activation: str,
        norm: str,
        residual: bool,
    ):
        super().__init__()
        self.heads = max(int(heads), 1)
        self.out_dim = out_dim
        self.merge = merge
        if self.merge not in ("mean", "concat"):
            raise ValueError("gat merge must be mean or concat")
        self.proj = nn.Linear(in_dim, out_dim * self.heads, bias=False)
        self.out_proj = (
            nn.Linear(out_dim * self.heads, out_dim, bias=False) if self.merge == "concat" else nn.Identity()
        )
        self.att_src = nn.Parameter(torch.empty(self.heads, out_dim))
        self.att_dst = nn.Parameter(torch.empty(self.heads, out_dim))
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.attn_dropout = nn.Dropout(attn_dropout_rate) if attn_dropout_rate > 0 else nn.Identity()
        self.norm = norm_layer(norm, out_dim)
        self.activation = activation_layer(activation)
        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.residual_proj = None
        if residual:
            self.residual_proj = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim, bias=False)
            init_linear(self.residual_proj)
        init_linear(self.proj)
        init_linear(self.out_proj)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        num_nodes = x.size(0)
        edge_index, edge_weight = add_self_loops(edge_index, edge_weight, num_nodes, x.dtype)
        src, dst = edge_index
        h = self.proj(x).view(num_nodes, self.heads, self.out_dim)
        scores = (h[src] * self.att_src.unsqueeze(0)).sum(-1) + (h[dst] * self.att_dst.unsqueeze(0)).sum(-1)
        scores = self.leaky_relu(scores).clamp(min=-10.0, max=10.0)
        exp_scores = torch.exp(scores) * edge_weight.clamp_min(1e-12).unsqueeze(-1)
        denom = index_sum(dst, exp_scores, num_nodes)
        alpha = exp_scores / denom[dst].clamp_min(1e-12)
        alpha = self.attn_dropout(alpha)
        out_heads = index_sum(dst, h[src] * alpha.unsqueeze(-1), num_nodes)
        if self.merge == "concat":
            out = self.out_proj(out_heads.reshape(num_nodes, self.heads * self.out_dim))
        else:
            out = out_heads.mean(dim=1)
        out = self.norm(out)
        out = self.activation(out)
        out = self.dropout(out)
        if self.residual_proj is not None:
            out = out + self.residual_proj(x)
        return out


class GATEncoder(nn.Module):
    """A stack of GAT layers with constant width."""

    def __init__(
        self,
        hidden_dim: int,
        layers: int,
        heads: int,
        merge: str,
        dropout_rate: float,
        attn_dropout_rate: float,
        negative_slope: float,
        activation: str,
        norm: str,
        residual: bool,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                GATLayer(
                    hidden_dim,
                    hidden_dim,
                    heads=heads,
                    merge=merge,
                    dropout_rate=dropout_rate,
                    attn_dropout_rate=attn_dropout_rate,
                    negative_slope=negative_slope,
                    activation=activation,
                    norm=norm,
                    residual=residual,
                )
                for _ in range(max(int(layers), 1))
            ]
        )

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, edge_index, edge_weight)
        return x
