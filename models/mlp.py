"""MLP building blocks shared by projectors, encoders and prediction heads."""

from typing import List

import torch
from torch import nn


def activation_layer(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "elu":
        return nn.ELU()
    if name == "silu":
        return nn.SiLU()
    if name == "leaky_relu":
        return nn.LeakyReLU(0.1)
    raise ValueError(f"Unsupported activation: {name}")


def norm_layer(name: str, dim: int) -> nn.Module:
    name = name.lower()
    if name == "batch":
        return nn.BatchNorm1d(dim)
    if name == "layer":
        return nn.LayerNorm(dim)
    if name == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported norm: {name}")


def init_linear(module: nn.Module) -> None:
    """Kaiming-normal weights and zero bias for linear layers."""
    if isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class MLPBlock(nn.Module):
    """Linear -> norm -> activation -> dropout, with an optional residual connection.

    Shapes:
        x: [M, in_dim]
        out: [M, out_dim]
    """

    def __init__(
        self, in_dim: int, out_dim: int, dropout_rate: float, activation: str, norm: str, residual: bool = False
    ):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        out = self.norm(out)
        out = self.activation(out)
        out = self.dropout(out)
        if self.residual_proj is not None:
            out = out + self.residual_proj(x)
        return out


class MLPStack(nn.Module):
    """Small MLP used by projectors, encoders, and heads.

    ``layers`` counts the linear layers; with ``layers=0`` it is a single linear map.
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
        layers = max(int(layers), 0)
        if layers == 0:
            self.net = nn.Linear(in_dim, out_dim)
            init_linear(self.net)
            return
        dims: List[int] = [in_dim]
        dims.extend([hidden_dim] * max(layers - 1, 0))
        dims.append(out_dim)
        modules = []
        for i in range(len(dims) - 2):
            modules.append(
                MLPBlock(dims[i], dims[i + 1], dropout_rate, activation, norm, residual and dims[i] == dims[i + 1])
            )
        final = nn.Linear(dims[-2], dims[-1])
        init_linear(final)
        modules.append(final)
        self.net = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPProjector(nn.Module):
    """Project one raw view into the shared hidden space.

    Shapes:
        x_v: [N, d_v]
        h_v: [N, hidden_dim]
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        projector_hidden_dim: int,
        layers: int,
        dropout_rate: float,
        input_dropout_rate: float,
        activation: str,
        norm: str,
    ):
        super().__init__()
        self.input_dropout = nn.Dropout(input_dropout_rate) if input_dropout_rate > 0 else nn.Identity()
        self.net = MLPStack(
            in_dim=in_dim,
            out_dim=hidden_dim,
            hidden_dim=projector_hidden_dim,
            layers=layers,
            dropout_rate=dropout_rate,
            activation=activation,
            norm=norm,
            residual=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.input_dropout(x.float()))


class MLPEncoder(nn.Module):
    """Token-wise MLP encoder.

    Shapes:
        x: [N, hidden_dim] or [N, T, hidden_dim]
        out: same shape as x
    """

    def __init__(
        self,
        hidden_dim: int,
        layers: int,
        expand_factor: float,
        dropout_rate: float,
        activation: str,
        norm: str,
        residual: bool,
    ):
        super().__init__()
        inner_dim = max(int(round(hidden_dim * expand_factor)), hidden_dim)
        self.net = MLPStack(
            in_dim=hidden_dim,
            out_dim=hidden_dim,
            hidden_dim=inner_dim,
            layers=layers,
            dropout_rate=dropout_rate,
            activation=activation,
            norm=norm,
            residual=residual,
        )

    def forward(self, x: torch.Tensor, edge_index=None, edge_weight=None) -> torch.Tensor:
        del edge_index, edge_weight
        if x.dim() == 2:
            return self.net(x)
        n, t, h = x.shape
        return self.net(x.reshape(n * t, h)).view(n, t, h)
