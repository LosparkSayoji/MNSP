"""The MNSP proxy network: encoders over the multi-view graph and heads that output
node and edge pseudomarginals of the coupled multi-view CRF."""

from typing import Any, Dict, List, Tuple

import torch
from torch import nn

from dataloader import MultiViewData
from utils import assert_finite

from .fusion import build_fusion, fusion_output_dim
from .gat import GATEncoder
from .gcn import GCNEncoder, build_ego_star_graph, index_sum
from .heads import EgoEdgeHead, IntraEdgeHead, PredictionHead
from .lbp import construct_potentials, symmetrize_pair_potentials
from .mlp import MLPEncoder, MLPProjector, activation_layer, init_linear, norm_layer
from .transformer import EgoTransformerEncoder, SampleTransformerEncoder


def _build_encoder(kind: str, args, transformer_cls, role: str) -> nn.Module:
    """Build one encoder; ``transformer_cls`` selects the sample- or ego-net-level Transformer."""
    if kind == "mlp":
        return MLPEncoder(
            args.hidden_dim,
            args.mlp_encoder_layers,
            args.mlp_expand_factor,
            args.dropout_rate,
            args.activation,
            args.norm,
            args.residual,
        )
    if kind == "gcn":
        return GCNEncoder(
            args.hidden_dim, args.gcn_layers, args.dropout_rate, args.activation, args.norm, args.residual
        )
    if kind == "gat":
        return GATEncoder(
            args.hidden_dim,
            args.gat_layers,
            args.gat_heads,
            args.gat_merge,
            args.dropout_rate,
            args.gat_attn_dropout,
            args.gat_negative_slope,
            args.activation,
            args.norm,
            args.residual,
        )
    if kind == "transformer":
        return transformer_cls(
            args.hidden_dim, args.transformer_layers, args.transformer_heads, args.transformer_ff_dim, args.dropout_rate
        )
    raise ValueError(f"unknown {role}: {kind}")


class InterViewEncoder(nn.Module):
    """Encoder over each sample's ego-net {x_i^(1), ..., x_i^(V), z_i}.

    Graph encoders (GCN/GAT) run on a star graph that links every view token to the
    consensus token of the same sample; MLP/Transformer encoders act on the tokens directly.

    Shapes:
        tokens: [N, V + 1, H], node order [view_0, ..., view_{V-1}, z]
        out: [N, V + 1, H]
    """

    def __init__(self, kind: str, num_views: int, args):
        super().__init__()
        self.kind = kind.lower()
        self.num_views = int(num_views)
        self.encoder = _build_encoder(self.kind, args, EgoTransformerEncoder, "inter-view encoder")

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.kind in ("mlp", "transformer"):
            return self.encoder(tokens)
        n, token_count, hidden_dim = tokens.shape
        flat = tokens.reshape(n * token_count, hidden_dim)
        edge_index, edge_weight = build_ego_star_graph(n, self.num_views, tokens.device, tokens.dtype)
        flat = self.encoder(flat, edge_index, edge_weight)
        return flat.view(n, token_count, hidden_dim)


class MNSPLayer(nn.Module):
    """One layer: intra-view encoding, view fusion into the consensus node, inter-view encoding."""

    def __init__(self, num_views: int, args):
        super().__init__()
        self.num_views = int(num_views)
        self.view_encoders = nn.ModuleList(
            [
                _build_encoder(args.view_encoder.lower(), args, SampleTransformerEncoder, "view encoder")
                for _ in range(num_views)
            ]
        )
        self.fusion = build_fusion(
            args.fusion, args.hidden_dim, num_views, args.dropout_rate, args.activation, args.norm
        )
        fused_dim = fusion_output_dim(args.fusion, args.hidden_dim, num_views)
        if fused_dim == args.hidden_dim:
            self.z_projector = nn.Identity()
        else:
            self.z_projector = PredictionHead(
                fused_dim,
                args.hidden_dim,
                args.hidden_dim,
                layers=1,
                dropout_rate=args.dropout_rate,
                activation=args.activation,
                norm=args.norm,
                residual=False,
            )
        self.inter_encoder = InterViewEncoder(args.inter_encoder, num_views, args)

    def forward(
        self,
        h_views: List[torch.Tensor],
        edge_index_views: List[torch.Tensor],
        edge_weight_views: List[torch.Tensor],
    ) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]:
        # Intra-view update; each h_views[v] is [N, H].
        updated_views = []
        for v, encoder in enumerate(self.view_encoders):
            updated_views.append(encoder(h_views[v], edge_index_views[v], edge_weight_views[v]))

        # Consensus node z_i from the views of the same sample: [N, H].
        fused_z, fusion_weights = self.fusion(updated_views)
        h_z = self.z_projector(fused_z)

        # Ego-net update over [view tokens, z token]: [N, V + 1, H].
        tokens = torch.cat([torch.stack(updated_views, dim=1), h_z.unsqueeze(1)], dim=1)
        tokens = self.inter_encoder(tokens)
        return [tokens[:, v, :] for v in range(self.num_views)], tokens[:, self.num_views, :], fusion_weights


class HeteroGCNProjector(nn.Module):
    """Project raw heterogeneous node features into one meta-path view (A_v X W).

    The adjacency is already normalized by the heterogeneous data loader, so its
    weights are used as they are.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        projector_hidden_dim: int,
        layers: int,
        dropout_rate: float,
        input_dropout_rate: float,
        activation: str,
        norm: str,
    ):
        super().__init__()
        self.input_dropout = nn.Dropout(input_dropout_rate) if input_dropout_rate > 0 else nn.Identity()
        layers = max(int(layers), 1)
        inner_dim = int(projector_hidden_dim) if projector_hidden_dim is not None else int(out_dim)
        dims = [int(in_dim)] + [inner_dim] * max(layers - 1, 0) + [int(out_dim)]
        self.linears = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.activations = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        for src_dim, dst_dim in zip(dims[:-1], dims[1:]):
            linear = nn.Linear(src_dim, dst_dim)
            init_linear(linear)
            self.linears.append(linear)
            self.norms.append(norm_layer(norm, dst_dim))
            self.activations.append(activation_layer(activation))
            self.dropouts.append(nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity())

    @staticmethod
    def _aggregate(x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        weight = edge_weight.to(device=x.device, dtype=x.dtype)
        return index_sum(dst, x[src] * weight.unsqueeze(-1), x.size(0))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        h = self.input_dropout(x.float())
        for linear, norm, activation, dropout in zip(self.linears, self.norms, self.activations, self.dropouts):
            h = self._aggregate(h, edge_index, edge_weight)
            h = linear(h)
            h = norm(h)
            h = activation(h)
            h = dropout(h)
        return h


class MNSP(nn.Module):
    """MNSP proxy network.

    Forward output shapes:
        tau_view[v]: [N, C]       view-node pseudomarginals
        tau_z: [N, C]             consensus-node pseudomarginals (used for prediction)
        tau_intra[v]: [E_v, C, C] intra-view edge pseudomarginals
        tau_ego[v]: [N, C, C]     view-consensus (ego-net) edge pseudomarginals
    plus the logits and the CRF potentials built from these pseudomarginals.
    """

    def __init__(self, view_dims: List[int], num_classes: int, args):
        super().__init__()
        self.view_dims = list(view_dims)
        self.num_views = len(view_dims)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(args.hidden_dim)
        self.eps = 1e-12
        self.lambda_intra = args.lambda_intra
        self.lambda_ego = args.lambda_ego
        self.data_mode = getattr(args, "data_mode", "multiview").lower()
        self.use_hetero_gcn_projector = self.data_mode == "hetero" and not bool(getattr(args, "hetero_knn", 0))

        if self.use_hetero_gcn_projector:
            self.projectors = nn.ModuleList(
                [
                    HeteroGCNProjector(
                        in_dim=dim,
                        out_dim=args.hidden_dim,
                        projector_hidden_dim=getattr(args, "hetero_projector_hidden_dim", None) or args.hidden_dim,
                        layers=getattr(args, "hetero_projector_layers", 1),
                        dropout_rate=args.dropout_rate,
                        input_dropout_rate=args.input_dropout_rate,
                        activation=args.activation,
                        norm=args.norm,
                    )
                    for dim in view_dims
                ]
            )
        else:
            self.projectors = nn.ModuleList(
                [
                    MLPProjector(
                        in_dim=dim,
                        hidden_dim=args.hidden_dim,
                        projector_hidden_dim=args.projector_hidden_dim,
                        layers=args.projector_layers,
                        dropout_rate=args.dropout_rate,
                        input_dropout_rate=args.input_dropout_rate,
                        activation=args.activation,
                        norm=args.norm,
                    )
                    for dim in view_dims
                ]
            )
        self.layers = nn.ModuleList([MNSPLayer(self.num_views, args) for _ in range(max(int(args.num_layers), 1))])

        def node_head():
            return PredictionHead(
                args.hidden_dim,
                num_classes,
                args.node_head_hidden_dim,
                args.node_head_layers,
                args.dropout_rate,
                args.activation,
                args.norm,
                args.residual,
            )

        def edge_head(head_cls):
            return head_cls(
                args.hidden_dim,
                num_classes,
                args.edge_head_hidden_dim,
                args.edge_head_layers,
                args.dropout_rate,
                args.activation,
                args.norm,
                args.residual,
            )

        # Heads are either shared by all views or view-specific.
        if args.shared_node_head:
            self.node_head = node_head()
            self.node_heads = None
        else:
            self.node_head = None
            self.node_heads = nn.ModuleList([node_head() for _ in range(self.num_views)])
        self.z_head = node_head()

        if args.shared_edge_head:
            self.intra_edge_head = edge_head(IntraEdgeHead)
            self.ego_edge_head = edge_head(EgoEdgeHead)
            self.intra_edge_heads = None
            self.ego_edge_heads = None
        else:
            self.intra_edge_head = None
            self.ego_edge_head = None
            self.intra_edge_heads = nn.ModuleList([edge_head(IntraEdgeHead) for _ in range(self.num_views)])
            self.ego_edge_heads = nn.ModuleList([edge_head(EgoEdgeHead) for _ in range(self.num_views)])

    def _node_head(self, v: int) -> nn.Module:
        return self.node_head if self.node_head is not None else self.node_heads[v]

    def _intra_edge_head(self, v: int) -> nn.Module:
        return self.intra_edge_head if self.intra_edge_head is not None else self.intra_edge_heads[v]

    def _ego_edge_head(self, v: int) -> nn.Module:
        return self.ego_edge_head if self.ego_edge_head is not None else self.ego_edge_heads[v]

    def _simplex(self, logits: torch.Tensor, name: str) -> torch.Tensor:
        """Softmax kept strictly positive, then renormalized."""
        tau = torch.softmax(logits, dim=-1).clamp_min(self.eps)
        tau = tau / tau.sum(dim=-1, keepdim=True).clamp_min(self.eps)
        assert_finite(name, tau)
        return tau

    def forward(
        self,
        data: MultiViewData,
        compute_structure: bool = True,
        direct_crf: bool = False,
    ) -> Dict[str, Any]:
        """Return node pseudomarginals and, if ``compute_structure``, edge pseudomarginals and
        CRF potentials. With ``direct_crf`` the head logits are used as potentials directly
        (traditional maximin baseline); otherwise potentials are built from the pseudomarginals."""
        if data.num_views != self.num_views:
            raise ValueError(f"data has {data.num_views} views but model expects {self.num_views}")
        if data.num_classes != self.num_classes:
            raise ValueError(f"data has {data.num_classes} classes but model expects {self.num_classes}")
        if data.edge_index_views is None or data.edge_weight_views is None:
            raise ValueError("data.edge_index_views and data.edge_weight_views must be built before forward")

        n, c = data.num_nodes, self.num_classes
        if self.use_hetero_gcn_projector:
            h_views = [
                projector(x, data.edge_index_views[v], data.edge_weight_views[v])
                for v, (projector, x) in enumerate(zip(self.projectors, data.x_views))
            ]
        else:
            h_views = [projector(x) for projector, x in zip(self.projectors, data.x_views)]
        h_z = None
        fusion_weights = None
        for layer in self.layers:
            h_views, h_z, fusion_weights = layer(h_views, data.edge_index_views, data.edge_weight_views)
        if h_z is None:
            raise RuntimeError("MNSP has no layers")

        node_logits, tau_view = [], []
        for v, h in enumerate(h_views):
            if h.shape != (n, self.hidden_dim):
                raise RuntimeError(f"h_views[{v}] shape mismatch: {tuple(h.shape)}")
            logits = self._node_head(v)(h)
            node_logits.append(logits)
            tau_view.append(self._simplex(logits, f"tau_view[{v}]"))

        z_logits = self.z_head(h_z)
        tau_z = self._simplex(z_logits, "tau_z")

        output: Dict[str, Any] = {
            "h_views": h_views,
            "h_z": h_z,
            "fusion_weights": fusion_weights,
            "node_logits": node_logits,
            "z_logits": z_logits,
            "tau_view": tau_view,
            "tau_z": tau_z,
        }
        if not compute_structure:
            return output

        edge_logits, tau_intra = [], []
        for v in range(self.num_views):
            logits = self._intra_edge_head(v)(h_views[v], data.edge_index_views[v], data.edge_weight_views[v])
            edge_logits.append(logits)
            tau = self._simplex(logits, f"tau_intra[{v}]").view(-1, c, c)
            tau_intra.append(tau)

        ego_logits, tau_ego = [], []
        for v in range(self.num_views):
            logits = self._ego_edge_head(v)(h_views[v], h_z)
            ego_logits.append(logits)
            tau = self._simplex(logits, f"tau_ego[{v}]").view(n, c, c)
            tau_ego.append(tau)

        if direct_crf:
            theta_intra = []
            for v, logits in enumerate(edge_logits):
                raw_theta = (
                    self.lambda_intra
                    * data.edge_weight_views[v].to(logits.dtype).view(-1, 1, 1)
                    * logits.view(-1, c, c)
                )
                theta_intra.append(symmetrize_pair_potentials(raw_theta, data.edge_index_views[v]))
            potentials = {
                "theta_view": node_logits,
                "phi_z": z_logits,
                "theta_intra": theta_intra,
                "psi_ego": [self.lambda_ego * logits.view(n, c, c) for logits in ego_logits],
            }
        else:
            potentials = construct_potentials(
                tau_view=tau_view,
                tau_z=tau_z,
                tau_intra=tau_intra,
                tau_ego=tau_ego,
                edge_index_views=data.edge_index_views,
                edge_weight_views=data.edge_weight_views,
                lambda_intra=self.lambda_intra,
                lambda_ego=self.lambda_ego,
                eps=self.eps,
            )
        output.update(
            {
                "edge_logits": edge_logits,
                "ego_logits": ego_logits,
                "tau_intra": tau_intra,
                "tau_ego": tau_ego,
                **potentials,
            }
        )
        return output


def build_model(feature_dims, num_classes, args) -> MNSP:
    return MNSP(feature_dims, num_classes, args)
