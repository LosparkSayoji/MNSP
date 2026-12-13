"""Coupled multi-view CRF: potentials built from pseudomarginals and alternating loopy BP."""

import math
from typing import Dict, List

import torch

from .gcn import index_sum


def _safe_log(prob: torch.Tensor, eps: float) -> torch.Tensor:
    return prob.clamp_min(eps).log()


def _clamp(x: torch.Tensor, enabled: bool, min_value: float = -20.0, max_value: float = 20.0) -> torch.Tensor:
    return x.clamp(min=min_value, max=max_value) if enabled else x


def construct_potentials(
    tau_view: List[torch.Tensor],
    tau_z: torch.Tensor,
    tau_intra: List[torch.Tensor],
    tau_ego: List[torch.Tensor],
    edge_index_views: List[torch.Tensor],
    edge_weight_views: List[torch.Tensor],
    lambda_intra: float = 1.0,
    lambda_ego: float = 1.0,
    eps: float = 1e-12,
    clamp_potentials: bool = True,
) -> Dict[str, object]:
    """Convert proxy pseudomarginals into log CRF potentials.

    Unary potentials are log q; pairwise potentials are log q_ij / (q_i q_j), scaled by
    lambda (and by the edge weight for intra-view edges). All potentials are clamped to
    [-20, 20] by default.

    Shapes:
        tau_view[v]: [N, C]
        tau_z: [N, C]
        tau_intra[v]: [E_v, C, C]
        tau_ego[v]: [N, C, C]
    """
    num_views = len(tau_view)
    theta_view = [_clamp(_safe_log(tau, eps), clamp_potentials) for tau in tau_view]
    phi_z = _clamp(_safe_log(tau_z, eps), clamp_potentials)
    theta_intra, psi_ego = [], []

    for v in range(num_views):
        src, dst = edge_index_views[v]
        denom = tau_view[v][src].unsqueeze(2) * tau_view[v][dst].unsqueeze(1)
        raw_theta = _safe_log(tau_intra[v], eps) - _safe_log(denom, eps)
        weighted_theta = lambda_intra * edge_weight_views[v].to(raw_theta.dtype).view(-1, 1, 1) * raw_theta
        theta_intra.append(_clamp(weighted_theta, clamp_potentials))

        ego_denom = tau_view[v].unsqueeze(2) * tau_z.unsqueeze(1)
        raw_psi = _safe_log(tau_ego[v], eps) - _safe_log(ego_denom, eps)
        psi_ego.append(_clamp(lambda_ego * raw_psi, clamp_potentials))

    return {
        "theta_view": theta_view,
        "phi_z": phi_z,
        "theta_intra": theta_intra,
        "psi_ego": psi_ego,
    }


def _reverse_mapping(edge_index: torch.Tensor) -> torch.Tensor:
    """For every directed edge (s, t), the index of (t, s), or -1 if it does not exist."""
    src, dst = edge_index[0].detach().cpu().tolist(), edge_index[1].detach().cpu().tolist()
    pos = {(s, t): i for i, (s, t) in enumerate(zip(src, dst))}
    rev = [pos.get((t, s), -1) for s, t in zip(src, dst)]
    return torch.tensor(rev, dtype=torch.long, device=edge_index.device)


def undirected_factor_mask(edge_index: torch.Tensor) -> torch.Tensor:
    """Select one directed entry for every bidirectional edge factor."""
    reverse = _reverse_mapping(edge_index)
    if (reverse < 0).any():
        raise ValueError("Traditional maximin requires bidirectional intra-view edges")
    edge_ids = torch.arange(edge_index.size(1), device=edge_index.device)
    return edge_ids <= reverse


def symmetrize_pair_potentials(
    potentials: torch.Tensor,
    edge_index: torch.Tensor,
) -> torch.Tensor:
    """Tie the two message directions of each undirected pairwise factor."""
    reverse = _reverse_mapping(edge_index)
    if (reverse < 0).any():
        raise ValueError("Traditional maximin requires bidirectional intra-view edges")
    return 0.5 * (potentials + potentials[reverse].transpose(1, 2))


def _incoming_sum(edge_index: torch.Tensor, messages: torch.Tensor, num_nodes: int) -> torch.Tensor:
    return index_sum(edge_index[1], messages, num_nodes)


def _normalize_log_messages(messages: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(messages, dim=-1)


def _joint_softmax(log_scores: torch.Tensor) -> torch.Tensor:
    shape = log_scores.shape
    return torch.softmax(log_scores.reshape(shape[0], -1), dim=-1).reshape(shape)


def _log_mix(old: torch.Tensor, proposed: torch.Tensor, damping: float) -> torch.Tensor:
    if damping <= 0:
        return _normalize_log_messages(proposed)
    if damping >= 1:
        return _normalize_log_messages(old)
    mixed = torch.logaddexp(math.log(damping) + old, math.log1p(-damping) + proposed)
    return _normalize_log_messages(mixed)


class AlternatingMultiViewLBP:
    """Alternating intra-view and ego-net message passing in log space.

    Each iteration
        1. updates the intra-view messages on every view graph;
        2. updates the inter-view messages between each view node y_i^(v) and z_i;
        3. recomputes the beliefs q_i^(v) and q_i^z.
    ``product="sum"`` gives sum-product (marginals), ``"max"`` gives max-product.
    Messages are damped and the loop stops when the beliefs change by less than ``tol``.
    """

    def __init__(
        self,
        num_classes: int,
        max_iter: int = 50,
        tol: float = 1e-4,
        damping: float = 0.3,
        inner_intra_steps: int = 1,
        inner_ego_steps: int = 1,
        product: str = "max",
    ):
        if product not in ("sum", "max"):
            raise ValueError("product must be sum or max")
        self.num_classes = int(num_classes)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.damping = float(damping)
        self.inner_intra_steps = max(int(inner_intra_steps), 1)
        self.inner_ego_steps = max(int(inner_ego_steps), 1)
        self.product = product
        self.history: List[float] = []

    def _reduce_source_classes(self, scores: torch.Tensor) -> torch.Tensor:
        # scores: [E or N, C_source, C_target] -> [E or N, C_target]
        if self.product == "sum":
            return torch.logsumexp(scores, dim=1)
        return scores.max(dim=1).values

    @torch.no_grad()
    def run(
        self,
        theta_view: List[torch.Tensor],
        phi_z: torch.Tensor,
        theta_intra: List[torch.Tensor],
        psi_ego: List[torch.Tensor],
        edge_index_views: List[torch.Tensor],
    ) -> Dict[str, object]:
        n, c = phi_z.shape
        if c != self.num_classes:
            raise ValueError("phi_z class dimension does not match num_classes")
        num_views = len(theta_view)
        device, dtype = phi_z.device, phi_z.dtype
        log_uniform = -math.log(c)

        # Directed messages for x_j -> x_i on each view graph: [E_v, C].
        msg_intra = [
            torch.full((edge_index_views[v].size(1), c), log_uniform, device=device, dtype=dtype)
            for v in range(num_views)
        ]
        # Ego messages y_i^(v) -> z_i and z_i -> y_i^(v): [N, C].
        msg_y_to_z = [torch.full((n, c), log_uniform, device=device, dtype=dtype) for _ in range(num_views)]
        msg_z_to_y = [torch.full((n, c), log_uniform, device=device, dtype=dtype) for _ in range(num_views)]
        reverse = [_reverse_mapping(edge_index_views[v]) for v in range(num_views)]

        q_view = [torch.softmax(theta_view[v], dim=-1) for v in range(num_views)]
        q_z = torch.softmax(phi_z, dim=-1)
        prev_q_view, prev_q_z = None, None
        converged, max_diff = False, float("inf")
        self.history = []

        for iteration in range(1, self.max_iter + 1):
            # 1. Fix ego messages, update intra-view messages on KNN graphs.
            for _ in range(self.inner_intra_steps):
                for v in range(num_views):
                    if edge_index_views[v].size(1) == 0:
                        continue
                    src = edge_index_views[v][0]
                    incoming = _incoming_sum(edge_index_views[v], msg_intra[v], n)
                    incoming_except = incoming[src].clone()
                    rev = reverse[v]
                    has_rev = rev >= 0
                    if has_rev.any():
                        incoming_except[has_rev] -= msg_intra[v][rev[has_rev]]
                    base = theta_view[v][src] + incoming_except + msg_z_to_y[v][src]
                    proposed = self._reduce_source_classes(base.unsqueeze(2) + theta_intra[v])
                    msg_intra[v] = _log_mix(msg_intra[v], proposed, self.damping)

            # 2. Fix intra messages, update ego-net y <-> z messages.
            for _ in range(self.inner_ego_steps):
                old_y_to_z = [m.clone() for m in msg_y_to_z]
                old_z_to_y = [m.clone() for m in msg_z_to_y]
                incoming_intra = [_incoming_sum(edge_index_views[v], msg_intra[v], n) for v in range(num_views)]
                sum_y_to_z = torch.stack(old_y_to_z, dim=0).sum(dim=0)
                for v in range(num_views):
                    view_base = theta_view[v] + incoming_intra[v]
                    proposed_yz = self._reduce_source_classes(view_base.unsqueeze(2) + psi_ego[v])
                    msg_y_to_z[v] = _log_mix(old_y_to_z[v], proposed_yz, self.damping)

                    z_base = phi_z + sum_y_to_z - old_y_to_z[v]
                    if self.product == "sum":
                        proposed_zy = torch.logsumexp(z_base.unsqueeze(1) + psi_ego[v], dim=2)
                    else:
                        proposed_zy = (z_base.unsqueeze(1) + psi_ego[v]).max(dim=2).values
                    msg_z_to_y[v] = _log_mix(old_z_to_y[v], proposed_zy, self.damping)

            # 3. Recompute beliefs.
            q_view = []
            for v in range(num_views):
                incoming = _incoming_sum(edge_index_views[v], msg_intra[v], n)
                q_view.append(torch.softmax(theta_view[v] + incoming + msg_z_to_y[v], dim=-1))
            q_z = torch.softmax(phi_z + torch.stack(msg_y_to_z, dim=0).sum(dim=0), dim=-1)

            if prev_q_z is not None:
                diffs = [(q_view[v] - prev_q_view[v]).abs().max().item() for v in range(num_views)]
                diffs.append((q_z - prev_q_z).abs().max().item())
                max_diff = max(diffs)
                self.history.append(max_diff)
                if max_diff < self.tol:
                    converged = True
                    break
            else:
                self.history.append(float("inf"))
            prev_q_view = [q.clone() for q in q_view]
            prev_q_z = q_z.clone()

        incoming_intra = [_incoming_sum(edge_index_views[v], msg_intra[v], n) for v in range(num_views)]
        q_intra = []
        for v in range(num_views):
            src, dst = edge_index_views[v]
            if src.numel() == 0:
                q_intra.append(theta_intra[v].new_empty((0, c, c)))
                continue

            src_cavity = theta_view[v][src] + incoming_intra[v][src] + msg_z_to_y[v][src]
            rev = reverse[v]
            has_rev = rev >= 0
            if has_rev.any():
                src_cavity = src_cavity.clone()
                src_cavity[has_rev] -= msg_intra[v][rev[has_rev]]

            dst_cavity = theta_view[v][dst] + incoming_intra[v][dst] + msg_z_to_y[v][dst] - msg_intra[v]
            pair_scores = src_cavity.unsqueeze(2) + theta_intra[v] + dst_cavity.unsqueeze(1)
            q_intra.append(_joint_softmax(pair_scores))

        q_ego = []
        sum_y_to_z = torch.stack(msg_y_to_z, dim=0).sum(dim=0)
        for v in range(num_views):
            view_cavity = theta_view[v] + incoming_intra[v]
            z_cavity = phi_z + sum_y_to_z - msg_y_to_z[v]
            pair_scores = view_cavity.unsqueeze(2) + psi_ego[v] + z_cavity.unsqueeze(1)
            q_ego.append(_joint_softmax(pair_scores))

        return {
            "q_view": q_view,
            "q_z": q_z,
            "q_intra": q_intra,
            "q_ego": q_ego,
            "num_iters": iteration,
            "converged": converged,
            "max_diff": max_diff,
            "history": list(self.history),
        }
