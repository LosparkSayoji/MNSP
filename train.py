"""Training objectives, the training loop and evaluation of MNSP."""

from __future__ import annotations

import copy
import os
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F

from dataloader import MultiViewData, build_knn_graph
from models.lbp import AlternatingMultiViewLBP, undirected_factor_mask
from models.proxy_network import build_model
from utils import LineLogger, save_json, set_seed, split_metrics

_LOSS_HISTORY_FILES = {
    "node_loss": "node_loss.txt",
    "z_loss": "consensus_loss.txt",
    "edge_loss": "intra_edge_loss.txt",
    "ego_loss": "ego_edge_loss.txt",
}


def _prepare_loss_history_files(out_dir: Path) -> Dict[str, Path]:
    paths = {name: out_dir / filename for name, filename in _LOSS_HISTORY_FILES.items()}
    for path in paths.values():
        path.write_text("epoch\tloss\n", encoding="utf-8")
    return paths


def _append_epoch_losses(paths: Dict[str, Path], epoch: int, losses: Dict[str, torch.Tensor]) -> None:
    for name, path in paths.items():
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{epoch}\t{losses[name].item():.10f}\n")


def _process_memory_stats_mb() -> Dict[str, float]:
    try:
        import psutil
    except ImportError:
        return {}
    info = psutil.Process(os.getpid()).memory_info()
    stats = {"process_rss_mb": info.rss / (1024**2)}
    peak_rss = getattr(info, "peak_wset", None)  # only reported on Windows
    if peak_rss is not None:
        stats["process_peak_rss_mb"] = peak_rss / (1024**2)
    return stats


def _save_representations_mat(path: Path, data: MultiViewData, output: Dict[str, object]) -> None:
    from scipy.io import savemat

    payload = {
        "representation": output["z_logits"].detach().cpu().numpy(),
        "label": data.y.detach().cpu().numpy(),
    }
    savemat(path, payload)


# ---------------------------------------------------------------------------
# Objectives
# ---------------------------------------------------------------------------


def _cross_entropy(logits: torch.Tensor, target: torch.Tensor, label_smoothing: float = 0.0) -> torch.Tensor:
    return F.cross_entropy(logits, target, reduction="mean", label_smoothing=label_smoothing)


def _empty_loss(reference: torch.Tensor) -> torch.Tensor:
    return reference.sum() * 0.0


def proxy_loss(
    data: MultiViewData,
    output: Dict[str, object],
    edge_supervision: str,
    lambda_node_loss: float,
    lambda_z_loss: float,
    lambda_edge_loss: float,
    lambda_ego_loss: float,
    mu_consistency: float,
    label_smoothing: float,
) -> Dict[str, torch.Tensor]:
    """MNSP proxy objective: supervise the pseudomarginals with the available labels.

    Node and consensus terms are cross-entropies on the training nodes; the intra-view
    edge term uses edges whose endpoints are labeled (see ``edge_supervision``); the
    ego-net term uses the pair (y_i, y_i) of every training node. The local consistency
    regularizer matches the marginals of every edge table to its node pseudomarginals
    (mean squared error). No CRF inference is run here.
    """
    y = data.y.long()
    c = data.num_classes
    train_mask = data.train_mask
    node_logits: List[torch.Tensor] = output["node_logits"]
    z_logits: torch.Tensor = output["z_logits"]
    edge_logits: List[torch.Tensor] = output["edge_logits"]
    ego_logits: List[torch.Tensor] = output["ego_logits"]
    tau_view: List[torch.Tensor] = output["tau_view"]
    tau_z: torch.Tensor = output["tau_z"]
    tau_intra: List[torch.Tensor] = output["tau_intra"]
    tau_ego: List[torch.Tensor] = output["tau_ego"]

    node_terms = [_cross_entropy(logits[train_mask], y[train_mask], label_smoothing) for logits in node_logits]
    node_loss = torch.stack(node_terms).mean()
    z_loss = _cross_entropy(z_logits[train_mask], y[train_mask], label_smoothing)

    edge_terms = []
    if lambda_edge_loss != 0:
        for v, logits in enumerate(edge_logits):
            src, dst = data.edge_index_views[v]
            if edge_supervision == "train_train":
                mask = train_mask[src] & train_mask[dst]
            elif edge_supervision == "any_labeled":
                mask = y[src].ge(0) & y[dst].ge(0)
            else:
                raise ValueError("edge_supervision must be train_train or any_labeled")
            if mask.any():
                pair_target = y[src[mask]] * c + y[dst[mask]]
                edge_terms.append(_cross_entropy(logits[mask].reshape(-1, c * c), pair_target, label_smoothing))
    edge_loss = torch.stack(edge_terms).mean() if edge_terms else _empty_loss(tau_z)

    ego_terms = []
    if lambda_ego_loss != 0:
        pair_target = y[train_mask] * c + y[train_mask]
        for logits in ego_logits:
            ego_terms.append(_cross_entropy(logits[train_mask].reshape(-1, c * c), pair_target, label_smoothing))
    ego_loss = torch.stack(ego_terms).mean() if ego_terms else _empty_loss(tau_z)

    # Local consistency: row/column sums of each edge table should equal its endpoint marginals.
    consistency_terms = []
    if mu_consistency > 0:
        for v, tau in enumerate(tau_intra):
            src, dst = data.edge_index_views[v]
            if tau.numel():
                consistency_terms.append(F.mse_loss(tau.sum(dim=2), tau_view[v][src]))
                consistency_terms.append(F.mse_loss(tau.sum(dim=1), tau_view[v][dst]))
        for v, tau in enumerate(tau_ego):
            consistency_terms.append(F.mse_loss(tau.sum(dim=2), tau_view[v]))
            consistency_terms.append(F.mse_loss(tau.sum(dim=1), tau_z))
    cons_loss = torch.stack(consistency_terms).mean() if consistency_terms else _empty_loss(tau_z)

    total = (
        lambda_node_loss * node_loss
        + lambda_z_loss * z_loss
        + lambda_edge_loss * edge_loss
        + lambda_ego_loss * ego_loss
        + mu_consistency * cons_loss
    )
    return {
        "loss": total,
        "node_loss": node_loss.detach(),
        "z_loss": z_loss.detach(),
        "edge_loss": edge_loss.detach(),
        "ego_loss": ego_loss.detach(),
        "cons_loss": cons_loss.detach(),
    }


def _categorical_entropy(prob: torch.Tensor) -> torch.Tensor:
    if prob.numel() == 0:
        return prob.new_zeros(prob.shape[:-1])
    return -(prob * prob.clamp_min(1e-12).log()).sum(dim=-1)


def _bethe_entropy(data: MultiViewData, beliefs: Dict[str, object]) -> torch.Tensor:
    """Bethe entropy of the coupled factor graph, evaluated at fixed LBP beliefs."""
    q_view: List[torch.Tensor] = beliefs["q_view"]
    q_z: torch.Tensor = beliefs["q_z"]
    q_intra: List[torch.Tensor] = beliefs["q_intra"]
    q_ego: List[torch.Tensor] = beliefs["q_ego"]
    n = data.num_nodes

    factor_entropy = q_z.new_zeros(())
    variable_entropy = q_z.new_zeros(())
    for v, edge_index in enumerate(data.edge_index_views):
        factor_mask = undirected_factor_mask(edge_index)
        factor_entropy = (
            factor_entropy + _categorical_entropy(q_intra[v][factor_mask].reshape(-1, data.num_classes**2)).sum()
        )
        factor_entropy = factor_entropy + _categorical_entropy(q_ego[v].reshape(n, -1)).sum()

        degree = q_z.new_ones(n)
        factor_edges = edge_index[:, factor_mask]
        if factor_edges.numel():
            ones = q_z.new_ones(factor_edges.size(1))
            degree.index_add_(0, factor_edges[0], ones)
            degree.index_add_(0, factor_edges[1], ones)
        variable_entropy = variable_entropy + ((1.0 - degree) * _categorical_entropy(q_view[v])).sum()

    z_degree = float(len(q_view))
    variable_entropy = variable_entropy + ((1.0 - z_degree) * _categorical_entropy(q_z)).sum()
    return factor_entropy + variable_entropy


def traditional_maximin_loss(
    data: MultiViewData,
    output: Dict[str, object],
    beliefs: Dict[str, object],
    edge_supervision: str,
) -> Dict[str, torch.Tensor]:
    """Baseline: maximin objective that updates the CRF potentials with LBP beliefs held fixed."""
    y = data.y.long()
    train_mask = data.train_mask
    theta_view: List[torch.Tensor] = output["theta_view"]
    phi_z: torch.Tensor = output["phi_z"]
    theta_intra: List[torch.Tensor] = output["theta_intra"]
    psi_ego: List[torch.Tensor] = output["psi_ego"]
    q_view: List[torch.Tensor] = beliefs["q_view"]
    q_z: torch.Tensor = beliefs["q_z"]
    q_intra: List[torch.Tensor] = beliefs["q_intra"]
    q_ego: List[torch.Tensor] = beliefs["q_ego"]

    z_gap = (q_z[train_mask] * phi_z[train_mask]).sum()
    z_gap = z_gap - phi_z[train_mask, y[train_mask]].sum()
    factor_count = int(train_mask.sum().item())

    node_gap = phi_z.new_zeros(())
    for v, theta in enumerate(theta_view):
        node_gap = node_gap + (q_view[v][train_mask] * theta[train_mask]).sum()
        node_gap = node_gap - theta[train_mask, y[train_mask]].sum()
        factor_count += int(train_mask.sum().item())

    edge_gap = phi_z.new_zeros(())
    for v, theta in enumerate(theta_intra):
        src, dst = data.edge_index_views[v]
        factor_mask = undirected_factor_mask(data.edge_index_views[v])
        if edge_supervision == "train_train":
            mask = factor_mask & train_mask[src] & train_mask[dst]
        elif edge_supervision == "any_labeled":
            mask = factor_mask & y[src].ge(0) & y[dst].ge(0)
        else:
            raise ValueError("edge_supervision must be train_train or any_labeled")
        if mask.any():
            edge_gap = edge_gap + (q_intra[v][mask] * theta[mask]).sum()
            edge_gap = edge_gap - theta[mask, y[src[mask]], y[dst[mask]]].sum()
            factor_count += int(mask.sum().item())

    ego_gap = phi_z.new_zeros(())
    for v, psi in enumerate(psi_ego):
        ego_gap = ego_gap + (q_ego[v][train_mask] * psi[train_mask]).sum()
        ego_gap = ego_gap - psi[train_mask, y[train_mask], y[train_mask]].sum()
        factor_count += int(train_mask.sum().item())

    normalizer = float(max(factor_count, 1))
    entropy = _bethe_entropy(data, beliefs)
    total = (node_gap + z_gap + edge_gap + ego_gap + entropy) / normalizer
    return {
        "loss": total,
        "node_loss": (node_gap / normalizer).detach(),
        "z_loss": (z_gap / normalizer).detach(),
        "edge_loss": (edge_gap / normalizer).detach(),
        "ego_loss": (ego_gap / normalizer).detach(),
        "cons_loss": (entropy / normalizer).detach(),
    }


def build_scheduler(optimizer: torch.optim.Optimizer, args):
    if args.scheduler == "none":
        return None
    if args.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs, eta_min=args.min_lr)
    if args.scheduler == "warmup_cosine":
        warmup_epochs = max(int(args.warmup_epochs), 0)
        if warmup_epochs <= 0:
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs, eta_min=args.min_lr)
        if warmup_epochs >= args.num_epochs:
            return torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.01, end_factor=1.0, total_iters=args.num_epochs
            )
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.num_epochs - warmup_epochs, eta_min=args.min_lr
        )
        return torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
    raise ValueError("scheduler must be one of none, cosine, warmup_cosine")


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class MNSPTrainer:
    def __init__(self, model, args, device: torch.device):
        self.model = model.to(device)
        self.args = args
        self.device = device

    def _ensure_graphs(self, data: MultiViewData) -> MultiViewData:
        """Build a KNN graph for every view unless the data already provides graphs."""
        if data.edge_index_views is not None and data.edge_weight_views is not None:
            return data
        edge_index_views, edge_weight_views = [], []
        for v, x in enumerate(data.x_views):
            edge_index, edge_weight = build_knn_graph(
                x,
                k=self.args.knn_k,
                metric=self.args.knn_metric,
                symmetric=self.args.knn_symmetric,
                weighted=self.args.knn_weight,
            )
            edge_index_views.append(edge_index)
            edge_weight_views.append(edge_weight)
            print(f"KNN graph view {v}: edges={edge_index.size(1)}")
        return data.clone_with_graphs(edge_index_views, edge_weight_views)

    def _run_lbp(self, output: Dict[str, object], data: MultiViewData) -> Dict[str, object]:
        lbp = AlternatingMultiViewLBP(
            num_classes=data.num_classes,
            max_iter=self.args.lbp_max_iter,
            tol=self.args.lbp_tol,
            damping=self.args.lbp_damping,
            inner_intra_steps=self.args.lbp_inner_intra_steps,
            inner_ego_steps=self.args.lbp_inner_ego_steps,
            product="sum" if self.args.use_traditional_maximin else self.args.lbp_product,
        )
        return lbp.run(
            theta_view=output["theta_view"],
            phi_z=output["phi_z"],
            theta_intra=output["theta_intra"],
            psi_ego=output["psi_ego"],
            edge_index_views=data.edge_index_views,
        )

    def _prepare_output_dir(self) -> Path:
        """Create the output folder; fall back to ./_fallback_results if it is not writable."""
        requested = Path(self.args.output_dir)
        fallback = Path(__file__).resolve().parent / "_fallback_results" / requested.name
        last_error = None
        for candidate in (requested, fallback):
            try:
                candidate.mkdir(parents=True, exist_ok=True)
                probe = candidate / ".write_test"
                probe.write_text("ok", encoding="utf-8")
                probe.unlink()
                if candidate != requested:
                    print(f"Warning: cannot write to {requested}; using {candidate}")
                    self.args.output_dir = str(candidate)
                return candidate
            except OSError as exc:
                last_error = exc
        raise OSError(f"Could not prepare output directory {requested}: {last_error}")

    @torch.no_grad()
    def evaluate(self, data: MultiViewData, run_lbp: bool) -> Dict[str, object]:
        """Predict with the consensus head (proxy read-out) and, if requested, with LBP."""
        self.model.eval()
        traditional_maximin = self.args.use_traditional_maximin
        run_lbp = bool(run_lbp or traditional_maximin)
        output = self.model(data, compute_structure=run_lbp, direct_crf=traditional_maximin)
        proxy_pred = output["tau_z"].argmax(dim=-1)
        proxy = split_metrics(proxy_pred, data.y, data.train_mask, data.val_mask, data.test_mask, data.num_classes)

        if run_lbp:
            lbp_result = self._run_lbp(output, data)
            refined_q = lbp_result["q_z"]
            refined_pred = refined_q.argmax(dim=-1)
            refined = split_metrics(
                refined_pred, data.y, data.train_mask, data.val_mask, data.test_mask, data.num_classes
            )
            delta = (refined_q - output["tau_z"]).abs()
            lbp_delta = {
                "qz_max_abs": delta.max().item(),
                "qz_mean_abs": delta.mean().item(),
                "pred_change": (refined_pred != proxy_pred).float().mean().item(),
            }
        else:
            lbp_result = {
                "q_view": output["tau_view"],
                "q_z": output["tau_z"],
                "num_iters": 0,
                "converged": True,
                "max_diff": 0.0,
            }
            refined_pred = proxy_pred
            refined = copy.deepcopy(proxy)
            lbp_delta = {"qz_max_abs": 0.0, "qz_mean_abs": 0.0, "pred_change": 0.0}

        return {
            "output": output,
            "proxy_pred": proxy_pred,
            "refined_pred": refined_pred,
            "proxy": proxy,
            "refined": refined,
            "lbp": lbp_result,
            "lbp_delta": lbp_delta,
        }

    def fit(self, data: MultiViewData) -> Dict[str, object]:
        """Train for args.num_epochs and keep the state with the best validation accuracy."""
        data = self._ensure_graphs(data).to(self.device)
        save_output = self.args.save_output
        save_loss_history = self.args.save_loss_history
        needs_artifact_dir = save_output or save_loss_history or self.args.save_representations
        out_dir = self._prepare_output_dir() if needs_artifact_dir else None
        logger = LineLogger(str(out_dir / "log.txt") if save_output and out_dir is not None else None)
        if save_output and out_dir is not None:
            save_json(out_dir / "config.json", vars(self.args))
        loss_history_paths = _prepare_loss_history_files(out_dir) if save_loss_history and out_dir is not None else {}

        if self.args.optimizer == "adamw":
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        elif self.args.optimizer == "adam":
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        else:
            raise ValueError("optimizer must be adam or adamw")

        scheduler = build_scheduler(optimizer, self.args)

        traditional_maximin = self.args.use_traditional_maximin
        eval_lbp_for_selection = traditional_maximin or self.args.selection_metric == "lbp"
        best_val, best_epoch, best_eval = -1.0, 0, None
        best_path = out_dir / "best.pt" if save_output and out_dir is not None else None
        best_state = None
        last_eval = None
        epoch_times: List[float] = []
        total_params = sum(parameter.numel() for parameter in self.model.parameters())
        trainable_params = sum(parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        logger.log(f"Model parameters: {total_params / 1e6:.4f}M")
        for epoch in range(1, self.args.num_epochs + 1):
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            epoch_start = time.perf_counter()
            self.model.train()
            optimizer.zero_grad()
            output = self.model(data, compute_structure=True, direct_crf=traditional_maximin)
            if traditional_maximin:
                beliefs = self._run_lbp(output, data)
                losses = traditional_maximin_loss(data, output, beliefs, edge_supervision=self.args.edge_supervision)
            else:
                losses = proxy_loss(
                    data,
                    output,
                    edge_supervision=self.args.edge_supervision,
                    lambda_node_loss=self.args.lambda_node_loss,
                    lambda_z_loss=self.args.lambda_z_loss,
                    lambda_edge_loss=self.args.lambda_edge_loss,
                    lambda_ego_loss=self.args.lambda_ego_loss,
                    mu_consistency=self.args.mu_consistency,
                    label_smoothing=self.args.label_smoothing,
                )
            losses["loss"].backward()
            if self.args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            if loss_history_paths:
                _append_epoch_losses(loss_history_paths, epoch, losses)

            logger.log(
                f"Epoch {epoch:03d} | loss={losses['loss'].item():.5f} | "
                f"node={losses['node_loss'].item():.5f} z={losses['z_loss'].item():.5f} "
                f"edge={losses['edge_loss'].item():.5f} ego={losses['ego_loss'].item():.5f} cons={losses['cons_loss'].item():.5f}"
            )
            if epoch % self.args.eval_every == 0 or epoch == self.args.num_epochs:
                last_eval = self.evaluate(data, run_lbp=eval_lbp_for_selection)
                selected = (
                    last_eval["refined"]["acc"]["val"] if eval_lbp_for_selection else last_eval["proxy"]["acc"]["val"]
                )
                local_name = "Unary" if traditional_maximin else "Proxy"
                logger.log(
                    f"{local_name} Acc: train={last_eval['proxy']['acc']['train']:.4f} "
                    f"val={last_eval['proxy']['acc']['val']:.4f} test={last_eval['proxy']['acc']['test']:.4f}"
                )
                if eval_lbp_for_selection:
                    inference_name = "Maximin LBP" if traditional_maximin else "LBP"
                    logger.log(
                        f"{inference_name} Acc: train={last_eval['refined']['acc']['train']:.4f} "
                        f"val={last_eval['refined']['acc']['val']:.4f} test={last_eval['refined']['acc']['test']:.4f} "
                        f"iter={last_eval['lbp']['num_iters']} max_diff={last_eval['lbp']['max_diff']:.6g}"
                    )
                # Ties go to the later epoch.
                if selected >= best_val:
                    best_val = selected
                    best_epoch = epoch
                    best_eval = last_eval
                    checkpoint = {
                        "epoch": epoch,
                        "best_val": best_val,
                        "model_state": {
                            key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()
                        },
                    }
                    if best_path is not None:
                        torch.save(checkpoint, best_path)
                    else:
                        best_state = checkpoint

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            epoch_times.append(time.perf_counter() - epoch_start)

        avg_epoch_time = sum(epoch_times) / len(epoch_times) if epoch_times else 0.0
        resource_stats = {
            "avg_epoch_time_sec": avg_epoch_time,
            "total_params": total_params,
            "trainable_params": trainable_params,
            **_process_memory_stats_mb(),
        }
        if self.device.type == "cuda":
            resource_stats["gpu_peak_allocated_mb"] = torch.cuda.max_memory_allocated(self.device) / (1024**2)
            resource_stats["gpu_peak_reserved_mb"] = torch.cuda.max_memory_reserved(self.device) / (1024**2)

        memory_parts = []
        if "process_rss_mb" in resource_stats:
            memory_parts.append(f"process_rss={resource_stats['process_rss_mb']:.2f}MB")
        if "process_peak_rss_mb" in resource_stats:
            memory_parts.append(f"process_peak_rss={resource_stats['process_peak_rss_mb']:.2f}MB")
        if "gpu_peak_allocated_mb" in resource_stats:
            memory_parts.append(f"gpu_peak_allocated={resource_stats['gpu_peak_allocated_mb']:.2f}MB")
            memory_parts.append(f"gpu_peak_reserved={resource_stats['gpu_peak_reserved_mb']:.2f}MB")
        memory_text = " | ".join(memory_parts) if memory_parts else "memory=unavailable"
        logger.log(
            f"Training Resources | avg_epoch_time={avg_epoch_time:.6f}s | {memory_text} | "
            f"parameters={total_params:,} (trainable={trainable_params:,})"
        )

        return {
            "model": self.model,
            "data": data,
            "best_epoch": best_epoch,
            "best_val": best_val,
            "best_eval": best_eval,
            "last_eval": last_eval,
            "best_state": best_state,
            "checkpoint": str(best_path) if best_path is not None else None,
            "output_dir": str(out_dir) if out_dir is not None else None,
            "training_stats": resource_stats,
        }


def train(data, feature_dims, num_classes, args, device: torch.device):
    args.seed = set_seed(args.seed, args.strict_deterministic, args.allow_tf32)
    print(f"Training Seed: {args.seed}")
    model = build_model(feature_dims, num_classes, args)
    trainer = MNSPTrainer(model, args, device)
    result = trainer.fit(data)
    result["trainer"] = trainer
    result["train_seed"] = args.seed
    return result


def test(train_result: Dict[str, object], args) -> Dict[str, object]:
    """Reload the validation-selected state and evaluate it on the test split."""
    trainer: MNSPTrainer = train_result["trainer"]
    checkpoint = train_result.get("best_state")
    if checkpoint is None:
        checkpoint_path = train_result.get("checkpoint")
        if checkpoint_path is None:
            raise RuntimeError("No best model state is available for evaluation")
        checkpoint = torch.load(checkpoint_path, map_location=trainer.device)
    if int(checkpoint["epoch"]) != int(train_result["best_epoch"]):
        raise RuntimeError("Loaded checkpoint does not match the validation-selected best epoch")
    trainer.model.load_state_dict(checkpoint["model_state"])
    run_lbp = bool(args.use_lbp_refine or args.use_traditional_maximin)
    eval_result = trainer.evaluate(train_result["data"], run_lbp=run_lbp)

    proxy_acc = eval_result["proxy"]["acc"]["test"]
    proxy_f1 = eval_result["proxy"]["f1"]["test"]
    refined_acc = eval_result["refined"]["acc"]["test"]
    refined_f1 = eval_result["refined"]["f1"]["test"]
    final_payload = {
        "best_epoch": int(checkpoint["epoch"]),
        "train_seed": train_result.get("train_seed"),
        "proxy_metrics": eval_result["proxy"],
        "refined_metrics": eval_result["refined"],
        "proxy_acc": proxy_acc,
        "proxy_f1": proxy_f1,
        "refined_acc": refined_acc,
        "refined_f1": refined_f1,
        "lbp": {
            "enabled": run_lbp,
            "converged": bool(eval_result["lbp"]["converged"]),
            "num_iters": int(eval_result["lbp"]["num_iters"]),
            "max_diff": float(eval_result["lbp"]["max_diff"]),
            "delta": eval_result["lbp_delta"],
        },
        "training_stats": train_result.get("training_stats", {}),
    }
    if args.save_representations:
        output_dir = train_result.get("output_dir")
        if output_dir is None:
            raise RuntimeError("An output directory is required to save representations")
        representation_path = Path(output_dir) / f"{args.dataset}.mat"
        _save_representations_mat(representation_path, train_result["data"], eval_result["output"])
        print(f"Representations saved to {representation_path}")
    if args.save_output:
        out_dir = Path(train_result["output_dir"])
        save_json(out_dir / "final_results.json", final_payload)
        torch.save(
            {
                "proxy_pred": eval_result["proxy_pred"].detach().cpu(),
                "final_pred": eval_result["refined_pred"].detach().cpu(),
            },
            out_dir / "predictions.pt",
        )
    return final_payload
