"""Seeding, device selection, metrics and result logging."""

import datetime
import json
import os
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch


class LineLogger:
    """Print messages and optionally append them to a text file."""

    def __init__(self, path: Optional[str] = None):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("", encoding="utf-8")

    def log(self, message: str) -> None:
        print(message)
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(message + "\n")


def assert_finite(name: str, tensor: torch.Tensor) -> None:
    if not torch.isfinite(tensor).all():
        bad = (~torch.isfinite(tensor)).nonzero(as_tuple=False)
        first = bad[0].tolist() if bad.numel() else []
        raise ValueError(f"{name} contains NaN/Inf at index {first}")


def set_seed(seed: int, strict_deterministic: bool = False, allow_tf32: bool = True) -> int:
    """Seed Python, NumPy and PyTorch, and configure cuDNN/TF32 determinism."""
    seed = int(seed) % (2**32)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = allow_tf32
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(strict_deterministic)
    return seed


def select_training_seeds(
    split_seed: int,
    rep_num: int,
    specified_seeds: Optional[Iterable[int]] = None,
) -> List[int]:
    """Return one training seed per repetition, drawn deterministically from the split seed."""
    if specified_seeds is not None:
        seeds = [int(seed) % (2**32) for seed in specified_seeds]
        if len(seeds) != 5:
            raise ValueError("specified_seeds must contain exactly five training seeds")
        return seeds

    if rep_num <= 1:
        return [int(split_seed)]
    rng = np.random.RandomState(int(split_seed) % (2**32))
    return [int(seed) for seed in rng.choice(100000, size=rep_num, replace=False)]


def setup_device(args) -> torch.device:
    if args.no_cuda or args.device == "cpu" or not torch.cuda.is_available():
        if args.device != "cpu" and not torch.cuda.is_available():
            print(f"Warning: requested cuda:{args.device}, but CUDA is unavailable. Using CPU.")
        return torch.device("cpu")
    if str(args.device).startswith("cuda"):
        return torch.device(args.device)
    return torch.device(f"cuda:{args.device}")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def accuracy(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    if mask.sum().item() == 0:
        return 0.0
    return (pred[mask] == target[mask]).float().mean().item()


def macro_f1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, num_classes: int) -> float:
    """Macro-F1 over the classes that occur in the prediction or the target."""
    if mask.sum().item() == 0:
        return 0.0
    pred_m, target_m = pred[mask], target[mask]
    scores = []
    for cls in range(num_classes):
        tp = ((pred_m == cls) & (target_m == cls)).sum().float()
        fp = ((pred_m == cls) & (target_m != cls)).sum().float()
        fn = ((pred_m != cls) & (target_m == cls)).sum().float()
        denom = 2 * tp + fp + fn
        if denom.item() > 0:
            scores.append((2 * tp / denom).item())
    return float(sum(scores) / len(scores)) if scores else 0.0


def split_metrics(
    pred: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
    num_classes: int,
) -> Dict[str, Dict[str, float]]:
    return {
        "acc": {
            "train": accuracy(pred, y, train_mask),
            "val": accuracy(pred, y, val_mask),
            "test": accuracy(pred, y, test_mask),
        },
        "f1": {
            "train": macro_f1(pred, y, train_mask, num_classes),
            "val": macro_f1(pred, y, val_mask, num_classes),
            "test": macro_f1(pred, y, test_mask, num_classes),
        },
    }


def summarize(values: Iterable[float]):
    """Mean and (population) standard deviation."""
    values = list(values)
    return float(np.mean(values)), float(np.std(values))


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Result file (<res_path>/<dataset>.txt): configuration, summary and per-run details
# ---------------------------------------------------------------------------


def _join_items(items: List[tuple]) -> str:
    return " | ".join(f"{key}={value}" for key, value in items)


def _section(title: str, width: int = 113) -> str:
    return title.center(width, "-")


def _format_run_config(args, metrics_list: List[Dict[str, object]]) -> str:
    train_seeds = [m["train_seed"] for m in metrics_list]
    train_seed_text = _join_items([(f"rep_{i + 1}", seed) for i, seed in enumerate(train_seeds)])
    return (
        f"{'=' * 113}\n"
        f"{'=' * 113}\n"
        f"Experiment: timestamp={datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | data_mode={args.data_mode} | "
        f"hetero_knn={args.hetero_knn} | dataset={args.dataset} | "
        f"rep_num={args.rep_num} | split_seed={args.seed} | Train Seeds: {train_seed_text} | "
        f"Ratio: train={args.train_ratio} | val={args.val_ratio} | test={args.test_ratio} | KNN: k={args.knn_k}"
    )


def _format_parameter_sections(args) -> str:
    hetero_projector_hidden = args.hetero_projector_hidden_dim or args.hidden_dim
    hetero_mode = "knn_from_Ax" if args.hetero_knn else "gcn_projector"
    model_line_1 = _join_items(
        [
            ("hidden_dim", args.hidden_dim),
            ("num_layers", args.num_layers),
            ("view_encoder", args.view_encoder),
            ("inter_encoder", args.inter_encoder),
            ("fusion", args.fusion),
            ("dropout", args.dropout_rate),
            ("input_dropout", args.input_dropout_rate),
            ("activation", args.activation),
            ("norm", args.norm),
        ]
    )
    model_line_2 = _join_items(
        [
            ("residual", args.residual),
            ("projector_layers", args.projector_layers),
            ("projector_hidden", args.projector_hidden_dim),
            ("mlp_layers", args.mlp_encoder_layers),
            ("mlp_expand", args.mlp_expand_factor),
            ("gcn_layers", args.gcn_layers),
            ("gat_layers", args.gat_layers),
            ("gat_heads", args.gat_heads),
            ("gat_merge", args.gat_merge),
            ("trans_layers", args.transformer_layers),
            ("trans_heads", args.transformer_heads),
            ("trans_ff", args.transformer_ff_dim),
        ]
    )
    return "\n".join(
        [
            _section("Model Hyperparameters"),
            model_line_1,
            model_line_2,
            _section("Heterogeneous GCN Projector"),
            _join_items(
                [
                    ("mode", hetero_mode),
                    ("hetero_knn", args.hetero_knn),
                    ("layers", args.hetero_projector_layers),
                    ("hidden", hetero_projector_hidden),
                    ("out_dim", args.hidden_dim),
                    ("dropout", args.dropout_rate),
                    ("input_dropout", args.input_dropout_rate),
                    ("activation", args.activation),
                    ("norm", args.norm),
                ]
            ),
            _section("Proxy Heads"),
            _join_items(
                [
                    ("node_layers", args.node_head_layers),
                    ("node_hidden", args.node_head_hidden_dim),
                    ("edge_layers", args.edge_head_layers),
                    ("edge_hidden", args.edge_head_hidden_dim),
                    ("shared_node", args.shared_node_head),
                    ("shared_edge", args.shared_edge_head),
                ]
            ),
            _section("Optimization"),
            _join_items(
                [
                    ("epochs", args.num_epochs),
                    ("optimizer", args.optimizer),
                    ("lr", args.lr),
                    ("weight_decay", args.weight_decay),
                    ("scheduler", args.scheduler),
                    ("warmup_epochs", args.warmup_epochs),
                    ("min_lr", args.min_lr),
                    ("grad_clip", args.grad_clip),
                    ("label_smoothing", args.label_smoothing),
                    ("eval_every", args.eval_every),
                ]
            ),
            _section("Learning Objective"),
            _join_items(
                [
                    ("use_traditional_maximin", args.use_traditional_maximin),
                    ("lambda_node", args.lambda_node_loss),
                    ("lambda_z", args.lambda_z_loss),
                    ("lambda_edge", args.lambda_edge_loss),
                    ("lambda_ego", args.lambda_ego_loss),
                    ("mu_consistency", args.mu_consistency),
                    ("edge_supervision", args.edge_supervision),
                    ("selection_metric", args.selection_metric),
                ]
            ),
            _section("LBP Refine"),
            _join_items(
                [
                    ("use_lbp_refine", args.use_lbp_refine),
                    ("max_iter", args.lbp_max_iter),
                    ("tol", args.lbp_tol),
                    ("damping", args.lbp_damping),
                    ("product", args.lbp_product),
                    ("inner_intra", args.lbp_inner_intra_steps),
                    ("inner_ego", args.lbp_inner_ego_steps),
                    ("lambda_intra", args.lambda_intra),
                    ("lambda_ego", args.lambda_ego),
                ]
            ),
        ]
    )


def _summary_line(title: str, acc_values: List[float], f1_values: List[float]) -> str:
    acc_mean, acc_std = summarize(acc_values)
    f1_mean, f1_std = summarize(f1_values)
    return f"{title}: ACC={acc_mean:.4f} +/- {acc_std:.4f} | F1={f1_mean:.4f} +/- {f1_std:.4f}"


def _split_summary_inline(metrics_list: List[Dict[str, object]], key: str) -> str:
    parts = []
    for split in ("train", "val", "test"):
        acc_values = [m[key]["acc"][split] for m in metrics_list]
        f1_values = [m[key]["f1"][split] for m in metrics_list]
        parts.append(_summary_line(split, acc_values, f1_values))
    return "  ".join(parts)


def _rep_detail(metrics_list: List[Dict[str, object]]) -> str:
    rows = [_section("Per-repetition")]
    for idx, metrics in enumerate(metrics_list, start=1):
        lbp = metrics["lbp"]
        rows.append(
            f"rep={idx} | seed={metrics['train_seed']} | best_epoch={metrics['best_epoch']} | "
            f"before: ACC={metrics['proxy_acc']:.4f}, F1={metrics['proxy_f1']:.4f} | "
            f"after: ACC={metrics['refined_acc']:.4f}, F1={metrics['refined_f1']:.4f} | "
            f"lbp: enabled={lbp['enabled']}, converged={lbp['converged']}, "
            f"iter={lbp['num_iters']}, max_diff={lbp['max_diff']:.6g}"
        )
    return "\n".join(rows)


_RESOURCE_FIELDS = (
    ("avg_epoch_time_sec", "avg_epoch_time", "s"),
    ("process_rss_mb", "process_rss", "MB"),
    ("process_peak_rss_mb", "process_peak_rss", "MB"),
    ("gpu_peak_allocated_mb", "gpu_peak_allocated", "MB"),
    ("gpu_peak_reserved_mb", "gpu_peak_reserved", "MB"),
)


def _format_training_resources(metrics_list: List[Dict[str, object]]) -> str:
    rows = [_section("Training Resources")]
    stats_list = [metrics.get("training_stats", {}) for metrics in metrics_list]

    for idx, stats in enumerate(stats_list, start=1):
        parts = [f"rep={idx}"]
        for key, label, unit in _RESOURCE_FIELDS:
            value = stats.get(key)
            if value is not None and np.isfinite(value):
                parts.append(f"{label}={float(value):.4f}{unit}")
        rows.append(" | ".join(parts) if len(parts) > 1 else f"rep={idx} | resources=unavailable")

    summary = []
    for key, label, unit in _RESOURCE_FIELDS:
        values = [float(stats[key]) for stats in stats_list if key in stats and np.isfinite(stats[key])]
        if values:
            mean, std = summarize(values)
            summary.append(f"{label}={mean:.4f} +/- {std:.4f}{unit}")
    rows.append("Summary | " + (" | ".join(summary) if summary else "resources=unavailable"))
    return "\n".join(rows)


def append_results(args, dataset: str, metrics_list: List[Dict[str, object]]) -> None:
    """Append the configuration and results of all repetitions to <res_path>/<dataset>.txt."""
    result_dir = Path(args.res_path)
    result_dir.mkdir(parents=True, exist_ok=True)
    result_file = result_dir / f"{dataset}.txt"
    local_title = "Unary-potential Results" if args.use_traditional_maximin else "Proxy Results"
    final_title = "Maximin LBP Results" if args.use_traditional_maximin else "LBP refine Results"
    text = (
        f"{_format_run_config(args, metrics_list)}\n"
        f"{_format_parameter_sections(args)}\n"
        f"{_section(local_title)}\n"
        f"{_split_summary_inline(metrics_list, 'proxy_metrics')}\n"
        f"{_section(final_title)}\n"
        f"{_split_summary_inline(metrics_list, 'refined_metrics')}\n"
        f"{_rep_detail(metrics_list)}\n\n\n"
        f"{_format_training_resources(metrics_list)}\n\n\n"
    )
    with result_file.open("a", encoding="utf-8") as f:
        f.write(text)
    print(f"Results appended to {result_file}")
