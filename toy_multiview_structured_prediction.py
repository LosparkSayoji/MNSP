"""A deterministic multi-view toy example for MNSP structured prediction.

The example is deliberately constructed so that node attributes contain no
class information: every sample has the same feature vector inside a view.
Consequently, the consensus-only ablation

    (lambda_node, lambda_z, lambda_edge, lambda_ego) = (0, 1, 0, 0)

is an ordinary non-structured classifier and can only make one constant
prediction.  In contrast, both view graphs contain observable homophilous
relations.  The full MNSP proxy objective learns equality factors from the
labelled edges and view-consensus factors from the labelled samples.  MNSP's
own AlternatingMultiViewLBP then conditions on the green labelled nodes and
propagates their labels through the two complementary graph views.

Run:
    python toy_multiview_structured_prediction.py

Outputs (under --output-dir):
    toy_multiview_structured_prediction.svg
    toy_multiview_structured_prediction.png
    toy_multiview_structured_prediction.pdf
    toy_multiview_structured_prediction_metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

from dataloader import MultiViewData, indices_to_masks
from models.lbp import AlternatingMultiViewLBP
from models.proxy_network import build_model
from train import proxy_loss
from utils import set_seed

NUM_NODES = 16
NUM_CLASSES = 2
NUM_VIEWS = 2
FULL_WEIGHTS = (1.0, 1.0, 1.0, 1.0)
CONSENSUS_ONLY_WEIGHTS = (0.0, 1.0, 0.0, 0.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MNSP multi-view structured-prediction toy example.")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--lr", type=float, default=3e-2)
    parser.add_argument("--clamp-strength", type=float, default=20.0)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("toy_example_outputs"))
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    return torch.device(requested)


def make_bidirectional_cycles(
    cycles: Sequence[Sequence[int]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build one or more bidirectional cycles from explicit node orders."""
    directed_edges = set()
    for cycle in cycles:
        for index, source in enumerate(cycle):
            target = cycle[(index + 1) % len(cycle)]
            directed_edges.add((source, target))
            directed_edges.add((target, source))
    ordered_edges = sorted(directed_edges)
    edge_index = torch.tensor(ordered_edges, dtype=torch.long).t().contiguous()
    edge_weight = torch.ones(edge_index.size(1), dtype=torch.float32)
    return edge_index, edge_weight


def build_toy_data() -> MultiViewData:
    """Build two complementary homophilous cycles with attribute ambiguity."""
    labels = torch.arange(NUM_NODES, dtype=torch.long) % NUM_CLASSES

    # The labelled nodes are spread around the circle.  In each view there is
    # at least one labelled-labelled edge for both classes, so pairwise
    # supervision is legitimate under edge_supervision="train_train".
    train_idx = torch.tensor([0, 2, 9, 11], dtype=torch.long)
    val_idx = torch.tensor([4, 5], dtype=torch.long)
    occupied = set(train_idx.tolist() + val_idx.tolist())
    test_idx = torch.tensor(
        [node for node in range(NUM_NODES) if node not in occupied],
        dtype=torch.long,
    )
    train_mask, val_mask, test_mask = indices_to_masks(NUM_NODES, train_idx, val_idx, test_idx)

    # No sample-specific or label-specific information is present in x.
    # The two constant vectors only identify which view a token came from.
    x_views = [
        torch.tensor([[1.0, 0.0]]).repeat(NUM_NODES, 1),
        torch.tensor([[0.0, 1.0]]).repeat(NUM_NODES, 1),
    ]

    # Both views have exactly the same complexity: two degree-2, eight-node
    # homophilous cycles.  View 2 only performs a local 2-edge swap inside
    # each class cycle, retaining 75% of View 1's undirected edges.
    view_1 = make_bidirectional_cycles([[0, 2, 4, 6, 8, 10, 12, 14], [1, 3, 5, 7, 9, 11, 13, 15]])
    view_2 = make_bidirectional_cycles([[0, 2, 4, 6, 10, 8, 12, 14], [1, 3, 5, 7, 11, 9, 13, 15]])
    return MultiViewData(
        x_views=x_views,
        y=labels,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        edge_index_views=[view_1[0], view_2[0]],
        edge_weight_views=[view_1[1], view_2[1]],
        num_views=NUM_VIEWS,
        num_classes=NUM_CLASSES,
    )


def model_args() -> SimpleNamespace:
    """Small deterministic MNSP configuration; all structural code is reused."""
    return SimpleNamespace(
        hidden_dim=16,
        num_layers=1,
        view_encoder="transformer",
        inter_encoder="transformer",
        fusion="mean",
        dropout_rate=0.0,
        input_dropout_rate=0.0,
        activation="relu",
        norm="none",
        residual=False,
        projector_layers=1,
        projector_hidden_dim=16,
        mlp_encoder_layers=1,
        mlp_expand_factor=1.0,
        gcn_layers=1,
        gat_layers=1,
        gat_heads=1,
        gat_merge="mean",
        gat_attn_dropout=0.0,
        gat_negative_slope=0.2,
        transformer_layers=1,
        transformer_heads=1,
        transformer_ff_dim=16,
        node_head_layers=1,
        node_head_hidden_dim=16,
        edge_head_layers=1,
        edge_head_hidden_dim=16,
        shared_node_head=False,
        shared_edge_head=True,
        lambda_intra=2.0,
        lambda_ego=2.0,
        data_mode="multiview",
        hetero_knn=1,
    )


def train_variant(
    data: MultiViewData,
    loss_weights: Sequence[float],
    epochs: int,
    learning_rate: float,
    seed: int,
    device: torch.device,
) -> Tuple[torch.nn.Module, Dict[str, object], Dict[str, float]]:
    """Train one ablation with the project's exact proxy_loss implementation."""
    set_seed(seed, strict_deterministic=True, allow_tf32=False)
    local_data = data.to(device)
    model = build_model(local_data.view_dims, local_data.num_classes, model_args()).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    lambda_node, lambda_z, lambda_edge, lambda_ego = loss_weights
    last_losses: Dict[str, torch.Tensor] = {}

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        output = model(local_data, compute_structure=True)
        last_losses = proxy_loss(
            data=local_data,
            output=output,
            edge_supervision="train_train",
            lambda_node_loss=lambda_node,
            lambda_z_loss=lambda_z,
            lambda_edge_loss=lambda_edge,
            lambda_ego_loss=lambda_ego,
            mu_consistency=0.01 if lambda_edge or lambda_ego else 0.0,
            label_smoothing=0.0,
        )
        last_losses["loss"].backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        final_output = model(local_data, compute_structure=True)
    scalar_losses = {name: float(value.detach().cpu()) for name, value in last_losses.items()}
    return model, final_output, scalar_losses


def clamp_observed_labels(
    output: Dict[str, object],
    data: MultiViewData,
    strength: float,
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Condition CRF unary potentials on the green, observed training labels.

    This realizes p(y_U | y_L, G), the same partially-labelled inference
    setting depicted in the motivating cyclic-grid example.
    """
    theta_view = [potential.clone() for potential in output["theta_view"]]
    phi_z = output["phi_z"].clone()
    observed = data.train_mask
    observed_labels = data.y[observed]

    for potential in theta_view:
        potential[observed] = -strength
        potential[observed, observed_labels] = strength
    phi_z[observed] = -strength
    phi_z[observed, observed_labels] = strength
    return theta_view, phi_z


def structured_inference(
    output: Dict[str, object],
    data: MultiViewData,
    clamp_strength: float,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    theta_view, phi_z = clamp_observed_labels(output, data, clamp_strength)
    lbp = AlternatingMultiViewLBP(
        num_classes=data.num_classes,
        max_iter=500,
        tol=1e-6,
        damping=0.2,
        inner_intra_steps=1,
        inner_ego_steps=1,
        product="max",
    )
    result = lbp.run(
        theta_view=theta_view,
        phi_z=phi_z,
        theta_intra=output["theta_intra"],
        psi_ego=output["psi_ego"],
        edge_index_views=data.edge_index_views,
    )
    return result["q_z"].argmax(dim=-1), result


def accuracy(prediction: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> float:
    return float((prediction[mask] == labels[mask]).float().mean().cpu())


def equality_mass(pair_beliefs: Sequence[torch.Tensor]) -> float:
    masses = []
    for tau in pair_beliefs:
        diagonal = tau.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        masses.append(diagonal.mean())
    return float(torch.stack(masses).mean().detach().cpu())


def circular_positions(num_nodes: int) -> np.ndarray:
    angles = np.linspace(np.pi / 2.0, np.pi / 2.0 - 2.0 * np.pi, num_nodes, endpoint=False)
    return np.column_stack([np.cos(angles), np.sin(angles)])


def draw_edges(
    axis: plt.Axes,
    positions: np.ndarray,
    edge_index: torch.Tensor,
    color: str,
    alpha: float,
    linewidth: float = 0.8,
    linestyle: str = "-",
) -> None:
    edges = edge_index.detach().cpu().t().tolist()
    for source, target in edges:
        if source >= target:
            continue
        axis.plot(
            [positions[source, 0], positions[target, 0]],
            [positions[source, 1], positions[target, 1]],
            color=color,
            alpha=alpha,
            linewidth=linewidth,
            linestyle=linestyle,
            zorder=1,
        )


def draw_nodes(
    axis: plt.Axes,
    positions: np.ndarray,
    node_labels: torch.Tensor,
    observed_mask: torch.Tensor,
    error_mask: Optional[torch.Tensor] = None,
    unknown_input: bool = False,
) -> None:
    labels_np = node_labels.detach().cpu().numpy()
    observed_np = observed_mask.detach().cpu().numpy()
    face_colors = []
    for index, label in enumerate(labels_np):
        if unknown_input and not observed_np[index]:
            face_colors.append("#bfc3c7")
        else:
            face_colors.append("#111111" if int(label) == 1 else "#ffffff")

    axis.scatter(
        positions[:, 0],
        positions[:, 1],
        s=400,
        facecolors=face_colors,
        edgecolors="#080808",
        linewidths=1.35,
        zorder=3,
    )
    if observed_np.any():
        axis.scatter(
            positions[observed_np, 0],
            positions[observed_np, 1],
            s=480,
            facecolors="none",
            edgecolors="#5EA0A2",
            linewidths=8.0,
            zorder=2,
        )
    if error_mask is not None:
        error_np = error_mask.detach().cpu().numpy()
        if error_np.any():
            axis.scatter(
                positions[error_np, 0],
                positions[error_np, 1],
                s=580,
                facecolors="none",
                edgecolors="#B84B63",
                linewidths=4.5,
                zorder=4,
            )


def style_axis(axis: plt.Axes, title: str) -> None:
    axis.set_title(title, fontsize=12, pad=9)
    axis.set_aspect("equal")
    axis.set_xlim(-1.18, 1.18)
    axis.set_ylim(-1.18, 1.18)
    axis.axis("off")


def visualize(
    data: MultiViewData,
    consensus_prediction: torch.Tensor,
    structured_prediction: torch.Tensor,
    output_path: Path,
) -> Tuple[Path, Path, Path]:
    positions = circular_positions(data.num_nodes)
    unknown_mask = data.val_mask | data.test_mask
    consensus_display = consensus_prediction.clone()
    consensus_display[data.train_mask] = data.y[data.train_mask]
    consensus_errors = unknown_mask & consensus_display.ne(data.y)
    structured_errors = unknown_mask & structured_prediction.ne(data.y)
    consensus_acc = accuracy(consensus_prediction, data.y, unknown_mask)
    structured_acc = accuracy(structured_prediction, data.y, unknown_mask)

    figure, axes = plt.subplots(1, 4, figsize=(15.6, 4.4), constrained_layout=False)
    draw_edges(axes[0], positions, data.edge_index_views[0], "#718096", 0.7)
    draw_nodes(
        axes[0],
        positions,
        data.y,
        data.train_mask,
        unknown_input=True,
    )
    style_axis(axes[0], "(a) Input: view 1")

    draw_edges(axes[1], positions, data.edge_index_views[1], "#718096", 0.55)
    draw_nodes(
        axes[1],
        positions,
        data.y,
        data.train_mask,
        unknown_input=True,
    )
    style_axis(axes[1], "(b) Input: view 2 (local rewiring)")

    draw_nodes(
        axes[2],
        positions,
        consensus_display,
        data.train_mask,
        error_mask=consensus_errors,
    )
    style_axis(
        axes[2],
        f"(c) Consensus-only\nUnknown ACC = {100.0 * consensus_acc:.1f}%",
    )

    draw_edges(axes[3], positions, data.edge_index_views[0], "#4c78a8", 0.28)
    draw_edges(
        axes[3],
        positions,
        data.edge_index_views[1],
        "#f28e2b",
        0.20,
        linestyle="--",
    )
    draw_nodes(
        axes[3],
        positions,
        structured_prediction,
        data.train_mask,
        error_mask=structured_errors,
    )
    style_axis(
        axes[3],
        f"(d) Full MNSP + LBP\nUnknown ACC = {100.0 * structured_acc:.1f}%",
    )

    legend_items = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#ffffff",
            markeredgecolor="#080808",
            markersize=8,
            label="class 0",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#111111",
            markeredgecolor="#080808",
            markersize=8,
            label="class 1",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#bfc3c7",
            markeredgecolor="#080808",
            markersize=8,
            label="unknown input",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="none",
            markeredgecolor="#55a85b",
            markeredgewidth=2.5,
            markersize=11,
            label="observed label",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="none",
            markeredgecolor="#ff6b6b",
            markeredgewidth=2.5,
            markersize=11,
            label="wrong prediction",
        ),
    ]
    figure.legend(
        handles=legend_items,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.075),
        fontsize=10,
    )
    figure.text(
        0.5,
        0.025,
        "All nodes have identical attributes within each view. "
        "Green = observed labels; red = incorrect predictions on unknown nodes.",
        ha="center",
        va="bottom",
        fontsize=10.5,
    )
    figure.subplots_adjust(left=0.02, right=0.99, top=0.86, bottom=0.19, wspace=0.17)

    svg_path = output_path.with_suffix(".svg")
    png_path = output_path.with_suffix(".png")
    pdf_path = output_path.with_suffix(".pdf")
    figure.savefig(svg_path, format="svg", bbox_inches="tight", facecolor="white")
    figure.savefig(png_path, dpi=240, bbox_inches="tight", facecolor="white")
    figure.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return svg_path, png_path, pdf_path


def main() -> None:
    args = parse_args()
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive.")
    device = resolve_device(args.device)
    data = build_toy_data()

    _, structured_output, structured_losses = train_variant(
        data=data,
        loss_weights=FULL_WEIGHTS,
        epochs=args.epochs,
        learning_rate=args.lr,
        seed=args.seed,
        device=device,
    )
    structured_prediction, lbp_result = structured_inference(
        structured_output,
        data.to(device),
        clamp_strength=args.clamp_strength,
    )

    _, consensus_output, consensus_losses = train_variant(
        data=data,
        loss_weights=CONSENSUS_ONLY_WEIGHTS,
        epochs=args.epochs,
        learning_rate=args.lr,
        seed=args.seed,
        device=device,
    )
    consensus_prediction = consensus_output["tau_z"].argmax(dim=-1)

    device_data = data.to(device)
    unknown_mask = device_data.val_mask | device_data.test_mask
    structured_unknown_acc = accuracy(structured_prediction, device_data.y, unknown_mask)
    consensus_unknown_acc = accuracy(consensus_prediction, device_data.y, unknown_mask)
    structured_test_acc = accuracy(structured_prediction, device_data.y, device_data.test_mask)
    consensus_test_acc = accuracy(consensus_prediction, device_data.y, device_data.test_mask)

    if structured_unknown_acc < 1.0:
        raise RuntimeError(
            "The full structured model did not perfectly solve the toy example. "
            "Keep the default seed/hyperparameters or increase --epochs."
        )
    if consensus_unknown_acc >= 0.75:
        raise RuntimeError("The consensus-only ablation unexpectedly solved the ambiguous toy data.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_stem = args.output_dir / "toy_multiview_structured_prediction"
    svg_path, png_path, pdf_path = visualize(
        data=device_data,
        consensus_prediction=consensus_prediction,
        structured_prediction=structured_prediction,
        output_path=figure_stem,
    )

    metrics = {
        "data": {
            "num_nodes": data.num_nodes,
            "num_views": data.num_views,
            "num_classes": data.num_classes,
            "train_nodes": int(data.train_mask.sum()),
            "validation_nodes": int(data.val_mask.sum()),
            "test_nodes": int(data.test_mask.sum()),
            "node_attributes_have_class_information": False,
            "topology": "two homophilous 8-cycles per view",
            "undirected_edges_per_view": [16, 16],
            "undirected_edge_overlap": 0.75,
        },
        "full_structured": {
            "loss_weights_node_z_edge_ego": list(FULL_WEIGHTS),
            "unknown_accuracy": structured_unknown_acc,
            "test_accuracy": structured_test_acc,
            "learned_intra_edge_equality_mass": equality_mass(structured_output["tau_intra"]),
            "learned_ego_equality_mass": equality_mass(structured_output["tau_ego"]),
            "final_training_losses": structured_losses,
            "lbp": {
                "product": "max",
                "converged": bool(lbp_result["converged"]),
                "iterations": int(lbp_result["num_iters"]),
                "max_diff": float(lbp_result["max_diff"]),
            },
        },
        "consensus_only": {
            "loss_weights_node_z_edge_ego": list(CONSENSUS_ONLY_WEIGHTS),
            "unknown_accuracy": consensus_unknown_acc,
            "test_accuracy": consensus_test_acc,
            "unique_unknown_predictions": sorted(set(consensus_prediction[unknown_mask].detach().cpu().tolist())),
            "final_training_losses": consensus_losses,
        },
        "outputs": {
            "svg": str(svg_path.resolve()),
            "png": str(png_path.resolve()),
            "pdf": str(pdf_path.resolve()),
        },
    }
    metrics_path = args.output_dir / "toy_multiview_structured_prediction_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 72)
    print("MNSP multi-view structured-prediction toy example")
    print(f"Device: {device} | Epochs: {args.epochs} | Seed: {args.seed}")
    print(
        "Full structured weights (node, z, edge, ego): "
        f"{FULL_WEIGHTS} -> unknown/test ACC "
        f"{structured_unknown_acc:.3f}/{structured_test_acc:.3f}"
    )
    print(
        "Consensus-only weights (node, z, edge, ego): "
        f"{CONSENSUS_ONLY_WEIGHTS} -> unknown/test ACC "
        f"{consensus_unknown_acc:.3f}/{consensus_test_acc:.3f}"
    )
    print(
        "Learned equality mass: "
        f"intra={metrics['full_structured']['learned_intra_edge_equality_mass']:.6f}, "
        f"ego={metrics['full_structured']['learned_ego_equality_mass']:.6f}"
    )
    print(
        "LBP: "
        f"converged={lbp_result['converged']} "
        f"iterations={lbp_result['num_iters']} "
        f"max_diff={lbp_result['max_diff']:.3g}"
    )
    print(f"Figure (SVG): {svg_path.resolve()}")
    print(f"Figure (PNG): {png_path.resolve()}")
    print(f"Figure (PDF): {pdf_path.resolve()}")
    print(f"Metrics: {metrics_path.resolve()}")
    print("=" * 72)


if __name__ == "__main__":
    main()
