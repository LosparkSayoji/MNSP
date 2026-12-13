"""Toy example: conflicting unstructured views versus consistent MNSP.

Two independent linear classifiers are genuinely trained on the two views.
For every unknown sample, their predictions conflict; each view reaches only
chance-level accuracy.  A full MNSP model is then trained on the same data
with node, consensus, intra-edge, and ego-edge losses.  Its learned CRF
compatibilities and the project's AlternatingMultiViewLBP recover the correct,
globally consistent prediction in both views and at the consensus node.

Run:
    python toy_multiview_conflicting_views.py

Outputs (under --output-dir):
    toy_multiview_conflicting_views.svg
    toy_multiview_conflicting_views.png
    toy_multiview_conflicting_views.pdf
    toy_multiview_conflicting_views_metrics.json
    toy_multiview_conflicting_views_predictions.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.lines import Line2D
from torch import nn

from dataloader import MultiViewData, indices_to_masks
from models.lbp import AlternatingMultiViewLBP
from models.proxy_network import build_model
from train import proxy_loss
from utils import set_seed

NUM_NODES = 16
NUM_CLASSES = 2
NUM_VIEWS = 2
FULL_WEIGHTS = (1.0, 1.0, 1.0, 1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Conflicting-view toy example for MNSP.")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--classifier-epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--lr", type=float, default=3e-2)
    parser.add_argument("--classifier-lr", type=float, default=5e-2)
    parser.add_argument("--clamp-strength", type=float, default=30.0)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("toy_conflict_outputs"))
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
    directed_edges = set()
    for cycle in cycles:
        for index, source in enumerate(cycle):
            target = cycle[(index + 1) % len(cycle)]
            directed_edges.add((source, target))
            directed_edges.add((target, source))
    ordered = sorted(directed_edges)
    edge_index = torch.tensor(ordered, dtype=torch.long).t().contiguous()
    return edge_index, torch.ones(edge_index.size(1), dtype=torch.float32)


def build_conflicting_data() -> MultiViewData:
    """Construct balanced view-wise errors and 100% cross-view disagreement."""
    labels = torch.arange(NUM_NODES, dtype=torch.long) % NUM_CLASSES
    train_idx = torch.tensor([0, 2, 9, 11], dtype=torch.long)
    val_idx = torch.tensor([4, 5], dtype=torch.long)
    occupied = set(train_idx.tolist() + val_idx.tolist())
    test_idx = torch.tensor(
        [node for node in range(NUM_NODES) if node not in occupied],
        dtype=torch.long,
    )
    train_mask, val_mask, test_mask = indices_to_masks(NUM_NODES, train_idx, val_idx, test_idx)

    # On observed nodes, both views provide the correct training pattern.
    # On unknown nodes, View 2 is the complement of View 1.  The nuisance bit
    # matches the true label for exactly half of the balanced unknown set.
    nuisance = ((torch.arange(NUM_NODES) // 2) % 2).long()
    x_view_1 = F.one_hot(nuisance, NUM_CLASSES).float()
    x_view_2 = F.one_hot(1 - nuisance, NUM_CLASSES).float()
    observed_features = F.one_hot(labels[train_mask], NUM_CLASSES).float()
    x_view_1[train_mask] = observed_features
    x_view_2[train_mask] = observed_features

    # Both views have identical complexity (two degree-2 homophilous cycles).
    # View 2 differs only by a local two-edge swap within each class cycle.
    view_1 = make_bidirectional_cycles([[0, 2, 4, 6, 8, 10, 12, 14], [1, 3, 5, 7, 9, 11, 13, 15]])
    view_2 = make_bidirectional_cycles([[0, 2, 4, 6, 10, 8, 12, 14], [1, 3, 5, 7, 11, 9, 13, 15]])
    return MultiViewData(
        x_views=[x_view_1, x_view_2],
        y=labels,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        edge_index_views=[view_1[0], view_2[0]],
        edge_weight_views=[view_1[1], view_2[1]],
        num_views=NUM_VIEWS,
        num_classes=NUM_CLASSES,
    )


def mnsp_args() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_dim=16,
        num_layers=1,
        view_encoder="mlp",
        inter_encoder="mlp",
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
        edge_head_layers=0,
        edge_head_hidden_dim=16,
        shared_node_head=False,
        shared_edge_head=True,
        lambda_intra=4.0,
        lambda_ego=4.0,
        data_mode="multiview",
        hetero_knn=1,
    )


def train_view_classifiers(
    data: MultiViewData,
    epochs: int,
    learning_rate: float,
    seed: int,
    device: torch.device,
) -> Tuple[List[nn.Module], List[torch.Tensor], List[float]]:
    """Train one independent linear classifier for each view."""
    local_data = data.to(device)
    classifiers: List[nn.Module] = []
    predictions: List[torch.Tensor] = []
    final_losses: List[float] = []
    for view, features in enumerate(local_data.x_views):
        set_seed(seed + view, strict_deterministic=True, allow_tf32=False)
        classifier = nn.Linear(features.size(1), data.num_classes).to(device)
        optimizer = torch.optim.Adam(classifier.parameters(), lr=learning_rate, weight_decay=1e-4)
        loss = features.new_zeros(())
        for _ in range(epochs):
            classifier.train()
            optimizer.zero_grad()
            logits = classifier(features)
            loss = F.cross_entropy(
                logits[local_data.train_mask],
                local_data.y[local_data.train_mask],
            )
            loss.backward()
            optimizer.step()
        classifier.eval()
        with torch.no_grad():
            prediction = classifier(features).argmax(dim=-1)
        classifiers.append(classifier)
        predictions.append(prediction)
        final_losses.append(float(loss.detach().cpu()))
    return classifiers, predictions, final_losses


def constrain_pairwise_heads_to_global_compatibility(model: nn.Module) -> None:
    """Use learned global CxC compatibility matrices, a standard CRF case.

    The input-dependent weights are fixed at zero, while the C^2 biases remain
    trainable through the project's intra-edge and ego-edge proxy losses.
    Nothing about the desired labels is hard-coded into these matrices.
    """
    heads = (model.intra_edge_head, model.ego_edge_head)
    for head in heads:
        linear = head.head.net.net
        if not isinstance(linear, nn.Linear):
            raise TypeError("edge_head_layers=0 must produce a single Linear layer")
        with torch.no_grad():
            linear.weight.zero_()
            linear.bias.zero_()
        linear.weight.requires_grad_(False)


def train_mnsp(
    data: MultiViewData,
    epochs: int,
    learning_rate: float,
    seed: int,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, object], Dict[str, float]]:
    set_seed(seed, strict_deterministic=True, allow_tf32=False)
    local_data = data.to(device)
    model = build_model(local_data.view_dims, data.num_classes, mnsp_args()).to(device)
    constrain_pairwise_heads_to_global_compatibility(model)
    optimizer = torch.optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=learning_rate,
        weight_decay=1e-4,
    )
    last_losses: Dict[str, torch.Tensor] = {}
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        output = model(local_data, compute_structure=True, direct_crf=True)
        last_losses = proxy_loss(
            data=local_data,
            output=output,
            edge_supervision="train_train",
            lambda_node_loss=FULL_WEIGHTS[0],
            lambda_z_loss=FULL_WEIGHTS[1],
            lambda_edge_loss=FULL_WEIGHTS[2],
            lambda_ego_loss=FULL_WEIGHTS[3],
            mu_consistency=0.01,
            label_smoothing=0.0,
        )
        last_losses["loss"].backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        output = model(local_data, compute_structure=True, direct_crf=True)
    scalar_losses = {name: float(value.detach().cpu()) for name, value in last_losses.items()}
    return model, output, scalar_losses


def run_structured_inference(
    output: Dict[str, object],
    data: MultiViewData,
    clamp_strength: float,
) -> Dict[str, object]:
    theta_view = [potential.clone() for potential in output["theta_view"]]
    phi_z = output["phi_z"].clone()
    observed = data.train_mask
    observed_labels = data.y[observed]
    for potential in theta_view:
        potential[observed] = -clamp_strength
        potential[observed, observed_labels] = clamp_strength
    phi_z[observed] = -clamp_strength
    phi_z[observed, observed_labels] = clamp_strength

    lbp = AlternatingMultiViewLBP(
        num_classes=data.num_classes,
        max_iter=1000,
        tol=1e-6,
        damping=0.2,
        inner_intra_steps=1,
        inner_ego_steps=1,
        product="max",
    )
    return lbp.run(
        theta_view=theta_view,
        phi_z=phi_z,
        theta_intra=output["theta_intra"],
        psi_ego=output["psi_ego"],
        edge_index_views=data.edge_index_views,
    )


def accuracy(prediction: torch.Tensor, data: MultiViewData, mask: torch.Tensor) -> float:
    return float((prediction[mask] == data.y[mask]).float().mean().cpu())


def disagreement(
    prediction_1: torch.Tensor,
    prediction_2: torch.Tensor,
    mask: torch.Tensor,
) -> float:
    return float((prediction_1[mask] != prediction_2[mask]).float().mean().cpu())


def circular_positions(num_nodes: int) -> np.ndarray:
    angles = np.linspace(
        np.pi / 2.0,
        np.pi / 2.0 - 2.0 * np.pi,
        num_nodes,
        endpoint=False,
    )
    return np.column_stack([np.cos(angles), np.sin(angles)])


def draw_edges(
    axis: plt.Axes,
    positions: np.ndarray,
    edge_index: torch.Tensor,
) -> None:
    for source, target in edge_index.detach().cpu().t().tolist():
        if source >= target:
            continue
        axis.plot(
            [positions[source, 0], positions[target, 0]],
            [positions[source, 1], positions[target, 1]],
            color="#98A2AD",
            alpha=0.55,
            linewidth=0.9,
            zorder=1,
        )


def draw_prediction(
    axis: plt.Axes,
    positions: np.ndarray,
    prediction: torch.Tensor,
    data: MultiViewData,
) -> None:
    prediction_np = prediction.detach().cpu().numpy()
    observed_np = data.train_mask.detach().cpu().numpy()
    unknown = data.val_mask | data.test_mask
    errors_np = (unknown & prediction.ne(data.y)).detach().cpu().numpy()
    face_colors = ["#111111" if int(label) == 1 else "#FFFFFF" for label in prediction_np]
    axis.scatter(
        positions[:, 0],
        positions[:, 1],
        s=300,
        facecolors=face_colors,
        edgecolors="#080808",
        linewidths=1.35,
        zorder=3,
    )
    axis.scatter(
        positions[observed_np, 0],
        positions[observed_np, 1],
        s=350,
        facecolors="none",
        edgecolors="#5EA0A2",
        linewidths=8.0,
        zorder=2,
    )
    if errors_np.any():
        axis.scatter(
            positions[errors_np, 0],
            positions[errors_np, 1],
            s=450,
            facecolors="none",
            edgecolors="#B84B63",
            linewidths=4.5,
            zorder=4,
        )


def draw_input(
    axis: plt.Axes,
    positions: np.ndarray,
    data: MultiViewData,
) -> None:
    observed_np = data.train_mask.detach().cpu().numpy()
    labels_np = data.y.detach().cpu().numpy()
    face_colors = [
        ("#111111" if int(label) == 1 else "#FFFFFF") if observed_np[index] else "#BFC3C7"
        for index, label in enumerate(labels_np)
    ]
    axis.scatter(
        positions[:, 0],
        positions[:, 1],
        s=400,
        facecolors=face_colors,
        edgecolors="#080808",
        linewidths=1.35,
        zorder=3,
    )
    axis.scatter(
        positions[observed_np, 0],
        positions[observed_np, 1],
        s=480,
        facecolors="none",
        edgecolors="#5EA0A2",
        linewidths=8.0,
        zorder=2,
    )


def style_axis(axis: plt.Axes, title: str) -> None:
    axis.set_title(title, fontsize=12, pad=8)
    axis.set_aspect("equal")
    axis.set_xlim(-1.28, 1.28)
    axis.set_ylim(-1.28, 1.28)
    axis.axis("off")


def visualize(
    data: MultiViewData,
    unary_predictions: Sequence[torch.Tensor],
    mnsp_predictions: Sequence[torch.Tensor],
    unary_conflict: float,
    mnsp_conflict: float,
    output_stem: Path,
) -> Tuple[Path, Path, Path]:
    """Rows: inputs, unstructured predictions, MNSP predictions; columns: the two views."""
    positions = circular_positions(data.num_nodes)
    figure, axes = plt.subplots(3, 2, figsize=(8.2, 12.0))
    for view in range(NUM_VIEWS):
        draw_edges(axes[0, view], positions, data.edge_index_views[view])
        draw_input(axes[0, view], positions, data)
        style_axis(axes[0, view], "")

    panels = [
        (axes[1, 0], unary_predictions[0], 0),
        (axes[1, 1], unary_predictions[1], 1),
        (axes[2, 0], mnsp_predictions[0], 0),
        (axes[2, 1], mnsp_predictions[1], 1),
    ]
    for axis, prediction, view in panels:
        draw_edges(axis, positions, data.edge_index_views[view])
        draw_prediction(axis, positions, prediction, data)
        style_axis(axis, "")

    legend_items = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#FFFFFF",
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
            markerfacecolor="#BFC3C7",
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
            markeredgecolor="#5EA0A2",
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
            markeredgecolor="#B84B63",
            markeredgewidth=2.5,
            markersize=11,
            label="incorrect prediction",
        ),
    ]
    figure.legend(
        handles=legend_items,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.012),
        fontsize=8.5,
    )
    figure.suptitle(
        "View-wise predictions: unstructured classifiers versus MNSP",
        fontsize=14,
        y=0.98,
    )
    figure.text(
        0.5,
        0.068,
        f"Cross-view disagreement on unknown nodes: "
        f"Unary = {100 * unary_conflict:.1f}%, MNSP = {100 * mnsp_conflict:.1f}%",
        ha="center",
        fontsize=10.0,
    )
    figure.subplots_adjust(left=0.04, right=0.96, top=0.93, bottom=0.12, hspace=0.48, wspace=0.12)

    svg_path = output_stem.with_suffix(".svg")
    png_path = output_stem.with_suffix(".png")
    pdf_path = output_stem.with_suffix(".pdf")
    figure.savefig(svg_path, format="svg", bbox_inches="tight", facecolor="white")
    figure.savefig(png_path, dpi=240, bbox_inches="tight", facecolor="white")
    figure.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return svg_path, png_path, pdf_path


def print_prediction_table(
    data: MultiViewData,
    unary_predictions: Sequence[torch.Tensor],
    mnsp_predictions: Sequence[torch.Tensor],
    consensus_prediction: torch.Tensor,
) -> None:
    print("node split true | unary_v1 unary_v2 | mnsp_v1 mnsp_v2 mnsp_z")
    print("-" * 69)
    for node in range(data.num_nodes):
        if data.train_mask[node]:
            split = "train"
        elif data.val_mask[node]:
            split = "val"
        else:
            split = "test"
        values = [
            int(data.y[node]),
            int(unary_predictions[0][node]),
            int(unary_predictions[1][node]),
            int(mnsp_predictions[0][node]),
            int(mnsp_predictions[1][node]),
            int(consensus_prediction[node]),
        ]
        print(
            f"{node:>4} {split:<5} {values[0]:>4} |"
            f"{values[1]:>9} {values[2]:>8} |"
            f"{values[3]:>8} {values[4]:>7} {values[5]:>6}"
        )


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.classifier_epochs <= 0:
        raise ValueError("Training epochs must be positive.")
    device = resolve_device(args.device)
    data = build_conflicting_data()
    device_data = data.to(device)
    unknown = device_data.val_mask | device_data.test_mask

    classifiers, unary_predictions, classifier_losses = train_view_classifiers(
        data,
        epochs=args.classifier_epochs,
        learning_rate=args.classifier_lr,
        seed=args.seed,
        device=device,
    )
    del classifiers

    model, mnsp_output, mnsp_losses = train_mnsp(
        data,
        epochs=args.epochs,
        learning_rate=args.lr,
        seed=args.seed,
        device=device,
    )
    lbp_result = run_structured_inference(
        mnsp_output,
        device_data,
        clamp_strength=args.clamp_strength,
    )
    mnsp_view_predictions = [belief.argmax(dim=-1) for belief in lbp_result["q_view"]]
    mnsp_consensus_prediction = lbp_result["q_z"].argmax(dim=-1)
    raw_mnsp_view_predictions = [probability.argmax(dim=-1) for probability in mnsp_output["tau_view"]]

    unary_accuracies = [accuracy(prediction, device_data, unknown) for prediction in unary_predictions]
    mnsp_accuracies = [accuracy(prediction, device_data, unknown) for prediction in mnsp_view_predictions]
    consensus_accuracy = accuracy(mnsp_consensus_prediction, device_data, unknown)
    unary_conflict = disagreement(unary_predictions[0], unary_predictions[1], unknown)
    mnsp_conflict = disagreement(mnsp_view_predictions[0], mnsp_view_predictions[1], unknown)
    view_consensus_conflicts = [
        disagreement(prediction, mnsp_consensus_prediction, unknown) for prediction in mnsp_view_predictions
    ]

    if any(abs(value - 0.5) > 1e-8 for value in unary_accuracies):
        raise RuntimeError(f"Expected both unstructured views at 50%, got {unary_accuracies}.")
    if abs(unary_conflict - 1.0) > 1e-8:
        raise RuntimeError(f"Expected 100% unstructured cross-view conflict, got {unary_conflict}.")
    if any(abs(value - 1.0) > 1e-8 for value in mnsp_accuracies):
        raise RuntimeError(f"Expected both MNSP views at 100%, got {mnsp_accuracies}.")
    if abs(consensus_accuracy - 1.0) > 1e-8 or abs(mnsp_conflict) > 1e-8:
        raise RuntimeError("MNSP did not produce perfectly accurate, consistent predictions.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_stem = args.output_dir / "toy_multiview_conflicting_views"
    svg_path, png_path, pdf_path = visualize(
        device_data,
        unary_predictions,
        mnsp_view_predictions,
        unary_conflict,
        mnsp_conflict,
        output_stem,
    )
    prediction_path = args.output_dir / "toy_multiview_conflicting_views_predictions.pt"
    torch.save(
        {
            "labels": device_data.y.detach().cpu(),
            "train_mask": device_data.train_mask.detach().cpu(),
            "val_mask": device_data.val_mask.detach().cpu(),
            "test_mask": device_data.test_mask.detach().cpu(),
            "unary_view_predictions": [prediction.detach().cpu() for prediction in unary_predictions],
            "mnsp_raw_view_predictions": [prediction.detach().cpu() for prediction in raw_mnsp_view_predictions],
            "mnsp_refined_view_predictions": [prediction.detach().cpu() for prediction in mnsp_view_predictions],
            "mnsp_consensus_prediction": (mnsp_consensus_prediction.detach().cpu()),
        },
        prediction_path,
    )

    metrics = {
        "data": {
            "num_nodes": data.num_nodes,
            "num_views": data.num_views,
            "train_nodes": int(data.train_mask.sum()),
            "unknown_nodes": int((data.val_mask | data.test_mask).sum()),
            "description": (
                "Unknown-node attributes are complementary across views; "
                "both graphs contain homophilous class cycles."
            ),
        },
        "unstructured": {
            "classifier": "independently trained linear classifier per view",
            "view_unknown_accuracy": unary_accuracies,
            "cross_view_disagreement": unary_conflict,
            "final_classifier_losses": classifier_losses,
        },
        "mnsp": {
            "loss_weights_node_z_edge_ego": list(FULL_WEIGHTS),
            "view_unknown_accuracy": mnsp_accuracies,
            "consensus_unknown_accuracy": consensus_accuracy,
            "cross_view_disagreement": mnsp_conflict,
            "view_consensus_disagreement": view_consensus_conflicts,
            "final_training_losses": mnsp_losses,
            "lbp": {
                "converged": bool(lbp_result["converged"]),
                "iterations": int(lbp_result["num_iters"]),
                "max_diff": float(lbp_result["max_diff"]),
            },
            "pairwise_parameterization": ("learned global label compatibility matrices"),
        },
        "outputs": {
            "svg": str(svg_path.resolve()),
            "png": str(png_path.resolve()),
            "pdf": str(pdf_path.resolve()),
            "predictions": str(prediction_path.resolve()),
        },
    }
    metrics_path = args.output_dir / "toy_multiview_conflicting_views_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=" * 78)
    print("Conflicting unstructured views versus globally consistent MNSP")
    print(f"Unstructured view ACC: {unary_accuracies} | " f"cross-view conflict: {100 * unary_conflict:.1f}%")
    print(
        f"MNSP view ACC: {mnsp_accuracies} | "
        f"consensus ACC: {consensus_accuracy:.3f} | "
        f"cross-view conflict: {100 * mnsp_conflict:.1f}%"
    )
    print(
        f"LBP: converged={lbp_result['converged']} "
        f"iterations={lbp_result['num_iters']} "
        f"max_diff={lbp_result['max_diff']:.3g}"
    )
    print_prediction_table(
        device_data,
        unary_predictions,
        mnsp_view_predictions,
        mnsp_consensus_prediction,
    )
    print(f"Figure (SVG): {svg_path.resolve()}")
    print(f"Figure (PNG): {png_path.resolve()}")
    print(f"Figure (PDF): {pdf_path.resolve()}")
    print(f"Metrics: {metrics_path.resolve()}")
    print(f"Predictions: {prediction_path.resolve()}")
    print("=" * 78)


if __name__ == "__main__":
    main()
