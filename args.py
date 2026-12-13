"""Command-line arguments of MNSP."""

import argparse

# Datasets that are run when --datasets is omitted or set to "all".
# Only BRCA is bundled in ./dataset; the other datasets used in the paper are publicly available.
DATASETS = [
    "BRCA",
]


def _lower(value: str) -> str:
    return value.lower()


def parameter_parser():
    parser = argparse.ArgumentParser(description="MNSP: multi-view structured prediction via graph proxy networks")

    group_exp = parser.add_argument_group("Experiment Settings")
    group_exp.add_argument(
        "--datasets",
        "--dataset",
        dest="datasets",
        type=str,
        nargs="+",
        default=None,
        help='Dataset name(s), e.g. "--datasets BRCA". Omit it or pass "all" to run every dataset in DATASETS.',
    )
    group_exp.add_argument(
        "--data-path",
        "--data_path",
        dest="data_path",
        type=str,
        default="./dataset/",
        help="Folder that contains <dataset>.mat (multi-view data).",
    )
    group_exp.add_argument(
        "--data-mode", "--data_mode", dest="data_mode", choices=("multiview", "hetero"), default="multiview"
    )
    group_exp.add_argument(
        "--hetero-data-path",
        "--hetero_data_path",
        dest="hetero_data_path",
        type=str,
        default="./dataset/",
        help="Folder that contains <dataset>.mat (heterogeneous graph data).",
    )
    group_exp.add_argument(
        "--hetero-knn",
        "--hetero_knn",
        dest="hetero_knn",
        type=int,
        choices=(0, 1),
        default=1,
        help="For hetero data: 1 uses the preprocessed A @ X as multi-view features with KNN graphs; "
        "0 projects X with a model-side GCN over the preprocessed A.",
    )
    group_exp.add_argument("--rep-num", "--rep_num", dest="rep_num", type=int, default=5, help="Number of repetitions.")
    group_exp.add_argument(
        "--seed", type=int, default=42, help="Seed of the data split; training seeds are derived from it."
    )

    group_seeds = parser.add_argument_group("Training Seeds")
    group_seeds.add_argument(
        "--use-specified-train-seeds",
        "--use_specified_train_seeds",
        dest="use_specified_train_seeds",
        action="store_true",
        default=False,
        help="Run exactly five repetitions using the values supplied by --train-seeds.",
    )
    group_seeds.add_argument(
        "--train-seeds",
        "--train_seeds",
        dest="train_seeds",
        type=int,
        nargs=5,
        default=[75721, 75721, 75721, 75721, 75721],
        metavar=("S1", "S2", "S3", "S4", "S5"),
    )

    group_split = parser.add_argument_group("Data Splitting")
    group_split.add_argument("--train-ratio", "--train_ratio", dest="train_ratio", type=float, default=0.1)
    group_split.add_argument("--val-ratio", "--val_ratio", dest="val_ratio", type=float, default=0.1)
    group_split.add_argument("--test-ratio", "--test_ratio", dest="test_ratio", type=float, default=0.8)
    group_split.add_argument("--standardize", action="store_true", default=True)
    group_split.add_argument("--no-standardize", action="store_false", dest="standardize")
    group_split.add_argument(
        "--standardize-scope",
        "--standardize_scope",
        dest="standardize_scope",
        choices=("train", "all"),
        default="train",
        help="Compute the feature statistics on the training split only, or on all samples.",
    )

    group_model = parser.add_argument_group("Model Hyperparameters")
    group_model.add_argument("--num-epochs", "--num_epochs", dest="num_epochs", type=int, default=500)
    group_model.add_argument("--hidden-dim", "--hidden_dim", dest="hidden_dim", type=int, default=256)
    group_model.add_argument(
        "--num-layers", "--num_layers", dest="num_layers", type=int, default=2, help="Number of MNSP layers."
    )
    group_model.add_argument(
        "--view-encoder",
        "--view_encoder",
        dest="view_encoder",
        type=_lower,
        choices=("mlp", "gcn", "gat", "transformer"),
        default="gcn",
        help="Intra-view encoder.",
    )
    group_model.add_argument(
        "--inter-encoder",
        "--inter_encoder",
        dest="inter_encoder",
        type=_lower,
        choices=("mlp", "gcn", "gat", "transformer"),
        default="gcn",
        help="Inter-view (ego-net) encoder.",
    )
    group_model.add_argument(
        "--fusion",
        type=_lower,
        choices=("mean", "sum", "adaptive", "attention", "concat"),
        default="attention",
        help="How the view representations are fused into the consensus node.",
    )
    group_model.add_argument(
        "--dropout-rate", "--dropout_rate", "--dropout-prob", dest="dropout_rate", type=float, default=0.2
    )
    group_model.add_argument(
        "--input-dropout-rate", "--input_dropout_rate", dest="input_dropout_rate", type=float, default=0.05
    )
    group_model.add_argument("--activation", choices=("relu", "gelu", "elu", "silu", "leaky_relu"), default="gelu")
    group_model.add_argument("--norm", choices=("batch", "layer", "none"), default="layer")
    group_model.add_argument("--residual", action="store_true", default=True)
    group_model.add_argument("--no-residual", action="store_false", dest="residual")

    group_model.add_argument("--projector-layers", "--projector_layers", dest="projector_layers", type=int, default=2)
    group_model.add_argument(
        "--projector-hidden-dim", "--projector_hidden_dim", dest="projector_hidden_dim", type=int, default=512
    )

    group_hetero_projector = parser.add_argument_group("Heterogeneous GCN Projector")
    group_hetero_projector.add_argument(
        "--hetero-projector-layers", "--hetero_projector_layers", dest="hetero_projector_layers", type=int, default=1
    )
    group_hetero_projector.add_argument(
        "--hetero-projector-hidden-dim",
        "--hetero_projector_hidden_dim",
        dest="hetero_projector_hidden_dim",
        type=int,
        default=None,
        help="Hidden dimension inside the hetero GCN projector. Defaults to hidden_dim when omitted.",
    )

    group_model.add_argument(
        "--mlp-encoder-layers", "--mlp_encoder_layers", dest="mlp_encoder_layers", type=int, default=2
    )
    group_model.add_argument(
        "--mlp-expand-factor", "--mlp_expand_factor", dest="mlp_expand_factor", type=float, default=2.0
    )

    group_model.add_argument("--gcn-layers", "--gcn_layers", dest="gcn_layers", type=int, default=1)
    group_model.add_argument("--gat-layers", "--gat_layers", dest="gat_layers", type=int, default=1)
    group_model.add_argument("--gat-heads", "--gat_heads", dest="gat_heads", type=int, default=4)
    group_model.add_argument(
        "--gat-merge", "--gat_merge", dest="gat_merge", choices=("mean", "concat"), default="concat"
    )
    group_model.add_argument(
        "--gat-attn-dropout", "--gat_attn_dropout", dest="gat_attn_dropout", type=float, default=0.1
    )
    group_model.add_argument(
        "--gat-negative-slope", "--gat_negative_slope", dest="gat_negative_slope", type=float, default=0.2
    )
    group_model.add_argument(
        "--transformer-layers", "--transformer_layers", dest="transformer_layers", type=int, default=1
    )
    group_model.add_argument(
        "--transformer-heads", "--transformer_heads", dest="transformer_heads", type=int, default=4
    )
    group_model.add_argument(
        "--transformer-ff-dim", "--transformer_ff_dim", dest="transformer_ff_dim", type=int, default=512
    )

    group_head = parser.add_argument_group("Proxy Heads")
    group_head.add_argument("--node-head-layers", "--node_head_layers", dest="node_head_layers", type=int, default=1)
    group_head.add_argument(
        "--node-head-hidden-dim", "--node_head_hidden_dim", dest="node_head_hidden_dim", type=int, default=256
    )
    group_head.add_argument("--edge-head-layers", "--edge_head_layers", dest="edge_head_layers", type=int, default=1)
    group_head.add_argument(
        "--edge-head-hidden-dim", "--edge_head_hidden_dim", dest="edge_head_hidden_dim", type=int, default=256
    )
    group_head.add_argument(
        "--shared-node-head", "--shared_node_head", dest="shared_node_head", action="store_true", default=False
    )
    group_head.add_argument(
        "--shared-edge-head", "--shared_edge_head", dest="shared_edge_head", action="store_true", default=False
    )

    group_optim = parser.add_argument_group("Optimization")
    group_optim.add_argument("--lr", type=float, default=1e-2, help="Learning rate (1e-2 or 1e-3 in our experiments).")
    group_optim.add_argument("--weight-decay", "--weight_decay", dest="weight_decay", type=float, default=5e-4)
    group_optim.add_argument("--optimizer", choices=("adam", "adamw"), default="adam")
    group_optim.add_argument("--scheduler", choices=("none", "cosine", "warmup_cosine"), default="warmup_cosine")
    group_optim.add_argument("--warmup-epochs", "--warmup_epochs", dest="warmup_epochs", type=int, default=50)
    group_optim.add_argument("--min-lr", "--min_lr", dest="min_lr", type=float, default=1e-5)
    group_optim.add_argument("--grad-clip", "--grad_clip", dest="grad_clip", type=float, default=1.0)
    group_optim.add_argument("--label-smoothing", "--label_smoothing", dest="label_smoothing", type=float, default=0.05)
    group_optim.add_argument("--eval-every", "--eval_every", dest="eval_every", type=int, default=1)

    group_proxy = parser.add_argument_group("Learning Objective")
    group_proxy.add_argument(
        "--use-traditional-maximin",
        "--use_traditional_maximin",
        dest="use_traditional_maximin",
        action="store_true",
        default=False,
        help=(
            "Optimize the CRF with alternating sum-product LBP and the traditional "
            "maximin objective instead of supervising proxy pseudomarginals."
        ),
    )
    group_proxy.add_argument(
        "--lambda-node-loss",
        "--lambda_node_loss",
        dest="lambda_node_loss",
        type=float,
        default=1.0,
        help="Weight of the view-node loss.",
    )
    group_proxy.add_argument(
        "--lambda-z-loss",
        "--lambda_z_loss",
        dest="lambda_z_loss",
        type=float,
        default=1.0,
        help="Weight of the consensus-node loss.",
    )
    group_proxy.add_argument(
        "--lambda-edge-loss",
        "--lambda_edge_loss",
        dest="lambda_edge_loss",
        type=float,
        default=0.5,
        help="Weight of the intra-view edge loss.",
    )
    group_proxy.add_argument(
        "--lambda-ego-loss",
        "--lambda_ego_loss",
        dest="lambda_ego_loss",
        type=float,
        default=0.5,
        help="Weight of the inter-view (ego-net) edge loss.",
    )
    group_proxy.add_argument(
        "--mu-consistency",
        "--mu_consistency",
        dest="mu_consistency",
        type=float,
        default=0.01,
        help="Weight of the local consistency regularizer.",
    )
    group_proxy.add_argument(
        "--edge-supervision",
        "--edge_supervision",
        dest="edge_supervision",
        choices=("train_train", "any_labeled"),
        default="train_train",
        help="Supervise intra-view edges whose two endpoints are both training nodes, or both labeled.",
    )
    group_proxy.add_argument(
        "--selection-metric",
        "--selection_metric",
        dest="selection_metric",
        choices=("proxy", "lbp"),
        default="proxy",
        help="Validation accuracy used for model selection: proxy read-out or LBP beliefs.",
    )

    group_graph = parser.add_argument_group("KNN Graph")
    group_graph.add_argument("--knn-k", "--knn_k", dest="knn_k", type=int, default=10)
    group_graph.add_argument(
        "--knn-metric", "--knn_metric", dest="knn_metric", choices=("euclidean", "cosine"), default="cosine"
    )
    group_graph.add_argument(
        "--knn-symmetric", "--knn_symmetric", dest="knn_symmetric", action="store_true", default=True
    )
    group_graph.add_argument("--no-knn-symmetric", action="store_false", dest="knn_symmetric")
    group_graph.add_argument(
        "--knn-weight", "--knn_weight", dest="knn_weight", choices=("binary", "rbf", "cosine"), default="cosine"
    )

    group_lbp = parser.add_argument_group("LBP Refine")
    group_lbp.add_argument(
        "--use-lbp-refine",
        "--use_lbp_refine",
        dest="use_lbp_refine",
        type=int,
        choices=(0, 1),
        default=0,
        help="Refine the test-time prediction with loopy belief propagation (off by default).",
    )
    group_lbp.add_argument("--lbp-max-iter", "--lbp_max_iter", dest="lbp_max_iter", type=int, default=10000)
    group_lbp.add_argument("--lbp-tol", "--lbp_tol", dest="lbp_tol", type=float, default=1e-4)
    group_lbp.add_argument("--lbp-damping", "--lbp_damping", dest="lbp_damping", type=float, default=0.3)
    group_lbp.add_argument("--lbp-product", "--lbp_product", dest="lbp_product", choices=("sum", "max"), default="max")
    group_lbp.add_argument(
        "--lbp-inner-intra-steps", "--lbp_inner_intra_steps", dest="lbp_inner_intra_steps", type=int, default=1
    )
    group_lbp.add_argument(
        "--lbp-inner-ego-steps", "--lbp_inner_ego_steps", dest="lbp_inner_ego_steps", type=int, default=1
    )
    group_lbp.add_argument(
        "--lambda-intra",
        "--lambda_intra",
        dest="lambda_intra",
        type=float,
        default=1.0,
        help="Scale of the intra-view pairwise potentials.",
    )
    group_lbp.add_argument(
        "--lambda-ego",
        "--lambda_ego",
        dest="lambda_ego",
        type=float,
        default=1.0,
        help="Scale of the inter-view pairwise potentials.",
    )

    group_hw = parser.add_argument_group("Hardware and Output")
    group_hw.add_argument("--device", type=str, default="0", help='CUDA device index, or "cpu".')
    group_hw.add_argument("--no-cuda", "--no_cuda", dest="no_cuda", action="store_true", default=False)
    group_hw.add_argument(
        "--res-path",
        "--res_path",
        dest="res_path",
        type=str,
        default="./results/",
        help="Folder of the summary file <dataset>.txt.",
    )
    group_hw.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        type=str,
        default="./results/",
        help="Folder of the per-run outputs enabled by the --save-* flags.",
    )
    group_hw.add_argument(
        "--save-output",
        "--save_output",
        dest="save_output",
        action="store_true",
        default=False,
        help="Save per-run checkpoints, logs, configs, metrics, and predictions. Disabled by default.",
    )
    group_hw.add_argument("--no-save-output", action="store_false", dest="save_output")
    group_hw.add_argument(
        "--save-loss-history",
        "--save_loss_history",
        dest="save_loss_history",
        action="store_true",
        default=False,
        help="Save node, consensus, intra-edge, and ego-edge losses for every epoch as four text files.",
    )
    group_hw.add_argument("--no-save-loss-history", action="store_false", dest="save_loss_history")
    group_hw.add_argument(
        "--save-representations",
        "--save_representations",
        dest="save_representations",
        action="store_true",
        default=False,
        help="Save the best model's consensus-classifier logits and labels as <dataset>.mat for t-SNE.",
    )
    group_hw.add_argument("--no-save-representations", action="store_false", dest="save_representations")
    group_hw.add_argument(
        "--strict-deterministic",
        "--strict_deterministic",
        dest="strict_deterministic",
        action="store_true",
        default=False,
    )
    group_hw.add_argument("--allow-tf32", "--allow_tf32", dest="allow_tf32", action="store_true", default=True)
    group_hw.add_argument("--no-allow-tf32", action="store_false", dest="allow_tf32")

    return parser.parse_args()
