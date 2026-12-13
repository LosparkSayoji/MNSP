"""Train and evaluate MNSP on one or more datasets."""

import os
from copy import copy
from warnings import simplefilter

# Set before torch is imported (through the modules below).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from args import DATASETS, parameter_parser  # noqa: E402
from dataloader import build_multiview_data, mv_generate_permutation, mv_load_data  # noqa: E402
from hetero_dataloader import hetero_load_data  # noqa: E402
from train import test, train  # noqa: E402
from utils import append_results, select_training_seeds, setup_device, summarize  # noqa: E402

simplefilter(action="ignore", category=FutureWarning)


def load_dataset(dataset: str, args):
    """Return features, labels, feature dims, #views, #classes and optional fixed graphs.

    The graphs are only returned for heterogeneous data with --hetero-knn 0; otherwise
    they are None and per-view KNN graphs are built by the trainer.
    """
    standardize_all = args.standardize and args.standardize_scope == "all"
    if args.data_mode == "hetero":
        return hetero_load_data(dataset, args.hetero_data_path, standardize=standardize_all, hetero_knn=args.hetero_knn)
    features, labels, feature_dims, num_views, num_classes = mv_load_data(
        dataset, args.data_path, standardize=standardize_all
    )
    return features, labels, feature_dims, num_views, num_classes, None, None


def run_dataset(dataset: str, args, device):
    traditional_maximin = args.use_traditional_maximin
    features, labels, feature_dims, num_views, num_classes, edge_index_views, edge_weight_views = load_dataset(
        dataset, args
    )

    print(f"\n>>> Starting MNSP | Dataset: {dataset} | Device: {device} <<<")
    print(f"Model: view_encoder={args.view_encoder} | inter_encoder={args.inter_encoder} | fusion={args.fusion}")
    print(f"Requested split: train={args.train_ratio}, val={args.val_ratio}, test={args.test_ratio}")

    # One fixed data split (args.seed); every repetition uses a different training seed.
    split_seed = args.seed
    specified_seeds = args.train_seeds if args.use_specified_train_seeds else None
    train_seeds = select_training_seeds(split_seed, args.rep_num, specified_seeds)
    rep_num = len(train_seeds)
    if args.use_specified_train_seeds:
        print(f"Using specified training seeds: {train_seeds}")
    metrics_list = []

    for rep in range(rep_num):
        print(f"\n--- Repetition {rep + 1}/{rep_num} ---")
        args.seed = split_seed
        train_idx, val_idx, test_idx = mv_generate_permutation(labels, args)
        data = build_multiview_data(
            features,
            labels,
            train_idx,
            val_idx,
            test_idx,
            num_views,
            num_classes,
            standardize_with_train=args.standardize and args.standardize_scope == "train",
        )
        if edge_index_views is not None and edge_weight_views is not None:
            data = data.clone_with_graphs(edge_index_views, edge_weight_views)

        train_args = copy(args)
        train_args.rep_num = rep_num
        train_args.seed = train_seeds[rep]
        train_args.output_dir = os.path.join(args.output_dir, dataset, f"rep_{rep + 1}")
        train_result = train(data, feature_dims, num_classes, train_args, device)
        metrics = test(train_result, train_args)
        metrics_list.append(metrics)

        local_name = "unary" if traditional_maximin else "proxy"
        final_name = "maximin" if traditional_maximin else "final"
        print(
            f"Final Test -> seed={metrics['train_seed']} best_epoch={metrics['best_epoch']} | "
            f"{local_name}_acc={metrics['proxy_acc'] * 100:.2f}% {local_name}_f1={metrics['proxy_f1'] * 100:.2f}% | "
            f"{final_name}_acc={metrics['refined_acc'] * 100:.2f}% {final_name}_f1={metrics['refined_f1'] * 100:.2f}%"
        )
        if metrics["lbp"]["enabled"]:
            inference_name = "Maximin LBP" if traditional_maximin else "LBP refine"
            print(
                f"{inference_name} -> converged={metrics['lbp']['converged']} "
                f"iter={metrics['lbp']['num_iters']} max_diff={metrics['lbp']['max_diff']:.6g}"
            )

    proxy_acc_mean, proxy_acc_std = summarize([m["proxy_acc"] for m in metrics_list])
    final_acc_mean, final_acc_std = summarize([m["refined_acc"] for m in metrics_list])
    final_f1_mean, final_f1_std = summarize([m["refined_f1"] for m in metrics_list])
    local_name = "Unary" if traditional_maximin else "Proxy"
    final_name = "Maximin" if traditional_maximin else "Final"
    print("=" * 80)
    print(f"Summary for {dataset}")
    print(f"{local_name} ACC: {proxy_acc_mean * 100:.2f}% +/- {proxy_acc_std * 100:.2f}%")
    print(f"{final_name} ACC: {final_acc_mean * 100:.2f}% +/- {final_acc_std * 100:.2f}%")
    print(f"{final_name} F1 : {final_f1_mean * 100:.2f}% +/- {final_f1_std * 100:.2f}%")
    print("=" * 80)

    args.seed = split_seed
    result_args = copy(args)
    result_args.rep_num = rep_num
    append_results(result_args, dataset, metrics_list)


def main():
    args = parameter_parser()
    device = setup_device(args)
    if not args.datasets or (len(args.datasets) == 1 and args.datasets[0].lower() == "all"):
        datasets = DATASETS
    else:
        datasets = args.datasets
    for dataset in datasets:
        args.dataset = dataset
        run_dataset(dataset, args, device)


if __name__ == "__main__":
    main()
