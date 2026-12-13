# Learning Multi-View Structured Prediction via Graph Proxy Networks

Official PyTorch implementation of **"Learning Multi-View Structured Prediction via Graph Proxy Networks"** (AAAI 2027).

## Requirements

The code requires Python 3.8+ and PyTorch 1.10+ (CPU or CUDA).

```bash
pip install -r requirements.txt
```

## Data

Datasets can be downloaded from [MultiView-Learning-Benchmark](https://github.com/LosparkSayoji/MultiView-Learning-Benchmark).
Put the `.mat` files in `./dataset/` or specify the directory with `--data_path` (multi-view and multi-omics data) or
`--hetero_data_path` (heterogeneous graphs).

## Usage

```bash
# Multi-view / multi-omics classification (GCN encoders, 5 repetitions, 10%/10%/80% split)
python main.py --dataset BRCA --data_path "/path/to/multiview-data" --device 0

# Heterogeneous graph node classification (20%/20%/60% split)
python main.py --data-mode hetero --dataset ACM --hetero_data_path "/path/to/heterogeneous-data" \
    --train-ratio 0.2 --val-ratio 0.2 --test-ratio 0.6 --device 0

# GAT intra- and inter-view encoders
python main.py --dataset BRCA --view-encoder gat --inter-encoder gat --lr 1e-2
```

Add `--no-cuda` to run on CPU, and pass several names to `--dataset` to run them in one call. Each run appends the
configuration and the mean and standard deviation over the repetitions to `./results/<dataset>.txt`. Run
`python main.py -h` for all options.

Toy examples on small synthetic two-view graphs (no data needed):

```bash
python toy_multiview_structured_prediction.py
python toy_multiview_conflicting_views.py
```

## Repository structure

```
main.py                 entry point: data loading, repetitions, result summary
args.py                 command-line arguments and their defaults
train.py                proxy objective, trainer and evaluation
dataloader.py           multi-view .mat loading, stratified splits, per-view KNN graphs
hetero_dataloader.py    heterogeneous graph loading (meta-path adjacencies as views)
utils.py                seeding, metrics, result files
models/                 MNSP network, CRF potentials and loopy BP, encoders, fusion and heads
toy_*.py                toy examples
```
