# Reproducing SLFM and RLFM

All commands below run from the repository root. The scripts generate their
own datasets and never require the private development result tree.

## 1. Environment

Recommended hardware for the full run is one CUDA GPU with at least 20 GB of
memory, 16 CPU cores, and 40 GB of free disk space. The smoke test needs less
than 4 GB of GPU memory and also runs on CPU.

```bash
conda env create -f environment.yml
conda activate slfm
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
pytest -q
```

## 2. Data and semantic coordinates

The main dataset is generated deterministically from the symbolic grammar:

```bash
python scripts/generate_symbolicgpt_subset.py \
  --root data/symbolicgpt_depthbalanced_2000_200_200 \
  --train_count 2000 --val_count 200 --test_count 200 \
  --num_vars_min 1 --num_vars_max 5 --num_points 100 \
  --max_depth 4 --seed 20260718 --depth-balanced
```

Create the fixed affine-invariant semantic coordinate checkpoint:

```bash
python scripts/build_sorted_projective_semantic_metric.py \
  --output checkpoints/semantic_metric.pt \
  --embedding-dim 128 --probe-count 80
```

Materialize Nguyen, Jin, Constant, and Livermore tasks:

```bash
python scripts/materialize_formula_benchmark.py \
  --seeds 0 --out data/materialized
```

`python scripts/reproduce.py prepare` executes all three commands.

## 3. SLFM training

SLFM uses one conditional simplex velocity field in two training stages:

1. **Causal bridge warm-up.** GT expressions are train-only endpoints used to
   learn valid root/operator/argument coordination.
2. **Semantic exchange.** The trunk is initialized from Stage 0 and trained on
   analytic finite-chart pushforward loss. Held-out charts use only reference,
   CEM, and fresh task-local GP proposals; GT routes are disabled.

```bash
python scripts/train_exchange_reference_v2.py \
  --config configs/slfm.yaml --device cuda
```

Expected checkpoints:

```text
runs/slfm/stage0/reference_flow.pt
runs/slfm/stage1/reference_flow.pt
```

The semantic-exchange stage writes `checkpoint_load_audit.json`; a run is
invalid if it reports zero loaded keys from the Stage-0 checkpoint.

## 4. RLFM baseline

```bash
python scripts/train_graph_rlfm.py \
  --config configs/rlfm.yaml --device cuda

python scripts/train_graph_rlfm.py \
  --config configs/rlfm.yaml --device cuda --eval-only
```

RLFM shares the same grammar and dataset. Its train-only warm-up and expert
replay may use compiled GT; evaluation never constructs a GT endpoint.

## 5. Main SLFM evaluation

SymbolicGPT depth-balanced test set:

```bash
python scripts/run_slfm_eval.py \
  --config configs/eval_symbolicgpt.yaml \
  --reference runs/slfm/stage1/reference_flow.pt \
  --semantic-metric checkpoints/semantic_metric.pt \
  --run-tag symbolicgpt200 --task-limit 200
```

Classic-34:

```bash
python scripts/run_slfm_eval.py \
  --config configs/eval_classic34.yaml \
  --reference runs/slfm/stage1/reference_flow.pt \
  --semantic-metric checkpoints/semantic_metric.pt \
  --run-tag classic34 --task-limit 34
```

Each evaluation directory contains:

```text
summary.json       Aggregate R², success, validity, and mechanism metrics
per_task.jsonl     Per-task expressions, R², structure, and timing
resolved_args.json Exact inference budget and seed
```

## 6. Ablations and noise recovery

`run_slfm_eval.py` exposes the paper ablations without separate code paths:

```bash
--variant main          # full SLFM
--variant no_search     # reference support only
--variant one_particle  # no population diversity
--variant no_adapt      # frozen pretrained field
```

Noise recovery adds normalized Gaussian noise to each task's observed target
values before inference:

```bash
--noise-level 0.01 --noise-seed 0
--noise-level 0.05 --noise-seed 0
--noise-level 0.10 --noise-seed 0
```

`python scripts/reproduce.py evaluate --device cuda` runs the main tables,
three ablations, all noise levels, and RLFM evaluation with the published
default budgets.

## 7. Fast validation

Before allocating a full run, validate the complete public call chain:

```bash
python scripts/reproduce.py smoke --device cuda
```

The smoke run is a connectivity test, not a paper-number reproduction. It must
finish without NaNs, produce non-empty checkpoints, load nonzero parameter keys,
and emit per-task evaluation records for both methods.
