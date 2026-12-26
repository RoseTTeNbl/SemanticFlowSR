# Reproducing SLFM and RLFM

Run all commands from the repository root. The scripts generate the datasets.
For the exact previous implementation, check out
[`88ee687`](https://github.com/RoseTTeNbl/SemanticFlowSR/tree/88ee6871b97cb70d3ef49ba270c09dcca62fdf80)
in a separate working directory. Keep its outputs separate from new evaluations.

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

The main generator writes 2,000 training, 200 validation and 200 test tasks.
The full training configs cap the training pool at 1,600 tasks.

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

The default configuration has two training stages.

1. **Causal bridge warm-up.** Stage 0 learns a graph reference field from
   ground-truth training expressions.
2. **Semantic exchange.** Stage 1 freezes the backbone and optimizes a
   support-conditioned correction head. Training banks can contain compiled
   ground truth and GP proposals (`bootstrap_gp`). The Stage 1 validation
   subset comes from the training task pool and uses observation-only banks
   (`reference_cem_gp`). It is an internal diagnostic.

```bash
python scripts/train_exchange_reference_v2.py \
  --config configs/slfm.yaml --device cuda
```

Expected checkpoints:

```text
runs/slfm/stage0/reference_flow.pt
runs/slfm/stage1/reference_flow.pt
```

Check `checkpoint_load_audit.json` for a nonzero Stage 0 weight count.
The public SLFM evaluator loads that checkpoint backbone and builds a CEM
support set after rollout. During rollout, `rollout_task_endpoint` supplies no
support features. The support-dependent head therefore returns zero. The
following refinement uses an analytic projection. Loading Stage 1 weights
alone cannot establish that the learned correction contributes at inference.

## 4. RLFM baseline

```bash
python scripts/train_graph_rlfm.py \
  --config configs/rlfm.yaml --device cuda

python scripts/train_graph_rlfm.py \
  --config configs/rlfm.yaml --device cuda --eval-only
```

RLFM shares the graph grammar and the held-out points with SLFM on SymbolicGPT.
Training may use compiled ground truth in warm-up and expert replay. Evaluation
uses ground truth for trajectory diagnostics only. Read the `heldout` and
`heldout_predictions` fields in `summary.json` for final fitted predictions.
The learned, shuffled, and adaptation trajectory statistics describe the
observed-data rollout.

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
resolved_args.json Effective inference arguments, variant and config path
```

### Evaluation protocol

The protocol identifier is `observed_selection_frozen_test_v1`. The previous
SLFM evaluator called the coefficient fitter on the test arrays, then selected
the best particle by the resulting test score. Its aggregates also skipped
tasks with failed support construction. Recompute comparisons under a common
protocol before interpreting changes in performance.

1. Use the observed task points for conditioning and search. Fit each
   candidate on the first 80% of these points and rank the candidate on
   the remainder using the existing fitted R² clipped to [−1, 1]. This
   ranking subset belongs to the observed data and can influence generation.
   Break exact ties by fewer active graph rows, then by particle order.
2. Freeze the selected graph, internal coefficients and affine readout.
   Evaluate it on all unseen points with the original protected operators.
   A negative raw R² remains negative. A missing prediction, a nonfinite
   prediction or a constant test target yields an undefined raw score.
3. In `summary.json`, compare `refined_heldout`, `reference_heldout` and
   `support_heldout`. Each method selects its own graph under the same rule.
   `mean_r2` averages defined raw scores and `scored_task_count` gives its
   denominator. `mean_r2_positive` averages max(0, R²) over all tasks,
   counting failures as zero. `success_rate` counts R² > 0.95 over all tasks.
   `flow_marginal_gain_mean` compares refined and support-only scores on
   `paired_gain_task_count` tasks where both raw values exist.
4. Per-task `evaluation` records the selected index, frozen prediction and
   held-out score. Skeleton and symbolic metrics use the selected expression
   **before** the affine readout. They describe that core under symbolic
   simplification. They do not certify equivalence of the fitted predictor
   with protected operators. Particle and support search scores outside
   `evaluation` and `reference_selected` are observed-data diagnostics.

## 6. Ablations and noise recovery

The public evaluator supports four variants.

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

`python scripts/reproduce.py evaluate --device cuda` runs SLFM on both task
sets, the three Classic-34 ablations and noise levels, and RLFM on SymbolicGPT.
Use `resolved_args.json` to compare the effective budgets. In a noise run,
only the observed targets are perturbed.

## 7. Fast validation

Before allocating a full run, validate the complete public call chain:

```bash
python scripts/reproduce.py smoke --device cuda
```

The smoke run tests pipeline connectivity. It should produce nonempty checkpoints,
load nonzero parameter keys, and emit per-task records for both methods.
The CPU equivalent is `python scripts/reproduce.py smoke --device cpu`.
