# SemanticFlowSR agent handoff

Repository root: `/home/ywj/wyh/SFSR/SemanticFlowSR`.

Use `/home/ywj/miniconda3/envs/semflow/bin/python` and set `PYTHONPATH=.` for
tests and scripts.

## Active code

There is one probability-edge graph representation under
`semflow_sr/graph_flow`.

- Research mainline: `scripts/train_graph_mainline.py` with
  `configs/train/graph_semantic_annealing.yaml`.
- RLFM comparison baseline: `scripts/train_graph_rlfm.py` with
  `configs/baselines/graph_rlfm.yaml`.

Do not merge the two objectives into a generic CLI. Do not add another graph,
register, trace, diffusion, GP-distillation, planner, matching, mutation, or
archive implementation.

The RLFM baseline may use compiled GT during its declared train-only warm-start
and expert replay. Public velocity, evaluation, test caches, and ordinary
inference must not accept or construct GT targets.

## Preserved infrastructure

- `semflow_sr/sr`: symbolic AST and protected operations.
- `semflow_sr/data`: benchmark/data generation.
- `semflow_sr/eval`: external baseline and paper result support.
- `results/clean_benchmark/external_baselines`: never remove or rewrite.

Prefer `rg`, preserve unrelated worktree changes, and write algorithm diagnosis
and result summaries in Chinese. Run a gate before any large experiment and
clean incomplete result directories after failures.
