# SemanticFlowSR agent handoff

Repository root: `/home/ywj/wyh/SFSR/SemanticFlowSR`.

Use `/home/ywj/miniconda3/envs/semflow/bin/python` and set `PYTHONPATH=.` for
tests and scripts.

## Active code (2026-07-26)

There is one probability-edge graph representation under
`semflow_sr/graph_flow`.

- Training mainline: `scripts/train_exchange_reference_v2.py`
  (Stage 0 GT causal bridge → Stage 1 analytic exchange with the
  support-conditioned correction head). Configs:
  `configs/train/graph_exchange_reference_v2.yaml` (full) and
  `configs/train/graph_exchange_reference_gate32.yaml` (mechanism gate).
  Stage 1 is **pure exchange training**: the trunk is frozen, only the
  support-conditioned head trains, and the reported bridge loss carries no
  gradient (diagnostic only).
- Deployment eval: `scripts/run_slfm_eval.py` →
  `scripts/run_semantic_task_refinement.py`; deployment gate:
  `scripts/run_reference_only_exchange_gate.py`; fail-fast audit:
  `scripts/audit_exchange_reference_workflow.py`.
- RLFM comparison baseline: `scripts/train_graph_rlfm.py` with
  `configs/baselines/graph_rlfm.yaml`.

Historical-line entries live in `scripts/legacy/` (see its README); the
corresponding modules stay under `semflow_sr/graph_flow/mainline/` and
`experimental/` but are not part of the mainline call chain. Do not start new
experiments from them.

Do not merge the two objectives into a generic CLI. Do not add another graph,
register, trace, diffusion, GP-distillation, planner, matching, mutation, or
archive implementation.

The RLFM baseline may use compiled GT during its declared train-only warm-start
and expert replay. Public velocity, evaluation, test caches, and ordinary
inference must not accept or construct GT targets.

## Tests

`pytest -q` runs the mainline suite (~138 tests). Historical-line tests are
marked `legacy` and excluded by default; run them with `pytest -m legacy`.
Every checkpoint-consuming entry must write a `checkpoint_load_audit.json`
(weight_source / SHA-256 / key count); a Stage-1 result is invalid when the
audit is missing or `loaded_key_count == 0`.

## Preserved infrastructure

- `semflow_sr/sr`: symbolic AST and protected operations.
- `semflow_sr/data`: benchmark/data generation.
- `semflow_sr/eval`: external baseline and paper result support.
- `results/clean_benchmark/external_baselines`: never remove or rewrite.
- `results/graph_flow/reference/gt_canonical_causal_stratified_native5_1600_full/`:
  the only healthy legacy reference checkpoint (Stage-1 warm start).
- `results/graph_flow/_archive/` and `_invalidated/`: quarantined history —
  read-only, never candidates for model discovery.

Prefer `rg`, preserve unrelated worktree changes, and write algorithm diagnosis
and result summaries in Chinese. Run a gate before any large experiment and
clean incomplete result directories after failures.
