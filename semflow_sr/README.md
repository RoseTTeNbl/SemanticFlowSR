# `semflow_sr` package map

The package has one symbolic state representation and two explicit algorithm
boundaries.

## Shared graph core

`graph_flow/` owns the only trainable symbolic construction:

- `spec.py`: variable-shape Occam DAG and packed edge simplexes;
- `executor.py`: continuous soft execution and single-expression hard decode;
- `geometry.py`: square-root Fisher bridges and sphere RK2;
- `model.py`: the shared conditional graph GNN;
- `data.py`, `compiler.py`: complete DAG candidates and diagnostic compilation;
- `runner.py`: the isolated complete-DAG RLFM/reference trainer.

The shared package does not export an optimization objective.

## Algorithm branches

- `graph_flow/baselines/rlfm.py` is a comparison baseline. Its training entry is
  `scripts/train_graph_rlfm.py`; the canonical baseline uses train-only
  compiled-GT warm-start followed by two small-LR expert-replay epochs. Only
  complete DAGs with fitted R2 at least 0.95 enter refinement, and selected
  targets receive fresh source noise. Evaluation and inference never construct
  GT targets.
- `graph_flow/mainline/reference.py` retains both the explicit train-only GT
  reference entry and complete-DAG RLFM refinement. Its public field remains
  `velocity(q, D, t)` and never accepts GT at inference.
- `graph_flow/mainline/endpoint_population.py` performs complete-DAG support
  filtering. A task without an observed fitted-R2 above 0.95 contributes no
  pseudo-direction.
- `graph_flow/mainline/semantic_advantage.py` estimates coherent complete-graph
  counterfactual action advantages and amortizes them with a task-conditioned
  critic.
- `graph_flow/mainline/preconditioned_tilt.py` maps the legal Fisher task score
  through a shared PSD low-rank-plus-identity geometry and contains the bounded
  zero-initialized task adapter.
- `graph_flow/mainline/pipeline.py` is the sole research dispatcher. Use
  `scripts/train_graph_mainline.py --stage reference|rlfm|reaction|eval` with
  `configs/train/graph_mainline.yaml`.
- `graph_flow/baselines/task_adaptation.py` provides two bounded test-time
  estimators from fitted-R2-ranked complete DAGs. `condition_tokens` refines only
  the encoded task, while `velocity` fine-tunes a task-local copy of the complete
  conditional field with a functional anchor to the amortized field. Every
  particle for a task shares the same adapted field, the global checkpoint is
  unchanged, and task-level reward acceptance rejects regressions. Configurations
  live under `configs/baselines/graph_rlfm_*adaptation.yaml`.

The baseline and mainline share exactly the same graph, task encoder, decoder,
reward, Fisher geometry, rollout, and diagnostics. Their checkpoint algorithm
tags are checked explicitly.

## Support packages

- `sr/`: expression AST, parser, protected operators, and evaluation.
- `data/`: benchmark manifests and mixed-variable task generation.
- `eval/`: external-baseline adapters, paper metrics, and symbolic metrics.
- `utils/`: numerical, logging, checkpoint, and cache helpers.

Historical register, trace, edge-flow, GP-distillation, and diffusion packages
were removed. Do not recreate parallel symbolic parameterizations inside this
package.

The canonical RLFM result is
`results/graph_flow/baselines/rlfm/gt_warmstart_reward_replay_2000`.
Rejected gates are grouped under the sibling `diagnostics/` directory.
