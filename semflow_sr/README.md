# `semflow_sr` package map

The package has one symbolic state representation and two explicit algorithm
boundaries.

The full semantic-latent/simplex training and task-adaptation contract is in
`docs/SEMANTIC_LATENT_SIMPLEX_MAINLINE.md`.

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
  Fisher-bridge reference and the dispatcher for the latent-pushforward
  reference. These are the only two public reference training methods.
- `graph_flow/mainline/latent_reference.py` builds the latent source from actual
  simplex source particles, trains conditional latent CFM to train-only GT
  semantic families, and realizes that velocity with one direct replicator
  simplex field. It uses no unrelated Gaussian latent prior and no explicit
  pullback.
- `graph_flow/mainline/semantic_metric.py` maps deterministic complete-
  expression behavior to an affine-invariant semantic coordinate.
- `graph_flow/mainline/semantic_refinement.py` defines the differentiable
  finite-bank semantic chart and the exact Gibbs reward velocity
  `beta_dot * Cov[f(C), R(C)]`.
- `graph_flow/mainline/semantic_field.py` directly parameterizes a legal
  product-Fisher tangent conditioned on that semantic velocity. Its loss takes
  a finite retracted simplex step and matches the induced semantic velocity;
  it contains no explicit pullback, pseudoinverse, or endpoint assignment.
- Use `scripts/train_graph_mainline.py --stage
  reference|semantic_metric|semantic_field|semantic_refine` with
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

Register-DFM remains a separate experimental branch and is never imported by
the simplex mainline. Historical projector/atomic-route implementations are
diagnostics only and are not public mainline stages.

The canonical RLFM result is
`results/graph_flow/baselines/rlfm/gt_warmstart_reward_replay_2000`.
Rejected gates are grouped under the sibling `diagnostics/` directory.
