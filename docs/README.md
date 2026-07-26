# SemanticFlowSR Docs

统一的 semantic-latent/simplex reference 与 task adaptation 算法契约见
[`SEMANTIC_LATENT_SIMPLEX_MAINLINE.md`](SEMANTIC_LATENT_SIMPLEX_MAINLINE.md)。

The current symbolic representation is the Occam-style probability-edge graph
in `semflow_sr/graph_flow`. The evolving flow-native theory is in:

```text
docs/draft/theory.md
docs/draft/content.tex
docs/ENDPOINT_ANCHORED_SEMANTIC_FLOW.md
```

Runnable entries are deliberately separate:

```text
scripts/train_graph_mainline.py         # reference, metric, direct-field and eval gates
scripts/export_solver_tasks.py          # provenance-locked task export
scripts/build_endpoint_cache.py         # supervised/gplearn endpoint cache
scripts/build_solver_cache.py           # optional PySR endpoint cache
configs/train/graph_semantic_posterior.yaml # small endpoint-semantic mechanism gate
scripts/train_graph_rlfm.py              # RLFM comparison baseline
```

The active continuous semantic path is:

```text
python scripts/train_graph_mainline.py --config configs/train/graph_mainline.yaml --stage reference
python scripts/train_graph_mainline.py --config configs/train/graph_mainline.yaml --stage semantic_metric
python scripts/train_graph_mainline.py --config configs/train/graph_mainline.yaml --stage semantic_refine
python scripts/train_graph_mainline.py --config configs/train/graph_mainline.yaml --stage semantic_refine
```

For GT-free cache enrichment or task-time exploration, replace the cache step
with `--backend gplearn`. PySR remains an optional backend; it must be launched
through the configured `pysr` conda environment so that its existing Julia
project is reused rather than creating a project under the base environment.

The metric is trained on deterministic complete-expression behavior.  A finite
decoder-fiber bank gives the probability graph a differentiable semantic chart,
and its reward-tilted Gibbs law gives an exact semantic target velocity.  The
simplex network directly emits a Fisher tangent and is trained by the semantic
motion caused by a finite retracted step.  No explicit semantic-to-simplex
inverse and no target-route assignment appears in the promoted path.

`scripts/check_graph_representation_gate.py` verifies the 133-task parser,
compiler, coefficient fitter, and oracle graph coverage before the mainline is
allowed to scale. The `eval` stage optionally enables bounded task adaptation
through the configuration; it never loads GT into the field.

The baseline and research entries share the graph/GNN/Fisher implementation but
reject incompatible checkpoints. A train-only GT-reference entry remains
available. GT is absent from solver-reaction inference. Running a quick solver
on a held-out task is test-time adaptation and must be reported as such, not as
zero-shot generation.

Older complete-expression, register-flow, edge-flow, planner, GP-distillation,
and trace-diffusion documents are retained only as experiment history. Their
former code paths and launchers no longer exist and must not be treated as
runnable methods.

Compile the flow-native draft from `docs/draft` with:

```bash
make pdf
```
