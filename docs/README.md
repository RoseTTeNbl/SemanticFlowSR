# SemanticFlowSR Docs

The current symbolic representation is the Occam-style probability-edge graph
in `semflow_sr/graph_flow`. The evolving flow-native theory is in:

```text
docs/draft/theory.md
docs/draft/content.tex
```

Runnable entries are deliberately separate:

```text
scripts/train_graph_mainline.py   # SemanticFlowSR research mainline
scripts/train_graph_rlfm.py       # RLFM comparison baseline
```

The research entry has four explicit stages on the same nested graph/GNN:

```text
python scripts/train_graph_mainline.py --config configs/train/graph_mainline.yaml --stage reference
python scripts/train_graph_mainline.py --config configs/train/graph_mainline.yaml --stage rlfm
python scripts/train_graph_mainline.py --config configs/train/graph_mainline.yaml --stage reaction
python scripts/train_graph_mainline.py --config configs/train/graph_mainline.yaml --stage eval
```

`scripts/check_graph_representation_gate.py` verifies the 133-task parser,
compiler, coefficient fitter, and oracle graph coverage before the mainline is
allowed to scale. The `eval` stage optionally enables bounded task adaptation
through the configuration; it never loads GT into the field.

The baseline and research entries share the graph/GNN/Fisher implementation but
reject incompatible checkpoints. The research mainline deliberately retains a
train-only GT-reference stage; GT is absent from RLFM reaction, adaptation and
ordinary inference.

Older complete-expression, register-flow, edge-flow, planner, GP-distillation,
and trace-diffusion documents are retained only as experiment history. Their
former code paths and launchers no longer exist and must not be treated as
runnable methods.

Compile the flow-native draft from `docs/draft` with:

```bash
make pdf
```
