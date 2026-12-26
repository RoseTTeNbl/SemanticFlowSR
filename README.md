# Semantic Latent Flow Matching for Symbolic Regression

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.5-ee4c2c.svg)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b.svg)](https://github.com/RoseTTeNbl/SemanticFlowSR/releases/latest/download/paper.pdf)

This repository implements **Semantic Latent Flow Matching (SLFM)** and the
reward-weighted RLFM baseline for symbolic regression on a graph of categorical
choices. The [paper](paper/main.pdf) and [technical supplement](paper/SLFM_Technical_Supplement.pdf)
describe the original study.

This revision evaluates frozen predictions on unseen points. See the
[protocol and migration notes](REPRODUCING.md#evaluation-protocol) before
comparing a run with earlier results.

## Method

For each task, the reference network conditions on observed input-output
pairs and transports random graph probabilities on the Fisher sphere.
The default SLFM evaluator builds a support set from decoded particles
and cross-entropy search, then applies analytic semantic refinement.
RLFM uses the same graph representation and a reward-weighted training loss.

Stage 0 trains the reference network on known expressions. Stage 1 freezes
the backbone and trains a correction head that requires support features.
The default rollout **does not supply those features**, so the head contributes
zero during deployment. Report the effect of analytic refinement separately
from any evidence for a learned correction. The summary records the loaded
head count and whether the rollout supplied support features.

## Installation

```bash
# From the checkout containing this README
conda env create -f environment.yml
conda activate slfm
```

An existing PyTorch environment can also use the editable install.

```bash
pip install -e '.[dev]'
```

## Smoke test

The smoke command generates a tiny synthetic dataset, constructs the fixed
semantic metric, trains SLFM and RLFM, and evaluates both.

```bash
python scripts/reproduce.py smoke --device cuda
```

CPU execution is supported for this small test.

```bash
python scripts/reproduce.py smoke --device cpu
```

## Run the benchmark pipeline

```bash
# 1. Generate the 2,000/200/200 depth-balanced dataset and Classic-34 tasks.
python scripts/reproduce.py prepare

# 2. Train SLFM and RLFM.
python scripts/reproduce.py train --device cuda

# 3. Run SymbolicGPT-200, Classic-34, ablations, and noise recovery.
python scripts/reproduce.py evaluate --device cuda
```

Or execute the complete pipeline:

```bash
python scripts/reproduce.py all --device cuda
```

The scripts write to `runs/`. Git ignores generated data, caches, checkpoints
and results. See [REPRODUCING.md](REPRODUCING.md) for
individual commands, expected files, evaluation protocol, and hardware notes.

## Repository layout

```text
references/papers/       Reading list and local copies of external papers
configs/                 Public SLFM/RLFM train and evaluation configs
scripts/                 Data, training, evaluation, and reproduction CLIs
semflow_sr/data/         Synthetic and Classic-34 task loaders
semflow_sr/graph_flow/   Shared graph simplex, SLFM, and RLFM implementations
semflow_sr/eval/         Frozen prediction scoring and symbolic metrics
semflow_sr/sr/           Symbolic AST, parser, evaluator, and protected operators
tests/                   Unit and smoke tests for the retained public paths
```

## Evaluation protocol

- Fit coefficients and select the graph using only observed points.
- Score the fixed prediction on the full test split. Report raw R², its
  positive part, and the fraction of tasks with R² greater than 0.95.
- Report structure for that same graph before its affine readout.
- Count failed tasks in the denominators for success, positive-part R²,
  skeleton match, and simplified symbolic equivalence.
