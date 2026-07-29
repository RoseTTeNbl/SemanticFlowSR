# Semantic Latent Flow Matching for Symbolic Regression

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.5-ee4c2c.svg)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b.svg)](https://github.com/RoseTTeNbl/SemanticFlowSR/releases/latest/download/paper.pdf)

Official implementation of **Semantic Latent Flow Matching (SLFM)**, a
flow-matching method that generates symbolic expressions on a product of
categorical probability simplices while matching a task-conditioned velocity
in a semantic latent space.

This public repository contains two algorithms:

- **SLFM (ours):** GT-supervised causal reference pretraining followed by an
  analytic semantic-exchange stage and GT-free task adaptation.
- **RLFM:** the reward-weighted flow-matching comparison baseline on the same
  graph representation.

> Paper: [Semantic Latent Flow Matching on Discrete Probability Simplices for
> Symbolic Regression](https://github.com/RoseTTeNbl/SemanticFlowSR/releases/latest/download/paper.pdf)

## Method

```mermaid
flowchart LR
    D[Task observations X, y] --> T[Analytic target direction]
    Q[Categorical graph simplex q_t] --> R[Reference velocity field]
    Q --> C[Finite semantic chart]
    C --> U[Latent target velocity]
    T --> U
    U --> E[Exact semantic exchange loss]
    R --> V[Single simplex velocity field]
    E --> V
    V --> O[ODE rollout on Fisher sphere]
    O --> P[Decoded expression population]
    P --> A[Task adaptation and final expression]
```

SLFM never decodes a latent vector through a separate generative model. The
network parameterizes one legal simplex velocity; its semantic pushforward is
matched to the latent target velocity. At test time, `(X, y)` defines the
semantic direction, while support expressions are used only to estimate the
local chart.

## Installation

```bash
git clone https://github.com/RoseTTeNbl/SemanticFlowSR.git
cd SemanticFlowSR
conda env create -f environment.yml
conda activate slfm
```

For an existing CUDA-enabled PyTorch environment:

```bash
pip install -e '.[dev]'
```

## Five-minute smoke test

The smoke command generates a tiny synthetic dataset, constructs the fixed
semantic metric, trains SLFM and RLFM, and evaluates both:

```bash
python scripts/reproduce.py smoke --device cuda
```

CPU execution is supported for this small test:

```bash
python scripts/reproduce.py smoke --device cpu
```

## Reproduce the paper experiments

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

Outputs are written under `runs/`; datasets, caches, checkpoints, and outputs
are intentionally excluded from Git. See [REPRODUCING.md](REPRODUCING.md) for
individual commands, expected files, evaluation protocol, and hardware notes.

## Repository layout

```text
configs/                 Public SLFM/RLFM train and evaluation configs
scripts/                 Data, training, evaluation, and reproduction CLIs
semflow_sr/data/         Synthetic and Classic-34 task loaders
semflow_sr/graph_flow/   Shared graph simplex, SLFM, and RLFM implementations
semflow_sr/sr/           Symbolic AST, parser, evaluator, and protected operators
tests/                   Unit and smoke tests for the retained public paths
```

## Evaluation protocol

- Numerical recovery uses held-out `R²` after affine coefficient fitting.
- Strict success is `R² > 0.95`.
- Structure reporting includes skeleton equivalence, operator dependencies,
  complexity, validity, and per-task expressions.
- Training may use GT expressions only for the declared reference warm-up.
  Validation and test-time SLFM support construction never receives GT routes.
