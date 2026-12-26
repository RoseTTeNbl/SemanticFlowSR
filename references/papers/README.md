# Reference papers

Use this directory for local PDF copies. Git tracks the reading list and ignores
downloaded files. Keep separate checkouts of third-party code in
`references/sources/`. Neither directory is needed for training or evaluation.

| Paper | Question to check | Source |
| --- | --- | --- |
| [EditFlowSR](https://openreview.net/forum?id=SiqvujQlIz) | How does equivalence-preserving repair affect expression length and prediction error? See Table 2. | [Inference code](https://github.com/SCUT-EIPI/EditFlowSR/tree/2b3f5307c76fc103e1758be24a77cf26191c72c7) |
| [Edit Flows](https://papers.neurips.cc/paper_files/paper/2025/file/cb43f46154e750746602faaffd65fbbb-Paper-Conference.pdf) | How are latent alignments marginalized to obtain rates on observable strings? | NeurIPS 2025 |
| [Discrete Flow Matching](https://arxiv.org/abs/2407.15595) | How is a discrete path simulated from a denoising distribution? | Gat et al. |
| [Fisher Flow Matching](https://arxiv.org/abs/2405.14664) | What does the square-root map preserve on the interior simplex? | Davis et al. |
| [Categorical Flow Matching on Statistical Manifolds](https://proceedings.neurips.cc/paper_files/paper/2024/hash/62a58f2130894e44e8a272c563a2c6f1-Abstract-Conference.html) | How does the statistical metric change the interpolation? | NeurIPS 2024 |
| [Dirichlet Flow Matching](https://arxiv.org/abs/2402.05841) | How can a continuous path target categorical vertices? | Stark et al. |
| [End-to-end Symbolic Regression with Transformers](https://arxiv.org/abs/2204.10532) | When are constants optimized and structures deduplicated? | [Code](https://github.com/facebookresearch/symbolicregression/tree/c4144c99d078dd611795338e24fb3da49a32b9d8) |
| [MOD-SR](https://proceedings.mlr.press/v306/xiang26d.html) | How does guidance use a differentiable tree? | [Code](https://github.com/KROX777/MOD-SR/tree/c167fafd0b99e7f05fa29967815979eb5d6309f5) |
| [Breaking the Simplification Bottleneck in Amortized Neural Symbolic Regression](https://proceedings.mlr.press/v306/saegert26a.html) | Which train and test expressions are equivalent after simplification? | ICML 2026 |
