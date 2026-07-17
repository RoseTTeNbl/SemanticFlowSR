# Findings

## Repository State

- `AGENT.md` currently points only to `AGENTS.md`; no shared `HANDOFF.md` exists.
- `AGENTS.md` defines durable repository invariants and the public field rule:
  GT may appear in declared train-only reference construction, but not in public
  velocity/evaluation/inference interfaces.
- `README.md` still describes the older One-Step Semantic Fisher Cycle and is
  not a reliable description of the newest mainline.
- The worktree contains extensive pre-existing edits and deletions. This task
  will only add `HANDOFF.md`, update `AGENT.md`, and write scoped planning files.

## Current Mainline Observed So Far

- Entry point: `scripts/train_graph_mainline.py` with stages `reference`,
  `rlfm`, `reaction`, and `eval`.
- Active representation: a fixed symbolic DAG whose categorical rows are edge
  probabilities. A full probability state lies in a product of simplices.
- Geometry: `sqrt(p)` maps each row to the positive unit sphere. The code uses
  product-sphere bridges, tangent projection, RK2 retraction, and Fisher distance.
- Conditioning: `GraphTaskContext` carries task observations and masks. The
  velocity model evaluates the soft symbolic graph on probe inputs and compares
  node/root curves with task outputs.
- Mainline reaction path: a reference field is augmented by a learned low-rank
  tangent basis and task-local coefficient/adaptation modules. Exact ownership
  of the losses and support gates is now confirmed below.

## Current Losses and Adaptation

- Reference and RLFM refinement use Fisher-sphere bridge velocity matching on
  complete graph endpoints. The promoted refinement freezes the reference and
  appends small residual heads.
- The default reaction mode is `projected_tangent_basis`. During this task the
  code changed to a stricter source-local construction: keep only complete DAGs
  above the success threshold, rebuild each support atom with the current source
  fingerprint, choose the closest support atom in active-row Fisher distance,
  and take a finite Fisher step toward it.
- The shared basis is trained by a support/query meta-loss. A coefficient is
  solved from the support half, while the learned basis must reproduce the
  bridge-velocity change on the query half.
- Evaluation repeats endpoint sampling, solves a low-dimensional coefficient
  update, tries bounded coefficient scales, and accepts only measured population
  improvements. No intermediate ODE state receives a reward.
- A second, non-default implementation learns an edge advantage critic from
  Monte Carlo complete-graph counterfactuals and passes its legal probability
  score through a PSD low-rank Fisher preconditioner. It is more expensive and
  depends on high-reward support gating.

## Theory-to-Code Mismatch

- The paper defines a semantic map `S_D`, Jacobian `J_D`, pullback metric, and
  metric-dual lift. Current code does not instantiate these objects explicitly.
- `execute_soft_graph` provides task-conditioned node/root curves, but no module
  currently trains the paper's semantic latent objective or forms an explicit
  `J_D^T H J_D` metric.
- `SharedTangentBasis` is the closest code analogue to an amortized lift. Its
  target is a finite high-reward-support bridge variation, not an explicit
  pullback metric solve or a continuous Boltzmann tilt.
- `SemanticAdvantageCritic` approximates task reward sensitivity by repeated hard
  graph evaluations on selected rows. It is an experimental estimator, not the
  deterministic semantic map described in the paper.
- The soft executor is a deterministic graph statistic; nonlinear operations
  mean it is not generally the exact expectation under the hard graph law.

## Evidence and Current Failure Mode

- Unit tests verify legal tangents, PSD preconditioning, zero-initialized task
  adapters, complete endpoint tilt, and support gating. They do not establish SR
  generalization.
- Small projected-reaction evaluations can improve mean best fitted R2 without
  improving the number of solved tasks. Example: the orthonormal-frame 4-task
  evaluation kept success at 25% while mean best R2 rose from about .271 to .376.
- The latest 32-particle transfer diagnostic found no high-reward support on
  three of four tasks and isolated support on one. Mean same-source and
  cross-source gains were negative. This is direct evidence that the current
  endpoint population often contains too little task information for reward
  tilt to recover a useful direction.
- The older reaction gate learned a nontrivial low-rank effect representation,
  but its velocity correction target cosine remained near zero. Representation
  fit alone is not evidence that the correction controls the rollout.
- Existing result artifacts predate the final source-local nearest-support
  interface observed at the end of this task. They diagnose earlier variants and
  should not be reported as validation of the latest implementation.

## Documentation Principle

The handoff must keep three statuses separate:

1. implemented and tested;
2. implemented as an experiment or approximation;
3. paper theory or proposed next implementation.
