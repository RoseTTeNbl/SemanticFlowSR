# One-Step Semantic Fisher Cycle

## Objective

Implement and validate v4 lineage-proximal single-expression semantic Fisher flow:

1. Bootstrap `v_psi` from strict GT traces, then use learned-flow rollout as the reference law.
2. Gate learned endpoints on distance to their own decoded single-expression cells.
3. Only after the gate passes, enumerate a small register-semantic-ranked local cell neighborhood.
4. Select the best raw semantic expression inside a Fisher radius without global sampling or KL tilt.
5. Preserve each source lineage; do not use cross-source Sinkhorn/Hungarian recoupling.
6. Train direct Fisher velocity matching with semantic conditioning, GT replay, inactive identity,
   and bounded terminal consistency.
7. Retract eval endpoints to the decoded single-expression stratum and report the projection cost.

Removed role:

- No one-step student/proposer is trained or used for endpoint generation/evaluation.

## Constraints

- Construction graph is `register_categorical_blocks`.
- No latent component matching or family-mass acceptance metric.
- No silent constant replacement, trace truncation, or inactive-block filling.
- Unsupported expressions fail compilation explicitly.
- Training and inference use the same block masks and endpoint decoding rules.
- Eval inference starts from random `theta0` and does not use compiled GT traces to construct endpoints; GT traces are diagnostics only unless an explicit oracle flag is enabled.
- Affine/post-fit metrics are reported separately and never replace raw metrics.
- Paper visualization uses fixed-source ODE snapshots with shared parameter/semantic embeddings;
  learned flow, local proximal targets, and diagnostic GT cells remain visually distinct.

## Phases

### 2026-07-13 SDDS trace-generation reset

- [complete] Define the grammar-prior baseline and verify that the current reward bridge does not beat it on task success.
- [complete] Audit DiffUCO's actual joint-variational discrete diffusion objective and implementation boundaries.
- [complete] Implement two matched SR variants: direct complete-trace reverse generation and probability-shaped categorical reverse generation.
- [complete] Add risk-seeking top-quantile training/evaluation, complete-trace path logging, and equal-budget grammar-prior comparison.
- [complete] Remove the obsolete planner/family-denoiser mainline and its launch interfaces while preserving reusable chart/compiler primitives.
- [complete] Run focused tests and a bounded 32/8 comparison; both variants failed the grammar-prior gate, so Fisher flow and larger-scale training remain blocked.

Acceptance for this phase:

- Both learned variants generate a causally valid complete trace with absorbing STOP and use identical task splits, source samples, and evaluation budgets.
- The direct variant represents the reverse state as discrete trace tokens; the probability variant represents it as categorical row probabilities but samples one coherent trace per reverse step.
- The SR energy is legality-gated fitted NMSE; risk-seeking reporting uses the top 25% and `R2_fit > 0.95` remains the only success threshold.
- No GT trace/family, route id, task id, or planner output enters ordinary sampling or inference.
- Fisher flow remains disconnected until a learned proposal strictly beats grammar prior.

### 2026-07-13 STOP-aware causal trace diffusion

- [complete] Audit `semflow_sr` imports and active entry points; merge only duplicated active primitives and remove only proven-unreferenced historical code.
- [complete] Extract the forward corruption, reverse denoising target, schedule, and decoding choices from DiffSR and DiffusionBasedSR.
- [complete] Define an exact STOP-aware causal corruption kernel over partial SSA traces with tractable transition probability.
- [complete] Implement an isolated `trace_diffusion` package and training entry with matched direct-token and probability-state modes.
- [complete] Add tests for prefix/MASK/suffix validity, exact forward probability, monotone reveal, STOP absorption, and direct/probability parity.
- [complete] Profile 16--32 diffusion steps and pass the matched grammar/direct/probability 32/8 gate.
- [in_progress] Scale to 96 train / 24 unseen with the same low-compute causal process; run direct first and probability only after the direct gate remains positive.

Acceptance:

- No GT expression/trace/family enters ordinary training or inference; GT remains output-only diagnostics.
- A forward step changes only a valid causal suffix or masked event set and never produces an invalid partial trace.
- Reverse sampling restores a small number of causal events per step; complete-trace switch count is no longer the denoising metric.
- The direct line samples discrete trace events; the probability line carries categorical rows under the identical corruption schedule and mask ordering.
- New code has an independent package, checkpoint objective, launcher, results root, and tests; it does not import a retired trainer.
- Cleanup preserves external-baseline reproducibility and `results/clean_benchmark`.

### 2026-07-13 Temperature-bridge conditional flow theory

- [in_progress] Freeze code changes and formalize the upper-level endpoint-temperature bridge independently of the block-autoregressive chart.
- [pending] Derive reverse-KL/model-sampling and forward-KL/importance-sampling objectives for an unnormalized conditional Boltzmann endpoint law.
- [pending] Derive the endpoint-law temperature tangent, semantic-metric continuity lift, and minimum-action correction field.
- [pending] Push the endpoint correction through the conditional flow map using the temperature Jacobi field and derive `partial_beta v`.
- [pending] State a self-consistent iterative reference-field update, its small-step guarantees, mode-seeking/mass-covering behavior, and GT-free consistency conditions.
- [pending] Relate the upper-level theory to autoregressive block-simplex realization without letting implementation coordinates enter the theorem statements.

Acceptance:

- The derivation distinguishes material time `t`, inverse temperature `beta`, and outer iteration `k`.
- Every distributional derivative has a normalized source and preserves total mass.
- The semantic geometry enters through a well-defined pullback/lift, not through simplex distance as a proxy for reward.
- The new field is a deterministic function of `(q,D,t,beta)` and therefore defines a legitimate conditional ODE field without route or particle identifiers.
- Reverse-KL and forward-KL estimators are derived from the same target law and their different support/mode behavior is explicit.
- No code or experiment is changed during this phase.

- [complete] Audit current endpoint and corrected-bridge baseline.
- [complete] Define particle, tilt, coupling, and cycle interfaces.
- [complete] Implement source-tracked endpoint atoms and flow matching.
- [complete] Add reliable diagnostics and trajectory visualization.
- [complete] Update algorithm, architecture, math, and closure docs.
- [in_progress] Remove discarded docs, results, and logs.
- [complete] Run focused tests and bounded validation for reference-bridge proposer.
- [complete] Verify normal eval does not mix reference oracle records into sample outputs.
- [complete] Implement flow-first semantic tilt with graph-native sharp targets.
- [complete] Add graph simplex visualization and flow-first diagnostics.
- [complete] Re-run unit, integration, smoke, and staged validation.
- [complete] Run medium GPU benchmark for several outer iterations.
- [in_progress] Audit the Fisher objective, block construction, ODE realization, and retained
  run metrics to localize the learned-endpoint failure before changing the algorithm.
- [pending] Add relative-to-zero and per-block-kind Fisher diagnostics, including readout
  terminal sharpness/margin trajectories and population-level eval summaries.
- [pending] Run focused tests and a short bounded GPU diagnostic; require evidence of readout
  sharpening and materially sub-baseline error before any longer run.
- [pending] Apply the smallest algorithmic correction justified by the diagnostic, then compare
  against an unchanged-control run with identical seeds and compute budget.
- [pending] Broaden evaluation across tasks and deterministic `theta0` populations; report
  distributional/common-error metrics rather than best-of-population results alone.
- [pending] Clean superseded diagnostic artifacts, update Chinese experiment/reflection records,
  and synchronize any major algorithm change to git without touching unrelated worktree changes.
- [complete] Implement v3 core probability tools: KL-constrained semantic weights, log-domain
  Sinkhorn transport, correction-budget diagnostics, and v3 objective versioning.
- [complete] Enforce the single-readout mainline and canonical full-expression register compilation.
- [complete] Replace heuristic cycle collection with learned rollout, complete-trace sampling,
  GT-anchor semantic proximal weighting, and soft reference-aware coupling.
- [complete] Enable soft/hard register semantic conditioning; add GT replay/teacher, inactive
  identity, differentiable terminal consistency, and eval terminal retraction.
- [complete] Add v3 unit/integration tests, relative/per-block diagnostics, and population eval
  summaries; run the focused regression suite.
- [complete] Run a bounded fixed-seed CPU/GPU diagnostic only; compare against the retained control
  before permitting medium training.
- [complete] Analyze the failed v3 smoke under the lineage-preserving semantic-proximal theory and
  reject KL-posterior/Sinkhorn recoupling as the active update.
- [complete] Replace the active outer update with per-lineage local Fisher-ball proximal MAP:
  learned endpoint, manifold gate, small deterministic cell neighborhood, raw semantic objective,
  same-source target bridge.
- [complete] Add direct rollout-to-GT diagnostics: hard GT hit, sampled GT hit, compiled GT trace mass,
  distance to decoded cell, and distance to nearest GT cell.
- [complete] Record fixed-source ODE snapshots across outer iterations and generate a paper-ready
  three-row parameter/expression 2D coupling figure for first/middle/final iterations.
- [complete] Update tests and run only focused/CPU smoke validation for the simplified proximal path;
  do not start another GPU or medium run because the existing smoke already fails the gates.
- [pending] Update Chinese algorithm/math/closure docs, clean only v3 superseded artifacts, and
  commit the major algorithm change without including unrelated worktree files.
- [in_progress] Fully reconstruct every organized external-baseline result directory and dataset by
  rerunning the repository's baseline scripts in their declared environments; preserve the running
  v4 medium output and suspend all code cleanup until baseline manifests/tables are restored.
- [pending] Monitor the medium bootstrap and first outer iteration; diagnose endpoint realization,
  literal GT generation, active manifold gap, runtime, and whether the local proximal gate opens.
- [pending] Remove inactive v2/v3 collection, KL/Sinkhorn, mutation/archive, obsolete proposer,
  online-guidance, and stale CLI/summary interfaces from the active trainer without changing the
  already-running medium process.
- [pending] Run focused regression/static checks after cleanup and write a concise handoff recording
  the launched run, source version boundary, diagnostics, retained interfaces, and remaining risks.

## Acceptance

- Strict compiler semantic oracle pass is explicit for every accepted trace.
- Coupling has uniform source occupancy and no dropped source particle.
- Semantic score records unfitted and coefficient-fitted errors.
- Flow tangent is finite, blockwise zero-sum, and trained on the same coupled pairs.
- No one-step proposer/student update is present in the active cycle.
- Outer iteration 2+ is proposed by the learned direct-velocity rollout; active v4 metrics report
  zero mutation, elite-selection, and previous-archive participation.
- Reports include raw expression/R2, fitted expression/R2, structure, endpoint action metrics,
  basin occupancy, source-target pairing cost, and runtime/candidate counts.
- Relative Fisher loss is reported against the exact zero-velocity predictor globally and by
  readout/op/arg/inactive block kind; absolute `1e0` loss is not an acceptance condition.
- Learned-flow eval reports every deterministic `theta0` draw plus task-level medians, quantiles,
  failure-mode frequencies, oracle-free sample consensus, and explicitly labeled best-of-N metrics.
- A longer medium run is permitted only after a short diagnostic shows that high-leverage readout
  probabilities/margins improve and the result is not explained only by coefficient fitting.
- The active v4 mainline has exactly one readout, uses learned rollout after bootstrap, and records
  zero mutation/elite/archive participation.
- No global semantic posterior, block-marginal target, Sinkhorn plan, or Hungarian assignment is
  created in active v4 training; the corresponding legacy CLI controls are not launch parameters.
- The simplified active update uses no KL posterior or cross-source OT.  Every accepted target keeps
  its original source lineage and minimizes raw semantic loss inside a bounded local Fisher cell
  neighborhood.
- Semantic proximal search is not attempted until learned reference endpoints pass the terminal
  single-expression manifold-gap gate; a failed gate is reported before expensive expression scoring.
- Learned rollout evaluation reports literal GT expression hits/mass/cell distance separately from
  fitted R2, medoid, or semantic-energy indicators.
- Eval retraction always preserves the decoded expression, restores inactive source identity, and
  reports both all-block and active-only mean/p95 Fisher displacement rather than hiding it.

## Errors

| Error | Attempts | Resolution |
|---|---:|---|
| Strict endpoint baseline stopped at epoch 16 with no output files | 1 | Treat as interrupted evidence; do not claim validation |
| `acos` Fisher distance returned `4.8e-7` at identical distributions | 1 | Use the equivalent stable half-angle `atan2` formula |
| GPU smoke and direct CUDA preflight both stalled before first output | 2 | Stop all processes; use CPU pipeline validation and report GPU environment blocker separately |
| First CPU smoke produced NaN proposer post-update metrics | 1 | Stabilize square roots in FR loss and keep proposal/evaluation on the same soft endpoint |
| Stratified cycle-time patch landed in archived score trainer | 1 | Restore score sampling and place five-bin rotation in `train_cycle_flow` |
| Whole-function cleanup patch missed exact trailing context | 2 | Switched to generated context-only `apply_patch` hunks; clean `run()` replacement succeeded |
| Planning patch first targeted the outer workspace cwd | 1 | Retried with absolute paths inside `SFSR/SemanticFlowSR` |
| Medium GPU run failed entering cycle collection summary due CPU/GPU tensor mix | 1 | Move semantic elite weights to the benchmark device before coupling and summary reductions |
| CPU reference-proposer smoke used removed `--nguyen-limit` CLI flag | 1 | Use `--suites nguyen` plus existing task limits |
| First reference-proposer medium left `gt_traces_per_task=1`, collapsing reference argmax diversity | 1 | Stop the run and rerun medium with `gt_traces_per_task=4` and lower projection sharpness |
| Retraction unit fixture `x0+x0` simplified to unsupported constant `2*x0` | 1 | Use representable `x0+x0**2`; no algorithm change required |
| First v3 CPU smoke rejected its only task at correction budget | 1 | Keep the 0.25 gate; persist a rejected cycle and report the best attainable ratio instead of crashing |
| 2-task v3 GPU short diagnostic stalled in trace semantic collection | 1 | Stop after bootstrap evidence; deduplicate/canonicalize traces before expensive semantic scoring and cache expression metrics |
| Legacy checkpoint policy test expected the old flag spelling | 1 | Update assertion to the new `--legacy-cycle-eval` alias; behavior was correct |
| GT endpoint had nonzero distance to its own cell | 1 | Make lineage cell projection idempotent when selected active probabilities already exceed `1-epsilon` |
| DSO smoke failed with `ModuleNotFoundError: semflow_sr` in `dso37` | 1 | External envs do not have the repo installed; rerun baseline restoration with `PYTHONPATH=$PWD` so manifest runners can import local package code. |
| Baseline command-plan redirect failed because `results/benchmark_plans/` did not exist | 1 | Create the directory before redirecting matrix script stdout. |
| First 8-layer benchmark profile loader lacked point/task limit fields | 1 | Add the complete benchmark loader namespace; no training step ran and no result was produced. |
| Zero-step planner checkpoint audit failed on an empty runtime quantile | 1 | Make zero-step runtime summaries explicit zeros, then rerun the checkpoint audit. |

## 2026-07-12 Bridge-Collision and Construction-Chart Diagnosis

- [complete] Add same-task multi-trace Fisher-bridge collision diagnostics at fixed times.
- [complete] Compare random, nearest-FR, commutative-variant, and canonical trace couplings.
- [complete] Add the smallest construction enhancement justified by collision evidence and rerun the 3-layer plain-FM gate.
- [complete] Inventory and clean historical mainline result directories while preserving every external-baseline directory/file.
- [complete] Run focused tests and record retained result artifacts and cleanup manifest.

Acceptance for this phase:

- Collision reports include nearest state pairs, trace identity, FR state distance, target-velocity disagreement, and time bins.
- A construction change must improve family-hit/active-match under identical seeds and budget; loss alone is not acceptance.
- Cleanup must operate from an explicit allow/delete manifest and must never descend into or remove any path containing `baseline` or `external_baselines`.

## 2026-07-12 Conditional Reference Promotion

- [complete] Remove learned readout from the main construction chart and add constrained typed `+1/-1` actions.
- [complete] Generate and strictly validate offline equivalent-construction trace families with canonical coordinate symmetry.
- [complete] Implement a strong task-conditioned reference field using a shared task/state trunk and shared source bank.
- [complete] Implement lightweight frozen residual heads, same-source nearest-top correction, FR line search, and accept/reject promotion gates.
- [complete] Add full-population, GT-family, structure, shuffled-condition, residual-norm, and partial-timeout diagnostics.
- [complete] Fix CPU/CUDA point-subsampling reproducibility and canonical-expression split leakage.
- [complete] Pass focused compiler/cache/Fisher/reference tests and a bounded end-to-end GPU smoke.
- [in_progress] Run the 32/8 conditional reference gate. Do not start 96/24 or any outer correction unless it passes.
- [pending] If 32/8 passes, run 96/24; only then enable at most three promoted correction rounds and 200/30 medium.

Acceptance for this phase:

- Ordinary inference accepts only `(theta, D, t)` and never receives a GT trace, route, task id, or source id.
- The same source bank is reused across tasks during conditional-reference bootstrap.
- Reference failure terminates before reward collection or residual training.
- A residual head is promoted only if it beats unchanged/all-sample controls, respects the FR budget, and remains condition-sensitive.
- No Hungarian, Sinkhorn, mutation, archive, Poisson objective, or compound auxiliary loss is active in this path.

## 2026-07-12 Multi-Data Layer-Token Conditional Reference

- [complete] Replace the flattened MLP reference with a layer-token network that injects task condition at every block and consumes causal register semantics.
- [complete] Replace fixed source-nearest assignments with fresh source sampling and complete-trace distribution sampling on every batch.
- [complete] Add low-cost vectorized candidate-action semantic features at the current construction frontier while preserving future source mass.
- [complete] Add tests for layer causality, source fingerprint retention, task conditioning, fresh-source sampling, and categorical tangent validity.
- [complete] Run a bounded integration smoke.
- [in_progress] Run the single authorized 64-train/16-unseen low-configuration reference experiment.
- [pending] Inspect population expressions and first divergent active blocks; do not add reward/residual updates unless the reference gate passes.

Error note: the first 64/16 run inherited full 64-task train evaluation before checkpoint save. This is
not an accepted runtime design; subsequent code caps train diagnostics at 16 tasks.

Acceptance for this phase:

- Public velocity remains `v(theta, D, t)` with no source id, route id, task id, or GT input.
- Every optimization batch samples new sources; no persistent source-to-trace assignment table exists.
- Genuine equivalent DAGs remain complete target atoms and are sampled as whole traces; inactive decisions never enter trace-hit identity.
- Future layers remain source-preserving until their causal frontier opens.
- Candidate semantics are batched one-step consequences on at most 8 probe points; no hard decode or full-expression execution occurs inside ODE evaluation.
- The 64/16 run reports correct/shuffled condition, new-source population metrics, expression collapse classes, and first active divergence.
- No outer correction, RWFM weighting, mutation, matching, or medium run starts before this reference gate passes.

## 2026-07-12 Tensorized Conditional FM and RWFM

- [in_progress] Replace Python frontier semantics with a task×particle×point tensorized register interpreter and profile it independently.
- [pending] Replace the task encoder with a low-cost PointNet-style encoder plus signed cross moments; inject it through FiLM in the structured graph denoiser.
- [pending] Save the best reference checkpoint before every population evaluation and hard-cap training diagnostics.
- [pending] Expand the verified trace cache to at least 128 train / 24 canonical-disjoint eval tasks.
- [pending] Pass the 20-step runtime gate: `<0.5s/step`; pass the 24-task K=4, 8-step eval gate: `<120s`.
- [pending] Train the 128/24 full conditional reference with fresh sources and complete trace atoms.
- [pending] If and only if the reference semantic gate passes, add RLFM whole-bridge reward weighting with a task-value baseline and 50/50 GT-online replay.
- [pending] Report only untrained/reference/RWFM stages; inspect full populations and first active divergence before any further algorithm extension.

Acceptance for this phase:

- No Python loop over task, particle, register, or action exists in ODE-time semantic feature construction; a fixed layer loop is permitted.
- Point-set encoding is computed once per task rollout and uses only `(X,y)`.
- The reference checkpoint is durable before evaluation starts.
- RWFM weights coherent complete-expression bridges; it never projects reward into block marginals.
- No residual heads, matching, mutation, archive, Poisson update, or compound auxiliary loss is active.

Coupling invariant: a fresh source is sampled every optimization step, but its target trace is the
deterministic nearest-Fisher member of that task's cached complete-trace family. Randomly selecting an
equivalent trace for a fixed source is forbidden because it introduces an unobserved route variable and
forces the conditional FM optimum to average incompatible source-boundary velocities.
- Failure of either runtime gate blocks reference training; failure of the reference semantic gate blocks RWFM.

## 2026-07-12 Clean-Trace Denoising Reparameterization

- [complete] Delete every generated result outside `results/clean_benchmark` and remove superseded diagnostic/reference/residual code paths.
- [complete] Replace last-non-KEEP decoding with an absorbing STOP construction chart that cannot be overwritten by suffix errors.
- [complete] Implement a structured clean-trace denoiser over noisy categorical probability tokens, with task conditioning and one-pass register semantics.
- [complete] Derive the public velocity analytically from the denoiser endpoint through the remaining Fisher bridge; do not regress velocity directly.
- [complete] Add per-layer probability-edge trajectory records and correct/shuffled-condition plus multi-source population diagnostics.
- [complete] Pass single-task single-trace, single-task multi-trace, and small multi-task conditional gates before any larger run or RWFM update.
- [complete] Probe the six-layer cubic chart and reject the artificial four-condition-to-two-combination extrapolation gate as underdetermined.
- [in_progress] Rebuild a strict eight-layer multi-data trace cache, then profile low task/source batches before any large training run.
- [pending] Evaluate natural held-out benchmark/SymbolicGPT conditions with full population and probability-edge diagnostics; stop before RWFM if the denoising reference gate fails.

Acceptance:

- A STOP decision is absorbing; later op/arg blocks are ignored and cannot replace the decoded root.
- For fixed `(theta0,D)` the clean trace is deterministic, while different sources can occupy different equivalent-trace basins.
- Teacher-noise complete-trace recovery exceeds 95% before free ODE rollout is evaluated.
- Diagnostics expose every target action probability/rank/margin over time and explicitly show whether any population member reaches the GT family.
- No RWFM, residual head, matching, mutation, archive, Poisson, or direct-velocity objective is active before the denoising gates pass.
# Current gate status (2026-07-12)

- [x] Reduce the active chart to 8 layers and rebuild trace cache.
- [x] Establish acceptable cost with isolated train and rollout profiles.
- [x] Train on 256 cached tasks and evaluate unseen tasks with full probability-edge trajectories.
- [x] Localize failure by block kind, layer, generated expression, correct versus shuffled condition.
- [ ] Replace the flat action decoder with causal prefix-semantic/candidate-action conditioning, then re-run the same gate.
- [complete] Implement a causal clean-prefix decoder: predict arguments from the current clean register bank, evaluate operator candidates on those predicted arguments, and update the clean soft bank layer by layer.
- [complete] Standardize large-run result rows so every generated sample includes GT expression, GT canonical key, complete cached trace family metadata, prediction, fitted/raw R2, and full probability-edge records.
- [complete] Re-run focused structural tests and identical requested 256/48 large-data configuration; effective strict-cache counts are recorded explicitly (226/32), with unchanged source, step, and rollout budgets.
- [pending] Replace the t=0 exact preselected-trace target with a complete-family objective that preserves trace correlations; require t=0 conditional recovery before another large run.

## 2026-07-13 Complete Trace Family Planner

- [complete] Implement arity-aware teacher-forced complete-family scoring and duplicate-invariant log-mean-exp NLL as a diagnostic.
- [pending] Split the shared causal model into planner/denoiser heads and add EMA complete-trace MAP selection without public route inputs.
- [pending] Replace t=0 nearest-trace labels with family events; add condition-swap, free-planner distillation, route evidence, and planner-first checkpoints.
- [pending] Add result schema fields for family probability, selected responsibility, head agreement, condition gap, and route switches; correct the theory endpoint to retain source mass.
- [pending] Pass unit and strict small-graph gates, profile the family expansion, then run 32/8 planner only. Recovery and flow remain blocked until their preceding gates pass.
- [ ] Only after unseen complete-trace and R2 gates pass, restore risk-seeking residual correction.

This route is retired as a mainline training objective. Its small-graph condition sensitivity came
from direct GT-family supervision, so family likelihood remains an ambiguity diagnostic rather than
a reference generator.

## 2026-07-13 Reward-Annealed Stochastic Bridge Reference

- [complete] Audit `REWARD_ANNEALED_SEMANTIC_BRIDGE_THEORY.md`, correct source-preserving endpoint
  geometry, and isolate the smallest executable stage that does not use GT traces.
- [complete] Implement a grammar-valid stochastic reverse bridge over absorbing-STOP complete traces,
  with task-local terminal semantic energy, entropy/grammar compatibility, value baseline, and exact
  complete-trace log probabilities.
- [complete] Implement local reverse-transition to Fisher-window records and train a separate
  `reference_velocity(theta, D, t)` by relative Fisher flow matching.
- [complete] Retire the planner stage from default launch scripts; keep family scoring only under an
  explicit diagnostic entry and reject planner checkpoints in the new reference trainer.
- [complete] Add focused tests for source-preserving endpoints, coherent trace sampling, task-local
  advantages, stochastic transition records, local Fisher targets, public velocity inputs, and no-GT
  training/eval boundaries.
- [in_progress] Run a bounded grammar-prior/stochastic-reference/local-FM smoke and record full expression
  populations plus per-edge motion. Do not start reward annealing or medium training before weak
  stochastic and distillation gates pass.

Acceptance for this phase:

- The stochastic reference consumes only `(theta, X, y, reverse_step)` and executable rewards; it
  never receives GT, cached trace families, route ids, source ids, or task ids.
- The construction chart remains 8-layer, single-output, absorbing STOP, arity-aware, typed-constant,
  and source-preserving on every inactive row.
- Each policy action is a coherent complete trace sampled causally from current register semantics;
  no independent block-marginal reconstruction is permitted.
- The weak reference is accepted only if unseen energy quantiles beat the grammar prior while
  validity, non-constant rate, semantic-class diversity, and correct-vs-shuffled condition all pass.
- The deterministic reference is accepted only if every local reverse window beats its zero-velocity
  baseline and its unseen energy/validity/coverage distribution tracks the stochastic teacher.
- PPO/actor-critic and local FM are the only active learning objectives in this first stage. ESS
  annealing, Poisson correction, semantic Jacobian, matching, mutation, archive selection, and GT
  family NLL remain disconnected.

Energy decision (2026-07-13): for a valid finite trace, the only energy is support-fit/query-score
affine `NMSE_fit = 1 - fitted_R2`, clipped to a finite maximum. Invalid/nonfinite traces receive the
maximum energy. Raw R2, correlation, constant status and complexity are diagnostics only.

## Errors (2026-07-13)

- Two combined planning-file patches used a findings context line that did not match byte-for-byte
  and were rejected atomically. Retried as independent append-only patches.
- The default shell Python has no PyTorch and the first inline smoke also contained an invalid import
  expression. Switched to `/home/ywj/miniconda3/envs/semflow/bin/python` and corrected the smoke.
- The first policy forward found a target-scale broadcasting error in semantic features (`[B]`
  against `[B,A]`). Keep the singleton action axis instead of squeezing it.
- The first end-to-end profile found that a cached shared task embedding stayed `[1,H]` for a
  multi-source batch. Expand shared embeddings to `[K,H]` before concatenating the value input.
- The second profile reached both learning stages, then passed flattened logits to a batched softmax
  during ODE evaluation. Reshape to `[particle, block, action]`. It also exposed a value-scale bug:
  unchanged-row forward-kernel constants dominated returns. Score only scheduled reveal rows and fit
  the critic to task-local standardized returns.
- The first expanded regression left `3e-5` float cancellation in the probability-tangent row sum
  because an untrained field emitted very large logits. Bound reference scores smoothly with tanh,
  then re-center; do not weaken the mass-conservation test.
- A near-scale GPU profile exposed missing per-task variable masks: one-variable tasks could read
  padded `x1/x2`, so ordinary variable expressions were constants on the task. Dynamic action masks
  now cover source sampling, stochastic policy, local FM and ODE rollout. Stable covariance affine
  fitting also replaced a matrix solve that produced false invalid records on large finite values.
- The first FM pool accidentally included unseen evaluation transitions. The pool now contains only
  train-task stochastic paths; unseen records are used only for energy/condition diagnostics.
- The first 128/24 fitted-NMSE run failed immediately after policy step 1 because semantic candidate
  operations produced nonfinite backward gradients before their outputs were sanitized. Bound
  operator inputs/exp, treat semantic consequences as detached policy observations, sanitize logits
  before categorical sampling, and reject nonfinite objectives/gradients before optimizer steps.
- The restarted 128/24 run failed before step 2 with a nonfinite PPO objective. Complete-trace
  likelihood ratios were exponentiated before clipping, so long-trace log-ratio changes could
  overflow. Clamp log-ratio before `exp`, bound critic output, validate PPO inputs, and checkpoint
  policy/optimizer/RNG every 10 updates.
- First checkpoint resume passed a CUDA tensor to `Generator.set_state`, which requires a CPU
  ByteTensor even for a CUDA generator. Keep serialized RNG state on CPU during restore.
- The next resume localized failure to nonfinite normalized advantages. Replace direct task-group
  standard deviation with max-scaled variance and validate fitted energy, transition/policy log
  probabilities, path returns and critic values separately before constructing advantages.
- Exact step-11 monitoring then localized a nonfinite energy to Feynman III.7.38: finite large values
  overflowed direct covariance/squared-error reductions in affine fitting. Perform regression and
  NMSE in max-scaled dimensionless coordinates so every finite task/expression yields finite energy.
- After stable step 20, endpoint reward execution became CPU-bound because each expression produced
  several Python floats from CUDA tensors, forcing repeated device synchronization. Cache support/
  query tensors on CPU per task and execute the one-time endpoint fitness there; ODE semantics remain
  batched on GPU.
- First ESS-temperature smoke referenced the removed local variable `energy` after renaming it to
  `raw_energy`; no optimizer step ran. Fix return allocation to use `raw_energy.device/shape`.
