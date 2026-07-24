# Findings

## 2026-07-17 baseline audit

- The accepted native five-layer checkpoint is graph-compatible and produces
  legal, diverse expressions, but its task conditioning is weak.
- On 32 unseen tasks with K=16 it achieves 37.5% best-R2 support, while direct
  variable outputs account for about 32.8% of samples.
- Mean AST depth is about 1.09; only 4.9% of successful samples are deep.
- Correct versus shuffled condition changes task success from 25% to 37.5%, but
  the mean best-R2 gap is only 0.046.
- Therefore it is useful as a syntax baseline, not as a strong complex-route
  prior for reaction training.

## Code attribution

- `train_gt_reference()` currently routes through the generic RLFM runner.
- GT warm start does use a deterministic complete family target, but subsequent
  reward-posterior training can favor easy shallow fitted surrogates.
- The separate middle-temperature collector mixes grammar/on-policy/GT mass as
  0.50/0.25/0.25. This is unsuitable for rebuilding a strong GT reference.
- Current time sampling already exposes a source atom and low-time interval;
  the new Stage 0 should preserve this idea but remove the auxiliary condition
  margin from the primary objective and use shuffled condition as a gate.
- A hard reachability mask is unsafe at diffuse early states: it can zero rows
  that must later become active. Keep reachability as a feature and enforce
  inactive behavior through source-preserving targets and measured drift.

## Theoretical boundary for the later reaction

- The reaction target must be the Tilt-Matching conditional covariance, not a
  nearest-route corrected bridge.
- Independent source/endpoint product coupling is required when estimating the
  conditional covariance; reusing the rollout source can collapse the residual.
- A low-dimensional effect map is only exact for reward components represented
  in its span. Effective rank, held-out reward explanation and covariance
  reconstruction must be gates, not assumed properties.

## 2026-07-17 formal-code audit

- The shared source bank was declared as size 32 but training always selected
  `bank[:sources_per_task]`. This reused only four source states per graph shape
  and made source memorization likely. Training now rotates shared bank indices
  across microbatches while preserving each source's deterministic family mode.
- The previous expected-index family fingerprint concentrated near 0.5 under a
  symmetric prior. It was replaced by a smooth first-row log-ratio coordinate,
  which exposes all family bins without a route input.
- Task point-set encoding was repeated once per source. It is now computed once
  per unique task and expanded only after task/variable tokens are available.
- Training metrics were multiplied by the compilable-task fraction, which made
  GT reward and loss diagnostics look artificially near 0.85. Logging is now
  normalized over contributing tasks and split into source/low/mid-high time.
- GT-only training previously collected an unused untrained on-policy pool due
  to a default config value. The dedicated config explicitly uses cache mode,
  so no reward/on-policy collection occurs in Stage 0.
- Native five-layer GT compilation availability is about 84.8% on the current
  512-task split. This is a graph-coverage fact and must remain separate from
  reference learning success.

## Formal corrected run

The source-bank rotation and deterministic family-selection fixes made the
GT-only reference run reproducible, but did not make it usable. The model
learned weak task dependence (0.27 learned success versus 0.24 after condition
shuffle) while autonomous rollouts collapsed to shallow variable routes. In
1,600 audited samples there were no deep-route samples and no exact GT-family
hits. Thus lower FM loss and rising active probabilities are insufficient
evidence of a valid reference; the failure is low-time/free-rollout route
realization and support coverage, not a missing checkpoint.

The next change should address that algorithmically before reaction modules or
new reward terms are added. The rejected checkpoint, per-sample records and
edge-probability plots are intentionally retained for that analysis.

## Target-corpus causal audit

The new supervised endpoint law is materially different from the rejected one,
not merely larger. In the inspected depth-balanced corpus, 76.3% of compiled
targets are depth>=3 and 51.1% use at least eight active rows, versus 33.9% and
24.3% in the original corpus. Nearly every compiled target has a distinct
complete route and mean pairwise route disagreement is 0.973. Therefore the
new `mu_D` contains enough task-specific structural information; if learned and
shuffled conditions remain similar after this run, the remaining fault is the
conditional network/low-time realization rather than endpoint homogeneity.

## Layer-balanced outcome

Uniform active-layer supervision fixed mid/high deep-row learning but did not
fix source-time planning. The final deep mid/high relative loss was 0.25 while
deep source/low stayed near 0.83. Free rollout became more diverse and more
condition-sensitive, yet no deep successful samples were produced and inactive
drift grew. This confirms two separate mechanisms: structural realization is
learnable once route evidence exists, while selecting and coherently opening a
deep route from the diffuse source remains unsolved.

The finite-consequence reaction operator now preserves dormant-node signals by
removing the old reachability multiplier. Current `_candidate_edge_curves` is
an exact finite root consequence only for root rows; for dormant argument rows
it is a local target-node consequence. This distinction is explicit and must be
validated with minimum complete-route margin before claiming a full semantic
root intervention.

## Solver-supported reaction boundary

- The solver cache is training data construction, not zero-shot inference. A
  cache built from train tasks is valid distillation supervision. A solver run
  on an evaluation task must be labeled task-time adaptation and may use only
  that task's support/training observations.
- Phase 1 intentionally removes the reference and learns the full bridge
  geometry. Phase 2 is the only stage that uses `u_bridge - v_ref`; inheriting
  a reference path in Phase 1 would silently train the wrong residual target.
- The first closed-loop smoke gives positive evidence that the y-blind finite
  consequence representation can transfer a support-fitted coefficient to
  independent query sources. It does not establish multi-task generalization,
  joint-route realization or population-R2 improvement.
- Historical `pipeline.py` is currently an accidental dependency of the new
  script only for data loading. This must be extracted before old algorithm
  modules can be removed without breaking the active path.
- That accidental dependency has now been removed. The active solver reaction
  config contains no reference curriculum or failed mechanism-gate settings.
- The first full-cache attempt exposed an engineering, not algorithmic,
  bottleneck: eager loading retained all task arrays and delayed the first
  solver call. Lazy loading reduced startup memory and made cache progress
  observable. This must not be confused with PySR search time in ETA reports.
- A two-step one-task smoke can improve query cosine strongly, but it is too
  underdetermined to establish cross-task geometry. The first meaningful gate
  is 32 cached tasks with independent support/query sources.
- PySR's Python API uses SymbolicRegression.jl. Julia is not required by the
  cache schema or reaction algorithm; it is only an implementation dependency
  of that solver backend. The observed stall was environment selection and
  precompilation, not Fisher-flow computation.
- Mechanism validation should use train-only supervised endpoints first. This
  removes proposal-support quality as a confound and directly tests whether the
  shared y-blind reaction transfers complete bridges across tasks. Solver
  quality is then measured separately with gplearn or another external search.
- One symbolic expression must not imply one route. Expanding it to a
  choice-distinct compiled family preserves graph-fiber multiplicity while
  keeping the semantic endpoint fixed.
- Perfect endpoint support alone does not make the current reaction mechanism
  transfer. On 12 supervised tasks its fixed held-out cosine distribution was
  concentrated near 0.17: only one task exceeded 0.3 and none exceeded 0.5.
  Solver cache quality and reaction representation are therefore separate
  gates.
- The formal reference must learn the same multi-solution endpoint law used to
  train reaction, rather than a GT-only law. Deterministic source fingerprints
  select modes without a route input or cross-source matching.
- A precomputed solver result for a held-out task can be valid task-time
  adaptation if it uses only that task's support data, but it is not zero-shot
  model performance and must be reported separately.
- The complete semantic-span diagnostic falsifies the current reaction
  representation. Allowing all eight probe consequence coordinates raises the
  mean projection ceiling only to 0.327, almost identical to the learned
  basis's 0.323. Therefore semantic-head optimization and basis rank are not
  the primary bottleneck.
- Single-edge finite consequences cannot span the simultaneous root/operator/
  argument bridge displacement needed to open a deep route. The next operator
  must contain coherent multi-edge/path consequences or an explicitly learned
  nonlinear pullback from a complete candidate DAG; it should not be another
  scalar reachability feature or a larger rank on the same edgewise span.
- Coherent route chords resolve the measured span bottleneck: the architecture
  ceiling rose from 0.327 to 0.853 mean. The remaining gap is now semantic
  mode gating and shared-coefficient generalization, not absence of the target
  Fisher direction.
- Evaluation previously changed the global seed with the training step despite
  claiming a fixed bank. This made trend comparisons invalid. A single fixed
  seed is now used for step 0, every periodic evaluation and final selection.
- A useful method figure must not use hard-decoded expressions as its semantic
  trajectory: argmax makes the plot discontinuous and can visually invent
  jumps that are absent from the probability flow.  The new figure embeds the
  continuous soft root curves in one PCA coordinate system shared across all
  times and target modes.  The exact bridge mode is labelled as a geometry
  diagnostic so it cannot be mistaken for learned free-rollout evidence.
- The exact-bridge visualization also exposes the joint-route threshold: the
  decoded expression can enter the correct argmax cell by t=0.25 while edge
  probabilities and continuous semantics are still moving.  Paper figures
  should therefore show both continuous probability/semantic trajectories and
  the decoded R2 diagnostic, not treat either one as a substitute for the
  other.
- The route-chord basis has now passed the representation question but not the
  mode-discovery question.  Supplying only correct GT-family modes makes a high
  ceiling expected.  The next falsifiable test must mix correct modes with
  rollout/random decoys and require a y-blind basis plus task coefficient to
  select the reward-relevant coherent route on independent query sources.
- Distractors must alter only the basis input set, not the bridge endpoint law.
  Making low-R2 modes into training targets would reproduce the original
  conditional averaging failure.  Keeping the oracle bridge fixed means the
  only way to reduce loss is for the shared semantic directions to downweight
  unrelated complete-route consequences.
- Solver output must obey the active graph's representational contract.  The
  first gplearn replacement silently spent all of its candidates on ephemeral
  inner constants, so graph filtering removed every mode.  Disabling those
  constants and retaining analytic root affine fitting repairs compatibility
  without expanding the graph or weakening validation.
- A shared semantic coefficient requires a shared coordinate system.  The old
  per-source QR basis was geometrically valid as a span but invalid as a
  cross-source representation: column j after QR had a different rotation for
  every source.  Column-wise Fisher normalization preserves scale control
  without destroying the meaning of `c_D[j]`.
- Fitting `c_D` directly to the bridge residual is a representation ceiling
  diagnostic, not the deployable reaction algorithm.  It lets task labels leak
  through the target direction and explains the misleading random-W cosine
  around 0.6.  The deployable gate must infer `c_D` only from endpoint rewards
  in y-blind semantic mode coordinates, then predict the held-out bridge
  direction on independent sources.
- A low-rank factorization is meaningful only when it is actually low rank.
  With P=8 probes and rank=8, W is generically invertible and the ridge-fitted
  task coefficient can undo its rotation.  With roughly eight mode labels per
  task it can also interpolate the reward table, so W receives no stable
  cross-task identification pressure.  The next valid gate requires rank < P
  and rank below the number of independent good/bad mode contrasts.
- That identifiability conclusion must be conditioned on how c_D is obtained.
  Once c_D is fixed by reward covariance rather than target inversion, rank 8
  inside a 16-probe space remains identifiable.  The measured full semantic
  effective rank near six makes rank 8 appropriate and rank 4 an avoidable
  capacity truncation.
- Random distractors provide mostly one binary oracle-vs-noise contrast.  Small
  coherent corruptions of an oracle route yield task-aligned semantic changes
  at multiple measured reward levels, which is the correct data for learning
  several shared semantic response directions.  Their actual fitted R2 must be
  recorded; mutation count alone is not a reward surrogate.
- Graded rewards exposed a remaining target mismatch.  With reward-derived
  coefficients, Bc estimates an empirical conditional covariance over all
  modes, proportional to `sum_m (R_m-Rbar) g_m`.  The current meta loss still
  compares it to one source-assigned oracle bridge.  These directions have mean
  cosine only 0.266 on the fixed eight-task diagnostic, so improving W cannot
  satisfy both.  Projection/semantic ceilings computed against the oracle
  bridge are representation diagnostics for a different target and must not be
  used as evidence that the deployable reward reaction should reach 0.7 on that
  loss.
- Direct probe residuals bypass that reference-availability bottleneck.  W is
  still y-blind, but contracting its semantic frame with known
  `normalize(y-S_X(q))` produces a state-specific task coefficient without
  Monte Carlo reward estimation.  Its random-initialization median cosine of
  0.577 versus 0.266 for reward covariance is direct evidence that the missing
  information was in c_D estimation, not the route-chord pullback operator.
- This direct residual is a deterministic local semantic descent proxy, not an
  unbiased estimator of the endpoint Esscher covariance.  It removes the need
  for a high-quality reward population when estimating the task direction, but
  it cannot create a route absent from the complete-mode/chord set.  Its proper
  validation is therefore two-part: tangent alignment on known modes followed
  by GT-free free-rollout improvement using only rollout/solver-free structural
  modes and observed `(X,y)`.
- The first SLFM patch was not active despite compiling: the config still chose
  `semantic_residual`, while the new target branch expected a reward-ridge
  `base_coefficient`.  It also scored uncentered mode coordinates, omitted LOO,
  and constructed bridge endpoints only from the oracle family.  These are
  algorithmic mismatches, not tuning issues, and must be corrected before the
  new loss is evaluated.
- The first corrected 8/4 holdout run exposed one more theory violation.  Its
  unseen median improved 0.159 -> 0.579, but oracle-vs-distractor score gap and
  win rate stayed essentially flat.  The bridge population was still sampled
  only from oracle modes, so W could fit good-route residuals without learning
  the endpoint reward response.  Exact SLFM requires every endpoint sample,
  including graded low-reward modes, to contribute its own `w_i * delta_i`.
- After correcting the full endpoint population, a 20-train/8-unseen gate still
  did not generalize.  Training-batch cosine reached about 0.39, but fixed
  unseen median changed 0.198 -> 0.163 and mean stayed 0.163 -> 0.164.  Mode
  score gap/win and projection ceiling were also flat.  The remaining problem
  is not zero target magnitude or missing endpoint whitening; the learned W is
  fitting task-specific semantic coordinates without becoming a shared
  pullback.
- The code still entangles two objects that the theory separates: W defines
  the endpoint coordinates used to infer a_D and simultaneously defines the
  pullback basis trained to realize that a_D.  This self-referential gauge lets
  training tasks be fit without identifying a task-invariant operator.  A
  future correction must fix/explicitly define consequence coordinates first,
  then train the pullback against multiple independent directions in that fixed
  space; simply scaling the current run is not justified.
- The ceiling diagnosis was confirmed exactly.  On the 20/8 fixed bank, a
  shared task coefficient gave semantic-span ceiling 0.724, while solving a
  coefficient per heterogeneous endpoint graph gave 0.9995.  The earlier
  apparent route-span regression was therefore a diagnostic null-model error.
- Implemented an independent `SemanticPullbackOperator`: fixed consequence
  coordinates are affine-normalized executor outputs, while Phi(q,X,t) is a
  separate y-blind edge-by-probe tangent map.  Endpoint modes are sampled
  independently of sources.  OAS covariance shrinkage is required because the
  endpoint support count is smaller than the 16-probe dimension; fixed
  lambda=1e-3 otherwise interpolates support rewards and explodes query scores.
- The independent operator has ample capacity (shared/per-graph ceiling about
  0.81/0.83) but the 20/8 unseen cosine stayed near zero after 60 steps.  This
  falsifies self-identification as the only bottleneck.  With one endpoint per
  source, the single-sample `w_i * delta_i` target has high conditional
  variance; at diffuse states positive and negative mode contributions cancel,
  so Fisher MSE can approach the near-zero conditional mean without learning a
  useful direction.  The next estimator must aggregate several independent
  endpoints for the same source/collocation state (or otherwise estimate the
  conditional covariance explicitly), not add capacity to Phi.
- The previous population target was not a decisive conditional-covariance
  test: it averaged endpoint directions uniformly and omitted the posterior
  factor `P(Q_1 | Q_t=q)`. A local Fisher-kernel estimator with parallel
  transport gives stable high-time directions on oracle-rich endpoint pools.
- Simplex Fisher geometry and deterministic FM are therefore not falsified by
  the learned all-time cosine failure. The current weak reference support and
  incorrectly conditioned reaction target are falsified. A strong supervised
  reference must own early basin selection; reaction should be a local
  mid/high-time correction.
- SACB falsified bridge correction as a reference-training distribution:
  active bridge loss reached 0.285 while holdout free-rollout mean best R2
  fell 0.181 -> 0.065 and validity fell 0.922 -> 0.883. This is off-bridge
  covariate shift/route-realization poisoning, not missing endpoint quality.
- The attached reward-linear semantic proposal is coherent as a Stage-1
  hypothesis, but its stated high-time density `p(t) proportional to
  (1-t)^nu` has the sign reversed and the `1/(1-t)^2` loss weight is singular.
  Use a bounded high-time distribution (for example Beta biased toward one)
  and capped weights only after Stage 0 passes.

## 2026-07-19 family-marginal Stage-0 gate

- SACB first-departure diagnostics show 16/16 particles leave every GT-family
  bridge tube at t=0.25; the first wrong rows are distributed across the graph,
  not concentrated at root. This confirms early off-bridge basin failure rather
  than a single late correction or primitive bug.
- A from-scratch 128-task complete-family marginal gate fits mid/high bridge
  states but fails free rollout: unseen 0/8 success, learned-minus-shuffled best
  R2 -0.007, valid 0.906 and inactive drift 5.48. Bridge loss alone is therefore
  not a promotion signal.
- The next decisive gate warm-starts from the historical 1600-task conditional
  reference. Only if the new endpoint law preserves/improves its free-rollout
  condition signal will a formal 1600-task continuation be launched.
- The attached Stage-1 proposal is retained only as an isolated option. Its
  stated p(t) proportional to (1-t)^nu biases low t, not high t, and the proposed
  1/(1-t)^2 weight is singular. Implemented primitives instead use p(t)
  proportional to t^nu and a capped terminal weight.
