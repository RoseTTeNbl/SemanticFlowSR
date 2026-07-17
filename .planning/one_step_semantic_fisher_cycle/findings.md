# Findings

## 2026-07-12 Plain-FM multi-trace diagnosis

- Same task, 8 commutative-equivalent traces, 3-layer plain Markov FM reached loss about `0.033` but only `50%` equivalent-family hit.
- Disabling free `0/1` argument sources removed the zero-expression failure and raised family hit to `62.5%`, but correlated recombinations such as `2*x0**2` remained.
- Canonicalizing commutative argument order raised family hit to `87.5%`; the remaining failure was a single op substitution (`square -> sin`).
- This evidence shows multiple traces are not intrinsically wrong. The unresolved question is whether their Fisher bridges collide in state space with incompatible target velocities. Direct collision measurement is required before changing the full chart.
- Constant terminals and bridge/mode ambiguity are separate mechanisms and require separate ablations.
- Fixed-time collision diagnostics did not find near-zero-distance bridge collisions. With nearest coupling, the minimum different-trace state FR distance was about `0.78` for commutative variants; random coupling had larger nearest velocity-conflict ratios.
- The original 8-trace cache contained only two unique traces, both pure `add` argument swaps. These are low-value coordinate fibers.
- Adding a meaningful algebraic construction fiber (`square(x)` versus `mul(x,x)`) produced two genuinely different traces. Under the same 3-layer, constant-free, nearest-coupled plain FM budget it achieved `100%` active match and `100%` equivalent-family hit.
- Therefore the construction policy should quotient pure coordinate symmetries while retaining semantically equivalent but computationally distinct graphs. Multiple traces are beneficial when they broaden construction support rather than duplicate a symmetric block labeling.
- Result cleanup reduced `results/` from about `124 MB` to `14 MB`. All external-baseline and paper-complete baseline artifacts were preserved; 8 current collision/plain-FM diagnostic JSON files remain under `results/risk_residual/diagnostics_20260712/`.

## 2026-07-10 Baseline audit

- The strict register endpoint baseline stopped after epoch 16 and wrote no checkpoint or evaluation output.
- Its best endpoint categorical NLL was about `0.503`; active argmax accuracy stayed near `0.58`, so it did not establish endpoint recovery.
- Existing code already has strict trace compilation, register action masks, analytic Fisher bridges,
  endpoint semantic evaluation, and coefficient fitting before semantic energy.
- Existing semantic endpoint correction reuses one model and does not implement an explicit
  source-preserving empirical coupling or a proposer-update phase.
- The new route requires two trainable objects with separate checkpoints and metrics:
  one-step endpoint proposer `G_phi` and legal tangent field `v_psi`.

## Design decisions

- Use systematic resampling to realize the tilted endpoint marginal with a fixed particle count.
- Use minimum-cost one-to-one assignment from fresh source particles to the resampled endpoint
  particles, with Fisher distance as cost. This preserves the empirical source marginal exactly.
- Train `v_psi` only on analytic Fisher bridge states/tangents from those paired particles.
- Distill `G_phi` on exactly the same source-endpoint pairs; do not independently shuffle targets.
- Keep raw and coefficient-fitted semantic metrics side by side.
- Semantic quality samples and transported endpoint particles must share the same
  soft endpoint distribution. Crediting sampled expressions to an unrelated argmax
  active mask would recreate the earlier false-target problem.
- Two-cycle validation confirms the update loop is real, but fitted-only semantic
  tilt can worsen raw numerical behavior: unique endpoints fell from 4 to 2 and
  unfitted raw MSE rose from about 1.95 to 11.18 while fitted distance improved.
- The next cycle must make `v_psi` the reference proposer. The existing independent
  `G_phi` proposer and fresh source resampling break the interpretation of the outer
  iteration because the velocity learned in one round is not what produces the next
  round's endpoints.
- Sharp endpoint targets should be conditioned on the assigned source particle:
  active trace blocks become epsilon-smoothed one-hot choices, while inactive blocks
  preserve the source probabilities. This keeps the target atomic in the decoded graph
  quotient without forcing irrelevant simplex coordinates to move.
- Medium bootstrap logs did not actually reach semantic cycle metrics. They show an
  endpoint-generation problem before the cycle: the optional one-step student/proposer
  only reached about `0.43` active argmax accuracy, and the direct flow bootstrap only
  reached about `0.68` target norm ratio. Using either as the endpoint authority can
  under-move particles and produce overly averaged endpoint distributions.
- The v2 CPU flow-rollout cycle had high source-target pair FR cost (`~4.0-4.5`) and
  near-zero cycle-flow norm ratio in the tiny setting, consistent with targets that were
  too sharp/far for the learned flow to recover. A teacher/reference proposer is needed
  as a diagnostic path to isolate tilt/coupling from learned-rollout error.
- Medium GPU with `gt_reference`, `gt_traces_per_task=4`, and projection sharpness `0.6`
  shows the semantic target construction is no longer the primary failure: tilted raw/fitted
  R2 reaches about `0.93/0.98`, ESS stays about `3.8` over four elite modes, and active graph
  diversity stays at four modes. The remaining failure is endpoint realization by the learned
  direct velocity field: cycle-flow norm ratio only improves from about `0.35` to `0.41`, and
  final flow eval endpoints remain high entropy (`~0.79`) with low max probability (`~0.35`).
- Graph-fiber duplication is material: medium elites had 28 unique active graph keys per
  iteration but only 11-16 unique expressions. Several tasks use multiple construction graph
  fibers for the same decoded expression, which spreads probability mass in the simplex even
  when expression-space selection is correct.
- `one_step_cycle_samples.jsonl` is final evaluation output from the learned flow rollout,
  not the cycle target/elites. High tilted R2 in `cycle_history` measures selected training
  targets before model rollout; it does not imply the learned flow endpoint realizes those
  targets during eval.
- A reference-field oracle eval that uses compiled traces plus the analytic source-conditioned
  Fisher bridge reaches exact raw/skeleton results on the three compiled Nguyen eval tasks.
  The same checkpoint's learned flow still emits simple/collapsed expressions with high
  terminal entropy and low active-target probabilities. This isolates the failure to learned
  flow realization/generalization, not the reference endpoint construction.
- The active outer-loop proposer has been changed from learned rollout/student endpoints to
  a direct reference-bridge endpoint sampler. Iteration 1 seeds from compiled traces only
  because no archive exists; iteration 2+ samples from the previous iteration's selected
  expression atoms and then redoes expression-level exploration/tilt/coupling.
- Expression-level graph-fiber collapse must be applied before projecting back to the simplex.
  Otherwise multiple construction graph fibers for the same decoded expression absorb separate
  elite slots and diffuse target mass. The active selector now collapses by decoded expression,
  records duplicate counts/choice keys, and uses one representative graph fiber for projection.
- Normal eval remains learned-flow inference only. The reference-field oracle is still available
  behind `--eval-reference-field-oracle`, but its rows are written separately to
  `reference_field_samples.jsonl` and are not mixed into `one_step_cycle_samples.jsonl`.
- Reference-bridge medium GPU validation confirms the new outer loop is logically closed:
  iteration 1 uses compiled trace seeds, while iterations 2-3 use `previous_elite_archive`
  in proposals, elites, and couplings. The archive sampler increases endpoint mode diversity
  (`unique_argmax_endpoint_count` from 1 to 4) and improves flow matching alignment
  (loss `0.787 -> 0.653 -> 0.586`, norm ratio `0.653 -> 0.723 -> 0.759`).
- The target side is now mostly healthy: selected elites remain valid, expression-level unique
  modes stay at four per task, and exact/near-exact expressions appear in the archive. Graph
  fiber duplication is still visible in candidates, but expression collapse reduces selected
  duplicate excess to about `0.57-1.43` per task.
- Final learned-flow eval still fails structurally despite better training alignment. Samples
  are valid expressions, but they are simple or fitted-only approximations such as `(x0+x1)**2`,
  `sqrt(Abs(x0**3))`, `x0`, and `x0**3`; skeleton and operator-dependency accuracy remain
  zero. Raw R2 median is only about `0.108`, while fitted R2 median is about `0.913`, showing
  coefficient-fit masking rather than true symbolic recovery.
- Hard-endpoint multi-term rerun evidence separates target-side and flow-side failures. In the
  interrupted medium run, iteration-1 target construction was healthy enough to explore:
  candidate unique expressions averaged `14.86` per task, candidate multi-term rate was `0.42`,
  tilted raw/term-fit R2 was about `0.93/0.99`, and cycle flow loss fell to `0.94` with norm
  ratio `0.70`. Eval hard endpoints still had terminal max probability only `0.38`, skeleton
  accuracy `0`, and term-count mean `1.0`. Therefore the main issue is not absence of expression
  candidates but weak realization of selected multi-term readout targets by the learned flow.
- Eval previously reported only the best candidate over several `theta0` starts. That hid the
  actual pushforward population. The active eval now uses deterministic per-task/per-index random
  `theta0` samples, records `theta0_hash`/argmax keys, and stores the full per-`theta0` hard
  endpoint population in each sample row.
- Register readout blocks are structurally high-leverage: three readout choices determine whether
  multi-term expressions survive hard decoding, but they previously received the same loss weight
  as ordinary argument blocks. Cycle flow now upweights readout and operator blocks by default
  (`readout=3.0`, `op=1.5`) while keeping inactive identity handling unchanged.

## 2026-07-10 learned-endpoint diagnostic handoff

- No algorithm code has been changed in this continuation yet. The retained evidence first needs
  to distinguish objective normalization, block imbalance, time-local integration error, and
  insufficient terminal categorical margin.
- Target construction is not the leading hypothesis: the `gt_reference` target population reaches
  roughly `0.93/0.98` tilted raw/fitted R2, and the analytic reference-field oracle exactly recovers
  the compiled tasks. Learned inference alone collapses to simple expressions with skeleton and
  operator-dependency accuracy `0`.
- The main discontinuity is continuous probability transport followed by hard graph decoding.
  A moderate aggregate tangent error can cross an argmax boundary in one readout/op block and
  replace the whole expression; therefore endpoint action margin and blockwise relative error are
  more causal diagnostics than aggregate Fisher loss or fitted R2.
- Current absolute loss is ambiguous without its exact zero-predictor denominator. Averaging over
  legal blocks can conceal a large relative error in only three readout blocks, and inactive/source-
  identity blocks may make an aggregate look better without improving the decoded active graph.
- Multi-sample inference is allowed as an oracle-free inference aid, but it must not be reported only
  as best-of-N against GT. Useful population measurements include per-task expression mode frequency,
  pairwise semantic agreement on observed `X`, stability across `theta0`, consensus/medoid quality,
  and separately labeled oracle evaluation of every sample and best-of-N scaling.
- Process inspection confirms no SemanticFlowSR training is active. GPU 1 is currently fully free
  (about 24 GB available); it is reserved only for a short diagnostic after metric instrumentation.
- Earlier structural-closure evidence found severe low-time error hidden by aggregate loss. The
  current cycle uses stratified time sampling, but the retained summaries do not establish whether
  relative error and readout/op error improve in every time bin. This must be measured directly.
- Retained result listing contains the three handoff medium runs plus a current CPU two-iteration
  artifact and a `_legacy_failed_20260710` quarantine directory. No result cleanup is needed before
  the next bounded diagnostic.
- The generic CLI default is `endpoint_bridge`, but the active one-step cycle constructor explicitly
  hardcodes `velocity_parameterization="direct_velocity"`. Therefore current multi-term cycle runs
  train and numerically integrate `v(theta_t,D,t,theta0)`; the generic CLI value is irrelevant to this
  mainline. This corrects an earlier provisional inference made before reading the constructor.
- Current algorithm/architecture prose still contains legacy `G_phi`, one-readout, and generic ODE
  descriptions that do not fully match the handoff's removed-student, three-readout active path.
  Documentation should be corrected only after the executable diagnosis is settled.
- Current multi-term logs confirm bootstrap and outer cycle both use Fisher probability-velocity
  regression under `direct_velocity`; there is no bootstrap/outer categorical-objective switch in
  the active path. The endpoint-map-loss hypothesis applies only to a dormant generic parameterization
  and is not a proposed mainline fix.
- The retained medium's low-time loss remains high after three rounds (`~0.68-0.72`) while the easy
  `t>0.1` bin is `~0.27`. Aggregate `0.586` is therefore optimistic even before normalizing by the
  zero predictor.
- Only eight tracked sources per task are coupled to four modes. Re-training on a fresh 8-point
  Hungarian assignment each round asks a high-dimensional `(D, theta0)->atom` network to extrapolate
  a semi-discrete transport partition from very sparse labels. This is a second structural cause of
  new-`theta0` collapse and should be measured via train-source versus fresh-source endpoint accuracy.
- Checkpoint inspection shows the retained `reference_bridge_medium_gpu1_3iter` used
  `template.output_terms=1`; the three-readout implementation was added afterward. That artifact is
  valid evidence for the endpoint-realization bottleneck but cannot validate the current multi-term
  readout construction or its new weights.
- Current multi-term active-graph traversal deliberately marks every readout slot active, including
  slots whose target is ZERO. Thus unused readout suppression is supervised; arbitrary activation of
  an untrained readout slot is not the primary construction bug.
- The source-conditioned target probabilities have decisive selected-action margin, but the direct
  field must realize them through the full low-time trajectory. Recent multi-term logs retain losses
  around `0.9-1.3` in low-time bins while `t>0.1` is near `0.37`; endpoint failure is consistent with
  unresolved early-trajectory error rather than a closed-form endpoint classifier.
- A concrete target/training mismatch remains: inactive target blocks equal `theta0`, but both the
  current runner and bootstrap set their loss weight to zero. Shared network updates can still move
  these blocks during rollout, and the model consumes the full evolving state. Per-inactive drift and
  an identity-weight ablation are therefore required diagnostics.

## 2026-07-10 v3 implementation decisions

- User approved the simpler v3 plan: direct velocity remains authoritative; mainline output has one
  readout; mutation, elite selection, and previous-elite archive leave the active path.
- Semantic correction is a KL-budgeted exponential tilt over complete trace particles. This is the
  minimum practical implementation of the semantic proximal/I-projection chain and avoids the later,
  rejected high-dimensional semantic-Wasserstein design.
- Source correction uses soft log-domain Sinkhorn with exact empirical marginals. The cost combines
  source-to-sharp-target Fisher distance and reference-rollout-to-target Fisher distance; posterior
  strength is shrunk when the correction ratio cannot meet `0.25`.
- Existing register semantic functions are reusable. The v3 field will receive both soft-state and
  hard-prefix semantic features; GT remains training-only through anchor/replay and a low-time
  semantic teacher loss.
- The dirty worktree contains extensive historical changes. Implementation should add isolated v3
  helpers/tests and avoid reverting, formatting, or committing unrelated paths.
- The active planning acceptance list still contained a v2 archive-replay requirement. It has been
  replaced by the v3 learned-rollout/no-archive invariant before implementation begins.
- `semflow_sr/one_step_fisher.py` is an untracked v2 helper module, so v3 probability primitives can
  be added there without modifying legacy callers; the old Hungarian/capacity functions will remain
  available only for explicit legacy paths.
- The v3 coupling is naturally a law over `(source, complete trace)` rather than a source-independent
  endpoint table: `P_epsilon(z; p0)` depends on the row source.  The implementation therefore keeps
  exact uniform source and trace-posterior marginals in a Sinkhorn plan and materializes a sharp
  endpoint for every nonzero source/trace edge.
- The correction budget may be infeasible for a fixed semantic column marginal, because changing
  only the assignment cannot move its mass back toward the reference law.  The helper first increases
  `lambda_corr`; only if that fails does it shrink posterior strength toward the pre-proximal trace
  prior, and it rejects the update if even the prior violates the budget.
- Focused v3 probability tests validate the actual invariants: the KL update lowers expected energy
  without exceeding its budget, Sinkhorn matches both marginals, and source-conditioned endpoints
  preserve inactive blocks while meeting the correction ratio.
- The register compiler already emitted bottom-up SSA and cached exact expression keys.  Making the
  expression tree canonical before emission is sufficient to turn that cache into deterministic CSE;
  no new graph representation is needed.  Multi-readout additive flattening remains reachable only
  for legacy templates, while the v3 runner rejects any `output_terms != 1`.
- The current collector is tightly bound to reference/archive atoms, mutation-generated candidates,
  top-mode selection, capacity resampling, and hard Hungarian assignment.  Reusing it conditionally
  would leave too many hidden v2 branches, so v3 should call a separate collector and emit its own
  complete-posterior diagnostics.
- Existing categorical sampling already respects every block's legal action mask.  For v3, direct
  temperature-1 samples from the learned rollout define the empirical complete-trace prior; graph
  fibers are aggregated by complete decoded expression before proximal weighting, with representative
  choices retained only to materialize a sharp atom.
- The current semantic energy performs a global affine fit before its signature score, which is
  incompatible with v3.  The new collector must compute raw NMSE/signature directly from the decoded
  output and leave all affine/term-fit quantities as diagnostics only.
- Exact signed-pair reachability contains `O(R^2)` candidates per layer.  A practical implementation
  can batch all raw NMSE terms and evaluate the existing richer signature only on a small NMSE
  shortlist; this retains the graph-aligned `h_r`, `h_a+h_b`, `h_a-h_b` geometry without making
  64-trace diagnostics prohibitively expensive.
- `CycleCoupledExample` previously represented one hard Hungarian assignment and had no probability
  mass.  V3 examples now need a `sample_weight` carrying the soft plan edge, the complete target trace
  choices, and a GT-anchor marker so training can sample the full coupling without capacity slots.
- Canonical recompilation provides a deterministic representative after expression-level fiber

## 2026-07-11 external baseline restoration

- The active baseline restoration path is the repository-owned paper-complete workflow:
  `scripts/run_paper_complete_benchmarks.sh` followed by
  `scripts/build_paper_complete_results.py`.
- The expected source-run buckets are
  `results/clean_benchmark_20260701/external_baselines/formula_dev/` and
  `results/clean_benchmark_20260701/external_baselines/symbolicgpt_large/`.
- The expected paper-readable outputs are under
  `results/clean_benchmark_20260701/paper_complete_20260702/` with `source_runs/`,
  `final_tables/`, `per_task/`, `manifests/`, `logs/`, and `trained_small_models/`.
- The current SFSR repo has no surviving baseline result JSON after the user's results cleanup;
  `logs/` only retains SemanticFlowSR training logs. Historical search under `/home/ywj/wyh/results`
  and `_internal/experiments/sfsr_isolated_20260702` did not find copyable SFSR baseline outputs.
- Required conda environments are present and startable: `semflow`, `deap`, `pysr`, `dso37`, and
  `tpsr`. The official TPSR checkpoint and local diffusion proposal files are present.
- `scripts/run_paper_complete_benchmarks.sh` has been upgraded to cover the full external-baseline
  method surface used by `configs/eval/external_baselines.yaml`: GP, GP-DEAP, PySR, DSO, TPSR, E2E,
  LocalDiffusionProposal, SymGPT-small, NeSymReS-small, HVAE-small, and NGGP-small. Its smoke checks
  confirm every method can write the shared baseline JSON schema and the paper-complete builder can
  ingest the resulting files.
  aggregation.  The empirical prior mass still sums every sampled graph fiber; only endpoint
  materialization uses the canonical SSA representative, so duplicate fibers cannot become separate
  posterior modes.
- V3 energy components are computed only from training observations: raw output NMSE, raw semantic
  signature distance, hard-register signed-pair reachability, and expression complexity.  Existing
  affine/term-fit values remain attached to particle rows solely as diagnostics.
- The soft coupling can be represented without stochastic resampling in memory: one example is kept
  per numerically nonzero Sinkhorn edge and sampled later according to its edge mass.  This is an
  unbiased finite representation of the plan and keeps exact source/target marginal diagnostics.
- A correction-budget failure is now a first-class collection outcome.  Rejected tasks produce
  posterior diagnostics but no training pairs; if every task is rejected, training stops before an
  invalid bridge objective is formed.
- The active runner now has executable v3 guards rather than descriptive flags: any nonzero mutation,
  elite count, archive size, soft-endpoint sampling, non-learned proposer, multi-readout chart, or
  non-atomic projection sharpness is rejected before training.
- The model currently routes both semantic feature switches to the same soft register computation.
  V3 needs two distinct views: soft-bank candidate consequences from the current probability state,
  and a hard-argmax prefix bank that exposes discrete structural reachability.  The existing local
  action head can accept these by widening register semantic features from 8 to 10 dimensions.
- Signed-pair conditioning is kept inference-safe: its two extra per-action values are the best
  normalized NMSE reachable by one register `+/-` composition and the gain over the action alone.
  They use only the current state, `X`, and observed `y`; hard-prefix projection is internal and does
  not expose GT traces or symbolic labels.
- The legacy semantic teacher helper is fixed-symbol-specific and cannot supervise register op/readout
  blocks correctly.  V3 should derive a register teacher distribution directly from the hard-prefix
  reachability feature, then bias the known GT active action during training-only replay.
- Inactive blocks have a zero target tangent, so the literal zero-predictor relative ratio is undefined
  (`0/0`).  Diagnostics should report their absolute Fisher drift and normalize it by the global active
  zero-predictor loss, while readout/op/arg use ordinary per-kind relative-to-zero ratios.
- The GT teacher is formulated as a training-only tangent-direction target, not an extra inference
  input: hard-prefix signed-pair reachability defines a smooth action distribution, the known GT action
  receives a finite bias on active blocks, and the predicted Fisher tangent is aligned by cosine only
  for low-time GT replay examples.
- Terminal consistency is implemented as a bounded auxiliary optimization pass after each FM epoch.
  Keeping it in small RK2 minibatches avoids retaining the computation graph for all 16 rollouts at
  once while preserving the requested 8-step differentiable endpoint supervision.
- The checkpoint metadata did not previously record semantic feature switches, so a state dict alone
  could be reconstructed with the wrong local-head width.  V3 must persist both soft/hard conditioner
  flags and reject incompatible objective versions before model construction.
- Legacy compatibility is intentionally read-only.  A v2 objective is accepted only when both
  `--eval-only` and `--legacy-v2-eval` are present; it reconstructs the old semantic-feature width from
  checkpoint metadata/defaults and writes outputs that retain the v2 objective label.
- Eval retraction uses the learned endpoint itself as the inactive-fiber base, matching
  `P_epsilon(decode(theta_tilde); p_tilde_1)`.  It preserves inactive probabilities exactly and
  short-circuits when active selected probabilities already exceed `1-epsilon`, which makes the
  executable map idempotent despite the raw epsilon-mixture formula not being algebraically idempotent.
- Because v3 retraction is defined by a single hard decode, soft-sample endpoint decoding would create
  a second incompatible trace law after projection.  The active v3 runner therefore requires hard
  argmax decode; multi-sample evaluation comes from independent deterministic `theta0` draws.
- The previous eval selector still optimized a coefficient-fit-aware score.  V3 now selects the raw
  semantic population medoid (pairwise signature distance, target-energy/complexity only as tie-breaks).
  Test R2 maxima remain available under explicitly named `eval_gt_oracle_best_of_n_*` diagnostics.
- The first minimal CPU smoke had only two GT-bootstrap optimizer steps; its direct field norm ratio
  was about `0.0013`.  Every sharp endpoint correction therefore violated the `0.25` trust ratio.
  This validates the rejection gate but also shows that a rejected outer update must be serializable
  rather than terminating the whole run.
- Correction failure now carries the best ratio attained at maximum penalty/prior shrinkage.  This
  distinguishes a genuine trust-region infeasibility from a generic Sinkhorn error and lets summaries
  retain the quantitative gate failure.
- The second CPU smoke completed the entire rejected-update/eval/checkpoint path.  Its KL proximal
  step exactly used the `0.10` budget, lowered expected energy `0.549 -> 0.397`, and lowered weighted
  raw NMSE `1.109 -> 0.758`; all mutation/elite/archive counters were zero.
- The same smoke correctly failed both downstream realization gates: correction best ratio was about
  `1.28e5` because reference source-to-endpoint cost was only `7.8e-6`, and eval retraction FR
  mean/p95 were `0.409/0.512` despite 100% expression preservation.  These values must not be treated
  as a successful diagnostic run.
- The active GT bootstrap was still using the old FM-only trainer.  V3 now materializes
  source-conditioned compiled GT atoms and applies the same inactive, semantic teacher, and terminal
  consistency objective before the first learned rollout; this removes a bootstrap/outer objective
  mismatch without exposing GT at inference.
- CLI bootstrap smoke confirms every v3 loss is active and finite.  With only two optimizer samples,
  global/readout/op/arg relative losses all remained about `1.0`, terminal loss was `4.40`, and the
  outer correction was still rejected.  This is execution evidence, not convergence evidence.
- The bounded 2-task GPU diagnostic completed two bootstrap epochs but failed the continuation gates:
  global relative Fisher loss improved only `0.998 -> 0.989`; readout/op/arg ended near
  `0.989/0.986/0.991`; terminal consistency remained `5.16`; norm ratio was only `0.019`.
- Trace semantic collection then took multiple minutes even for only `2 tasks x 4 sources x 8 traces`.
  The current implementation canonicalizes and computes full hard-register reachability separately
  for every raw sample, including duplicate expressions.  Expensive semantic metrics must move after
  cheap expression/fiber aggregation and be cached by canonical expression key before any 8x8x64 run.
- The optimized collector now performs only canonical identity/decode work per raw sample, aggregates
  empirical mass, and then scores each unique expression once.  All signed-pair raw NMSE candidates
  remain batched and exhaustive; rich signature distance is evaluated for the best two NMSE candidates
  per layer instead of eight.

## 2026-07-11 lineage-proximal simplification

- The new theory identifies the correct update as endpoint support motion along each existing source
  lineage, not global reweighting and recoupling.  The active chain should be
  `theta0 -> learned bar_theta -> local semantic/Fisher proximal theta+ -> same-source FM`.
- Smoke evidence says `bar_theta` is not yet a meaningful expression endpoint: relative Fisher loss
  is about `0.989`, velocity norm ratio about `0.019`, terminal consistency about `5.16`, and the CPU
  source-to-reference Fisher cost is near zero.  Hard-decoded/sample expressions are therefore prior
  artifacts; KL energy improvement cannot be interpreted as GT generation.
- A global Sinkhorn plan cannot repair this regime.  The huge correction ratio comes from asking an
  almost stationary flow endpoint to jump to an epsilon-sharp cell, not from poor assignment.
- The cheap, falsifiable algorithm is: first gate on distance to the endpoint's own decoded cell; only
  then enumerate a small deterministic set of nearby complete-expression cells, choose the minimum
  raw semantic loss inside a Fisher radius, and retain the same `theta0`.
- Final semantic energy should use only decoded raw output behavior (raw NMSE/signature); intermediate
  register semantics may rank which local cell neighbors to evaluate, but should not add another
  expensive per-layer reward.
- Direct evidence must count whether learned rollout argmax or a small fixed number of samples equals
  GT, plus GT-trace probability and nearest-GT-cell distance.  Fitted R2 and posterior energy are only
  secondary diagnostics.
- Expensive semantic work is now fail-fast.  Before the learned endpoint reaches its own decoded cell,
  the active collector performs zero local semantic evaluations.  After it passes, structural proposal
  enumeration may inspect active-block alternatives cheaply, but raw semantic execution is capped at
  six complete expressions per source by default instead of 16/64 global samples.
- The paper visualization must use a single embedding basis across all selected outer iterations and
  ODE times.  Parameter vectors are `2*sqrt(p)` so Euclidean geometry matches the Hellinger/Fisher chart;
  expression vectors are raw output semantic signatures.  GT cells are diagnostics, not flow points or
  selection targets, and are drawn separately from accepted proximal targets.
- Manifold and retraction gates must be active-block statistics.  Averaging unchanged inactive blocks
  reduced the first v4 CPU own-cell mean from the true active value `2.533` to `0.133`, which would have
  incorrectly admitted an almost-zero flow.  Eval now keeps the old all-block number for compatibility
  but reports active mean/p95 as the causal endpoint-realization metric.

## 2026-07-10 cleanup audit

- Focused geometry/register tests pass after the stratified-time fix (`12 passed`).
- The active trainer still imports and dispatches the discarded latent-component model and
  the old semantic endpoint/pushforward correction flows.
- Historical complete-expression artifacts currently occupy seven run directories and five
  top-level logs; none is the final stratified validation.
- The clean mainline should retain only `one_step_semantic_fisher_cycle`; archived token
  scripts and root planning chronology are historical material, not active interfaces.
- After removing public legacy dispatch, the remaining complexity is dead online semantic
  guidance/projection code and a score network still embedded in the trainer; the active cycle
  always evaluates with guidance off and does not need those objects.

## 2026-07-11 medium relaunch and cleanup

- Before the requested cleanup, `results/` occupied about `289M` and contained paper/baseline archives
  plus v1-v3 SemanticFlowSR runs. The user explicitly requested clearing the results directory, so no
  result artifact is being treated as retained state; quantitative history already lives in this plan.
- GPU 3 is the only fully idle device (`~24.1 GB` free, 0% utilization). GPUs 0/2 are saturated and
  GPU 1 is active, so the v4 medium run should be pinned to GPU 3.
- Historical medium sizing was consistently `12 train tasks / 4 eval tasks`, hidden `128`, 12 layers,
  8 source particles, 3 outer iterations, 6 bootstrap epochs, and 6x60 outer flow updates. The new
  launch should retain that training budget while increasing eval coverage rather than reviving the
  old global-expression sampling/OT path.
- `results/README.md` is the only tracked file under `results/`; cleanup must preserve it and delete
  generated top-level result trees only. There are no result-directory symlinks.
- Repository policy confirms the only active entrypoints are the complete-expression trainer and the
  one-step GPU wrapper. Target-conditioned reference, latent endpoint, semantic endpoint correction,
  and token pushforward are explicitly historical and are safe candidates for interface removal from
  the active trainer, provided unrelated modules/worktree edits are preserved.
- Static audit: the active trainer is `7,798` lines and `one_step_fisher.py` is `932` lines. Two wholly
  unreferenced collectors occupy roughly lines `4,872-5,658`: mutation/archive/Hungarian v2 and
  KL/Sinkhorn v3. The old graph-simplex HTML writer and the earlier stage1 trainer are also uncalled.
- The CLI still publicly exposes latent, syntax-prior, reference-attractor, score-network, online
  guidance, semantic-endpoint, KL/OT, mutation/archive, soft-decode, proposer, and legacy-checkpoint
  flags even though v4 either ignores or rejects them. This is the largest readability/interface
  problem and can be removed independently of the running process.
- `one_step_fisher.py` still exports old resampling, Hungarian, KL and Sinkhorn dataclasses/functions;
  current tests preserve those historical APIs. Cleanup should first determine the exact v4 imports,
  then rewrite tests around the retained Fisher path/projection primitives before deleting helpers.
- Baseline recovery audit after the mistaken deletion: same-host isolated-result directories are empty;
  no matching copy exists under OneDrive, the paper workspace, other `results/` roots, Trash, or open
  deleted file handles. Git history contains only a much older edge-flow smoke, not the July paper
  baseline tree. `/home` is ext4 with no exposed snapshot and noninteractive sudo is unavailable, so
  direct filesystem undelete is not currently viable from this session.
- The remaining recovery path is reconstruction from benchmark manifests, baseline source outputs,
  root logs, and the paper-result assembly scripts. No further cleanup/refactor should proceed until
  the recoverable baseline scope is enumerated and rebuilt.

## 2026-07-12 conditional reference promotion

- Equivalent construction diversity is real but task-dependent: the rebuilt cache averages 1.77 traces
  per task, has a median of 1, and reaches 5. Canonicalizing coordinate symmetries removes bridge targets
  that differ only by commutative argument order while retaining power expansion, reassociation, CSE reuse,
  and legal recomputation variants.
- Typed constants solve the structural shortcut without deleting useful constants: `+1/-1` are available
  only in the second argument of binary arithmetic and cannot be selected as a root, copy input, or unary
  input. Free zero/one source registers are masked in the mainline.
- Cache validation exposed a previously hidden numerical inconsistency: seeded point subsampling depended
  on whether tensors were already on CPU or CUDA. The cache was correct; GPU training selected different
  points. Sampling on CPU before transfer is required for exact offline-cache reproducibility.
- The 2-step smoke produced valid nonconstant expressions but no semantic/structural success, which is the
  expected outcome at that budget. Its value is control-flow validation: no risk residual was trained and
  the run ended as `reference_gate_failed` rather than treating small metric changes as success.
- A strict 3-layer/two-task fixed-source diagnostic initially produced identical expressions because the
  pooled task embeddings had cosine similarity `0.99994`. Adding signed `X-y` and `X^2-y` cross moments
  made the correct-condition rollout achieve 100% family hit/raw R2 while shuffled conditions achieved 0%.
- That success did not establish source-coupling generalization. In a 6-layer gate with four training tasks,
  three-to-four true DAG variants per task, four shared training sources, and eight unseen sources, FM loss
  fell near `0.10` but seen-task unseen-source success was only `21.875%`; two unseen semantic tasks achieved
  `0%`. Outputs retained common polynomial fragments but failed joint signs/arguments.
- Therefore deterministic nearest-trace assignment removes random-label noise but does not by itself define
  a smooth source-to-trace transport learnable from finite bridges. The current field memorizes sampled
  bridge tubes and does not reliably infer basin membership for new sources. Scaling this coupling is blocked.
- The register implementation already exposes the needed low-cost primitive:
  `register_low_cost_semantic_features` computes per-action consequences from the soft register bank without
  hard prefixes or pair enumeration. The replacement network can reshape these rows into layer/block/action
  tokens instead of adding another semantic executor.
- RLFM's most transferable coupling choice is fresh source resampling, not a better discrete matcher. Its
  conditional FM samples independent Gaussian noise on every update and inference, so the learned flow defines
  the source-to-mode partition. SemanticFlowSR should likewise sample new categorical sources and whole trace
  atoms every batch rather than memorize a finite nearest-trace assignment table.
- The current `ConditionalFlowTrunk` flattens all block probabilities and one global register summary before a
  two-layer MLP. This discards layer locality and gives task condition only one weak entry point. The replacement
  should use layer tokens, causal attention, per-action semantic rows, and repeated FiLM-like task/time injection.
- A genuinely causal reference also needs a causal bridge target. Merely masking future network outputs while
  supervising the standard all-block Fisher geodesic creates an objective mismatch. Each layer therefore needs a
  monotone local clock `s_l(t)`; its blocks remain exactly at source before their window, follow their own Fisher
  bridge during the window, and remain at target afterwards. This makes source-fingerprint preservation part of
  the target path rather than an auxiliary penalty.
- The first 64/16 layer-token run proved the training cost is acceptable but exposed a severe evaluation design
  bug: post-training code launched full 64-task train evaluation before checkpoint save, causing tens of minutes
  of CPU-bound frontier-semantic recomputation. The run was stopped at user request after all 400 updates; best
  validation Fisher loss had improved `4.750 -> 2.329`, but no checkpoint/result was retained.
- External encoder review: SymbolicGPT's PointNet/tNet uses pointwise 1x1 transforms followed by global max
  pooling; NeSymReS uses induced set attention blocks plus pooling-by-multihead-attention; the diffusion SR repo
  uses token self-attention and reports a T-Net-conditioned discrete token model as its strongest structured
  variant. These support separating a cached task set encoder from a structured expression/graph denoiser.
- RLFM does not use a residual-reference decomposition in its implementation. It first trains the same full
  conditional velocity on coherent expert trajectories, then applies reward or group-advantage weights to the
  same whole-trajectory FM error and appends online samples to expert replay. A faithful first comparison should
  mirror this simple two-stage algorithm before reintroducing residual heads.
# 2026-07-12 tensorized conditional-FM findings

- The dominant training cost was not PointNet, attention, or the differentiable register conditioner. Before bridge tensorization, median step time was `1.073 s`, of which `1.031 s` was repeated per-task/per-particle endpoint and Fisher-bridge construction.
- Batched target atoms and a single flattened task-particle bridge call reduced median bridge time to `0.122 s`; the full optimization step is now `0.286 s` median and `0.466 s` p95. Network forward is `0.124 s` median and backward/update `0.032 s`.
- A 24-task, K=4, 8-step evaluation completes in `67.36 s`, satisfying the predeclared runtime gate.
- At only 20 training steps, each of four source fingerprints decoded to exactly the same expression across all 24 conditions. This isolates the current failure as an undertrained/ignored condition, while source diversity itself remains present. Reward weighting cannot repair this unless the conditional reference first learns task-dependent endpoint changes.
- The 20-step population was mostly too shallow (72/96), with zero GT-family or structural hits and mean target-active rank `5.13`. These values are diagnostic only; they are not a converged reference result.
- Independent random choice among equivalent traces is not a valid reparameterization for a deterministic conditional ODE: at fixed `(theta0,D,t=0)` it produces multiple teacher velocities but supplies no corresponding latent variable at inference. The corrected coupling maps each fresh source deterministically to the nearest complete trace atom in the task family. Multimodality is retained across source basins rather than averaged inside one source.
- The deterministic assignment is batched across tasks and synchronizes once. Its accepted 128/24 profile is mean/median/p95 `0.166/0.133/0.259 s` per optimization step.
- Three 128/24 reference evaluations all failed the hard gate. Nearest staged FM reached unseen mean best fitted R2 `0.133`; moving/stationary-balanced staged FM reached `0.162` and showed the clearest correct-vs-shuffled separation (`0.162` vs `0.033`), but neither produced any R2>0.95 or structural hit. Complete-bridge/all-layer semantics fell to `0.063`, introduced `18.75%` constants, and also produced zero successes.
- The latest complete-bridge samples diverge at the first active block in 79/96 cases. Legal syntax and nontrivial operation counts therefore do not imply that the construction decisions realize the conditional target. RWFM remains invalid because the reference proposal support contains no accepted high-quality task solutions.
- Absorbing STOP plus clean-trace denoising removes the observed failure on the strict small chart. A single suffix error can no longer overwrite the root, and the network is trained to identify a coherent complete trace rather than regress unrelated block velocities.
- Multiple equivalent constructions are compatible with a deterministic ODE when source state selects the trace basin. In the two-trace diagnostic, fixed sources split across both variants and every rollout stays inside one complete family member.
- The analytic remaining-horizon Fisher velocity transports actual state-edge mass monotonically toward the denoiser endpoint: correct-action mass rose from roughly `0.52` at t=0 to `0.998` at t=1, while the clean denoiser prediction was already above `0.97` and condition-specific at t=0.
- Shuffling the task condition swaps the generated plus/minus expression for every source. This is stronger evidence of condition usage than a small aggregate R2 difference and directly rejects the former source-specific fixed-expression failure mechanism on this chart.
- Visual inspection of the final heatmap confirms that all supervised state edges brighten smoothly toward one rather than only the final block changing. The clean prediction is already nearly one-hot at t=0, while the actual noisy simplex retains source-dependent uncertainty and is transported monotonically to the selected trace.
# 8-layer benchmark finding (2026-07-12)

The clean-trace formulation passes strict small single/multi-trace and two-condition tests, but does not yet scale to broad expressions. Large-data denoising loss alone is misleading: 0.704 still corresponds to only 31.5% complete-trace recovery on fixed noisy bridges and 0% unseen exact-family recovery in free ODE rollout. Probability-edge records show that the primary bottleneck is operator prediction (terminal target rank 6.32), not argument selection (2.51). The predicted clean endpoint becomes less aligned with the target along its own rollout, demonstrating off-manifold autoregressive error amplification. Shallow `sqrt`, square, and cube expressions are consequences of early operator/STOP decisions, not evidence that additional loss terms or reward tilting are needed.

The next structural change should make each layer's operator/action predictor explicitly consume the differentiable semantics of the current soft construction prefix and candidate-action outputs. The present global task embedding plus flat state tokens is adequate for small gates but does not represent the causal question "which operation improves the current register bank toward y?" on diverse tasks.

Code audit found the concrete mismatch: `register_all_frontier_semantic_features_batched` evaluates each operator using the argument mixtures from the *noisy current theta*. At a high-noise source those mixtures are random, so binary operator candidate semantics are not the semantics of the clean trace that the decoder is predicting. Stable shallow unary candidates then dominate and the flat Transformer learns a dataset-frequency prior. The replacement must form a differentiable predicted clean prefix and evaluate operator candidates using the decoder's predicted clean arguments at each layer.

Simply adding a task context vector to every candidate action was insufficient: embeddings and logits changed numerically, but mostly through a common shift and did not change the action argmax. Multiplicative action-wise FiLM is required so the condition changes relative candidate scores. On the strict plus/minus gate this changed complete-trace recovery from 63.8%/0% free hit to 100%/100% and restored condition sensitivity.

The large run separates construction validity from conditional planning. The same chart and decoder exactly solve the strict two-task gate, so execution, STOP, and Fisher integration are not intrinsically broken. Across 226 tasks, however, validation at t>=0.5 approaches zero while t=0 stays at cross-entropy 2.1-2.3 even under low-t-heavy sampling. Thus aggregate denoising loss measures trace copying, not source-to-expression planning. Free rollout collapses into a deterministic source-specific codebook independent of D. The next target cannot be a preselected exact GT trace at t=0; it must score/lift the complete equivalent trace family or otherwise define a learnable semantic distribution without block-marginal averaging.

## 2026-07-13 reward-annealed bridge audit

- A finite-temperature Gibbs law `p_grammar(z) exp(-beta E_D(z))` fixes the planner contradiction:
  reference quality means valid, diverse, condition-sensitive, and better than grammar prior, not
  exact recovery of a cached GT route.
- The path reverse-KL is usable because the endpoint KL is bounded by a joint stochastic-path KL.
  Terminal energy supplies task semantics; entropy plus grammar/forward compatibility protects the
  high-temperature reference from immediate short-expression collapse.
- Distillation must use adjacent reverse states. A long pure-noise-to-clean bridge recreates the high
  conditional-velocity variance and mean-field failure; local states already carry structural evidence.
- Weighted FM and Fisher-Poisson are finite and infinitesimal implementations of the same inverse-
  temperature step and must not both be applied in one iteration.
- Equation 1.2 must use `(1-epsilon) one_hot(z_b) + epsilon q_source,b` on active rows; inactive rows
  remain exactly source. Uniform bottom noise would again destroy source fingerprints.
- The bounded first implementation is only a grammar-valid stochastic reverse policy, task-local
  terminal energy/value baseline, and local-transition Fisher FM. Annealing, Poisson and semantic JVP
  remain gated off.
- Existing construction/network invariants remain binding: 8 layers, absorbing STOP, one output,
  arity masks, typed +/-1, argument-before-operator causal semantics, nonlinear expectations,
  PointNet task encoding, action-wise FiLM, and full probability-edge diagnostics.
- Runtime profiling localized the first new bottleneck to repeated task calls, not symbolic execution.
  Task x path tensorization reduced a 2-task/4-path policy step from 2.60s to 1.23s; a realistic
  4-task/8-path/4-step batch takes 2.04s and local FM 0.16s on GPU 1.
- Per-sample inspection found that most apparent constants were reads from padded unavailable
  variables. Dynamic task-specific action masks reduced grammar-prior constant/invalid rates from
  roughly 40--50% to 0% in the matched profile without adding a reward penalty.
- Exact same-argument `sub(r,r)` and `protected_div(r,r)` are now grammar-invalid. Same-argument
  `add` and `mul` remain legal because they encode meaningful scale and power constructions.
- Correct and shuffled condition diagnostics now share the same source and categorical random stream
  and swap only between tasks with the same variable count. This removes source/grammar confounding.
- The deterministic reference is trained only on local transitions from train tasks. Every reverse
  window has a separate held diagnostic relative to the exact zero-velocity predictor.
- Fitted-NMSE-only monitoring shows the stochastic path objective currently optimizes the wrong
  practical balance. At step 110, q25 improves and shuffled q25 is worse, but successful-task count
  does not beat uniform grammar. The per-step `T(log C - log pi)` path contribution is tens of nats
  for a complete trace while terminal fitted-NMSE is order one, so task-local normalization preserves
  a signal dominated by grammar/entropy/length. Falling policy/value loss is therefore not evidence
  of better symbolic regression.
- The next correction should not be another penalty. Use the document's ESS-determined inverse
  temperature on the sole fitted-NMSE energy, i.e. `-beta E + log C - log pi`, and report the chosen
  beta/ESS per task. Do not resume deterministic FM until successful-task and population-hit rates
  beat grammar on fixed common-random-number evaluation.
- ESS scaling worked numerically (mean beta ranged roughly 6--15 and achieved ESS 0.5) but did not
  improve fixed unseen success. This falsifies reward/path scale as the primary blocker. With only
  16 complete traces per task, terminal fitted-NMSE supplies too little per-decision credit across an
  8-layer joint trace; the conditional policy does not increase the regeneration rate of rare good
  samples, especially on SymbolicGPT tasks where grammar support has zero high-R2 candidates.
- Do not resume stochastic path actor-critic or deterministic FM from these checkpoints. The next
  experiment must first demonstrate, on the same collected population, that a complete-trace
  risk-seeking weighted-likelihood update can increase held-out regeneration of its top traces. If
  even that fails, the issue is the causal policy/semantic representation rather than bridge theory.
# 2026-07-13 DiffUCO/SDDS audit

- In this project, `grammar prior` means the task-unconditional legal complete-trace sampler: it samples masked op/argument actions, respects arity, typed constants and absorbing STOP, and only receives the number-of-variables mask. It does not read `(X,y)` and is therefore the minimum proposal baseline.
- The retained 24-task comparison shows the learned reward bridge does not beat this prior at the actual success threshold: learned solves 5/24 tasks with best-of-16 fitted `R2 > 0.95`, grammar prior solves 6/24. A better reward quantile without better task success is not acceptance.
- DiffUCO does not supervise a chosen target solution or target route. It samples an entire reverse Markov chain from a stationary categorical prior and minimizes a tractable joint reverse-KL upper bound.
- Its paper's Eq. 6 decomposes the temperature-scaled joint KL into: negative reverse-transition entropy, negative forward-noise log probability, and terminal problem energy. Temperature annealing removes entropy pressure near the end and makes the model mode-seeking/optimization-oriented.
- The implementation samples a discrete state at every reverse step and accumulates the transition log probability over the whole path. REINFORCE/PPO credit is applied to path actions; the terminal energy is not projected into independent block marginals.
- For SR, the state cannot be an unconstrained product over raw rows: it must be a causally valid partial/complete SSA trace with absorbing STOP. Otherwise SDDS would reproduce the same invalid cross-row recombination failure already observed.
- The direct variant should therefore diffuse/generate complete discrete trace tokens. The probability-shaped variant may keep categorical parameters as state, but each reverse transition must still decode/sample a coherent causal trace and update rows conditional on the current register bank.
- DiffUCO's Boltzmann target is mass-seeking at finite temperature and optimization-like as `T -> 0`; SR evaluation is explicitly top/risk-seeking, so the engineering adaptation should use legality-gated fitted NMSE and top-quantile advantages for policy updates/reporting rather than average energy alone.
- Matched 32-train/8-eval, 20-update diagnostic (`K=16`, four reverse steps) gives the first evidence that representation matters:
  - grammar prior: 3/8 tasks solved, population `R2_fit>0.95` rate 3.91%, mean fitted R2 0.3230;
  - direct complete-trace SDDS: 4/8 solved, population hit 5.47%, mean fitted R2 0.3218;
  - probability-shaped adaptation: 3/8 solved, population hit 4.69%, mean fitted R2 0.3020.
- Direct generation is the only variant that strictly beats grammar prior at 20 updates, but the margin is one task and is not yet a robust gate. Its correct-condition mean fitted R2 exceeds shuffled by 0.0695, although both solve 4/8 tasks; task conditioning is present but weak.
- All sampled reverse paths switched complete traces at every one of the three transitions in the 20-step diagnostic. This is legal under the complete-state refresh chain, but shows that the learned reverse kernel has not yet become a gradual denoiser.
- Sample inspection still finds many shallow modes (`x0`, `x0^2`, `log|x0|`, `sin(x0)`), but no single global collapse: direct evaluation contains 100 unique expressions among 128 samples, 100% valid, 3.1% constant.
- The probability-shaped state is currently strictly harder: it dilutes the last complete trace with previous categorical mass while providing no measurable success benefit. Fisher/probability transport should remain disconnected unless this changes under adequate training.
- The 120-update direct run removes the apparent 20-update gain: direct and grammar both solve 3/8 with identical 3.91% population success; direct mean fitted R2 is lower (0.3109 vs 0.3230), and shuffled condition solves 4/8. The learned proposal therefore fails the grammar gate.
- Every evaluated path changes its complete trace at all 3 reverse transitions. The exact whole-trace refresh kernel is too coarse: equality probability is negligible, so its forward log probability collapses to a near-constant grammar term and supplies no gradual-denoising credit.
- The joint path cost has magnitude 6--48 while the terminal top tilt is at most about 8. Optimizing the joint term therefore repeats the earlier failure in which prior/path regularization dominates semantic reward. The SR adaptation must use the DSR top-risk path gradient as its active loss and retain the joint quantity only as a diagnostic.

# 2026-07-13 STOP-aware trace diffusion references

- DiffuSR ("Discovering Mathematical Equations with Diffusion Language Model") uses continuous Gaussian diffusion over token embeddings, a square-root noise schedule with 2000 steps, predicts clean token embeddings/tokens, and applies grammar category masks during rounding. Its useful lesson here is dense iterative refinement plus legality-constrained token projection, not its continuous latent representation.
- DDSR ("Diffusion-Based Symbolic Regression") explicitly reports that D3PM-style perturbation of every token at every step damages expression structure. Its forward process masks exactly one previously unmasked token per step; the reverse process starts fully masked, reconstructs one token per step, and permanently preserves reconstructed tokens.
- DDSR trains on a random diffusion time using the clean-expression token likelihood under the corrupted input. Its SR update is risk-seeking: only top-alpha expressions are used, weighted by `R-R_alpha`; token-wise GRPO clipping and a reference KL are stability additions rather than the definition of the corruption process.
- DDSR samples each token under a validity mask derived from the current incomplete expression and terminates early when the expression is valid. It uses BFS token ordering to keep related tree nodes nearby.
- For the SSA register chart, the closest structurally valid analogue is a causal event sequence `(op_l, used args_l, ..., STOP)`. A clean suffix mask preserves an executable prefix and has a deterministic, exactly known forward transition. Starting from a fully masked state, reverse sampling restores the frontier event and never revisits a frozen prefix.
- Randomly masking an arbitrary internal SSA event would be closer to DDSR's literal token operation but can leave visible later register decisions dependent on missing earlier writes. The mainline should therefore use causal suffix masking; arbitrary random-mask corruption can remain a diagnostic only if masked-register semantics are explicitly represented.
- The prior 3-step whole-trace refresh experiment is not a valid test of this process: it changed every complete trace at every step, had no local denoising state, and used far fewer steps than either reference.
- The corrected 32-train/8-unseen experiment uses K=8, 80 population updates, four random suffix-mask denoising updates per population, and about 14.5 actual reverse events per trace.
- Both direct and probability modes solve 5/8 unseen tasks versus grammar prior 2/8; population `R2_fit>0.95` rises from 9.38% to 17.19%, mean fitted R2 from 0.288 to 0.319, while validity stays 100% and constant rate stays 1.56%.
- Shuffling conditions reduces learned success to 3/8 and population hit to 10.94%, demonstrating that the improvement is not only a changed unconditional grammar.
- Direct and probability checkpoints differ (maximum parameter difference about 0.0092) but produce identical discrete samples under common random numbers at this scale. The soft-state perturbation has not yet crossed categorical decision boundaries, so neither superiority nor inferiority of the probability representation is established.
- Frontier diagnostics show learned probability/margin increases on several solved one-variable tasks, while two-variable Jin tasks remain unsolved. The remaining bottleneck is condition/data coverage and multi-variable argument routing, not invalid corruption or whole-trace switching.

# 2026-07-13 Temperature-bridge conditional flow theory

- The upper-level target is the conditional Gibbs endpoint law `pi_{beta,D}(dq) proportional to exp(-beta U_D(q)) mu_D(dq)`. Its exact temperature tangent is `partial_beta pi=-(U-E_pi U)pi`, independent of the chosen flow parameterization.
- Reverse KL is directly estimable from model/CNF samples and is mode-seeking. Forward KL requires target expectations; self-normalized importance weights from a full-support reference/proposal estimate them and are mass-covering. When the proposal already tracks `pi_beta`, the adjacent-temperature weights reduce to `exp(-delta_beta U)`.
- Around one common law, forward and reverse KL have the same second-order expansion, so infinitesimal temperature continuation has one shared tangent even though finite-temperature projections have different mode behavior.
- Reward defines mass change, not geometry. The mass tangent must first be pushed to a semantic law, where a weighted continuity equation and minimum-action principle define the semantic velocity. Fisher geometry is used only for the minimum-norm lift back to legal simplex tangents.
- With semantic map `Phi_D`, the exact pushforward source is conditional energy `E[U|Phi=s]-E[U]`. The minimum-action velocity solves `div(nu grad_h psi)=(conditional_energy-mean_energy)nu`.
- The lifted endpoint temperature field is extended to generation time with boundary `g_0=0`, `g_1=u_beta`. For the Eulerian temperature variation `g=partial_beta F o F^{-1}`, mixed derivatives give `partial_beta v=partial_t g+nabla_v g-nabla_g v`.
- Choosing the extension that minimizes the squared field change yields the smallest bridge-compatible residual. An exact endpoint tangent plus this compatibility equation gives `F_{beta+delta,#}mu=pi_{beta+delta}+O(delta^2)` without matching or route labels.
- The proposed autoregressive block chart is a triangular realization of the same theorem: global source noise contains all block noises, only one block evolves during its time segment, completed registers are frozen, and later block fields condition on the current semantic register state. The top-level Gibbs/temperature theory is unchanged.
- The theory is GT-free provided the grammar/high-temperature base has full support and energies are observable. As beta tends to infinity, Gibbs mass outside any epsilon-optimal set decays exponentially; reverse KL may select a subset of optimal modes, while forward KL seeks to cover all supported optimal modes.

# 2026-07-13 package cleanup audit

- `semflow_sr` contains many historical algorithms, but they are still imported by dedicated scripts/tests and some support external-baseline reproducibility. Deleting them by directory would repeat the earlier over-broad cleanup failure.
- The currently duplicated active experiment code is localized to `reward_bridge` plus `sdds`; these can be merged behind the new isolated `trace_diffusion` entry after shared chart/energy primitives are migrated. Other historical packages should remain compatibility code until their callers are retired explicitly.
- The merged causal sampler now takes about 21 reverse events on the 8-layer chart instead of the rejected 3 whole-trace transitions. A 2-task x 4-path profile costs 2.7--2.8 seconds/update for both direct and probability modes; naive 4-task x 16-path training would therefore be too expensive.
- The two-step profile is only a correctness/runtime check, but it confirms monotone local reveal, 100% valid expressions, no constant collapse, and correct/shuffled condition separation. Direct and probability modes intentionally produce identical discrete traces under uniform exploration and common random numbers; their state representation differs only once learned posterior probabilities affect later decisions.
- A cost-acceptable first comparison is 32 train / 8 eval with task batch 2, K=8, 40 updates, width 64, 4 semantic probes and 32 points. Expected runtime is roughly 4--5 minutes per mode rather than 20+ minutes per mode at the earlier full batch.
