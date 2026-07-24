# Occam Graph Reference Flow

## Objective

Maintain one canonical probability-edge graph flow implementation and compare
two mathematically distinct objectives on exactly the same graph, encoder,
source law, decoder, reward, rollout, and diagnostics: faithful RLFM-weighted
conditional FM and the annealed weak-Poisson field from `docs/draft`.

## Phases

- [completed] Graph representation, execution, decoding, and Fisher geometry.
- [completed] Conditional graph velocity and batched rollout.
- [completed] Candidate cache, fitted-R2 temperature tilt, and source coupling.
- [completed] Mixed-variable data and train/eval entrypoints.
- [completed] Fisher sphere correction, probability-edge diagnostics, and reference validation.
- [completed] Layer-local graph topology, semantic root, compiler coverage, and prior audit.
- [completed] Restore one direct Fisher-tangent velocity network and implement plain RLFM weighting.
- [completed] Remove active historical interfaces and split the canonical graph flow into shared core plus two objectives.
- [completed] Align RLFM with fresh independent source noise per target sample and rerun it.
- [completed] Implement and profile the draft annealed weak-Poisson branch without endpoint matching.
- [completed] Compare RLFM failure mechanisms using identical probability-edge and expression diagnostics.
- [completed] Repair shared conditional deep-edge construction sufficiently to pass the 1996/200 RLFM baseline gate.
- [completed] Test the full-root scalar-potential field on the identical shared-source deterministic-target diagnostic.
- [completed] Test parameter-free proposal-ancestry gating and reject its high-entropy self-reinforcing bias.
- [completed] Add a trace-coherent Fisher risk and verify improved joint deep-edge realization on shared sources.
- [completed] Prove single- and three-condition complex-expression realization under the strict deterministic gate.
- [pending] Pass the eight-complex-task conditional stability gate without adding a second network.
- [completed] Replace the ordered probe-only task encoder with cached all-point DeepSets and variable-specific condition tokens inside the existing GraphVelocity.
- [completed] Add exact task microbatch/gradient accumulation and pass the runtime/memory gate.
- [pending] Re-run the eight-complex-task deterministic gate with the revised representation.
- [completed] Scale the field to leakage-safe mixed-variable train/eval splits for an algorithm gate; the representation gate failed on multi-variable tasks.
- [completed] Run a GT-free faithful RLFM weighted-FM experiment on the 1996/200 dataset.
- [completed] Compare learned, shuffled-condition, and grammar-prior populations on unseen tasks.
- [completed] Test a DSR-style top-25% risk-seeking RLFM gate on 512/100 and reject it before a wasteful 1996-task rerun.
- [pending] Test the annealed-Poisson mainline only after the representation and conditional field gates pass.
- [completed] Make RLFM an explicitly isolated baseline package and keep the semantic annealing objective as the only named research mainline.
- [completed] Audit imports and remove abandoned GP-distill, trace-diffusion, edge-flow, register/block/path-posterior, and obsolete trainer implementations without touching external baseline reproduction.
- [completed] Replace scalar-weight-only RLFM target formation with GT-warm-started complete-DAG posterior targets and fresh-source Fisher bridges.
- [completed] Add tests for warm-start isolation, complete-graph posterior sampling, source independence, and branch import boundaries.
- [completed] Run support/realization gates and a 1996-train/200-unseen RLFM baseline with GT-free evaluation.
- [completed] Add bounded reward-driven test-time adaptation by optimizing only the current task condition tokens while freezing the single velocity field.
- [completed] Verify adaptation uses no GT/bootstrap target, leaves model parameters unchanged, and records pre/post reward plus runtime.
- [completed] Run a 20-unseen-task adaptation gate; retain it as an optional mean-R2 improvement and reject a 200-task expansion because exact-success rate did not improve.
- [completed] Add bounded task-specific velocity-network fine-tuning on a per-task model copy, with functional anchoring and whole-population acceptance.
- [completed] Compare condition-token and velocity-field adaptation on the same 20 unseen tasks before any larger evaluation.
- [completed] Repair task-local field realization with a fixed complete-DAG coupling and row-balanced zero residual on inactive rows.
- [completed] Vectorize graph-specific bridge times so every adaptation update minimizes the same full-path RK2 collocation objective.
- [completed] Require the reward-supported task_000017 to reproduce its R2>0.95 DAG before expanding the eval candidate support.
- [completed] Add bounded GT-free on-policy proposal collection before task adaptation; pass the 20-task gate at 55% success.
- [completed] Validate the frozen-flow proposal plus bounded field adaptation on all 200 unseen tasks.
- [pending] Add a small task-independent canonical primitive proposal basis before any further field changes; verify direct fibers such as square(x_j) are present.
- [completed] Replace the narrow five-layer graph with one nested nine-layer graph family that can represent the complete 133-task SRBench ground-truth set, including fitted internal constants and inverse-trigonometric primitives.
- [completed] Pass the graph representation gate: 133/133 metadata parse, 133/133 structural compile, and at least 95% clean oracle fitted-R2 above 0.999.
- [completed] Implement the independent Monte-Carlo semantic residual/Fisher-gradient estimator and residual critic; remove the single-argmax mainline energy approximation.
- [completed] Implement the residual-metric density-bridge field plus finite-particle IPS teacher/diagnostic.
- [completed] Implement the GT-reference endpoint-tilt increment branch with source-key collision fallback, promotion/rejection, and bounded task adaptation.
- [pending] Run the 256/64 and 5000/500/500 gates before the exact 133-task, four-noise, eight-seed SRBench protocol.
- [completed] Close the small-data numerical loop: exact residual-gradient oracle, critic/weak-Poisson analytic checks, compact reference feasibility, prior/shuffled controls, and rejection of unsupported global correction before any larger run.
- [completed] Replace the high-variance complete-choice score diagnostic with a Rao--Blackwellized conditional-completion estimator and a coherent-path compatible-gradient diagnostic.
- [completed] Pass the exact small-graph semantic-gradient gate against enumeration, including cross-seed stability and inactive-row zero influence.
- [completed] Pass the deterministic deep-target gate: complete target-trace probability and all active root/operator/argument edges rise together under a small Fisher semantic step.
- [completed] Run an unseen-task task-local adaptation gate from the frozen conditional reference; compare no adaptation, raw score adaptation, conditional-completion adaptation, lightweight correction, and full task-specific field adaptation.
- [pending] Amortize conditional action consequences and semantic secants so task adaptation no longer requires thousands of hard graph executions per task; keep the exact estimator as an oracle teacher.
- [completed] Re-enter algorithm two with bounded test-time adaptation: a task-local edge/time residual realizes supported complete-DAG modes without full-network tuning and passes the 8-task R2 gate.
- [pending] Replace the exact endpoint probe with an amortized consequence critic, then evaluate the same algorithm-two adapter on a larger unseen split with structural/symbolic metrics.

## Constraints

- Do not import or modify `trace_diffusion` for the new mainline.
- Do not modify external baseline results.
- The research mainline is GT-free. The RLFM comparison baseline may use train-only
  GT demonstrations for warm-start/replay; evaluation and inference remain GT-free.
- ODE execution remains soft and continuous; hard decoding occurs only at endpoints.
- Preserve unrelated dirty worktree changes.
- Use one conditional GraphVelocity network and one Fisher FM objective. In RLFM,
  reward may define a posterior over complete DAG targets; never project it to
  independent block marginals.
- Do not train an endpoint predictor, semantic potential, planner, value network,
  residual head, or auxiliary semantic teacher in the RLFM branch.
- The draft branch may use one scalar-potential field directly as its deployed
  field; do not add a second distillation/deployment network in that branch.
- `graph_flow` is the only active symbolic construction and flow mainline.
- `graph_flow/core` is shared infrastructure; `graph_flow/baselines/rlfm` is not the
  paper mainline; `graph_flow/mainline` contains the semantic annealing method.
- Remove untracked trace-diffusion/SDDS experiments and legacy graph-flow coupling
  modes from the active API. Preserve external-baseline reproducibility code.
- Do not use the discrete-solution SDDS REINFORCE loss as the graph-flow objective.
- Do not restore global OT, capacity quota, or population-hidden assignments.
- Graph gate precedes algorithm gate: no semantic transport training until compile
  coverage, prior depth, constant rate, and shallow-expression concentration pass.
- Never select a diagnostic checkpoint by the minimum loss at one sampled time;
  compare complete time cycles and evaluate the final field by free ODE rollout.
- The three graph budgets are nested views of one graph family and one GNN; they
  must not become separate planners or task-type classifiers.
- Mainline hard semantic rewards are expectations over complete choices sampled
  from the current probability state. A single hard argmax is endpoint diagnostics,
  never the training definition of the soft-state residual.
- A larger dataset or longer run is forbidden while critic-gradient cosine, potential
  direction cosine, or active-edge movement is numerically inconsistent on the fixed
  small-data oracle. Diagnose estimators and geometry before model capacity.
- Test-time adaptation must use one task-local field shared by all particles, keep
  the amortized checkpoint immutable, use no GT, and report amortized/proposed/adapted
  populations separately.
- Keep outer source particles and inner semantic probes separate. Semantic probes
  estimate local black-box residual geometry only and never become ODE sources,
  endpoint assignments, hidden routes, or cross-particle couplings.
- A conditional-completion probe must preserve the complete sampled graph context
  while changing one reachable action or one coherent active subgraph. No symbolic
  decoder derivative and no block-marginal endpoint are permitted.
- [completed] Gate a genuine 512-task shared conditional endpoint-tilt increment
  trained from on-policy fitted-R2 endpoint rewards with a fixed stage-k field.
- [completed] Add GT-free task-specific adaptation that updates only a fresh
  task-local edge/time increment from that task's sampled endpoint rewards, while
  separately preserving and reporting the amortized population.
- [pending] Improve task-time high-reward support without unbounded coefficient-fit
  search; compare structured complete-DAG proposals or cached semantic consequence
  proposals under an explicit runtime budget before training any stronger adapter.
- [in_progress] Replace the endpoint-target residual surrogate with exact Fisher
  Explicit/Implicit Tilt Matching on current-model endpoints and interpolants.
- [pending] Run the same tilt parameter updates per eval task using its own sampled
  rewards, then rerollout the same source population and accept only real R2 gains.
- [pending] Gate on >=90% high-R2 task success as requested; if it fails, report the
  precise support/conditioning/structure mechanism rather than tuning around it.
- [in_progress] Replace task-from-scratch edge residuals with a pretrained,
  permutation-invariant endpoint-reward response field following `docs/draft`.
- [pending] Add bounded coherent complete-DAG exploration with explicit proposal
  provenance; never turn explored graphs into independent block marginals.
- [pending] Train the reaction mechanism across many tasks, then adapt only its
  small task-local adapter on unseen tasks and compare against frozen reference,
  untrained adaptation, and current atom-ITM controls.
- [pending] Gate the revised mainline first on a small multi-task configuration;
  inspect endpoint support, response alignment, edge trajectories, condition
  shuffle, and realized fitted-R2 before any larger run.
- [completed] Stop and reject reward-clock endpoint-set direct edge response as
  the replacement for algorithm one: it improves local edge ranks but not joint
  high-R2 solve rate (8-task success remains 37.5%).
- [completed] Replace algorithm one with the shared effect-statistic projection
  and low-rank tangent reaction operator from the new theory attachments.
- [completed] Validate the new branch on exact feature-tilt algebra, simplex tangent
  legality, leave-one-out target isolation, condition sensitivity, and a small
  multi-task reward-response gate before any larger experiment.
- [in_progress] Validate the analytic minimum-Fisher horizontal lift on 16 tasks:
  require local Jacobian rank and teacher `J_phi U*` consistency, then require the
  shared GNN basis to fit that teacher and improve complete-expression reward.
- [pending] Repeat finite-displacement + analytic-lift on 32/8. Do not scale beyond
  it unless complete-expression R2 changes, not merely latent coordinates or edges.
- [completed] Replace finite-displacement contraction with the projected endpoint
  score and train the full shared covariance response operator.
- [completed] Record support-complete active edge probability, rank and joint match
  across every adaptation round; retain the best reward-validated round.
- [completed] Add low-cost candidate action curve shape and reachability features.
- [blocked] Do not scale beyond 16/4: exact nonlinear downstream-to-root consequence
  and multi-edge joint coherence remain unresolved; 32/8 regresses to 12.5%.

## 2026-07-16 mainline consolidation

- [completed] Promote the stage-two conditional RLFM checkpoint with checksum and
  provenance, then preserve only the canonical reference and 16x4 mainline result.
- [completed] Replace the old density/endpoint/reward-clock/standalone-tilt packages
  with reference, endpoint-population, semantic-advantage, preconditioned-tilt and
  pipeline modules.
- [completed] Implement the support-gated complete-DAG advantage teacher, PSD Fisher
  preconditioner and bounded rank-4 task adapter.
- [completed] Switch the sole public CLI to staged mainline execution and remove old
  scripts/configs/exports/tests after import migration.
- [completed] Verify baseline hashes, run the full suite and execute the strict small
  advantage/preconditioner gate before any 32/8 run.

## 2026-07-16 feasibility continuation

- [completed] Audit the frozen reference on 16 train / 4 unseen tasks with fixed
  sources: full-population R2, high-reward support, shallow/invalid collapse and
  correct-vs-shuffled condition gaps.
- [in_progress] If support and condition gates pass, profile and train the reaction
  on those supported tasks; current audit failed, so change the reference/support
  algorithm before any reaction optimization.
- [completed] Pass the strict single-task two-basin family gate with smooth
  source coupling before touching multi-task reaction training.
- [pending] Retrain a small conditional reference using the corrected family cache
  and first-row source basins, then rerun the 16/4 support/condition audit.
- [pending] Compare frozen reference, shared reaction and bounded task adaptation
  on the identical sources, reporting population rather than best-of-N alone.
- [pending] Expand to 32/8 only after the 16/4 mechanism gate changes complete-DAG
  population quality and does not merely lower a regression loss.
- 2026-07-16 corrected gate decision: the 12.5% 32/8 run is a failed from-scratch
  universal-graph replacement, not the accepted mainline reference. Resume reward
  and reaction work from the preserved conditional RLFM stage-two field. Keep the
  universal-graph reference as a separately gated migration and do not let its
  failure rewind the accepted performance line.
- [pending] Restore a reproducible training path for the accepted GT-reference plus
  two-stage RLFM lineage, rather than defaulting `reference -> rlfm` to the weak
  replacement recipe.
- [pending] Re-run reaction/task-adaptation gates from the promoted stage-two field
  on identical sources, then improve support/reaction without retraining reference
  from scratch.

## 2026-07-16 strong-reference restoration

- [in_progress] Restore the reproducible GT warm-reference plus two-stage on-policy
  RLFM correction training path, matching the promoted checkpoint composition.
- [pending] Make the promoted stage-two checkpoint the explicit canonical default
  for reaction/eval; quarantine from-scratch universal-reference diagnostics from
  all mainline gates.
- [pending] Reproduce the frozen strong-reference evaluation on fixed sources before
  training any new reaction parameters.
- [pending] Train and evaluate the semantic-preconditioned reaction from that frozen
  field, reporting unsupported tasks separately instead of blocking the stage.

## 2026-07-19 endpoint-anchored semantic posterior mainline

- [in_progress] Retire the formal use of sampled intermediate-DAG execution as the
  semantic coordinate.  Train a y-blind denoised semantic map
  `E_omega(Q_t, X, t)` against clean endpoint functional kernel features under a
  known Fisher corruption process.
- [in_progress] Add endpoint semantic anchors, equivalence-invariance, held-out
  corruption reconstruction, latent metric preservation and Jacobian
  reachability/conditioning gates.  Do not train a semantic velocity before this
  representation gate passes.
- [completed] Replace the single-target semantic chord trainer with an exact empirical
  reward-temperature law over all available expressions and a maximal-diagonal
  adjacent-temperature coupling.  Every expression/reward must contribute; no
  ridge direction `a_D`, endpoint matching, or block marginal is permitted.
- [pending] Validate the no-network semantic cooling teacher first: construct exact
  endpoint semantic velocities, project them to `Im D E_omega`, lift them through
  the Fisher minimum-norm right inverse, and require real population R2 gains.
- [pending] Only after the direct teacher gate passes, amortize the semantic velocity
  in the learned latent image and deploy
  `(I-HJ)v_ref + H u_sem`; keep early structure under the frozen reference.
- [completed] Reclassify the coherent-DAG Monte-Carlo KME encoder and the old
  single-target semantic chord trainer as diagnostics, remove them from the public
  training CLI/exports, and preserve the isolated CTMC backend as the matched
  lower-transport comparison.

## 2026-07-19 dual strong-baseline implementation

- [in_progress] Implement an isolated register/operator Discrete Flow Matching
  branch.  Each block is one coherent operator-plus-input-register token with
  STOP-aware corruption; the denoiser sees task data and deterministic current
  register semantics, and sampling uses legal CTMC/tau-leaping transitions.
- [in_progress] Implement an isolated latent RLFM branch over clean endpoint
  functional coordinates `zeta_X(C)`: task-conditioned Euclidean CFM from a
  task-independent source law to a Gibbs endpoint law, nearest-bank expression
  decoding, and bounded reward-driven task adaptation.
- [pending] Audit both branches for GT-free evaluation, endpoint reward correctness,
  deterministic decoding, checkpoint/result isolation and comparable metrics.
- [pending] Run focused tests and small smoke/gate experiments for both branches;
  only after finite losses and real decoded-R2 movement, launch the requested two
  background training jobs and record their process/log/result locations.
- [completed] Restore correction-head training with zero initialization, fixed
  complete-DAG pairs, microbatch updates, and validity/condition-gap promotion
  guards; preserve rejected 32/8 outputs as diagnostics only.
- [completed] Add evaluation-time support gating so reaction is applied only to
  tasks whose frozen reference has a real high-R2 support population.
- [pending] Run the reaction gate on the historical 100-task support scale and
  compare supported-task gain against the frozen stage-two field before any longer
  reaction run.
- [completed] Run the 100-train/20-unseen K=16 support-pool reaction gate.  The
  reaction preserves condition sensitivity but does not improve complete-expression
  success over the frozen stage-two reference.
- [pending] Isolate a task with an extra high-R2 support candidate that is not
  already solved by the fixed K=8 population; debug support-to-joint-route
  realization there before increasing reaction steps or adding losses.

## 2026-07-16 projected tilt reaction correction

- [completed] Replace the edge-critic/PSD main path with a shared Fisher tangent
  basis and a closed-form low-dimensional task coefficient fitted from all endpoint
  rewards and bridge residuals.
- [completed] Meta-train the basis with support/query endpoint splits so it learns a
  transferable reward-response mechanism rather than a task codebook.
- [completed] Implement 2--3 GT-free eval rounds: rollout, centered reward tilt,
  coefficient solve, rerollout on fixed sources, and reward-based acceptance.
- [completed] Validate on a small multi-task gate against frozen stage-two and the
  retired critic/PSD reaction before scaling.
- [completed] Remove basis/coefficient scale collapse with per-graph
  Fisher-orthonormal tangent frames and bounded endpoint coefficient fitting.
- [in_progress] Diagnose source-basin transfer; population success remains below
  the required gate, so do not scale to medium yet.

## 2026-07-19 distributional semantic quotient flow

- [completed] Replace mean-field soft execution as the semantic state with a
  coherent complete-DAG Monte-Carlo kernel-mean embedding.
- [completed] Add a local semantic-image chart/tangent projector on top of the
  ambient KME; do not treat the whole RKHS as reachable.
- [completed] Implement score-function Jacobian products, minimum-Fisher horizontal
  lift, vertical reference projection and commutation diagnostics on packed graphs.
- [completed] Add an offline endpoint-law provider with solver provenance,
  proposal weights and ESS; online rollout samples remain diagnostics/adaptation.
- [completed] Add an isolated hard-DAG CTMC/discrete-FM lower-transport comparison
  sharing the same graph, endpoint law, task encoder and evaluator.
- [pending] Add semantic-space CFM primitives and connect the new geometry to one
  isolated Stage-1 training entry without changing the running Stage-0 reference.
- [completed] Pass small exact/enumerated tests: embedding convergence, dead-route
  sensitivity, row mass, right-inverse residual and vertical projection residual.
- [completed] Generate keep/delete manifests for mainline/reference results, preserve
  baselines and canonical checkpoints, summarize useful rejected findings in docs,
  then delete redundant smoke/gate artifacts and retired code interfaces.
- [in_progress] Run a low-cost Stage-1 mechanism gate only after the geometry tests pass;
  do not infer success from latent loss without free-rollout expression metrics.

## 2026-07-19 matched strong baselines: register DFM and latent RLFM

- [completed] Add an isolated register-program DFM with coherent
  `(operator,arg0,arg1)` blocks, STOP/MASK, deterministic intermediate-register
  semantics, typed constants, task conditioning, CTMC/tau-leap rollout and
  reward-only task-local adaptation.
- [completed] Combine train-only GT anchors with fitted-R2-weighted compilable
  cache programs; keep evaluation free of GT/cache targets.
- [completed] Add an isolated latent RLFM over audited clean semantic anchors,
  with uniform empirical source endpoints, Gibbs target endpoints, Euclidean CFM,
  task-local nearest-bank decoding and bounded reward adaptation.
- [completed] Correct the finite-atom transport: retain an independent uniform
  source key so a deterministic latent ODE can realize non-uniform Gibbs mass
  instead of collapsing conflicting targets to a conditional mean.
- [completed] Pass focused validation: 14 register-DFM tests, 9 latent-RLFM tests,
  plus 21 existing discrete/endpoint-law regressions.
- [in_progress] Run both formal 1600-task baselines in isolated tmux sessions and
  monitor population R2, task success, validity, diversity and runtime.

## 2026-07-17 reaction information and transfer gate

- [completed] Add a read-only diagnostic stage on the accepted reference and
  current source-key reaction checkpoint: classify each task as no-support,
  isolated-support, or distributed-support at K=32.
- [completed] Measure same-source versus independent-source task coefficient
  transfer with identical rewards, graph, and rollout budget.
- [completed] For sampled high-reward complete DAGs, record every active edge's
  probability/rank/margin over time, the minimum route margin, complete argmax
  hit, and first divergent root/operator/argument edge.
- [completed] Decide the modification from evidence only: strengthen the existing
  basis GNN with downstream root-consequence/source-state features when
  same-source succeeds but cross-source fails; otherwise fix the tilt target or
  reference support before changing representation.
- [completed] Add strict successful-support filtering and low-dimensional time-gated
  coefficients only after the diagnostic identifies flat-task dilution or
  low/mid/high-time conflicts.
- [completed] Re-run the identical 16-train/4-unseen K=16 gate and require improved
  population success and complete-route margin, not only best-R2.
- [in_progress] Replace the insufficient shared low-rank realization at evaluation
  with a bounded task-local correction-head update initialized from the frozen
  cross-task reaction; keep reference and shared checkpoint frozen.

## 2026-07-17 full reaction implementation

- [completed] Add the full-dimensional Fisher reaction field and freeze the
  accepted conditional RLFM reference trunk.
- [completed] Replace split-one-population training with independent support/query
  source banks and first-order meta updates of the reaction edge head.
- [completed] Add deterministic endpoint deformation step selection, path-normalized
  complete-route residual loss, and actual inactive-output control.
- [completed] Add four-bank GT-free task adaptation and success-first acceptance.
- [completed] Run focused tests and the fixed two-support-task/16x4 mechanism
  diagnostic. Full reaction can transfer the cube route to 37.5% of an
  independent population, but cross-source cosine remains about 0.46--0.51,
  exp-route hit remains zero, and inactive endpoint drift exceeds the 0.02 gate.
- [completed] Make support/exploration bank seeds task-local and save the best
  feasible shared reaction checkpoint.
- [pending] Re-run only the bounded mechanism gate with the final deterministic
  bank/checkpoint-selection implementation.
- [pending] Run the formal two-support-task residual gate, then the fixed
  16/4 mechanism gate. Stop before reference retraining unless these gates pass.

## 2026-07-17 middle-temperature reference reset

- [completed] Add an ESS-controlled Gibbs endpoint law over complete on-policy
  DAGs plus bounded train-only GT family anchors; remove hard top selection from
  the active reference stage.
- [completed] Replace nearest/systematic source-to-route matching with deterministic
  inverse-CDF reparameterization from a task-independent source fingerprint.
- [completed] Add reference coverage diagnostics for K=16 support, active-row depth,
  operator signatures, diversity, condition shuffle and repeated assignment.
- [completed] Make packed graph reductions deterministic; identical CUDA rollout
  is now bitwise equal and hard choices match 16/16 for a fixed source bank.
- [completed] Run a bounded 32-task profile/coverage gate. The accepted reference
  remains at 31.25% task support, 5.27% population success and 0% deep support;
  the first residual-head middle-temperature stage was rejected.
- [completed] Compare frozen-trunk edge MLP, graph-message residual and direct
  full-field middle-temperature FM. Only full-field FM changed support/condition
  behavior (0/8 -> 1/8 train support, condition gap -0.167 -> +0.147), but it
  increased cumulative inactive drift and failed promotion.
- [completed] Correct the graph-migration attribution error: the failed coverage
  gates used the accepted legacy checkpoint on a different universal-compact
  graph. They are migration diagnostics and do not invalidate the accepted
  reference.
- [pending] Restore the explicit frozen
  `phi -> a_D=C^dagger c_D -> B_phi a_D` pipeline with independent-source
  covariance teachers and no route deformation or full-head task adaptation.
- [pending] Treat middle-temperature training only as an optional same-legacy-graph
  coverage enhancement after the covariance reaction mechanism is validated on
  the existing 38/100 support-bearing training tasks.
