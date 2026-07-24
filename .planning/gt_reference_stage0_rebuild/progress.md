# Progress

## 2026-07-17

- Read the proposed GT-reference analysis, current reference trainer, generic
  RLFM warm-start path, current config and the 100/32 native-reference audit.
- Confirmed the historical checkpoint is compatible but shallow-biased.
- Defined the isolated GT-only Stage-0 training boundary and later covariance
  reaction boundary. No training or model mutation was started.
- Cleaned 71 superseded mainline result runs (35.5 MiB) while preserving the
  canonical reaction gate, native-reference audit, external/RLFM baselines and
  reference checkpoints; hashes were unchanged.
- Added native five-layer GT-reference config, deterministic distinct-family
  selection, structure-balanced replay, rotating shared source-bank coverage,
  once-per-task condition encoding and honest time-binned metrics.
- Added and visually checked a reusable multi-checkpoint 2D visualizer for
  Fisher edge-state trajectories, decoded semantic trajectories, probability
  density and probability change.
- Focused graph tests pass (31 tests). Launched the corrected 10-epoch formal
  reference run on GPU0 as PID 3924645.

## Formal run result

- The corrected 10-epoch GT-only run completed and passed its profile gate
  (mean 1.72 s/step, p95 3.52 s/step on CUDA).
- It is rejected as a deployable reference: learned test success is 0.27,
  shuffled success is 0.24, mean unique expressions is 3.73, deep-route
  fraction and exact GT-family hit are both zero, and inactive-drift is 0.788.
- The checkpoint and complete diagnostics are retained under
  `results/graph_flow/reference/gt_complete_family_native5_512/` for the next
  route-realization investigation. Reaction training is blocked.
- The new edge-probability/semantic-flow visualizer was run on task 0; its
  probability-change panels show diffuse movement rather than a coherent
  deep-route concentration.

## Depth-balanced reference rebuild

- Added a depth-balanced supervised generator mode and a read-only target
  corpus audit before spending GPU time.
- The new corpus audit compiled 619/712 inspected tasks (86.9%). Of compiled
  targets, 76.3% have expression depth >=3, 51.1% have >=8 active rows, and
  612 complete routes are distinct. Mean cross-task route distance is 0.973.
- The old corpus comparison has only 33.9% depth>=3 and 24.3% deep-active
  targets, confirming that its endpoint law was structurally shallow.
- Enlarged the conditional GNN to hidden 128, four message layers and eight
  probes. Added positive-floor soft reachability mobility and shifted 70% of
  bridge-time mass to t<=0.1, including a 40% source atom.
- Focused tests pass: 68 passed. The formal 1600-task/20-epoch run is active in
  tmux session `semflow_ref_depthbalanced` on GPU0.

## Layer-balanced run and reaction rebuild

- The 1600-task layer-balanced run completed. It improved diversity and task
  sensitivity but failed promotion: learned/shuffled task success is 0.17/0.09,
  deep successful sample rate is zero, exact GT-family hit is zero, and the
  inactive drift diagnostic is 1.56. Reaction was correctly blocked.
- Added depth x time Fisher diagnostics. At epoch 20, deep mid/high relative
  loss reached 0.25, while deep source/low remained about 0.83; this isolates
  the remaining failure at low-time task-conditioned route planning.
- Added a time curriculum and shuffled-condition hinge. A 256-task/8-epoch gate
  is active in tmux `semflow_ref_curriculum_gate` on GPU0.
- Replaced the free reaction basis path with an experimental y-blind structured
  `FiniteConsequenceBasis`: root edges use finite root consequences and dormant
  argument edges use ungated local-node consequences. Tests pass.
- The 64-task reaction profile found two genuine support tasks and executed the
  full support/query coefficient path at about 1.95 s/step. Untrained query
  cosine is 0.12, so this is only an execution proof, not a quality result.

## 2026-07-18 solver-supported reaction

- The curriculum reference gate finished and was rejected: source relative
  Fisher loss 0.877, deep-low loss 0.885, condition gap -0.031 and inactive
  drift 1.812. The reference watcher correctly did not launch reaction.
- Added task export and pure PySR cache builders so the solver environment does
  not import torch/semflow. Exported 2,200 train/validation tasks with data
  fingerprints; a 1-task PySR smoke produced multiple perfect-R2 modes.
- Added Phase-1/Phase-2 reaction training from cached solver endpoints. The
  2-step closed-loop smoke improved held-out query cosine 0.177 -> 0.239 and
  loss 0.322 -> 0.293. This validates execution, not cross-task quality.
- A 1,600-task PySR cache build is running in the background. It has not yet
  produced its first entry, so observability/startup behavior is being audited
  before relying on its ETA.
- Current work isolates solver reaction from the historical pipeline, fixes
  cleanup preservation rules, adds provenance tests, then starts a larger
  Phase-1 run as soon as enough cache entries are available.
- Extracted active task-cache loading from the historical pipeline, added a
  solver-only reaction config, removed three unused historical launchers and
  tightened `train_graph_mainline.py` to the retained GT-reference entry.
- Fixed a cache-builder startup bug that eagerly loaded all 1,600 NPZ arrays
  before solving. The restarted process now lazily loads one task, writes
  atomically and logs Julia setup in real time.
- The post-refactor 1-task smoke completed on GPU0: query cosine rose from
  0.089 to 0.542 in two updates and query loss fell 0.326 -> 0.246. This is an
  execution/signal check only; the 32-task automatic gate remains pending.
- Cleaned obsolete mainline runs while preserving protected baseline/reference
  hashes. The retained smoke is now `solver_phase1_refactor_smoke`.

## 2026-07-18 lightweight endpoint-cache gate

- Identified the PySR delay precisely: direct invocation kept the base conda
  prefix, causing `juliapkg` to create and precompile a new base Julia project
  instead of reusing `envs/pysr/julia_env`. SymbolicRegression precompile took
  roughly 40 minutes; the first reported 4,464-second task included setup.
- Stopped the incorrectly launched full PySR cache. The configured Julia
  environment was left unchanged.
- Added a common non-Julia endpoint cache builder with explicit `supervised`
  and `gplearn` backends. The supervised backend exports train-only known
  expressions; gplearn provides GT-free solver enrichment/adaptation.
- A cached expression now expands through `compile_expression_family`, giving
  up to four choice-distinct equivalent DAG modes instead of one fixed route.
- Built a 12-task supervised mechanism cache instantly and launched a 60-step
  reaction gate with deterministic per-task cosine distributions at steps 30
  and 60. A separate four-task gplearn cache smoke is running.
- The four-task gplearn smoke completed in about 200 seconds under extreme host
  load. It produced three modes per task with best fitted R2 values 1.000,
  0.854, 1.000 and 0.712; two task caches compiled into the current graph.
- Stopped the supervised reaction gate after its step-30 fixed evaluation:
  cosine median 0.173, mean 0.171, only 1/12 tasks above 0.3 and none above
  0.5. The supervised cache is retained only as a mechanism diagnostic.
- Corrected the formal path: solver/hybrid multi-solution cache trains both the
  conditional reference and Phase-1 reaction; Phase 2 aligns to the frozen
  reference; evaluation performs bounded reward-driven endpoint-pool updates.
- Added a convergence/representation gate with oracle projection ceilings,
  raw-versus-orthonormal spans and effective rank diagnostics.
- The decisive 28-task no-training architecture ceiling is complete. Actual
  cosine mean/median is 0.239/0.210; learned-basis ceiling is 0.323; the full
  eight-probe finite-consequence span ceiling is only 0.327. The learned-to-full
  gap is 0.004 and orthonormalization changes the ceiling by -0.004.
- Stopped longer optimization: the current finite-consequence operator, not
  training duration, rank-8 semantic head or orthonormalization, is the binding
  limitation.
- Implemented `RouteConsequenceBasis`: complete candidate DAGs produce Fisher
  Log chords and complete output consequences; a y-blind semantic head gates
  coherent route columns rather than independent edge directions.
- The 28-task route-chord architecture gate passed. Full route-span ceiling is
  0.853 mean (92.9% tasks above 0.5, 71.4% above 0.8), versus 0.327 for the old
  single-edge span. No-training route-basis median cosine is about 0.62 on the
  fixed evaluation bank.
- Fixed the periodic evaluation seed: all steps now use the exact same task,
  source and time bank, and step-0 is eligible as the best checkpoint.
- Exported 200 test tasks without GT and launched the optional PySR
  solver-assisted cache in the configured `pysr` environment. It skipped Julia
  installation and entered task search directly.
- Launched the 32-task route-basis convergence gate with early stopping; its
  fixed step-0 median is 0.619 and 64.3% of tasks exceed cosine 0.5.

## 2026-07-18 compact flow visualization

- Replaced the old heatmap-heavy visualization with a compact two-row paper
  figure: grayscale graph-edge probabilities above and a fixed global PCA of
  continuous soft-graph semantics below.  It supports exact Fisher-bridge
  mechanism diagnostics and learned-reference rollouts as explicitly separate
  modes, records active-edge probabilities/ranks, and exports PNG/PDF/JSON.
- The first execution attempt used the system Python and failed because that
  interpreter does not contain matplotlib.  The script itself passes syntax
  compilation; the next attempt must use the configured semflow environment
  rather than installing into or modifying the system environment.
- Generated and visually inspected a low-temperature exact-bridge example for
  `add(sin(x2),x1)`.  The upper row shows active-route edge probabilities
  becoming dark; the lower row uses one robust, fixed semantic PCA for all
  times and target modes.  The figure is exported as PNG/PDF plus trajectory
  JSON in `solver_reaction/visualization_low_temperature_demo`.
- Verified learned-reference mode with the accepted historical RLFM checkpoint.
  On the automatically selected complex unseen task the population moves in
  semantic space but remains separated from the GT-family modes and decoded R2
  stays about -0.02.  This is a useful failure visualization, not a broad
  checkpoint audit.
- Focused graph tests pass (4 passed) and the new visualization CLI compiles
  and runs in both bridge and reference modes.
- The 32-task route-basis gate completed: fixed best cosine median 0.669, mean
  0.523, 60.7% of tasks above 0.5; learned projection ceiling 0.852 and full
  route semantic span ceiling 0.898.  Increasing training length on the same
  clean family is no longer the priority.
- Test-only PySR cache is 6/200. Excluding the first Julia/startup task, recent
  tasks average about 438 seconds, projecting roughly 24 additional hours. It
  remains optional solver-assisted data and does not block training-side gates.

## 2026-07-18 discriminative route gating

- Stopped the 6/200 PySR test cache.  The completed entries are preserved, but
  the projected roughly 24-hour remainder was not justified for the current
  mechanism gate.
- Added deterministic valid complete-DAG distractors to the reaction data.
  Oracle family members remain the only bridge targets; distractors are seen
  only by the y-blind route basis.  Each task now stores oracle modes and four
  low-R2 structured modes separately, so the target law is not polluted.
- Added observable mode-selection diagnostics after support coefficient fit:
  oracle/distractor mean scores, score gap and oracle top-mode win rate.  This
  separates true semantic gating from the old random route-span baseline.
- Added a warmup plus cosine-decay optimizer schedule and reduced the base
  learning rate from 3e-4 to 1e-4.  The change addresses batch-to-batch rotation
  of normalized semantic directions, not an endpoint or loss change.
- The first gplearn replacement run produced 0 graph-compatible modes because
  ephemeral numerical constants cannot be represented by the legacy graph.
  Stopped it after 6 tasks, disabled gplearn inner constants (root affine fit is
  retained), verified a generated expression compiles, and restarted a clean
  200-task cache in `test_gplearn_noconst4x250`.
- Added deterministic distractor tests; focused solver/basis tests pass (11
  passed).  A four-task runtime smoke completed and reported a nontrivial mode
  score gap and oracle win rate, confirming the diagnostic path executes.
- Launched the fixed 32-task discriminative route gate in tmux session
  `semflow_route_distractor_gate32`; its primary promotion condition is fixed
  cosine median >0.75 together with a rising oracle-vs-distractor score gap and
  win rate.
- Stopped that first distractor gate at step 30: fixed cosine 0.514 -> 0.487,
  mode gap 0.204 -> 0.209 and oracle win rate 0.621 -> 0.623.  Distractors alone
  did not repair the mechanism.
- Found and fixed two algorithmic violations.  The task coefficient was still
  solved from the oracle bridge target rather than endpoint rewards, bypassing
  the advertised reward-response mechanism.  In addition, per-graph QR
  orthonormalization rotated semantic columns differently for every source, so
  one support coefficient could not retain its meaning on query sources.
- The active route basis now preserves column identity with per-column Fisher
  normalization.  `c_D` is fitted from centered complete-mode rewards and
  y-blind semantic coordinates; the meta loss trains query-source direction
  cosine, leaving magnitude to the bounded task-time gain.
- The corrected four-task smoke starts at an honest fixed cosine median 0.144
  instead of the old bridge-fitted random baseline near 0.6.  Its positive mode
  gap confirms reward coordinates can distinguish oracle and distractor modes,
  but it was too short to test learning.

## 2026-07-19 GT-family marginal Stage 0

- Rejected SACB as a formal reference objective: it reduced on-bridge loss but
  degraded free-rollout R2 and validity, an off-bridge covariate-shift failure.
- Replaced permanent source-fingerprint-to-route assignment with sampling one
  coherent complete DAG from the task GT-family endpoint law for every bridge.
  The reward temperature acts only on the endpoint law; FM loss is not weighted
  a second time.
- Reduced the excessive low-time mass so the ambiguous family mean at t=0 does
  not dominate training while retaining explicit source-state supervision.
- Disabled the solver-anchored algorithm in the formal reference dispatcher;
  its implementation remains available only for historical diagnostics.
- The from-scratch 128x4 gate was rejected on a quick unseen-8 audit: 0/8
  success, learned-minus-shuffled best R2 -0.007, valid 0.906 and inactive
  drift 5.48.  It was stopped before the redundant 200-task evaluation.
- A historical-reference warm-start 128x2 gate retained syntax (valid 0.969,
  constant 0.031) and improved mean best R2 to 0.336, but still had 0/8
  success, learned-minus-shuffled best R2 0.004 and inactive drift 1.56.
  This is not a passed condition-reference gate.
- Per the explicit request, launched the formal 1600-task/20-epoch Stage-0 run
  in tmux `semflow_ref_stage0_family1600`, initialized from the historical
  1600-task conditional reference.  Profile p95 is 9.43 s/step.  The run is
  provisional and reaction remains blocked until free-rollout metrics pass.
- Added an isolated y-blind reward-linear semantic encoder, OAS task-direction
  inference, correctly high-time-biased sampling, and bounded ETM/ITM targets.
  These Stage-1 primitives are tested but are not wired into Stage 0.
- Focused reference/reaction tests pass: 77 tests.
- The low-priority gplearn training cache has 328/1600 task files, including
  166 with R2>=0.80 and 137 with R2>=0.95; it is not an input to Stage 0.
- Launched an 8-task/90-step corrected reward-coordinate gate in tmux session
  `semflow_reward_coordinate_gate8`.  The 32-task gate remains blocked until
  fixed cosine rises from this honest baseline.
- Added a direct structured-graph cache backend.  A small random structured
  smoke was graph-compatible but both slower and lower quality than desired;
  it is retained as an exploration fallback, not treated as the oracle solver.
  The no-inner-constant gplearn test cache was resumed in the background as the
  faster PySR replacement; low-quality entries will be filtered rather than
  mislabeled as support.
- Stopped the first reward-coordinate gate at step 30: fixed median 0.319 ->
  0.308 and the mode score diagnostics were unchanged.  This exposed an
  identifiability error rather than an optimization failure: probe_count=8 and
  rank=8 made W a full-dimensional coordinate transform, while eight mode
  rewards let the per-task coefficient absorb essentially any W rotation.
- Changed the mechanism gate to a proper learned subspace: 16 probe semantics
  and rank 4.  Launched `semflow_reward_subspace_gate8`; W must now choose four
  transferable semantic directions instead of presenting an invertible basis.
- At the fixed step-60 evaluation the rank-4 gate shows genuine but incomplete
  learning: median cosine 0.412 -> 0.468, mean 0.286 -> 0.390, and 75% of tasks
  exceed 0.3 versus 50% initially.  One protected-domain task remains negative
  and the gate is still far below 0.75, so this is evidence for the mechanism,
  not promotion to 32 tasks.

## 2026-07-18 graded semantic modes

- The completed rank-4 diagnostic decomposed cleanly: full 16-probe semantic
  ceiling 0.802, rank-4 projection ceiling 0.563 and actual mean cosine 0.390.
  This supports the linear Wc form and identifies capacity plus reward data as
  separate gaps; it does not justify rejecting the theory.
- Restored rank 8 inside 16 probes.  Reward-derived coefficients already remove
  the old full-rank gauge ambiguity, while the observed semantic effective rank
  near 5.85 makes rank 4 structurally too small.
- Replaced random low-R2 distractors with deterministic one/two/three-active-row
  corruptions of complete oracle routes.  Candidates are scored and selected
  near requested R2 levels 0.90/0.75/0.60/0.40/0.20.  Oracle family members
  remain the only bridge targets.
- A four-task smoke produced genuinely graded spectra, e.g. 0.898/0.722/0.689/
  0.378/0.182, with reward standard deviation around 0.29--0.35 on three tasks.
  Rank-8 projection ceiling recovered above the rank-4 value.  One protected
  deep task still has catastrophic corruptions and remains a later numerical
  diagnostic rather than the main gate.
- Focused tests pass (13 passed).  Launched the 8-task fixed graded-rank8 gate
  in `semflow_graded_rank8_gate8`; promotion requires fixed cosine learning,
  not merely the recovered projection ceiling.
- The graded-rank8 gate completed and failed promotion.  Best fixed median was
  0.232 at step 60 (mean 0.126 after reloading the best checkpoint), far below
  0.7.  Projection ceiling stayed around 0.642 and full semantic ceiling 0.802,
  while mode gap stayed near 0.13 and oracle win rate fell to about 0.59.
- Added a target-consistency diagnostic.  The empirical reward-covariance
  direction `sum_m (R_m-Rbar) g_m` has mean cosine only 0.266 with the single
  oracle bridge target, while the current prediction has cosine 0.185 with the
  reward-covariance direction.  Thus the active loss asks reward-derived c_D
  to reproduce a different object than the endpoint-tilt covariance formula.
- The no-constant gplearn cache is still running; at the latest audit 91 tasks
  were written, 19 had R2>=0.95 and 24 were empty.  It is useful as optional
  support, but its incomplete/low-quality entries cannot be treated as oracle.

## 2026-07-18 direct semantic residual reaction

- Implemented a new coefficient source
  `c_D(q,t)=W(q,X,t)^T normalize(y_probe-S_X(q))`.  The semantic frame remains
  strictly y-blind; y enters only in the analytic per-state coefficient after
  W has been computed.
- Restored the stable oracle bridge as the W training target.  The empirical
  reward covariance remains a separately reported availability diagnostic, so
  its low alignment no longer supplies a near-zero/noisy training vector.
- Added a target-consistency diagnostic showing the graded reward covariance
  has mean cosine only 0.266 with the oracle bridge on the fixed eight tasks.
  This confirms that reward-derived c_D and a single oracle-chord loss were
  supervising different objects.
- The no-training direct-residual diagnostic is strongly positive: fixed
  median cosine 0.577 and mean 0.479, close to the current rank-8 projection
  ceiling 0.621, while reward-covariance/oracle alignment remains 0.266.
- Focused tests remain green (13 passed).  Launched a 60-step fixed gate in
  `semflow_direct_residual_gate8` to check whether training stably crosses 0.6.
- At step 30 the direct-residual fixed distribution remains strong and becomes
  less brittle: mean cosine 0.501 -> 0.532, minimum -0.243 -> -0.022 and rank-8
  projection ceiling 0.624 -> 0.641.  Median stays about 0.55 rather than
  crossing 0.6, so the coefficient path is validated but not yet promoted.
- The 60-step gate completed.  Fixed mean reached 0.537, minimum became +0.013,
  projection ceiling reached 0.647, and median remained 0.553.  The old reward
  covariance/oracle alignment stayed fixed at 0.266.  Therefore the direct
  residual estimator demonstrably bypasses the old 0.278 bottleneck, but extra
  W training does not materially improve the median; the next decisive test is
  rollout/route realization and endpoint R2, not a longer tangent-only run.

## 2026-07-18 endpoint-consequence SLFM correction

- Replaced the inactive direct-residual training path with the endpoint reward
  ridge direction and `semantic score * bridge residual` Fisher MSE target.
- Fixed global consequence centering, added leave-one-mode-out task directions,
  and made the configuration actually select the new estimator.  The previous
  patch compiled but still selected `semantic_residual` and could not exercise
  the advertised target.
- Added a strict task holdout so optimizer tasks and mechanism-evaluation tasks
  are disjoint.  Focused tests pass (14 passed).
- A four-task execution smoke has non-degenerate signal:
  semantic-score RMS 0.139, score gap 0.287, target norm 1.009 and reward
  direction explained fraction 0.524.  This validates the numerical path only.
- Launched an 8-train/4-unseen, 60-step fixed gate in tmux
  `semflow_slfm_gate8x4`.  Its unseen step-0 median cosine is 0.159; semantic
  score RMS 0.400 and target norm 4.735 show that the supervision is strong
  rather than the near-zero covariance target seen previously.
- Stopped that gate after its step-30 audit despite median cosine reaching
  0.579: mode score gap stayed 0.054 -> 0.051 and oracle win rate only
  0.375 -> 0.391.  The endpoint paths were still oracle-only, allowing bridge
  imitation without reward-mode discrimination.
- Changed deterministic source assignment to cover the complete oracle+graded
  endpoint population.  Every sampled endpoint now receives its own held-out
  semantic score times its own bridge residual.  A 4-train/2-unseen smoke runs
  end-to-end with nonzero target and score diagnostics.  Launched the corrected
  8/4 fixed gate as `semflow_slfm_fullpop_gate8x4`.
- The full-population 8/4 gate improved only weakly at step 30 (median
  0.142 -> 0.188; no task above 0.3) and was stopped.
- Repeated the exact algorithm on the available 32-task cache, yielding 20
  optimizer tasks and 8 strict unseen tasks.  At step 30, unseen median changed
  0.198 -> 0.163, mean 0.163 -> 0.164, high-cosine coverage stayed 1/8,
  oracle-mode win changed 0.711 -> 0.695 and reward-direction explained stayed
  about 0.316.  The run was stopped and formal training was not launched.
- Final focused tests pass (14 passed).  The failed gate and its partial
  diagnostics remain under `solver_reaction/slfm_full_population_gate24x8`.
- Added shared-vs-per-graph ceiling diagnostics.  The 20/8 no-training audit
  measured learned basis 0.517 shared / 0.671 per graph (raw 0.760) and complete
  route span 0.724 shared / 0.9995 per graph, confirming the capacity diagnosis.
- Added the independent fixed-coordinate semantic pullback operator, affine
  consequence normalization, independent source-endpoint product assignment
  and OAS covariance shrinkage.  Focused tests pass (17 passed).
- The OAS smoke stabilized covariance shrinkage near 0.5 and target norms near
  4--6.  Launched the decisive 20-train/8-unseen gate in tmux
  `semflow_fixed_pullback_gate24x8`; initial unseen median is 0.028 with a high
  shared projection ceiling of 0.806, leaving measurable room for learning.
- The full 60-step 20/8 run completed and failed.  Unseen median was
  0.028/0.041/0.044 at steps 0/30/60; mean was 0.020/0.045/0.017 and no trained
  checkpoint exceeded the random initialization.  Shared/per-graph ceiling
  remained high at about 0.81/0.83.  Formal training and free-rollout scoring
  were not launched.

## 2026-07-19 decisive Fisher-FM conditional-signal diagnostic

- Added `scripts/diagnose_fm_conditional_signal.py`. It estimates
  `Cov(U_t, R(Q_1) | Q_t=q)` directly with independent source/endpoint product
  samples, a Fisher-distance RBF kernel, product-sphere parallel transport,
  fixed local ESS, and cross-seed repeats. No learned reaction module enters.
- Corrected an initially over-broad median kernel to an adaptive local kernel
  with ESS 8 for 64 samples. Added best, median, and low-reward query anchors.
- On four tasks, the oracle-rich population at t=0.9 has cross-seed cosine
  0.627/0.730/0.656 and SNR 1.60/1.76/1.71 for best/median/low anchors.
- The historical RLFM reference produced no R2>0.95 endpoint on these tasks;
  best R2 values were 0.923, 0.895, -0.259, and -1.0. Its t=0.9 cosine was
  only 0.472/0.431/0.538. Verdict: `reference_support_failure`, not
  `fm_interpolant_conflict`.
- Focused reaction tests remain green: 17 passed.

## 2026-07-19 full endpoint-cache generation

- Re-exported an explicit train-only 1600-task solver manifest; all 1600
  records carry `solver_role=reaction_train` and a known-expression anchor.
- Added resumable sharding to `scripts/build_endpoint_cache.py`.
- Started a supervised GT-anchor cache and four train-only gplearn enrichment
  shards (`generations=4`, population 250, four restarts, constants disabled)
  in persistent tmux sessions.  All workers run at niceness 19 because machine
  load was 148--163 on 32 cores.
- The existing 200-task gplearn cache is test split and remains evaluation-only;
  it is not mixed into reaction training.

## 2026-07-19 solver-anchored conditional bridge reference

- Added the SACB reference objective while retaining the GT reference entry.
  Solver expressions are recompiled and rescored in the active graph before
  they may supervise a source-preserving Fisher bridge.
- The warm reference is frozen and a zero-initialized graph-message correction
  is trained with a two-stage curriculum: first 40% uses R2>=0.95 and
  t in [0.3,1], then R2>=0.80 and full time.  No on-policy endpoint enters.
- Enforced shared source banks for tasks with the same graph shape; a first
  smoke was stopped when task-specific source seeds were found.
- Added train/evaluation cache role checks, strict SACB holdout separation,
  independent val-split holdout support, baseline-before-training audit, and
  rejected-checkpoint isolation under diagnostics.
- The corrected 20-train/8-holdout 40-step gate reduced active bridge loss
  from 1.0 to 0.332 but did not improve free rollout (0/8 support, mean best
  R2 0.089), so it was correctly rejected.
- Started a 168-train/8-holdout 400-step mechanism gate from 200 requested
  train tasks.  The historical warm reference baseline has support 1/8 and
  mean best R2 0.181, leaving a clear improvement target.
- Added four SACB-specific tests; the focused reference/reaction suite passes
  21 tests, and the final SACB subset passes 4/4 after holdout changes.
- The 168-train/8-holdout, 400-step SACB gate completed and was rejected.
  Active bridge loss fell from 1.0 to 0.285, but holdout support fell from
  1/8 to 0/8, mean best R2 fell 0.181 -> 0.065, and valid rate fell
  0.922 -> 0.883.  This is a bridge-imitation/free-rollout realization failure,
  not evidence that endpoint supervision was absent.  The candidate remains
  only at `diagnostics/rejected_candidate.pt`.
- Train gplearn enrichment reached 290/1600 tasks after about 9.4 hours under
  heavy system load.  Of these, 148 have best R2>=0.80, 122 have R2>=0.95,
  42 are empty, and mean retained mode count is 1.54.  Four low-priority shards
  remain active.  Train GT anchors and val GT anchors are complete.
