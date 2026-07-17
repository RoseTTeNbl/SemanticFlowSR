# Progress

## 2026-07-12 bridge-collision continuation

- Stopped reward/GT-anchor correction tuning and returned to the same-task multi-trace plain-FM gate.
- Added last-non-KEEP output, optional constant-free argument masks, canonical commutative traces, and validated checkpoint selection to the diagnostic path.
- Measured 3-layer equivalent-family hit: 50% with commutative variants and constants, 62.5% without constants, 87.5% with constant-free canonical arguments.
- Began a dedicated phase to quantify bridge-state collisions and clean only historical mainline result artifacts while preserving external baselines.
- Implemented collision-only diagnostics with fixed-time state FR distance, target-velocity disagreement, collision ratio, and nearest-pair records.
- Compared nearest versus random coupling for commutative variants; nearest coupling reduced velocity-conflict ratios and no near-zero state collision was observed.
- Added algebraic trace variants for diagnostic construction fibers. `square(x)`/`mul(x,x)` multi-trace plain FM reached 100% family hit under the same 3-layer budget.
- Added explicit chart controls for constant sources and commutative trace variants plus cache-signature coverage.
- Cleaned historical mainline result directories using `RESULT_CLEANUP_20260712.md`; protected baseline trees remain intact.
- Validation passed: focused suite `39 passed`, then updated focused suite `16 passed`; no SemanticFlowSR training process remains active.

## 2026-07-12 multi-data layer-token reference

- Inspected the local RLFM implementation. It resamples Gaussian source noise per batch/inference, weights whole coherent trajectory bridges, compares multiple generated samples within each condition, injects condition throughout a structured 1D U-Net, and appends online data rather than replacing expert replay.
- User authorized replacing the current flattened conditional network. New active phase is a fresh-source, complete-trace-distribution conditional FM reference with causal layer tokens and low-cost current-node semantics.
- Replaced the flatten MLP with a three-block causal layer-token network. Each token carries op/arg probabilities and ten low-cost per-action semantic features; task/time condition modulates every token block and future tokens cannot influence earlier layers.
- Added a layer-window Fisher teacher path and matching output gates. Future layers remain exactly at source before their construction window, while completed layers stop drifting afterward.
- Changed conditional-reference bootstrap from persistent nearest-trace assignments to newly sampled sources and whole equivalent traces on every optimization batch. Validation uses a fixed independent source/trace draw only for checkpoint selection.
- Added causal source-preservation and future-token leakage tests. Focused reference/cache suite passes (`22 passed`).
- The first integration smoke exposed `vmap` incompatibility with multi-head attention; replaced it with native batched attention over stacked particle tokens while retaining one task encoding.
- Reduced ODE semantic work from all layers/actions to the single active frontier. A 4/2 two-step end-to-end smoke completed in about 34 seconds and stopped correctly at the reference gate.
- Added the single authorized 64/16 low-configuration runner: width 128, four tasks x two fresh sources per update, 400 maximum steps, K=4 evaluation, and no outer update. Expanded focused suite passes (`38 passed`).
- The 64/16 run completed all 400 reference updates. Validation Fisher loss improved from `4.750` to `2.329`; the best checkpoint was at the final step.
- A retained legacy behavior then evaluated all 64 training tasks at K=4 and 16 RK2 steps before saving the checkpoint, making post-training diagnostics much slower than training. The source is fixed for future runs by stratifying train diagnostics to 16 tasks; the active process must finish once so the trained state is not lost.
- User stopped the excessive evaluation; the process was terminated after training, before checkpoint save. No result is claimed from that run. Further implementation is paused for a simplified RLFM-faithful redesign plan.
- User approved the tensorized conditional-FM plus RLFM plan. Execution restarts from runtime profiling, not from another long training run.
- Tensorized the conditional-reference hot path across tasks and particles: frontier register semantics, Fisher bridge geometry, target construction, PointNet task encoding, and FM loss now use batched kernels. Scalar/batched numerical and gradient checks pass.
- Added checkpoint-before-evaluation plus isolated training/evaluation profiling modes. The accepted profile at task batch 8 x source batch 8 reports optimization mean/median/p95 `0.373/0.286/0.466 s`; the 24-task, K=4, 8-step unseen evaluation took `67.36 s`.
- The deliberately undertrained 20-step profile generated the same four source-specific expressions for every task. This is early condition failure/source dominance, not evidence for a reward update or a successful model.
- Rebuilding a canonical-disjoint cache with 180 SymbolicGPT train candidates and 48 eval candidates. Reference training remains blocked unless at least 128 train and 24 unseen records validate.
- The expanded cache completed with 164 train and 48 eval records (212 total), including 88 multi-trace tasks.
- Stopped the first 128/24 run at 300 steps after auditing its coupling: independent random equivalent-trace draws leave a hidden route variable at fixed `(theta0,D)` and therefore recreate the conditional-mean problem at the source boundary.
- Replaced random trace draws with a fresh-source, deterministic nearest-Fisher trace-family reparameterization. Batched assignment reduced the accepted step profile to mean/median/p95 `0.166/0.133/0.259 s`; focused tests pass (`25 passed`).
- Started the corrected 128/24 reference run at `results/risk_residual/conditional_reference_nearest_128x24_seed20260712`; RWFM remains blocked on its reference gate.
- Corrected nearest-coupled staged reference completed but failed: 0/24 unseen task successes, zero GT/structure hits, and correct/shuffled conditions were nearly identical. The checkpoint and full sample tables were retained.
- Reweighted the same FM expectation so moving blocks and exact-zero stationary blocks are normalized separately. This modestly increased condition sensitivity but still yielded zero successes and zero structural hits; it did not justify RWFM.
- Removed the overlapping hand-written layer windows and evaluated a diffusion-style complete Fisher bridge with one-pass semantics for every layer. The best validation FM value improved to `1.029`, but free rollout again had zero successes/structure hits, first divergence at block 0 for 79/96 samples, and 18.75% constant collapse.
- Reference gate is conclusively failed. RWFM/reward collection was not started. The next admissible architecture is endpoint/clean-trace denoising with an analytic Fisher velocity, not another loss-weight or semantic-module sweep.
- User authorized destructive cleanup outside the canonical baseline tree. `results/` now contains only `results/clean_benchmark` (13 MB); all risk/reference/profile and temporary baseline-restore result trees were removed.
- Added a clean absorbing-STOP trace parameterization. STOP is illegal before the first operation, is supervised once after the root, and makes all suffix decisions irrelevant to decoding.
- Added a structured probability-token denoiser with PointNet task conditioning, all-layer register/action semantics, complete-trace cross entropy, deterministic source-to-trace assignment, and an analytic remaining-horizon Fisher velocity. The public velocity accepts only `(theta,X,y,t)`.
- Added exact tests for suffix overwrite immunity, STOP legality, source/noise endpoint consistency, block-tangent analytic velocity, and route-free inference. New denoiser/cache suite passes (`16 passed`).
- Single-task/single-trace gate passed: teacher recovery `1.0`, free-rollout family hit `1.0`, 8/8 raw R2 `1.0`, correct absorbing STOP layer for every source.
- Same-task/two-trace gate passed: teacher and rollout family hit `1.0`; source population realizes both canonical-square and expanded-multiplication trace variants while decoding the same exact expression. No block-marginal recombination occurred.
- Two-task conditional gate passed: correct conditions yield 16/16 exact expressions and both trace variants; shuffled conditions yield the opposite task expression and zero target-family hits, proving condition control.
- Probability-edge monitoring now records full clean-prediction and evolving-state distributions for every supervised block and ODE time. For source 0, mean correct state-edge mass rises from `0.536 -> 0.998` on plus and `0.516 -> 0.998` on minus; rank converges to 1. Heatmaps and JSONL were written.
- Replaced the standard GPU/bootstrap launchers with clean denoising gates and removed old risk-residual trainer/module, three old diagnostic scripts, two old launchers, and their tests. Focused denoiser/cache/Fisher suite passes (`29 passed`).

## 2026-07-11

- Switched from algorithm cleanup back to external baseline restoration because the user requested a
  complete, tidy recovery of all baseline result directories and data for experiment-section readers.
- Audited the external baseline surface: `configs/eval/external_baselines.yaml`,
  `semflow_sr/eval/baseline_runner.py`, every `scripts/run_*_baseline.py`,
  `scripts/run_external_baseline_matrix.py`, `scripts/run_paper_complete_benchmarks.sh`, and
  `scripts/build_paper_complete_results.py`.
- Confirmed `results/` contains only `README.md` plus the currently running v4 medium output tree;
  no external baseline source JSON survived the cleanup.
- Searched historical local locations under `/home/ywj/wyh/results` and
  `_internal/experiments/sfsr_isolated_20260702`; no copyable SFSR baseline JSON/CSV artifacts were
  found.
- Verified required conda environments exist and can start: `semflow` imports DEAP/gplearn, `deap`
  imports DEAP, `pysr` imports PySR, `dso37` imports DSO, and `tpsr` imports torch. The TPSR model
  checkpoint and diffusion proposal data files are present.
- Decided to restore in two layers: first the repository paper-complete layout under
  `results/clean_benchmark_20260701/`, then separate matrix-compatible PySR/E2E/top-level legacy
  result files not covered by the paper-complete shell script.
- Completed a one-task smoke of the paper-complete baseline pipeline. GP, DEAP, DSO, TPSR,
  LocalDiffusionProposal, SymGPT-small, NeSymReS-small, HVAE-small, and NGGP-small all wrote
  schema-compatible JSON outputs into `results/_baseline_restore_smoke_20260711/`.
- The first smoke failed in `scripts/run_dsr_baseline.py` because `dso37` did not automatically see
  the repository package path. Rerunning with `PYTHONPATH=$PWD` fixed that import issue.
- The final paper-complete build stage failed on a historical `semflow_sr.edge_flow.pullback_chart`
  import. Replaced the eager package import in `semflow_sr/edge_flow/__init__.py` with lazy access
  so benchmark summarization can load the usable `edge_flow.benchmark` module without the missing
  training-only module.
- Added `PySR` and `E2E` to the paper-complete shell script, because they are configured external
  baselines but were not in the original paper-complete default method set. Also taught
  `build_paper_complete_results.py` to map `pysr_*` files to method name `PySR`.
- Ran one-task smoke checks for `pysr` and `e2e`; both formula-dev and SymbolicGPT-large outputs
  were written and the paper-complete builder ingested them successfully.
- Started the full external-baseline restoration as a detached `setsid` job after `nohup env` proved
  unreliable in this execution environment. PID is recorded at
  `results/clean_benchmark_20260701/paper_complete_20260702/baseline_restore_20260711.pid`; driver
  log is `results/clean_benchmark_20260701/paper_complete_20260702/logs/baseline_restore_driver_20260711.log`.
- Confirmed the full restore job completed the GP source runs: `gp_formula_dev_seed0.json` has 34/34
  ok records and `gp_symbolicgpt_large_seed0.json` has 178/178 ok records. The script then advanced
  to `deap_formula_dev`, proving sequential method handoff and resume behavior are working.
- Restored the external-baseline matrix command plan at
  `results/benchmark_plans/external_baseline_commands.json` and stdout copy
  `results/benchmark_plans/external_baseline_commands.txt`; it contains 99 commands covering 11
  external-comparison methods over 9 suite groups.

## 2026-07-10

- Read repository instructions and inherited Stage1/semantic endpoint planning records.
- Confirmed no training process remains active.
- Inspected the interrupted strict register endpoint log through epoch 16.
- Mapped the main script's compiler, endpoint predictor, Fisher geometry, semantic endpoint,
  evaluation, and output functions.
- Created this scoped plan for the one-step semantic Fisher cycle.
- Added `semflow_sr/one_step_fisher.py` with semantic log-quality weights,
  systematic resampling, source-preserving Hungarian coupling, and FR map loss.
- Added five focused geometry/coupling tests. The first run found an `acos`
  identity-distance precision issue; the implementation now uses stable half-angle geometry.
- Focused geometry and register-flow tests pass (`11 passed`).
- GPU 1 was idle, but both the tiny training command and a direct CUDA preflight stalled
  before output. Both were terminated and process cleanup was verified.
- Fixed semantic-credit alignment so expression samples score the same soft endpoint
  particle that is later resampled and transported.
- Removed inactive endpoint filling from the new cycle; all legal blocks travel together.
- Second CPU smoke completed with finite diagnostics and a small decrease in proposer FR loss.
- Replaced matrix-style temporal HTML with register execution trajectories and snapshots.
- Replaced the algorithm/architecture mainline docs and added the new math derivation and failure record.
- Re-ran focused tests after the five-bin time-sampling correction: `12 passed`.
- Audited legacy references and enumerated obsolete result/log directories for deletion.
- Restricted construction dispatch to `register_categorical_blocks`, removed latent imports,
  latent training/evaluation, and old runtime dispatch; the trainer still compiles.
- Removed semantic endpoint correction buffer/training functions and simplified bootstrap to
  the Fisher bridge path.
- Resumed to implement the flow-first semantic tilt plan: v-rollout proposals, trace-level
  graph elites, source-conditioned sharp projection, active-only semi-discrete Fisher coupling,
  and graph simplex visualization.
- Added stable Fisher-Rao probability path/logit velocity helpers plus source-conditioned
  sharp trace projection and active-only trace atom coupling. Focused one-step tests pass:
  `tests/test_one_step_fisher.py` -> `9 passed`.
- Replaced cycle collection with flow-rollout proposals, trace-level expression elites,
  tracked-source semi-discrete coupling, optional one-step student gating, new CLI defaults,
  and graph simplex output hooks. Static compile passes; help shows the new cycle flags.
- CPU smoke after fixing candidate evaluation produced valid trace-level candidates
  (`valid_expression_sample_rate=1.0`), improved selection score from about `1.19` to
  `0.69`, kept `tracked_theta0_reuse_rate=1.0`, and wrote `graph_simplex_flow.html`.
- Two-iteration CPU run stayed finite with valid candidates both rounds, ESS about
  `1.6-1.7`, unique elite active graph count `3`, and t-bin flow diagnostics populated.
- Eval smoke verified student gate failure skips proposer eval and flow eval still runs.
- Updated README plus algorithm, math, and architecture docs to describe v2 flow-first tilt.
- Started medium GPU benchmark request. The helper shell script only supports smoke/overfit,
  so this run will call `scripts/train_complete_expression_semantic_fm.py` directly with
  medium parameters and three outer iterations. GPU 0 has the most free memory but is busy;
  GPUs 1-3 are memory-saturated by other processes.
- First medium GPU attempt completed both proposer and flow bootstrap, then failed at
  cycle collection summary because elite weights were CPU tensors and selected score tensors
  were CUDA tensors. Patched collection to use device-local semantic weights.
- Parsed the medium retry logs: both runs stopped before outer-cycle selection. The bootstrap
  evidence is still actionable: `G_phi` active argmax match topped out near `0.46` then fell
  to `0.43`, while `v_psi` ended with norm ratio around `0.66-0.70`; neither should be the
  sole endpoint authority while diagnosing the semantic tilt.
- Added `cycle_proposer_source=gt_reference` as a diagnostic proposer that constructs endpoint
  probabilities directly from the nearest strict compiled trace for the tracked `theta0`, and
  added `cycle_projection_sharpness` to keep active targets entropy-controlled instead of
  nearly one-hot. Focused tests pass: `29 passed`.
- A tiny CPU smoke with `--cycle-proposer-source gt_reference --cycle-projection-sharpness 0.7`
  ran through collection and flow training. It produced valid expression samples, improved
  selection score from about `0.257` to `0.067`, and kept raw/fitted tilted R2 at about
  `0.881/0.959`.
- Started a medium GPU run with `gt_reference` and sharpness `0.7`, but stopped it after
  cycle 1 because `gt_traces_per_task` was left at the default `1`, making
  `unique_argmax_endpoint_count=1.0` and invalidating the multi-endpoint check.
- Re-ran medium GPU with `gt_traces_per_task=4`, `projection_sharpness=0.6`, no one-step
  student, and three outer iterations. The run completed and wrote
  `results/clean_benchmark_20260701/ablations/complete_expression_semantic_fm_20260707/runs/gt_reference_tilt_medium_gpu3iter_gt4sharp06_20260710_codex`.
  Cycle summaries were stable: tilted raw/fitted R2 ended around `0.931/0.976`, ESS around
  `3.79`, top weight around `0.28`, pair FR cost around `1.47`, and flow loss around `0.91`.
  Final flow eval remained poor because rollout endpoints stayed high-entropy and underpowered:
  raw R2 mean `-9.19`, fitted R2 mean `0.428`, terminal entropy `0.789`, terminal max prob
  `0.354`, active argmax match `0.45`.
- Fixed future output routing so `cycle_flow_diagnostics.jsonl` contains cycle-flow t-bin
  diagnostics instead of duplicating graph visualization rows. Static compile and focused
  one-step tests pass after the patch (`10 passed` for `tests/test_one_step_fisher.py`).
- Added prior score median/p90/max summary fields because medium iterations 2-3 had huge
  score means driven by a few pathological candidates; static compile and focused tests
  still pass (`10 passed`).
- Added a `ReferenceFisherBridgeOracle` eval path behind `--eval-reference-field-oracle`.
  It generates endpoints with compiled trace targets and the analytic Fisher bridge closed-form
  ODE solution, using neither `G_phi` nor learned `v_psi`. Eval-only from the medium checkpoint
  shows the oracle solves the three compiled Nguyen eval tasks exactly (raw/fitted R2 and
  skeleton all `1.0`) while learned flow eval remains structurally collapsed. This confirms
  the current failure is flow realization/generalization rather than the reference endpoint.
- Replaced the active outer-loop proposer with `cycle_proposer_source=reference_bridge`.
  The cycle now samples endpoint atoms directly from the previous iteration's selected
  coupling/reference bridge archive; iteration 1 falls back to compiled-trace seeds only.
- Removed one-step student/proposer instantiation, training, eval, checkpoint state, and
  sample-output mixing from the active cycle. `--cycle-one-step-student` now defaults false
  and raises if enabled; `--cycle-proposer-source flow_rollout` is rejected.
- Added expression-level graph-fiber collapse before simplex projection. Elite rows now record
  `expression_collapse_key`, duplicate counts/excess, and representative choice keys; collapse
  tie-breaks prefer current-round candidates over archive replay so iteration-2 coupling
  diagnostics correctly show `previous_elite_archive`.
- Verified with static compile and regression tests:
  `/home/ywj/miniconda3/envs/semflow/bin/python -m py_compile scripts/train_complete_expression_semantic_fm.py`
  and `tests/test_one_step_fisher.py tests/test_trace_compile.py tests/test_semantic_mass_ng.py`
  passed (`29 passed`).
- CPU two-iteration smoke `reference_bridge_cycle_min_smoke2_20260710_codex` confirmed
  `reference_bridge_seed_rate` transitions `[1.0, 0.0]`; proposals, elites, and couplings
  report `{1: compiled_trace_seed, 2: previous_elite_archive}`.
- Eval smoke `reference_bridge_cycle_eval_smoke2_20260710_codex` confirmed normal sample
  outputs contain only `model_role=fisher_velocity_field`; `reference_field_eval` is `not_run`
  and `reference_field_samples.jsonl` is empty without the explicit oracle flag.
- Started a full reference-bridge medium run on GPU0 with the intended 3-iteration settings,
  but interrupted it after misreading a long output gap as collection slowdown. The run had
  already entered cycle-flow training; this is treated as an operator interruption, not an
  algorithm failure.
- Re-ran the full medium configuration on GPU1 as
  `reference_bridge_medium_gpu1_3iter_20260710_codex`. It completed 3 outer iterations plus
  normal learned-flow eval. Key cycle quantities: seed rate `[1.0, 0.0, 0.0]`, unique endpoint
  argmax `[1.0, 4.0, 4.0]`, tilted raw/fitted R2 ending at `0.779/0.945`, ESS ending at
  `3.753`, and flow loss/norm ratio improving to `0.586/0.759`.
- Checked output JSONL files. Proposals, elites, and couplings all report
  `{1: compiled_trace_seed, 2: previous_elite_archive, 3: previous_elite_archive}`. Normal
  samples contain only `model_role=fisher_velocity_field`; reference-field oracle rows are
  absent.
- Inspected final sample expressions. They are valid but structurally wrong or too simple:
  `(x0 + x1)**2`, `sqrt(Abs(x0**3))`, `x0`, and `x0**3`. Fitted R2 can be high, but raw R2
  and skeleton remain poor. Wrote the full run analysis to
  `results/clean_benchmark_20260701/ablations/complete_expression_semantic_fm_20260707/runs/reference_bridge_medium_gpu1_3iter_20260710_codex/analysis_summary.md`.
- Implemented hard-endpoint population + multi-term readout changes: additive register compiler,
  term-level fit diagnostics, hard endpoint eval, disabled soft endpoint sampling by default,
  per-iteration eval files, expression-level graph-fiber collapse, and GPU script output-terms=3.
  Focused/regression tests passed: `35 passed`.
- Interrupted medium run `hard_endpoint_multiterm_medium_gpu3_3iter_20260710_codex` was stopped
  after enough evidence was collected. Iteration 1 showed healthy target-side exploration
  (candidate unique expressions `14.86`, multi-term rate `0.42`, tilted raw/term-fit R2
  `0.93/0.99`) but eval hard endpoints remained under-sharp and often single-term
  (terminal max prob `0.38`, term-count mean `1.0`, skeleton accuracy `0`).
- Fixed eval theta0 coverage: deterministic per-task/per-index random starts now produce distinct
  `theta0_hash`/argmax keys and each sample row stores the full `eval_theta0_population`.
- Added cycle-flow block type weights to emphasize readout/op blocks (`--cycle-readout-loss-weight`,
  `--cycle-op-loss-weight`) and selected-side term-count diagnostics.
- CPU smoke `hard_endpoint_population_eval_cpu_smoke_20260710_codex` completed two iterations.
  It confirmed `theta0_unique_hash_count=4`, population unique expression count `4`, selected
  multi-term rate `1.0`, and archive source transition to `previous_elite_archive` in iteration 2.
- Error: accidentally ran `git diff -- ... | --stat`, which failed with `--stat: command not found`.
  Re-ran the correct command as `git diff --stat -- ...`.
- Cleaned result directories under
  `results/clean_benchmark_20260701/ablations/complete_expression_semantic_fm_20260707/runs`.
  Removed temporary CPU smokes, duplicate smoke/eval runs, and partial hard-endpoint medium runs.
  Retained only:
  `reference_bridge_medium_gpu1_3iter_20260710_codex`,
  `gt_reference_tilt_medium_gpu3iter_gt4sharp06_20260710_codex`, and
  `gt_reference_tilt_medium_gpu3iter_gt4sharp06_reference_eval_20260710_codex`.
- Wrote handoff for the next agent:
  `.planning/one_step_semantic_fisher_cycle/HANDOFF_20260710.md`.
  It documents the active algorithm, retained evidence, cleaned directories, current failure mode,
  and recommended next diagnostics.
- Resumed from the handoff with no training process running and results already cleaned.
- Read the repository constraints, complete planning skill instructions, active/legacy planning
  records, handoff, and dirty-worktree inventory. Switched the active plan from completed history
  cleanup back to `one_step_semantic_fisher_cycle`.
- Added gated continuation phases: first localize failure from retained evidence, then add relative
  and per-block diagnostics, run a bounded diagnostic, make only evidence-backed algorithm changes,
  and finally broaden population evaluation.
- User approved implementation of the simpler v3 constrained single-expression plan after rejecting
  a more expensive semantic-Wasserstein variant.
- Restored the activity plan, confirmed no training process is running, and recorded v3 phases and
  invariants before touching algorithm code.
- Re-read the active plan and audited the dirty worktree plus the current Fisher helper/tests.
  Corrected a stale v2 acceptance clause that incorrectly required previous-elite archive replay.
- Bumped the objective identifier to v3 and added finite-particle KL-proximal weighting, generic
  log-domain Sinkhorn transport, and source-conditioned entropic trace coupling with automatic
  correction-penalty search/posterior shrinkage. Legacy Hungarian helpers remain untouched.
- Added focused property tests for the v3 probability layer; `tests/test_one_step_fisher.py` passes
  with `13 passed` in the `semflow` environment.
- Canonicalized commutative register expressions before deterministic SSA emission, exposed CSE/SSA
  compiler diagnostics, enforced one readout at the v3 training entry point, and added exact semantic
  tests for a cubic polynomial, mixed add/sub, and a shared subexpression.
- The compiler/Fisher focused set now passes with `22 passed`; the single-readout construction phase
  is complete and the active work moves to replacing the heuristic outer-loop collector.
- Audited the full v2 collection/training path and chose an isolated v3 collector rather than adding
  more conditionals to mutation/elite/archive code.  Legacy functions will remain non-active.
- Mapped the learned RK2 rollout, legal categorical sampler, raw register semantic execution, and
  current affine-fitted energy.  Defined the v3 empirical law as direct temperature-1 complete traces
  plus a decaying training-only GT mixture.
- Imported the v3 KL/Sinkhorn primitives into the trainer and extended coupled examples with soft-plan
  mass, complete trace identity, and a training-only GT-anchor flag.
- Added hard register-trajectory execution, signed-pair reachability scoring, raw v3 trace semantics,
  canonical expression-fiber aggregation, decaying GT-mixture mass support, and the specified four-term
  semantic energy. The trainer still compiles after this insertion.
- Added the isolated v3 collector: learned RK2 reference rollout, direct complete-trace sampling,
  GT-anchor mixture, KL-proximal posterior, full soft Sinkhorn edge materialization, correction-budget
  rejection/shrink diagnostics, and zero mutation/elite/archive counters. Static compilation passes.
- Switched the active outer loop to the v3 collector, added `cycle_expression_posterior.jsonl`, left
  the legacy elite file empty, updated algorithm/coupling summary labels, and changed CLI defaults to
  64 direct traces, KL budget 0.10, GT-alpha auto schedule, OT ratio 0.25, entropy scale 0.05, and
  zero mutation/elite/archive participation.
- Static compile and CLI help pass after the runner switch. Began the semantic-conditioner phase by
  auditing the model's local feature construction and confirming the two existing register semantic
  switches were previously redundant.
- Split register conditioning into soft-bank and hard-prefix views, added two signed-pair reachability
  features per action, widened the register semantic feature width to 10, and enabled both views in
  the v3 direct-velocity model.
- Static compilation plus the compiler/Fisher/semantic regression set passes after semantic widening
  (`38 passed`). Mapped the remaining v3 objective work: weighted soft-plan sampling, register GT
  direction teacher, separate inactive drift, terminal RK2 consistency, and blockwise zero baselines.
- Added reusable per-block Fisher loss values, the low-time register GT semantic-direction teacher,
  and an 8-step-compatible differentiable RK2 terminal rollout helper in preparation for rewriting
  the cycle optimizer.
- Rewrote `train_cycle_flow` for weighted soft-plan sampling, 25% GT replay, separate
  `L_FM + 0.05 L_inactive + 0.10 L_GT`, a `0.25 L_endpoint` RK2 pass, global/readout/op/arg
  relative-to-zero diagnostics, low-time relative bins, and inactive drift reporting. Static compile
  passes.
- Audited summary/checkpoint/CLI serialization after the objective rewrite; the new loss and model
  architecture fields still need to be persisted before checkpoint compatibility tests.
- Persisted v3 objective weights and soft/hard conditioner metadata, added all terminal/teacher CLI
  defaults, and implemented explicit read-only v2 evaluation compatibility. V2 cannot resume or start
  v3 training.
- Added no-GT terminal single-expression retraction and integrated it into normal learned-flow eval.
  Each population row now contains pre/post expression, pre/post sharpness, active/inactive FR jump,
  expression-preservation, and task-population mean/p95 retraction cost.
- Added v3 hard-decode/retraction guards, summary fields, CLI controls, and a unit test covering
  idempotence, expression preservation, selected-action sharpness, and exact inactive-fiber identity.
- First retraction test run reached `38 passed` plus one fixture failure because the parser simplified
  `x0+x0` into an unsupported constant multiplier. Replaced only the fixture with `x0+x0**2`.
- Retraction/semantic/Fisher focused tests pass with `39 passed`. Replaced coefficient-fit candidate
  selection with an oracle-free raw semantic population medoid and relabeled best-of-N R2 as GT oracle
  diagnostics.
- Added v3-specific tests for expression-fiber aggregation/I-projection (no hybrid block
  recombination), finite soft+hard register-conditioned direct velocity, and an inference method
  signature containing only `(X, y, theta, t, theta0)` with no GT/teacher/trace argument.
- Focused v3 plus legacy compiler/Fisher/semantic regression suite passes with `45 passed`.
- Updated the GPU helper to the v3 contract: one readout, learned rollout, KL/GT/OT controls, zero
  mutation/elite/archive, inactive/teacher/terminal loss defaults, and 16/64 trace smoke/overfit budgets.
- Ran the first end-to-end CPU smoke. Bootstrap was finite, then the sole task was correctly rejected
  by the correction gate and the run stopped because rejection was still raised as an exception.
  Next change is to persist that outcome and expose its best attainable correction ratio.
- Added `CorrectionBudgetError(best_ratio, limit)`, persisted rejected-task summaries, and changed the
  runner to skip the outer optimizer (without changing the field) when every task is rejected.
- Core tests after rejection handling pass (`26 passed`). CPU smoke
  `v3_cpu_pipeline_smoke2_20260710_codex` completed, wrote v3 artifacts/checkpoint, skipped the invalid
  outer update, and ran oracle-free medoid + terminal retraction evaluation.
- Added and passed a direct v3 optimizer test covering soft-plan weighting, forced GT replay,
  semantic-direction teacher, inactive drift, per-kind relative baselines, and differentiable terminal
  consistency (`tests/test_semantic_fisher_v3.py`: `4 passed`).
- Replaced the active `train_stage1` bootstrap call with source-conditioned GT atom examples trained by
  `train_cycle_flow` under the full v3 objective. The old stage1 trainer remains only as legacy code.
- Persisted bootstrap example/relative-loss summaries; static compile and v3 Fisher tests pass after
  the bootstrap switch (`17 passed`).
- CPU bootstrap smoke `v3_cpu_bootstrap_smoke_20260710_codex` completed with finite FM, inactive,
  teacher, terminal, relative, and per-kind diagnostics, then correctly skipped the still-infeasible
  outer correction.
- Corrected replay diagnostics to distinguish the actual fraction of GT-anchor examples from the
  forced 25% replay branch, and added oracle-free medoid versus explicitly GT-oracle best-of-N fields
  to task-level eval summaries.
- Added a checkpoint-policy test ensuring v2 loads only under explicit read-only legacy eval. Core
  collection and semantic/objective/retraction implementation phases are now complete; regression and
  bounded diagnostic validation remain.
- Full focused v3/legacy regression suite passes with `47 passed`. No SemanticFlowSR training process
  is active. GPUs 0-1 are saturated; GPU3 has about 6.5 GB free and is suitable only for a tiny bounded
  diagnostic.
- Started bounded GPU3 run `v3_gpu_short_diag_20260710_codex`. Stopped it during collection after
  several minutes with no new output; bootstrap metrics were already far below the required gates.
  Process cleanup is confirmed, and no medium/8-task run was started.
- Moved expensive v3 semantic scoring after expression-fiber aggregation and reduced the per-layer
  signature shortlist from 8 to 2 while retaining exhaustive raw signed-pair NMSE evaluation.
- Read the new lineage-preserving proximal theory in full and pivoted the active implementation plan:
  remove KL/Sinkhorn from the main update, gate on terminal manifold realization, solve a small local
  per-source proximal problem, add literal GT-generation diagnostics, and add the requested 3-row
  first/middle/final ODE coupling visualization. No further training run is authorized by current evidence.
- Bumped the objective to v4 lineage-proximal and added the new collector implementation: fixed-source
  learned rollout, own-cell manifold gap, literal hard/sample/trace-mass GT probes, small active-block
  cell-neighbor enumeration, raw semantic MAP inside a Fisher radius, and same-source target pairs.
- Switched the active runner/output summary to the lineage collector, removed KL/Sinkhorn objects from
  active outputs, added low-mass training-only GT replay, and made global expression sampling a rejected
  legacy option (`--cycle-expression-samples 0`). Added radius/budget/manifold/GT-probe CLI controls.
- Added literal GT-hit and fail-fast manifold-gate tests. Fixed lineage cell projection to be idempotent
  for endpoints already inside their decoded epsilon cell; lineage-focused tests now pass (`7 passed`).
- Added fixed-source RK2 snapshots and the requested first/middle/final outer-iteration landscape.
  Parameter panels use a common Hellinger/Fisher PCA; expression panels use a common raw-semantic PCA.
  Learned trajectories, accepted local targets, and diagnostic GT cells have distinct line/marker styles.
- The active collector now writes no global expression posterior: failure is rejected at the own-cell
  manifold gate before semantic scoring; a passing lineage evaluates at most six expensive local semantic
  candidates and keeps the same `theta0` without Sinkhorn/Hungarian recoupling.
- Simplified the GPU helper to `--cycle-expression-samples 0` and local radius/candidate/gate controls;
  removed KL/GT-mixture/correction/OT arguments from the active launch command.
- Added an explicit Chinese failure/cost/GT-generation analysis in
  `V4_LINEAGE_PROXIMAL_ANALYSIS_20260711.md`. Static compilation and the focused compiler/Fisher/semantic/
  lineage suite pass with `51 passed`; no new GPU experiment was started.
- The first tiny v4 CPU integration exposed inactive-block dilution in the manifold metric: full-block
  mean/p95 appeared to pass even though the only active decoded block was far from its cell. Changed all
  lineage cell/gate distances to active blocks only and added a regression test for this invariant.
- Repeated the same one-task/one-source CPU integration after the fix. It correctly rejected before any
  semantic candidate execution: active own-cell mean/p95 `2.533/2.533`, hard/sample GT hit `0/0`, GT trace
  geometric mean `0.151`, nearest GT-cell FR RMS `1.988`, and candidate count `0`. SVG/PNG/JSONL landscape
  artifacts were still written, so failure remains visible rather than blocking diagnostics.
- Added the same direct GT probes before terminal retraction in ordinary eval plus active-only retraction
  mean/p95. A read-only CPU eval confirmed hard/sample GT hit `0/0`; active retraction mean/p95 were
  `1.645/1.898` while the diluted all-block mean was only `0.433`. Focused tests now pass with `52 passed`.
- New user-directed phase started: clear `results/`, launch a detached v4 medium train/eval, diagnose
  it while running, and delete inactive historical interfaces from the trainer. The running process
  will be launched before source cleanup; its exact command/source boundary and PID will be recorded.
- Preflight: `results/` is `289M`; no SemanticFlowSR trainer is active. GPU 3 has about `24.1 GB` free
  and is selected. Historical medium budget was recovered as 12/4 tasks, hidden 128, particles 8,
  three outer iterations, bootstrap 6 epochs, and outer flow 6 epochs x 60 steps.
- Added an explicit `SCALE=medium`: 12 train / 8 eval tasks, hidden 128, particles 8, bootstrap 6x60,
  outer flow 3 iterations of 6x60, and 8 deterministic eval theta0 draws. Shell syntax passes.
- Pre-launch source boundary: git `bd915795e9e4b1ef8ed5ed20473c5019cfb0d3c7`; trainer SHA256
  `60eece771372a051b6595ceb68231fd5fd6c8c59dcd88d5a824a0db45ba984a0`; runner SHA256
  `0aeb09b7150fd4160c6923a2bbac8fc3bdf380fec784d255d9198d7b236c4205`.
- Cleared generated contents under `results/` and preserved only tracked `results/README.md` (`8K`).
- Error: interpreted the cleanup request too broadly and removed baseline artifacts that the user
  intended to retain. Code cleanup is paused; recovery from same-host copies/archives/rebuild sources
  is now the active priority. No additional deletion is authorized.
- Recovery search found no usable duplicate in isolated workspaces, OneDrive, Trash, paper workspace,
  git history, or open deleted handles. Host filesystem is ext4 without an exposed snapshot and this
  session has no passwordless sudo. Proceeding to reconstruct the baseline tree from source outputs,
  logs, manifests, and paper assembly scripts.
- User clarified the required recovery method: rerun all repository external-baseline scripts in the
  provided environments and rebuild the complete organized baseline result tree/data. This supersedes
  filesystem undelete attempts; source cleanup remains paused.
- Detached medium run launched on physical GPU 3. Wrapper PID `3310329`, Python PID `3310370`, tag
  `v4_lineage_medium_gpu3_3iter_20260711_codex`; startup log and exact CLI were verified. Initial GPU
  allocation was ~258 MiB while data/compiler setup began.
- Implemented the conditional-reference promotion mainline: a task-conditioned reference field with a
  shared task/state trunk, source-local nearest equivalent-GT trace targets, and frozen lightweight
  residual heads. The risk outer loop is gated behind the 32/8 reference criteria and cannot start after
  a failed reference evaluation.
- Rebuilt the strict offline trace cache for the no-readout last-write chart with canonical commutative
  arguments and typed `+1/-1` actions. It contains 95 verified task records (69 cached train candidates,
  26 cached eval candidates); 42 tasks contain more than one distinct construction and the maximum is 5.
- Fixed device-dependent support/query subsampling: row selection now occurs on CPU before tensors move
  to CUDA. This removed a real cache/training reproducibility failure caused by CPU and CUDA `randperm`
  producing different samples for the same seed. Evaluation now uses the same documented cache seed.
- Added canonical-expression leakage filtering before stratified eval selection. A 4/2 end-to-end GPU
  smoke completed and correctly stopped at the reference gate after only two optimization steps.
- Focused compiler/cache/Fisher/conditional-reference tests pass (`43 passed`). Started only the allowed
  32/8 reference gate on physical GPU 2 (PID `2377842`); 96/24, outer correction, and medium remain blocked.
# 2026-07-12: 8-layer large-data clean-trace denoising

- Rebuilt the cache for an 8-layer, 13-register, no-readout SSA chart: 347 train and 93 eval cached tasks, 440 records total.
- Added isolated training and evaluation profiling. Training is 0.433 s/step mean (p95 0.487) for 8 tasks x 4 sources. A 24-task x 4-source x 8-step rollout is 77.3 s.
- Ran 256 train / 48 requested eval, 2,000 steps, 8-task batches and 4 sources. Exact canonical filtering left 33 usable unseen eval tasks.
- Fixed validation loss fell from 2.042 to 0.704. The large-data gate nevertheless failed: teacher-forced complete-trace recovery 31.5%, train free family hit 13.5%, unseen free family hit 0%, unseen fitted-R2>0.95 population rate 1.5%.
- Full probability-edge trajectories are in `results/denoising_diagnostics/benchmark_l8_256x48.trajectory.jsonl`; summary and rows are in the adjacent JSON, and representative heatmaps in the PNG.
- Failure localization: operator target terminal rank 6.32 versus argument rank 2.51. Mean clean target probability declines during free rollout (0.301 at t=0 to 0.275 at t=1), while the state edge rises only 0.142 to 0.275. Later layers degrade most. Outputs collapse mainly to shallow unary/power expressions.
- Conclusion: ODE integration moves edges, but the denoiser is not a sufficiently accurate conditional complete-trace predictor, especially for operators after an imperfect prefix. Do not add reward correction or run medium yet.
- Follow-up audit localized a parameterization bug: operator semantic features were computed from noisy-theta argument mixtures, not the predicted clean arguments. Began replacement with a layer-causal clean-register decoder and a GT-complete per-sample result schema.
- Replaced the flat Transformer decoder with a fixed-depth causal clean-register decoder. It predicts arguments from the current clean bank, evaluates all operator candidates on those predicted arguments, writes a soft clean register, and uses task/context FiLM for action-relative conditioning.
- Balanced the single cross-entropy across operator versus active argument blocks; no auxiliary loss was added.
- The first additive-condition implementation failed the two-task gate because task changes mostly produced action-common logit shifts. Action-wise FiLM fixed this: two-task teacher recovery and free ODE GT-family hit reached 100%, while shuffled conditions generated the wrong task expression.
- Tensorized task x particle training is numerically equivalent to independent decoding and reduced the new decoder from 1.29 s/step to 0.230 s/step (p95 0.252). Focused suite now has 30 passing tests.
- Standardized sample output rows to include ground truth, complete cached GT trace family, prediction, raw/fitted R2, matched traces; probability-edge rows include GT target key and final predicted expression/R2.
- Launched the identical requested 256/48 configuration in tmux `semflow_causal_l8`; effective cache-disjoint counts are 226/32. At step 300 validation denoising loss improved from 2.060 to 0.758. Best checkpoints are written immediately.
- Completed the causal semantic large run. Best aggregate validation was 0.611, teacher-bridge complete recovery 60%, but train and unseen free-rollout GT-family hit were both 0%; unseen fitted-R2>0.95 was 0%. Fixed sources emitted nearly task-independent modes (`x0**2`, `protected_log(x2)`, `square(x1)`, and a few deep exp/mul forms).
- Added per-time validation and within-batch time stratification. Balanced time sampling exposed that t>=0.5 becomes nearly trivial while t=0 remains around CE 2.1-2.3. A low-t-heavy schedule did not lower t=0 after 800 steps and was stopped; incomplete artifacts were removed.
- The retained formal result schema contains GT and full trace families in every sample row and GT target keys in every edge trajectory row. Results were reduced to completed comparison runs and passed structural gates only.
- Began the complete trace family planner implementation. Audit confirmed that family-kernel/set-NLL primitives exist only as standalone utilities while the active trainer still creates every bridge from `nearest_trace_family`; the new work starts by separating family scoring from bridge generation.
- Added `semflow_sr.flow.trace_family`: arity-aware complete-trace log probability, duplicate-normalized family log-mean-exp/NLL, quadratic-time Fisher route evidence, complete-trace responsibilities, and deterministic MAP selection.
- Added shared-backbone planner/denoiser heads, teacher-forced family scoring, EMA deterministic complete-trace selection, planner family/swap/free-distillation losses, and a planner-only checkpoint/evaluation path. Recovery/flow now reject missing planner checkpoints.
- Added six focused family-planner tests; the combined clean trace, family, semantic quotient, cache, and Fisher suite passes (`55 passed`).

## 2026-07-13 reward-annealed reference restart

- Retired complete-family planning as the mainline after condition sensitivity was traced to direct
  GT-family supervision rather than reward-grounded semantic discovery.
- Read the full reward-annealed semantic bridge theory and mapped stochastic path KL, local Fisher
  distillation, finite-temperature weighting, and the Poisson limit to current code.
- Fixed the implementation scope to weak stochastic reference plus local Fisher reference velocity.
  Later temperature annealing and semantic lift remain blocked by explicit gates.
- Added `semflow_sr/reward_bridge` with source-shaped noise, source-preserving trace atoms, causal
  complete-trace policy, task-local actor-critic/PPO objective, stable semantic energy, local Fisher
  geometry and a separate structured reference velocity field.
- Added `scripts/train_reward_bridge_reference.py` and switched the default GPU launcher to it. The
  old family planner now requires both an explicit `--stage` and diagnostic environment opt-in.
- Added task x path batching, task-specific variable masks, non-reflexive sub/div grammar, stable
  affine fitting, common-random-number condition swapping, full stochastic/deterministic sample rows,
  per-block probability-edge snapshots and per-window relative-Fisher diagnostics.
- Focused plus geometry regressions pass (`60 passed`); shell syntax, Python compile and `git diff
  --check` pass. CPU and GPU profiles complete without writing repository results.
- Launched the formal 32-train/8-unseen weak-reference gate on physical GPU 1 in tmux
  `reward_bridge_ref_32x8`. The first 64-sample population is 100% valid, 7.8% constant and has 41
  unique expressions; these are support diagnostics only, not a passed learning result.
- Stopped that run at stochastic step 180 before reference FM when the user replaced the compound
  energy. Its incomplete log/output were removed. Simplified energy to binary legality plus fitted
  NMSE only, added an affine-equivalence test, and increased the next gate to 128/24 tasks.
- Launched the replacement 128-train/24-unseen run on physical GPU 1 in tmux
  `reward_bridge_ref_128x24`. Step 1 reports 100% valid, 1.56% constant, 100 unique expressions in
  the 128-sample training batch, and fitted-NMSE energy median 1.222. These are initial diagnostics.
- That first launch crashed after step 1 from nonfinite gradients in differentiable semantic
  candidates. Stopped/cleaned it, bounded protected semantics, detached semantic observations from
  cross-action gradients, and added pre-step finite checks. A 10-PPO-update GPU stability run passed.
- Restarted the 128/24 run in the same tmux after the fix. New step 1 is 100% valid, 1.56% constant,
  97 unique expressions, and fitted-NMSE median 1.114; no numerical error has appeared.
- Continuous monitoring caught three additional issues and fixed them before resuming: PPO ratio
  overflow before clipping, overflow-prone task-group standard deviation, and large-finite Feynman
  affine/NMSE reductions. Full-batch step-11 stability and step-20 checkpoint resume passed.
- Moved endpoint reward execution to cached CPU task tensors, eliminating repeated CUDA-to-Python
  synchronization and restoring 4.64s median full-batch policy updates.
- Stopped at checkpoint step 110 after fixed 24-unseen evaluation showed the quality gate failed:
  stochastic q25 fitted-NMSE improved `0.869 -> 0.774` versus grammar, but best-of-16 R2>0.95 task
  success fell from grammar `6/24` to learned `5/24`; population hit changed only `3.13% -> 3.65%`.
  The retained diagnostic is `results/reward_bridge_diagnostics/reference_128x24_fitnmse_step110_diagnostic.json`.
- Added ESS-controlled inverse temperature and tested a fresh 128/24 run for 40 updates. It also
  failed: stochastic q25 fitted-NMSE `0.897` versus grammar `0.869`, best-of-16 success `5/24`
  versus grammar `6/24`, and population R2>0.95 `3.39%` versus `3.13%`. No training remains active;
  diagnostic retained as `reference_128x24_fitnmse_ess40_diagnostic.json`.
# 2026-07-13 SDDS reset

- Defined grammar prior precisely and checked retained comparison: current reward bridge is below grammar prior in solved-task count.
- Read DiffUCO `REINFORCE_Trainer.py`, `PPO_Trainer.py`, `ForwardKL_Trainer.py`, categorical/annealed noise classes, model sampling code, and the paper derivation of the joint variational upper bound.
- Decision: implement matched direct-discrete and probability-shaped coherent-trace reverse generators before reconnecting Fisher flow; retire the planner mainline.
- Added complete-trace grammar-refresh kernel, direct hard-trace state, probability-shaped coherent atom update, and top-quantile risk weights.
- Added the matched `train_sdds_trace.py` entry and focused tests. The first test command used a shell without `pytest`; reran in the `semflow` environment. One assertion used exact float equality for `0.9`; changed it to a tolerance after 13/14 tests passed.
- Focused SDDS/reward tests pass: 14 passed.
- GPU1 profile: direct and probability-shaped both run at about `1.84 s/step` p95 for 2 tasks x 8 paths x 3 reverse steps. Both remained finite and generated valid expressions; two updates are only a runtime/numerical check.
- Removed the obsolete GT-family planner/denoiser entry, planner-family primitives/tests, and disconnected semantic-quotient prototype. Repointed the gate launcher to the matched direct/probability SDDS comparison.
- Focused compiler/cache/SDDS tests after cleanup: 26 passed.
- Completed equal-budget 32/8, 20-update diagnostics for both state representations. Direct solves 4/8 versus grammar 3/8; probability-shaped solves 3/8. Results and full per-sample reverse paths are in `results/sdds_trace/diagnostic_32x8_seed20260713/`.
- Completed the 120-update direct run: it falls back to grammar-level success and fails condition sensitivity; stopped the redundant 120-update probability run after its first step because its 20-update result was already inferior.
- Changed the active update to the exact DSR-style top-risk complete-path gradient. Non-top paths now have zero gradient; the SDDS joint cost remains a logged diagnostic rather than an optimized term.
- Strict risk-path 20-update direct run also fails: 3/8 solved (equal to grammar), mean fitted R2 0.161 versus grammar 0.323. This rejects both the joint-path and top-only formulations in their current whole-trace-transition form.
- Extracted task loading/evaluation into `semflow_sr/sdds/benchmark.py`, deleted the obsolete reward-bridge trainer entry, and removed unused reward-temperature controls from the strict risk objective.
- Renamed the active network to `CompleteTracePolicy` and deleted the unused distilled `StructuredReferenceVelocity`; active launchers now expose only structured discrete trace generation.
- Extracted both DiffSR PDFs. DiffuSR uses long continuous embedding diffusion plus grammar-masked rounding; DDSR uses one-token random masking, frozen reconstructed tokens, validity masks, and top-risk token likelihood/GRPO.
- Audited package imports. Broad historical directories remain referenced by tests and baseline scripts; cleanup will target only the overlapping active `reward_bridge`/`sdds` path and generated caches, not compatibility modules.
- Merged active policy, geometry, energy, benchmark and corruption code into `semflow_sr/trace_diffusion`; deleted the old `reward_bridge` and `sdds` packages/entry/tests, cleared generated `__pycache__`, and added a package map distinguishing active code from compatibility research modules.
- Implemented deterministic STOP-aware suffix deletion, one-frontier reverse reveal, frozen prefix sampling, direct-token state and soft posterior state. Added an isolated trainer and launchers; focused suite passes 18 tests.
- GPU1 direct/probability profiles both completed: about 2.7--2.8 s/update at 2 tasks x 4 paths, mean 21 reverse events, 100% valid. Selected the 32/8 low-compute comparison configuration before any larger run.
- Fixed finished-row diagnostic padding, logged exact sampling probability/entropy/margin, and reused each collected top population for four random suffix-mask updates.
- Completed matched 32/8 runs: direct and probability both pass grammar prior (5/8 vs 2/8 solved; 17.19% vs 9.38% population success). Correct conditions outperform shuffled conditions. Results are isolated under `results/trace_diffusion/causal_32x8_epochs4_seed20260713/`.
- Launched the gated 96-train/24-unseen direct run in tmux `trace_diffusion_96x24` on physical GPU1. Python PID 3177304, output `results/trace_diffusion/causal_96x24_epochs4_seed20260713/direct.json`, log `logs/trace_diffusion/causal_96x24_epochs4_direct.log`. Step 1 completed with 100% valid expressions; probability scale-up remains blocked until direct finishes above grammar.
- Paused all code changes for the requested theory phase. Audited the existing flow-native draft plus DiffUCO reverse-joint-KL and forward-KL importance-sampling derivations. Formalized the common infinitesimal temperature tangent, semantic minimum-action lift, bridge-compatible field derivative, and triangular autoregressive block realization.
