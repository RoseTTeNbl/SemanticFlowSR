# Progress

## 2026-07-19 distributional semantic quotient refactor

- Read the revised theory and audited the active mainline/source and result trees.
- Corrected one interpretation before implementation: a low condition gap is not
  evidence of a vertical reference until `J v_ref` is explicitly removed/measured.
- Added a staged refactor and cleanup plan.  No source or result deletion has been
  performed yet.

## 2026-07-15 small-data density numerical audit

- Ran a real GPU profile on GPU3 without touching the resident process. New p95:
  compact 0.714 s, standard 0.777 s, full 1.121 s; peak allocations remain bounded.
- Ran `density_bridge_smoke32_gpu3_retry_20260715` end to end. Training and evaluation
  completed, but the field failed the semantic and probability-edge gates.
- Started a strict numerical-debug phase. Next checks are exact small-graph residual
  gradients, fixed-batch critic overfit, analytic weak-Poisson direction, then a
  minimal free-flow edge-trajectory check.
- First residual-noise probe failed before execution because the dataset loader was
  imported from `graph_flow.data`; the canonical loader is
  `semflow_sr.data.symbolicgpt_subset`. Corrected the diagnostic import rather than
  repeating the same command unchanged.
- First focused pytest command referenced removed `tests/test_graph_flow.py`; the
  retained suites are `test_graph_mainline.py` and `test_graph_reference_flow.py`.
- The first reproducible 32/8 simplified endpoint gate was rejected before training:
  the profiler incorrectly expanded the diagnostic source bank of 32 onto the full
  graph and exhausted the remaining shared-GPU memory. The actual run is compact.
  Profile now respects `train.fixed_budget` and has an independent source count.
- The retry completed all 800 reference updates, then exposed an eval control-flow
  defect: a failed fixed-compact result was not accepted as the final budget, leaving
  `task_rows=None`. Evaluation now treats the last configured budget as terminal.

## 2026-07-15

- Accepted the full-task graph representation and dual-mainline implementation plan.
- Restored the active planning context and verified the retained graph/paper test
  subset passes 39/39 in the `semflow` environment.
- Audited all local SRBench metadata and established the graph representation ceiling:
  current topology cannot reach the requested DDSR symbolic-solution target.
- Started Phase 1: unified nine-layer graph family, fitted internal coefficient slots,
  inverse-trigonometric primitives, and nested budget views.
- Implemented the nested universal spec (`compact/standard/full`), four coefficient
  leaves, protected asin/acos, cot parsing, variable-width compiler scheduling, and
  deterministic internal-constant fitting. A two-variable asin-plus-scaled-square
  graph compiles and reaches fitted R2=1.0.
- Current graph sizes for two variables are 1,585 / 3,542 / 9,288 edges for
  compact / standard / full. This confirms the full view must remain a gated fallback.
- Passed the structural representation gate after fixing numeric constant folding
  and depth-sensitive CSE recomputation: all 133 SRBench metadata formulas parse and
  compile into the universal full graph.
- Passed the clean numerical oracle gate: all 119 materialized datasets exceed
  fitted R2 0.999, and all 14 missing-table Strogatz formulas reach R2=1 on a
  deterministic safe-domain semantic check. Legacy graph tests remain 31/31.
- Implemented the complete-choice semantic residual estimator, LOO score-function
  Fisher gradient, active-row variance removal, sphere conversion, residual critic,
  and positive rank-one mobility. Added the corrected weak-Poisson density loss,
  automatic ESS temperature calibration, and a finite RBF-Galerkin IPS teacher.
- Implemented the endpoint-tilt field as one shared GraphVelocity trunk plus
  zero-initialized lightweight score heads, ESS-bounded tilt weights, residual-metric
  increment loss, collision diagnostics, and deterministic source-key resampling.
- Added copy-symmetry GT graph-family compilation; the same expression now yields
  multiple choice-distinct equivalent fibers without random route labels.
- Mainline plus retained graph tests currently pass 42/42.

## 2026-07-13

- Inspected repository state, OccamNet architecture, current edge-flow implementation, datasets, and GPU availability.
- Confirmed the new mainline should be implemented as an isolated `graph_flow` package.
- Started graph representation and geometry implementation.
- Implemented and tested the variable-shape graph, soft executor, hard single-expression
  decoder, compiler, candidate cache, conditional GNN, and mixed-variable dataset.
- Completed the original 3-epoch diagnostic and wrote full edge trajectories. It
  failed: task success 8%, prior 7%, shuffled 11%, inactive drift ratio 0.739.
- Inspected DiffUCO/SDDS reverse-KL source and briefly implemented a diagnostic, then
  stopped it after the first update exposed NaN gradients and after confirming the
  discrete-solution score objective is not the correct graph-flow loss. Deleted that
  entrypoint and its incomplete results.
- Stabilized protected sqrt gradients and added finite-gradient regression coverage.
- Reparameterized the mainline to the Fisher square-root product sphere and added
  counterfactual candidate-edge semantic conditioning.
- Focused/regression suite currently passes: 26 tests.
- Launched the clean 10-epoch T=0.5 sphere-reference run on GPU1 in tmux session
  `graph_sphere_ref`; results target is
  `results/graph_flow/reference_initial_temperature/occam_mixedvars_t05_sphere10`.
- Rejected two unstable sphere attempts before evaluation: the first exposed
  unnormalized graph message sums, the second exposed raw cross-task semantic scale.
- Formal replacement run uses 15 epochs, lr=1e-4 and an epoch-5 zero-field gate.
  Epoch 1 relative Fisher loss is 0.473 (active loss 0.441, inactive loss 0.105),
  so it is currently valid and continues on GPU1 in `graph_sphere_ref`.
- Completed that run: training bridge passed but correct condition equaled shuffled,
  so the reference gate failed and no outer iteration was started.
- Removed largest-remainder/capacity assignment from the active configuration.
  Added vectorized source-local reward+path MAP coupling and order-invariance test.
- Launched `occam_mixedvars_t05_sphere_local` on GPU1 in tmux
  `graph_sphere_local`; first two relative losses are 0.468 and 0.365.
- Completed shared-bank and inactive-weight diagnostics. Shared candidates recover a small
  correct-vs-shuffled gap, while inactive weight 1 reduces drift but assigned-target match
  remains only 0.237. Denoised-endpoint parameterization was rejected after relative loss
  rose to 2.636; no eval was run.
- Read the new source-local semantic-transport theory and started the graph-first repair.
- Next implementation target: remove dense historical skips, make root semantic across layers,
  update compiler, and run compile/prior diagnostics before training any new field.

## 2026-07-14

- Completed the local-layer graph/compiler audit. Five layers compile 176/195 parsable
  test formulas (90.26%); eight layers do not improve this, so depth is not the main
  compiler limitation. The prior is valid but remains shallow-biased.
- Added an analytic semantic mirror prototype and rejected it as a training component:
  it reduced probe energy but did not improve query fitted-R2.
- Inspected `external/flowmatching_policy_rl`: its regular RWFM update is ordinary
  conditional FM multiplied by a detached exponential reward/advantage weight.
- User selected the minimal validation route. Next: one direct Fisher-tangent network,
  no endpoint predictor or second learned model, and matched unweighted/RLFM runs.
- Removed the denoised-endpoint predictor and analytic semantic-mirror module from
  the active package. `GraphVelocity` now directly projects one GNN edge score onto
  each square-root simplex tangent space.
- Added detached, per-task normalized exponential RLFM weights and a graph-level
  weighted sphere-FM loss. Added reward-independent candidate-aligned bridges with
  shared candidate and source banks across tasks.
- Focused graph-flow suite passes: 16 tests. The first bare `pytest` invocation failed
  because the shell has no pytest; reran with the `semflow` environment successfully.
- Ran matched 512-train/100-test fixed-pair control and RLFM diagnostics. Control and
  RLFM both beat the grammar-prior mean slightly, but neither used task conditioning:
  control success 20%, RLFM 21%, shuffled 20%/23%. This exposed an invalid fixed-pair
  RLFM adaptation rather than a useful conditional result.
- Began correcting RLFM to use uniform target sampling with fresh independent source
  noise. User then requested a mainline cleanup and two explicit objective branches;
  no new independent-noise training has been launched yet.
- Consolidated the active implementation under `semflow_sr/graph_flow`: candidate
  data no longer stores coupling state, only square-root Fisher geometry is exported,
  and the single entry `scripts/train_graph_flow.py` dispatches exactly two objectives.
- Deleted the untracked trace-diffusion package and its stale launchers. Added the
  RLFM-weighted objective and the draft weak-Poisson scalar-potential objective.
- Focused suite passes 16 tests. RLFM steady profile p95 is 0.194 s; annealed
  source-MC p95 is 0.778 s. The two-rollout annealed configuration was rejected at
  6.96 s p95. A tangent test initially used an overly strict absolute float32
  tolerance; replaced it with a relative radial-component check.
- Completed faithful independent-noise RLFM on 512 train / 100 test. It failed the
  algorithm gate: learned success 16% versus grammar prior 18%; correct-minus-shuffled
  mean best R2 was only 0.015; high-reward candidate active match was 0.221.
- Tightened root to the final layer with explicit identity carry. The shared-source
  deterministic-target diagnostic reached 48.4% exact hits and 14.1% shuffled hits,
  establishing real but incomplete task conditioning. Layer 1 remains the weakest
  target-probability stage at 0.397.
- Tested the potential field on the identical shared-source diagnostic. A potential-only
  field failed structurally; a frozen direct reference plus potential correction reached
  50.0% exact hit versus 12.5% shuffled, only a 1.6-point gain. A linear downstream-root
  approximation degraded the result and was reverted. Larger-data gates remain closed.
- Tried two structural joint-consistency mechanisms and rejected both by deterministic
  target diagnostics: depth-aligned top-down demand (42.2% hit) and binary argument
  mean-field compatibility (6.25% hit). Reverted both; focused tests remain 16/16.
- Rejected a third parameter-free proposal-ancestry gate: exact hit collapsed to
  6.25% because high-entropy early mistakes suppressed the correct ancestry.
- Fixed deterministic checkpoint selection to use the final field after a complete
  time cycle rather than the incomparable minimum loss at one sampled time. Added
  per-active-edge probability, rank, margin, predicted choice, and first-error logs.
- Added trace-coherent Fisher FM, an entropic worst-active-row risk over each full
  target graph. Fair 512-step shared-source comparison: row FM 51.56% exact versus
  trace-coherent 57.81%; shuffled 14.06% versus 12.5%; layer-1 probability 0.384
  versus 0.508. Focused suite passes 17/17.
- Added strict complex-task filtering by effective operation count/depth, exact task
  selection, and per-edge rank/margin/first-error diagnostics. Corrected checkpoint
  selection remains final-cycle based.
- Established a positive lower-level result: one complex task reaches 8/8 and three
  complex tasks reach 24/24 after 1536 steps; three-task shuffled-condition hit is 0.
- The strict eight-complex-task gate remains failed: 57.81% exact and 68.75% high-R2.
  Tested and reverted recovery noise, deeper message passing, direct-variable graph
  edges, softer endpoints, sharper trace risk, low-t redistribution, and nonlinear
  task-token fusion. No failed module remains in the active model.
- Started the GT-free scaling phase. Audited the formal RLFM trainer and selected
  two in-framework changes: a cacheable DeepSets task token inside GraphVelocity,
  and exact task microbatch gradient accumulation. No second network is introduced.
- Implemented the all-point DeepSets task token and cached it across RK2 time steps.
  Implemented task microbatch accumulation; full-batch and microbatch AdamW updates
  match numerically. Focused suite passes 19/19.
- Built the 1996-task, 64-candidate cache in about two minutes and profiled the new
  trainer. Profile failed at 1.876 s p95, and candidate high-R2 support is only 9.87%.
  Formal RLFM training was correctly not started.
- Added a GT-free structured 128-graph grammar bank, reduced probes/sources to 4,
  and passed cost profile at 0.762--0.780 s p95. Candidate support rose to 16.33%.
- Completed formal 1996-train/200-unseen RLFM. Optimization converged to relative
  Fisher loss 0.283, but generation failed: learned success 1.0% versus prior 5.5%.
  Per-variable diagnostics identify loss of variable identity in the pooled task token.
- Implemented variable-specific task tokens and verified point permutation invariance,
  variable permutation equivariance, cached-context equality, and microbatch equality.
  Focused suite passes 21/21. The 512/100 RLFM gate still underperforms prior, so full
  retraining was not launched.
- Added DSR-style grouped top-25% weights to the same trace-coherent Fisher FM loss:
  non-top samples receive exactly zero weight and top ties use a deterministic uniform
  fallback. Added regression coverage; the focused suite reached 22/22.
- Completed `rlfm_variable_tokens_risk_512`. It failed decisively: learned/prior
  success is 1%/6%, learned/prior mean best fitted R2 is 0.133/0.174, and the
  correct-condition advantage over shuffled is only 0.0066. No 1996-task risk run
  was launched.
- Inspected all 800 generated samples. There are 799 unique expressions, so this is
  not collapse to a small expression set. Root probabilities sharpen while complete
  reward-best ancestry stays near random; multi-variable routing and absent high-R2
  candidate support are the active failure mechanisms.
- Started the package-boundary cleanup requested after the failed risk gate. Import
  audit confirms that the repository still contains multiple abandoned construction
  systems and a generic trainer that dispatches both the RLFM baseline and research
  mainline. The cleanup will preserve external baseline reproduction plus shared
  `sr`, data, evaluation, and utility code.
- Completed the cleanup: `semflow_sr` now contains only `graph_flow`, `sr`, `data`,
  `eval`, and `utils`. Migrated shared symbolic metrics out of edge-flow and removed
  the register dependency from synthetic generation before deleting old packages,
  scripts, configurations, and tests.
- Split objectives and entries into `graph_flow/baselines/rlfm.py` with
  `scripts/train_graph_rlfm.py`, and `graph_flow/mainline/semantic_annealing.py` with
  `scripts/train_graph_mainline.py`. Updated package and agent documentation.
- Implemented train-only compiled-GT warm-start plus full-bank complete-DAG reward
  posterior sampling with fresh sources. Initial focused/static suite passes 28 tests.
- Full retained suite passes 65 tests after cleanup. The 512-task profile reports
  83.4% compilable bootstrap coverage and p95 2.10 s under a saturated GPU0.
- Ran the 128/32 gate on GPU2. Clean profile p95 is 0.447 s and ten training epochs
  take 46.9 s, but final unseen performance is below grammar prior. Scheduled one
  warm-start-boundary evaluation to determine whether reward-posterior training erased
  useful conditional structure or the bootstrap field never generalized.
- Warm-start-only evaluation also failed. Added a bounded 32-task train free-rollout
  diagnostic to every formal baseline run. The 512/100 configuration now uses ten
  warm-start plus ten reward-posterior epochs; this is the first run able to separate
  fitting capacity from unseen-task generalization.
- Completed the 512/100 run in 357 s training with p95 0.325 s/update. It modestly
  improves mean R2 and condition gap but fails the R2>0.95 gate and even the seen-task
  realization diagnostic. Started the final necessary isolation: ten warm-start-only
  epochs on the same 512/100 split.
- Warm-start-only 512/100 succeeds relative to all previous RLFM variants: 21% unseen
  tasks exceed R2 0.95, mean best R2 is 0.356, prior is 6%/0.174, and shuffled is
  10%/0.251. Implemented strict reward-support filtering and started a five-epoch
  refinement from this checkpoint with no GT replay.
- Supported-only reward refinement failed by catastrophic forgetting (2% unseen
  success). Started a final two-epoch expert-replay refinement: the posterior retains
  train-only GT demonstrations while adding discovered R2>0.95 complete DAGs. This is
  the last RLFM baseline gate; further fixes would cross into the residual-field
  research mainline rather than remain a faithful single-network baseline.
- Expert replay refinement passes the relative baseline gate at 20% success and mean
  R2 0.387, but sample structure remains too shallow and multi-variable performance
  is weak. Updated the sole canonical RLFM config to 1996 available train / 200 unseen
  and launched it as the final data-scale test before closing the baseline branch.
- Completed the canonical 1996/200 run. Training takes 994 s, profile p95 is 0.753 s,
  and final relative Fisher loss is 0.171. Unseen success is 30%, prior is 5.5%,
  shuffled is 10%, and mean best R2 is 0.458/0.147/0.214 respectively.
- Consolidated results so only the canonical run remains at the RLFM result root;
  rejected and mechanism-diagnostic runs now live under `rlfm/diagnostics`. Removed
  noncanonical baseline configs and retained one self-contained `graph_rlfm.yaml`.
- Final verification: compileall succeeds, the retained suite passes 65/65, both
  separate CLIs load, stale historical-package import audit is empty, diff whitespace
  checks pass, and no graph training process remains.
- Final retained suite passes 65 tests; both separate CLIs import, and a CPU profile
  smoke confirms the semantic-annealing mainline remains runnable after cleanup.
- Added the nested 5/7/9-layer universal SRBench graph with 1--9 variables, inverse
  trig primitives, four binary-only coefficient slots, state migration, and one
  shared packed GNN. The formal representation gate now passes 133/133 parsing,
  133/133 structural compilation, 133/133 exact-coefficient oracle evaluation, and
  133/133 deterministic 48-step coefficient refinement.
- Replaced edge-count-biased grammar probabilities with category-mass balancing.
  On the same 64 unseen mixed-variable tasks and K=32 candidates, R2>0.95 support
  rises from 14.06% to 35.94%, passing the required 30% support gate without a
  model or loss change.
- Implemented complete-choice Monte-Carlo semantic residuals, leave-one-out score
  gradients, the residual critic, rank-one mobility, Fisher-consistent potential
  gradients, weak-Poisson density training, and the K=16 RBF-Galerkin IPS check.
- Implemented the GT-reference endpoint-tilt route with zero-initialized lightweight
  increments, ESS-controlled endpoint weights, low-time collision diagnostics,
  deterministic source-key systematic fallback, and head promotion/rejection.
- Budget escalation now migrates the same terminal state compact -> standard ->
  full. SRBench evaluation streams one task at a time; task encoding, reward fitting,
  and final full-data coefficient refinement use separate bounded data paths.
- Both routes complete end-to-end CPU closure smokes. The full retained suite passes
  86 tests. Formal GPU budget profiling is waiting for an unoccupied 3090.
- Generated the complete 5000/500/500, 1--9-variable, depth-6 dataset atomically.
  Removed global SymPy simplification and serialize the protected operator AST
  directly; all 6000 tasks load and the sampled parse audit passes.
- On the harder full-scale data, K=32 grammar support is 21.88%; increasing only the
  offline support diagnostic to K=64 raises it to 37.5%, with 97.9% validity, zero
  constant expressions, and 58.3/64 mean unique expressions. Training residual K
  remains 8; the larger pool is a support-ceiling/test exploration diagnostic.
- Reduced internal-coefficient prior mass from 0.10 to 0.02 while preserving full
  support. In a batch=4, particles=4 CPU probe, residual estimation falls from
  1.20/1.43/1.64 s to 0.66/0.72/0.84 s for compact/standard/full.
- Fixed a split-leakage defect in the generated 5000/500/500 corpus: the first
  version contained 105 exact train/test formula duplicates. Generation now keeps
  one global protected-AST set, yielding 6000/6000 unique formulas and zero overlap.
- On the leakage-free harder split, nested support scans at K=64/128/512 fail;
  nine cached independent K=64 restarts (K=576 total) reach 32.81% support and pass
  the 30% gate. This is a one-time offline ceiling cache; training remains K=8.
- The first formal GPU profile correctly rejected batch=4 tasks: p95 was
  1.307/1.511/2.060 s. Vectorized row-score accumulation, shared-task hard-choice
  execution, coefficient-mass control, and task microbatch 2 reduce the CPU cost
  probe enough for a second formal GPU profile; no training ran after rejection.
- Started test-time adaptation requested by the user. Chosen boundary: no new model,
  no GT, no route IDs, and no persistent parameter update. Only the current task's
  encoded condition tensors are optimized for a small number of reward-guided FM
  steps, after which the same frozen GraphVelocity performs rollout.
- The first field-head gate attempt failed before optimization because the evaluator's
  outer `no_grad` context suppressed its backward graph. Added an explicit local
  `enable_grad` boundary and a regression test that calls adaptation under `no_grad`.
- Completed four adaptation gates and retained only the best bounded token variant.
  It improves mean best R2 by 0.092 without reducing success, while full-head and
  terminal variants add cost without exact successes and have been deleted.
- Added base/adapted expressions and R2, task-level acceptance diagnostics, candidate
  reward ceiling, token shifts, and adaptation runtime to the result schema. Full
  retained suite now passes 66 tests; no 200-task adapted run was launched.
- User clarified that test-time adaptation may also update the velocity network.
  Started a bounded implementation that clones one field per task, fine-tunes the
  shared task-conditional field rather than per-particle routes, and never writes
  the adapted parameters back to the global checkpoint.
- Implemented `velocity` adaptation scope. It jointly optimizes a task-local model
  copy and free task/variable condition tokens against complete-DAG Fisher bridges,
  with a functional anchor to the amortized field. Added a regression proving the
  global checkpoint is bytewise unchanged; full suite passes 67/67.
- The equal 20-task gate did not improve exact success: base/adapted success is
  35%/35%, mean best R2 is 0.512/0.538, accepted adaptation is 5/20, and adaptation
  costs 0.77 seconds/task. Retained the capability as optional, but token-only
  adaptation remains the empirically better default (mean best R2 0.604).
- Tooling note: the shell has no unqualified `python`; diagnostics were rerun with
  `/home/ywj/miniconda3/envs/semflow/bin/python` successfully.
- Repaired test-time field adaptation end to end: fixed one complete-DAG/source
  coupling, anchored inactive corrections to the amortized field, packed all RK2
  time queries into every update, added exact active-row rollout stopping, and
  selected the shortest graph fiber inside the R2>=0.95 support.
- Added GT-free K=32 frozen-flow proposals while keeping the reported population at
  K=8. Only unresolved tasks with a qualified target run field adaptation. Added
  proposed populations, target edge trajectories, step/match diagnostics, proposal
  timing, and adapted inactive drift to results.
- Final 200-task result: 30% amortized to 46% adapted success, mean best fitted R2
  0.459 to 0.542, validity 93.1% to 93.9%, and inactive drift 2.28 to 2.02. Proposal
  plus adaptation costs 1.26 seconds/task on a shared GPU. Forty unsolved tasks have
  qualified support; 32 are solved and eight remain realization failures.
- Full retained suite passes 70/70, compileall and diff whitespace checks pass, and
  no SemanticFlowSR training process remains.
- Warm-start-only 512/100 passes a useful baseline threshold: 21% unseen success and
  mean best R2 0.356, both well above prior. Added an efficient continuation config
  that initializes from this checkpoint and samples the reward posterior over the
  union of random complete DAGs and the train-only expert DAG.
- Fixed-bank expert replay completed but retained only 7% success. Implemented a
  one-shot on-policy collector over the warm-start field, with batched task/particle
  rollout, complete-DAG deduplication, reward diagnostics, and fresh-source posterior
  training. This is the faithful RLFM baseline gate.

## 2026-07-15 small-data algorithm closure

- Replaced dataset-size-dependent reference epochs with an exact optimizer-step
  budget and added an optional deterministic source bank.
- Simplified endpoint correction to complete-DAG reward support, fresh-source sharp
  endpoints, inactive source preservation, and residual Fisher FM. Removed noisy
  K=4 semantic-gradient metric from the active correction path.
- Added exact-success promotion: a correction cannot be retained for merely making
  negative fitted R2 values less negative.
- Passed the compact seen feasibility gate at 7/8 and established a positive but
  modest 128/16 condition-generalization result above prior and shuffled controls.
- Rejected and reverted layer staging. Rejected shared global reward correction and
  mixed-budget continuation. Defaults now keep the conditional reference and disable
  global tilt until a held-out success-rate gate is passed.
## 2026-07-15 conditional-completion semantic geometry

- Started the requested three-gate experiment sequence: exact small graph,
  deterministic deep target, then unseen-task local adaptation.
- Scope is restricted to `graph_flow/mainline`, focused tests, and a dedicated
  diagnostics result directory. Existing baseline results and unrelated dirty
  worktree changes remain untouched.
- The first implementation target is a shared-context conditional-completion
  estimator for complete hard graphs, with raw score and coherent-path ridge kept
  as explicit controls rather than silently replacing the active method.
- Implemented `ConditionalCompletionEstimate` and the endpoint-only shared-context
  estimator. Added exact inactive-row handling, active-row entropy selection, and
  a complete-path compatible-gradient control.
- Added focused regression tests; `tests/test_graph_mainline.py` passes 18/18.
- Ran `scripts/diagnose_conditional_semantic_geometry.py`. Exact and deterministic
  deep-target gates both pass; formal result is at
  `results/graph_flow/mainline/diagnostics/semantic_geometry/conditional_completion_gate_20260715/summary.json`.
- Next: compare task-local endpoint adaptation using the frozen reference under
  no update, raw score, and conditional completion. Do not train a global field
  until this gate shows actual unseen-task reward improvement.
- First support-gated field smoke stopped before training because a local list
  shadowed the scalar `baseline_best` argument. Removed the shadowing variable;
  no experiment result was produced by that failed invocation.
- Completed the 8-task endpoint-only gate. Conditional completion improves expected
  residual and high-R2 population mass but not best-of-particle solve rate; the
  field stage had no eligible unsolved task with R2>0.95 probe support.
- Ran a targeted higher-support diagnostic on test task 7. The probe found R2=0.9852
  support, but the trained correction did not realize it in free rollout despite
  low bridge loss. Added the missing unsupported-particle zero-correction anchor
  and scheduled an identical rerun before any other change.
- The first full-field task adaptation invocation reached training but reused one
  differentiable cached task encoding across optimizer steps, causing PyTorch's
  expected "backward through graph a second time" error. Correction-only mode may
  cache its frozen encoding; full-field mode now recomputes it each update.
- Added coherent complete-DAG coordinate exploration. It starts from multiple sampled
  graph contexts and applies sequential root/active-ancestry action changes while
  retaining one executable choice vector; no block marginals or source matching are
  formed. Focused mainline tests pass 21/21.
- Lightweight correction remained unable to realize the supported task even after
  source-local high-reward modes were broadcast to all source particles. Switched
  only algorithm-one diagnostic to full task-specific field fine-tuning.
- Full-field targeted gate passed on task 7 (best R2 0.8178 -> 0.9721). The formal
  8-task gate passed with solve rate 25% -> 37.5%. Result:
  `results/graph_flow/mainline/diagnostics/semantic_geometry/task_local_full_field_gate8_20260715/summary.json`.
- First attempt to load the strong 2000-task RLFM reference stopped before rollout:
  the checkpoint predates asin/acos and has a 15-row operator embedding, while the
  current universal graph has 17 rows. Added explicit common-row migration; all
  other tensor shape mismatches remain hard errors.
- Larger runs remain closed. Next implementation must amortize conditional completion
  and semantic secants, then retest algorithm two's lightweight residual realization.
- Cleaned `results/` under an explicit preserve list. External baselines, canonical
  paper benchmark data and every RLFM baseline result remain intact. Mainline retains
  only representation, current reference, exact semantic geometry, algorithm-one
  formal 8-task result and algorithm-two formal 8-task result.
- Replaced the failed frozen-feature scalar correction for test-time algorithm two
  with `TaskLocalEdgeResidual`: a four-basis continuous per-edge Fisher residual.
  Added packed eight-time RK2 collocation and deterministic nearest-mode propagation
  from the task's discovered high-reward complete DAGs.
- Added 32 extra GT-free on-policy proposal particles, isolated from the fixed K=8
  reported population and from residual-gradient estimation. Conditional completion
  uses only local q samples; proposals only expand complete-DAG support.
- Formal algorithm-two gate passed in 250.1 seconds: 8-task solve rate 25% -> 50%,
  mean best fitted R2 0.5780 -> 0.7302. Each of the two supported unsolved tasks is
  realized; unsupported tasks are not modified. Result:
  `results/graph_flow/mainline/diagnostics/semantic_geometry/algorithm2_edge_residual_gate8_20260715/summary.json`.
- Added the true multi-task iterative endpoint-tilt entrypoint and configuration:
  `scripts/train_iterative_endpoint_tilt.py` and
  `configs/train/graph_iterative_endpoint_tilt.yaml`.
- Rejected the initial full residual GNN after a 32/8 run showed unchanged hard
  rollouts. Replaced it with a lightweight score head on frozen reference features.
- Fixed the stage-k residual target to exclude the head under optimization. Added
  selected-edge movement, inactive loss, correction/reference norm and complete
  hard-graph change diagnostics.
- Started the corrected 512-train/100-unseen single-stage run. Evaluation is GT-free;
  GT appears only in the pretrained reference and configured train-only replay.
- Completed stage one at 32% unseen K=8 success and mean best fitted R2 0.410;
  formal result: `results/graph_flow/mainline/endpoint_tilt_iterative/iterative_endpoint_tilt_512_shared_head_fixed/summary.json`.
- Added checkpoint resume and completed stage two at 34% success / 0.430 mean best
  fitted R2; formal result: `results/graph_flow/mainline/endpoint_tilt_iterative/iterative_endpoint_tilt_512_stage2/summary.json`.
- Added GT-free task-specific adaptation with fixed source particles, complete-DAG
  endpoint sampling, an R2>0.95 support gate and a task-local edge/time residual.
  The bounded K=16 gate finds no new acceptable support and correctly applies zero
  updates. Result: `results/graph_flow/mainline/endpoint_tilt_task_adaptation/endpoint_tilt_stage2_support095_adaptation_gate20/summary.json`.
- Removed interrupted/obsolete endpoint-tilt diagnostic result directories; retained
  only the two formal amortized stages and final bounded adaptation gate. External
  and RLFM baseline results were not touched.
- Full repository regression passes: 93 tests.
- Completed K=16 evaluation of the official stage-two field: 43% unseen solve rate,
  mean best fitted R2 0.548, shuffled 34% / 0.468. Result:
  `results/graph_flow/mainline/endpoint_tilt_iterative/iterative_endpoint_tilt_512_stage2_eval_k16/summary.json`.
- Ran a GT-replay-free third temperature stage. It reaches 36% correct-condition
  success but 28% shuffled success and is rejected as shallow unconditional cooling.
  Added `CONDITION_GATE_REJECTION.json`; the official checkpoint remains stage two.
- Added a condition-gap preservation term to future stage promotion. Full regression
  still passes 93/93 after the gate change.
- Replaced the endpoint-target surrogate with standalone Fisher ETM/ITM modules,
  scripts and configs. Added exact target/loss/risk-reward tests.
- Corrected the stochastic interpolant to use independent source and endpoint draws.
- Corrected the terminal random variable to a sampled complete graph atom rather
  than an undifferentiated soft probability state.
- Completed the 512-task atom-risk ITM gate. Mean best R2 rises before promotion but
  solve rate stays 34%, so the shared head is rejected.
- Completed two-stage per-task atom-risk ITM on 20 unseen tasks: sampled solve rate
  25% -> 35%, hard solve rate 30% -> 35%. Formal result:
  `results/graph_flow/mainline/tilt_matching_adaptation/fisher_itm_atom_risk_task_gate20/summary.json`.
- Running the same total task tilt with four h=0.25 stages to separate annealing
  discretization error from endpoint-support failure.
- Four-stage task ITM completed: sampled success remains 35%, mean best R2 0.568,
  below two-stage h=0.5 (35% / 0.592). The official task adaptation diagnostic is
  the two-stage atom result; the four-stage run is retained as a step-size control.
- Started the reward-clocked response revision requested from `docs/draft`.
  Confirmed that current task adaptation is from-scratch per-edge fitting rather
  than a pretrained cross-task response.  Next code changes will add a shared
  endpoint-set encoder/response field, closed-form reward-clocked Fisher training
  pairs, and bounded coherent complete-DAG exploration.
- Cache identity audit found that `_load_or_build_caches` used the task's list
  index as its filename.  Offset/sliced evaluation could therefore load another
  task's cache.  The first patch had a missing boolean conjunction and failed
  compile once; it was immediately corrected.  Cache paths now use a stable task
  name hash and legacy cache reuse requires exact task/data identity.
- The first edge-trajectory-enabled adaptation run stopped after task zero with
  `NameError: before_endpoint`; the rollout tensor was locally named `endpoint`.
  Fixed the diagnostic-only variable reference and reran after focused tests.
- A combined multi-file `apply_patch` hunk for reducing response-scale trials was
  malformed and rejected before changing files.  Reissued it as a valid patch;
  no code state was partially modified.
- The first effect-reaction smoke stopped during reference rollout because
  `_load_endpoint_field` moved the reference trunk to GPU before creating its
  stored correction heads, leaving those heads on CPU.  Correction heads are now
  explicitly moved to the requested device when restored.
- A first combined patch for iterative effect-reaction evaluation was malformed
  and rejected before modification.  Reapplied the module and configuration
  changes as separate valid patches.
- Replaced the active algorithm-one config/dispatcher with `effect_reaction`.
  Added the task-independent effect encoder, empirical Fisher score projection,
  leave-one-out projected Tilt Matching target, shared low-rank tangent basis,
  and three-round GT-free endpoint adaptation.  The old density-bridge code stays
  disconnected for historical diagnostics.
- Formal 32/8 feasibility result is stored at
  `results/graph_flow/mainline/effect_reaction/effect_reaction_32_gate/`.
  Iterative eval: success 0 -> 12.5%, mean best R2 0.2940 -> 0.3081; one task reaches
  R2 0.9656.  Full retained suite passes 106 tests.
- Split effect-reaction training into a validated y-free effect phase and a frozen
  geometry lift phase. The 32-task representation gate passes.
- Rejected the finite-difference lift after `J_phi U` stayed near zero. Implemented
  Moore--Penrose horizontal-lift teachers and finite tilted-effect displacement.
  A 16-task analytic-lift gate is running before repeating 32/8.
- Added soft-root-ancestry layer pooling and leave-one-out source-key response
  training.  Normalising the arbitrary effect-coordinate scale yields 25% unseen
  success on the 16/4 gate and a new R2=0.9656 complete expression.
- Started the unchanged normalized-response algorithm on 32 train / 8 unseen.
- Full focused mainline suite passes 39 tests; the prior full suite passed 107.
- 32/8 normalized response completed at 25% success / 0.334 mean best R2; two
  supported tasks reached 0.9996 and 1.0.  A closed-form latent coefficient adapter
  was evaluated GT-free and rejected (12.5%).
- Root-curve and naive reachability-in-basis variants were tested as structural
  diagnostics and are not active; they did not robustly improve complete-route
  generation.  Keep ancestry pooling in the effect chart, but do not suppress
  candidate edges merely because their current reachability is low.
- Completed 32/8 coherent-completion gate: 25% success, mean best R2 0.367, explored
  support 25%.  A root-source fingerprint basis diagnostic did not change the gate.
- No effect-reaction training process remains running.  The next algorithm decision
  must address how to learn a state-dependent distributional response operator;
  more probes, hidden features, or generic epochs are not justified by these gates.
- Implemented the attachment's Fisher projected task coefficient and complete
  covariance response operator, plus active-edge probability/rank/joint-match
  diagnostics and best-adaptation-round retention.
- Added a bounded GT-free task adapter initialized from the pretrained response;
  reference, effect encoder and graph geometry remain frozen.
- Added candidate action curve shapes and reachability to the reaction basis.  The
  retained result is
  `results/graph_flow/mainline/effect_reaction/effect_reaction_16_candidate_consequence/`:
  25% success and mean best fitted R2 0.5235 on 4 unseen tasks.
- Rejected hybrid effects, nearest-single-route adaptation, hand-written root
  consequence propagation and the 32/8 scale-up.  Full regression passes 109/109.
- Began the approved strong-reference + RLFM + semantic-preconditioner consolidation.
  Baseline anchors: clean benchmark 101 files, canonical RLFM 167, legacy RLFM 28,
  RLFM feasibility 14.  No baseline files may change during cleanup.
- Audited the promoted stage-two checkpoint schema.  It contains a reference trunk
  plus frozen correction heads and depends on the GT-warm reference artifact; the
  new reference loader must preserve this composition before old code is deleted.
- Added the first clean mainline modules: `reference.py`,
  `endpoint_population.py`, `semantic_advantage.py`, and
  `preconditioned_tilt.py`.  The reference module retains explicit GT-reference
  training and complete-DAG RLFM refinement entry functions while exposing a
  GT-free public field at inference.
- Compiled the four new modules and ran a direct sphere-geometry smoke in the
  `semflow` environment.  The low-rank-plus-identity preconditioner returned a
  non-negative Fisher quadratic form and the rank-4-style task adapter is exactly
  zero at initialization.  The system shell has no `python` alias, so all further
  verification uses `/home/ywj/miniconda3/envs/semflow/bin/python`.
- Added the staged `mainline/pipeline.py`, the sole staged CLI, and
  `configs/train/graph_mainline.yaml`.  Stages are now `reference`, `rlfm`,
  `reaction`, and `eval`; the reference stage remains an explicit GT-reference
  trainer while reaction/eval load only the frozen public conditional field.
- Replaced the legacy mainline unit-test surface with focused graph, support-gate,
  tangent, PSD, zero-init adapter, and GT-reference-interface tests.  Removed the
  obsolete Poisson tests from the shared reference suite.  Focused verification:
  38 tests passed in 3.94 seconds.
- Promoted the accepted stage-two field to
  `results/graph_flow/reference/conditional_rlfm_stage2/` with SHA256
  `7e15678d660c48c076ed4041b42ae94b867bceedb3c8e5d565bd1a20deb2750c`,
  and moved the retained 16x4 diagnostic under the new canonical mainline root.
  Deleted the other 218 MB of obsolete mainline result variants.  Protected
  baseline trees retained exactly the same file counts, byte counts and cleanup
  snapshot digests.
- Deleted the disconnected density/Poisson, endpoint-tilt, reward-clock,
  standalone Tilt Matching, effect-reaction and old semantic-residual modules,
  along with their scripts/configs/tests.  Removed the obsolete `GraphPotential`
  API; graph flow now exposes the conditional simplex-edge velocity only.
- Fixed reaction/reference graph compatibility: reaction now reads its graph and
  model configuration from the frozen reference checkpoint rather than silently
  applying a five-layer checkpoint to a universal compact graph.
- Added bounded GT-free rank-4 task adaptation.  It updates only a fresh task-local
  PSD adapter from real high-reward endpoint support and accepts the adapted field
  only on a measured fitted-R2 improvement; shared reference, critic and
  preconditioner remain frozen.
- Full retained regression passes: 77 tests in 8.22 seconds.  A one-task CPU
  pipeline profile completed in 0.152 seconds and correctly rejected reaction
  training because the on-policy population had no R2>0.95 support.
- Passed the strict known-support semantic-preconditioner gate on `square(x0)` with
  four distinct sources.  The deployed critic-to-PSD reaction reaches relative
  Fisher loss 0.219, mean active velocity cosine 0.865, raises every target active
  probability, and preserves a 4/4 complete argmax hit.  This validates local
  reaction coherence but deliberately does not claim unseen-task support coverage.
- Verified the retained GT-reference entry through the real staged CLI on CPU with
  one task.  The train-only bootstrap compiled at fitted R2 0.999998 and the
  complete-bridge profile step took 0.086 seconds.  The temporary profile result
  was removed after verification.
- Final regression passes 77/77 in 7.39 seconds.  Final cleanup dry-run reports no
  remaining obsolete mainline result directories, and all four protected baseline
  snapshots remain byte-for-byte unchanged.
- Corrected the task-adapter geometry from an unconstrained additive low-rank
  update to `W W^T-lambda I`, so shared plus local adaptation is exactly
  `U U^T+W W^T` and remains PSD.  The adapter is still exactly zero at
  initialization with non-zero first-order trainability.  The strengthened PSD
  regression and full suite pass 77/77 in 8.28 seconds.
- Added a complete-DAG reference support audit with correct/shuffled conditions
  and per-sample expressions.  On the promoted reference, 16 train tasks have
  only 37.5% support tasks and 8.2% population success; 4 unseen tasks have 25%
  support and 1.6% population success.  The correct-vs-shuffled best-R2 gap is
  0.103 on train and 0.0 on unseen, while shallow expressions are about 86% of
  train samples.  Reaction training is blocked by support/conditioning, not by
  reaction loss.
- Found and fixed a compiler-level family bug: variant search rotated duplicate
  nodes but not legal layer placements, so many apparent GT families were
  actually one route.  Layer-rotated compilation now yields multiple
  choice-distinct, semantically exact fibers; 40 focused tests pass.
- Added deterministic source-fingerprint family assignment.  A repeated source
  receives the same complete trace fiber, while a source bank covers multiple
  fibers without exposing a route ID.  A single complex-task 16-source FM gate
  reduced relative loss from 1.0 to 0.177 at its best checkpoints and reached
  6/16 exact free rollouts (37.5%), proving the graph/bridge can realize the
  family but that multi-task conditional basin selection remains unresolved.
- Removed all temporary family-reference training outputs after diagnosis; only
  canonical gate diagnostics remain.
- Fixed-step integration diagnostics on the same single-task trained field gave
  success 0/8 at ODE steps 4, 8, 16 and 32 (best R2 only 0.358, 0.358, 0.532,
  0.532).  Increasing RK2 resolution therefore does not solve the family/basin
  error; another ODE-step tuning loop is not justified.
- Diagnosed the first source-family assignment as a hidden high-frequency route
  hash.  Replacing it with a smooth source fingerprint made the same complex
  single-task gate reach 8/8 exact rollouts at 201 steps (when the narrow source
  bank fell into one smooth basin), confirming the previous failure was caused by
  discontinuous coupling rather than an impossible graph.  The fingerprint is
  now computed from a few stable simplex-row positions and stretched smoothly to
  expose multiple basins; family coverage is being rechecked before promotion.
- The first smooth map collapsed a narrow 8-source bank into one basin and gave
  8/8 exact rollouts, which is a useful realizability proof but not a diversity
  gate.  The production map now uses several stable row-position summaries and
  a bounded smooth stretch; its multi-basin histogram still needs validation.
- Full regression after family/coupling changes passes 80/80 in 22.53 seconds.
- Passed the strict two-basin complete-family gate on the complex task
  `sin(exp(cos(x3)))`: two choice-distinct full traces, source basin counts 5/11,
  overall free-rollout success 15/16 (93.75%), with basin success 1.0 and
  0.909.  The sole failure is a local deep subtraction deviation, not basin
  averaging or shallow-expression collapse.  Production source coupling now
  uses the same smooth first-construction-row coordinate.
- 2026-07-16 latest: reference-only investigation remains active and reaction is
  blocked. Shared source bank, state token, direct task conditioning, small edge
  initialization and source-time mass are implemented; focused suite passes 42.
  Single-task complete-family FM is feasible (8/8 after 200 updates). Multi-task
  reference reaches 33% seen success on 8 tasks and 12.5% train/test on 32/8;
  condition shuffle is now clearly worse, but full-trace R2 is unacceptable.
  Do not start reaction or medium until a joint consequence formulation passes.

## 2026-07-16 historical-line correction

- Audited retained checkpoints, summaries, provenance, current YAML and staged
  loaders before making further model changes.
- Confirmed the accepted conditional RLFM stage-two checkpoint is intact and is
  still the configured reaction reference. It materially outperforms the later
  from-scratch universal-graph family reference.
- Reclassified `conditional_reference_32x8_t0_mass_v20` as a failed graph/reference
  migration diagnostic, not the current mainline reference and not evidence against
  reward tilt or reaction.
- The next continuation must resume from the promoted stage-two field and its
  reward/adaptation line. Universal-graph work is a separately gated migration;
  it must not reset the accepted reference or block reaction feasibility testing.
- Started implementation of the corrected continuation: restore the historical
  reference training lineage and run reaction from the promoted stage-two anchor.
- Restored correction-head training with zero-initialized increments, fixed
  complete-DAG pairs, microbatch optimization and promotion gates for reward,
  condition gap, validity and constant collapse. A 32/8 diagnostic correctly
  rejected both unsupported stages instead of overwriting the strong anchor.
- Ran the first reaction profile and 8-step gate from the promoted checkpoint SHA.
  Exact-teacher loss fell from about 16.6 to 2.0, but sampled support failure was
  78%; this is now the active reward-support/reaction problem.
- Eval initially failed because CLI `--run-tag` updated `eval_stage` rather than
  the reaction checkpoint directory. Fixed the routing before rerunning eval.
- Added `configs/train/graph_strong_reference.yaml` for the restored 512/100
  lineage, keeping the original GT-reference entry separate.  The new refinement
  code uses zero-initialized correction heads, fixed complete-DAG pairs,
  source-preserving endpoint interpolation, microbatch optimization, and stage
  promotion guards.
- The 32/8 restoration diagnostic ran 445.9s.  The initial warm field had 0/8 on
  this fixed subset; both correction stages were rejected because they did not
  improve mean R2 and/or condition gap.  This is a valid rejection, not a reason
  to replace the accepted 512/100 anchor.
- Reaction profile from the accepted SHA is about 18.6s/step.  An 8-step reaction
  gate reduced exact-teacher loss from 16.6 to about 2.0, but the raw support
  failure was 78%.  Ungated reaction degraded a 4-task evaluation; a new
  evaluation-time support gate leaves unsupported tasks on the frozen reference.
  After gating, the same 4-task result is exactly the frozen reference (25%
  success, mean best R2 0.384), so the reaction no longer harms bad-only tasks but
  has not yet demonstrated a gain.
- Replaced per-step stochastic support search with a fixed stage support pool:
  16 train tasks yielded 5 supported tasks (31.25%), and reaction step time fell
  to about 12.5s.  The 16-step reaction loss was finite but no unseen-task gain
  appeared on the 4-task subset.
- Passed support candidates into task-local adaptation and packed all RK2
  collocation times into every adapter update.  The first adaptation diagnostic
  correctly rejected a harmful update (solved task 0.9996 -> 0.348) and exposed
  that solved tasks must be skipped.  Added `skip_solved` and frozen-reference
  fallback for rejected/unsupported tasks.
- Full regression after restoration and support gating passes 83 tests.  Do not
  launch a 64-step reaction run until the 100-task support pool is used; the next
  diagnostic is to measure reaction gain only on tasks with genuine K=16 support.
- Completed the 100-train/20-unseen reaction gate from the accepted stage-two
  field.  The fixed support pool contains 38/100 train tasks.  After eight reaction
  updates, exact-teacher loss is about 0.36, but frozen and reaction eval are
  identical at 40% success / 0.4777 mean best fitted R2; shuffled condition is
  20% / 0.3669.  Reaction preserves the condition gap and validity (97.5%) but
  does not improve complete-expression reward.
- Task adaptation on the same 20 tasks made zero accepted attempts: eight tasks
  were already solved and twelve had no K=16 support.  No unsupported update was
  hidden by fallback.  The active issue is support-to-joint-route realization,
  not reference regression or adapter bookkeeping.
# 2026-07-17 status

- [x] Replace default reaction with shared tangent-basis projected reward tilt.
- [x] Add centered reward tilt, closed-form r-dimensional coefficient solve,
  fixed-source multi-round evaluation, and GT-free result logging.
- [x] Fix coefficient-score collection cost with bounded reverse-mode fitting.
- [x] Fix bilinear basis/coefficient collapse using per-graph Fisher-orthonormal
  tangent frames; 18 focused graph-mainline tests pass.
- [x] Run 16-task/16-source/24-step diagnostic. Query cosine reached 0.258 and
  coefficient norm O(1); ESS remained 0.69--0.83.
- [x] Run 4-task/K=8 GT-free adaptation. Acceptance 3/4, best-R2 mean
  0.2715 -> 0.3764, population success unchanged at 3.125%.
- [ ] Do not claim success: unseen source-basin transfer and >0.95 population
  success are still unresolved. Next diagnosis must distinguish response-frame
  coverage from reference support coverage before changing losses again.
- [x] Correct the deterministic-bridge mismatch with source-key finite endpoint
  tilt and re-run K=16 profile/training/eval. Query cosine became positive and
  GT-free adaptation improved mean best R2, but deep-route support remains the
  limiting failure.
- [x] Add `scripts/diagnose_graph_reaction_transfer.py`: K=32 support
  classification, same/cross-source coefficient transfer, fixed-source
  acceptance, and complete active-edge probability/rank/margin trajectories.
- [ ] Run the diagnostic on the current 4 unseen tasks and use its measured
  same/cross gap to decide whether the next edit belongs in the reaction GNN or
  the reference support/exploration path.
- [x] Run K=32 transfer diagnostics: 3/4 first-bank tasks had no high-R2 support;
  the isolated elite was damaged by non-elite-preserving resampling, while its
  argument margin improved. A second independent bank exposed missed support.
- [x] Make source-key tilt elite-preserving and verify the exact best endpoint is
  retained while same/cross population means improve.
- [x] Fix task-local eval RNG so exploration cannot change later tasks' fixed
  evaluation sources; add one bounded second probe bank for no-support tasks.
- [x] Strengthen only the shared reaction basis: full task semantics, five-layer
  backward graph messages, explicit source fingerprint/reachability, and
  minimum tilt-information filtering. Profile is 1.30s mean/step with initial
  query cosine 0.203.
- [x] Finish the identical 16x16 training/eval gate and compare population
  success, route margins and same/cross transfer to the old basis.
- [x] Replace the accidental all-population softmax target with a strict
  complete-DAG `R2>0.95` support gate. Bad-only tasks now produce no reaction
  update. On the four-task fixed gate this exposed a real transfer result:
  `cube(x0)` population success increased from 2/16 to 16/16 before inactive
  control was corrected.
- [x] Fix the finite residual formula. The old code subtracted velocities at
  different bridge states and divided by eta without multiplying eta back at
  deployment. The target is now evaluated at the corrected bridge state as
  `u_eta - v_ref(q_eta,D,t)`. Typical target RMS fell from about 0.18 to 0.05
  and coefficient norms from 10--12 to 2--4.
- [x] Put actual inactive prediction into both the coefficient normal equation
  and query loss. This removed the false all-particle collapse: the cube task
  now improves population success from 2/16 to 3/16 while retaining diverse
  expressions instead of moving unrelated rows with the target route.
- [x] Add two generation-time coefficient channels and a cross-source exact
  bridge diagnostic. On unseen `exp(x2)`, the independent-source active
  residual cosine is about 0.70, but complete route hit remains zero; the
  active RMSE is about 74% of target RMS.
- [x] Test a low-cost downstream semantic consequence feature. It reduced
  cross-source cosine (0.702 -> 0.695) and increased RMSE, so it remains an
  optional diagnostic and is disabled by default. Do not continue adding
  semantic features without a sharper error mechanism.
- [ ] Next algorithmic step: initialize a small task-local correction head from
  the frozen shared reaction and fit it on exact high-reward support bridges.
  This must improve independent-source complete-route realization while keeping
  the shared checkpoint frozen; otherwise the continuous low-rank reaction
  representation is the bottleneck.
# 2026-07-17 full reaction status

- [x] Added `FullReactionField`, full graph message propagation, exact corrected
  bridge residuals, deterministic complete-mode deformation and four independent
  eval banks.
- [x] Added task-local backtracking updates; shared checkpoints and frozen reference
  are never mutated during adaptation.
- [x] Added complete-route normalized inactive control and 26 focused tests.
- [x] Ran 16-task/K=16 profiles and 32-step gates from the accepted reference SHA.
  Step time is about 6.3--6.9s; support rate is 31--38%, so this remains a bounded
  mechanism diagnostic rather than a scalable training configuration.
- [x] Verified a real cube transfer effect (up to 37.5% population success), but the
  residual/inactive gates fail and exp complete-route hit remains zero.
- [ ] Re-run with deterministic exploration seeds and best-feasible checkpoint
  selection. Do not start middle-temperature reference training or medium until
  cross-source cosine, inactive drift and complete-route gates pass together.

# 2026-07-19 dual-baseline launch

- [x] Implemented and smoke-tested `experimental/register_dfm`; formal 1600-task
  run is active in tmux `semflow_register_dfm1600`, logging to
  `logs/graph_flow/register_dfm_1600.log`.
- [x] Implemented and smoke-tested `experimental/latent_rlfm`; formal 1600-task
  run is active in tmux `semflow_latent_rlfm1600`, logging to
  `logs/graph_flow/latent_rlfm_1600.log`.
- [x] Register-DFM formal data audit: 1463/1600 GT programs compile and all 1463
  matched the reward cache, providing 3084 retained reward-weighted modes.
- [x] Latent-RLFM explicitly records GT endpoint supervision versus GT-free
  inference, solver provenance, the auxiliary source key, and flow-over-uniform
  population metrics.
- [ ] Wait for both formal summaries before comparing them to RLFM/reference and
  deciding whether the simplex or discrete lower transport deserves promotion.

# 2026-07-17 Stage-0 implementation status

- [x] Implement ESS-controlled complete-DAG Gibbs laws, minimum base-ESS
  tempering, deterministic inverse-CDF source reparameterization and train-only
  GT family anchors. No matching or block marginals are used.
- [x] Fix the graph-flow determinism bug by replacing CUDA atomic packed sums with
  stable differentiable segment reductions; add bitwise rollout regression test.
- [x] Add partial collection/coverage diagnostics, provisional candidate
  checkpoints, deterministic promotion gate and failed-stage rollback.
- [x] Keep the explicit GT-reference training entry and disable reaction in the
  default config until Stage 0 passes.
- [x] Run the 32-task deterministic gate and two 8-task realization diagnostics.
  Target-law signal is present, but the accepted reference remains shallow and
  no candidate passed support/depth/inactive gates.
- [ ] Replace the current product-bridge realization with a multi-basin conditional
  reference objective that preserves inactive source fibers and does not average
  deep routes. This is now the only active algorithm problem.
- [ ] Only after that gate passes, implement y-free semantic coordinates with rank
  control, independent-source completion-covariance `B_phi` targets, and eval-time
  adaptation restricted to `a_D` plus gain.

# 2026-07-17 reference-line correction

- [x] Verified that the accepted stage-two checkpoint is a legacy five-layer
  graph model, while the latest Stage-0 gates used a universal-compact override.
- [x] Restored the native checkpoint graph as the mainline default and reclassified
  the universal runs as graph-migration diagnostics.
- [x] Kept GT-reference and conditional-RLFM training/loading paths intact.
- [in_progress] Implement the strict frozen-reference covariance reaction using
  the existing 38/100 support-bearing task pool; do not wait for a 70% reference
  coverage gate and do not restore full-head route-teacher adaptation.
- 2026-07-19 distributional geometry core: added a y-blind coherent-DAG RFF kernel-mean encoder, an unbiased leave-one-out score Jacobian in Fisher sphere coordinates, reachable semantic projection, minimum-Fisher horizontal lift, vertical projection, and commutation loss. Exact tiny-graph finite-difference and packed-variable tests pass (8/8).
- Added an explicit offline semantic endpoint-law contract. Solver samples cannot silently stand in for the reference law: the implementation requires importance probabilities or an explicit solver-augmented empirical base and reports ESS/provenance. Focused endpoint-law tests pass (3/3).
- Recorded the corrected semantic-image theory and matched continuous/discrete transport contract in `docs/SEMANTIC_IMAGE_FLOW_TRANSPORT_CONTRACT.md`. The RKHS is now treated as ambient; local chart/reachable projection and CTMC generator pushforward are explicit.
- Added an isolated hard-DAG Discrete Flow Matching backend under `graph_flow/experimental/discrete_flow`. It reuses the canonical `GraphSpec`, implements posterior CE, Eq.24 CTMC probability velocity, safe tau-leaping and semantic generator action. Its focused exact continuity/path tests pass (14/14); the continuous semantic-image geometry/law/chart tests pass (15/15).
- Simplified the paper-facing theory to `docs/SEMANTIC_IMAGE_FLOW_THEORY.md`; the public mainline now exposes only distributional semantics, semantic FM, endpoint law, Fisher realization and reference training. Removed the retired free-basis/PSD/route-reaction pipeline, its trainer/config/tests and 48 superseded result directories after writing a manifest/history summary. Protected baselines and the live Stage-0 run remain intact.
- Ran reachability diagnostics. Online independent MC was rejected despite high apparent reachability because lift cosine was 0.043. Fixed proposal banks and truncated rank improved cross-bank lift cosine to 0.481 but did not pass the stability gate, especially at low time. Continuous full training remains blocked.
- Completed the discrete backend with a shared GraphVelocity task/graph trunk, complete-DAG posterior denoiser, GT-family train-only endpoint law, no-GT test rollout, checkpoint/result writer and CLI/config. End-to-end smoke ran successfully (valid rate 1.0 at three training steps); a 32/8 mechanism gate is running in tmux `semflow_dfm_gate32x8` after filtering tasks without compilable endpoint families.
- 2026-07-19 audited the live formal/reference processes and current semantic-image wiring. Reference epoch 9/20 is running normally; DFM 32/8 completed at 12.5% best-of-8 success. Identified that continuous semantic FM is not yet connected to the public trainer/rollout and that the current Euclidean semantic loss still needs quotient-metric weighting for exact equivalence to Fisher-space horizontal FM.
- A first CPU native-5 semantic-geometry probe over 8 tasks/8 sources returned no captured output after completion (likely too broad for the inline runner). It is not treated as evidence; the next attempt is reduced to 4 tasks/4 sources with explicit progress/error output rather than repeating the same workload.
- Completed reduced native-5 probe and refreshed the fixed-bank small-graph reachability diagnostic. Upper reward-tilt covariance is stable, while horizontal lift stability is low at early time and improves to about 0.66 mean cross-bank cosine at late time. Native reference endpoints are only weakly task-separated and low-quality on the sampled held-out tasks, so no formal semantic-flow run should launch yet.
- First semantic-flow profile failed once because the retained `GraphCandidate` schema has no `variable_dependent` field. Replaced the stale assumption with an explicit variable-occurrence check on the decoded expression before rerunning; no algorithm change was needed.
- 2026-07-19 began replacing the formal continuous semantic mainline.  Added a new plan phase that retires sampled-intermediate execution and the single-target chord trainer, specifies endpoint-anchored denoising semantics, an all-expression reward-temperature law, exact finite coupling, and a no-network cooling gate before amortization.  The live 1600-task Stage-0 reference process remains untouched and healthy.
- Implemented `FunctionalSemanticAnchor`, the y-blind variable-shape `DenoisedSemanticMap`, its state Jacobian, clean-endpoint Fisher-corruption trainer/evaluator, exact empirical temperature weights, maximal-diagonal coupling, and a direct semantic-cooling Fisher-lift gate.  Removed the obsolete single-target `semantic_training.py` entry and replaced public CLI stages with `semantic_map` and `semantic_cooling`.  Focused regression passes 44 tests in 95.57 s; an 8-task/2-epoch CPU mechanism smoke is running.
- Centering the fixed functional anchors exposed the first smoke as a mean-feature false positive: on 6-train/2-unseen tasks the real centered explained fraction is 0.02 and semantic-distance correlation 0.28.  The public gate now uses centered explained fraction, metric preservation, clean/mid corruption accuracy and equivalent-family spread; cooling refuses a failed map checkpoint.  Focused regression is 53/53.  First attempt to launch the 32-task background gate was rejected by the command guard because it included `rm -f`; no process or file was changed, and the relaunch uses a fresh append-only log.
- Launched `semflow_semantic_map_gate32` on CPU (30 compilable tasks, 12 epochs) while Stage-0 reference continues.  A separate anchor-only audit confirms the supervision itself is well posed: effective rank 8.75, exact equivalent-family invariance, and strong cross-task separation.  Epoch 1 of the learned map is still below the centered mean baseline, so the run remains a representation gate rather than a promoted model.
- Unified the lower-transport comparison with the new upper law: the discrete backend now converts the same maximal-diagonal adjacent-temperature coupling into an exact CTMC generator satisfying `p Q = (p_next-p)/h`, and its generator semantic pushforward matches the finite semantic-law derivative.  The continuous branch differs only in Fisher realization.  Combined semantic/discrete tests pass 26/26.
- The first 32-task map run was stopped after four epochs because a structural audit showed the variable encoder discarded raw input mean/scale, although the corpus spans means from -0.89 to 0.84.  Added raw mean and log-scale to each X-variable token.  A second run was stopped after one epoch because it still mixed highly ambiguous low-t corruption before identifying the clean semantic chart.  Implemented the theoretically required one-loss curriculum (clean/mild alignment first, full posterior denoising second) and relaunched `endpoint_semantic_posterior_gate32_aligned`; no reference process was touched.
- At the user's request, stopped `semflow_semantic_map_gate32` before further local adjustment.  The independent long-running Stage-0 reference remains active.  Current review conclusion: the clean endpoint anchor law is well posed, but the learned posterior map is calibrated only under a synthetic endpoint-corruption joint law and has no guarantee on free-reference rollout states; using its Jacobian there risks repeating the same off-bridge covariate shift in semantic coordinates.  The direct cooling stage was correctly blocked and has not been run.
