# Progress

## 2026-07-26
- Read the user-provided full training/adaptation redesign.
- Started code audit before modifying bank construction.
- Stopped the superseded robust reference and its waiting evaluation scheduler.
- Located existing cached-GP route-mixture code, fresh gplearn restart code, analytic-CEM builder,
  semantic metric, and from-q decoding path.
- Added fresh no-cache GP population proposal generation in `support_search.py`.
- Added reward-free semantic farthest-first selection with an optional analytic-target anchor.
- Static compilation and a small selector sanity check passed.
- Focused analytic/diversity tests passed (3 tests).
- Tiny fresh-GP graph compilation smoke passed in 3.26s: 12 discovered programs,
  6 graph-compatible programs, 12 fibers, and 4 retained candidates. Duplicate
  semantics across distinct fibers confirmed the need for semantic filtering.
- Started a one-task epoch-10 deployment smoke using reduced CEM and GP budgets on CPU;
  the active shell cannot expose CUDA without disturbing the running reference job.
- Added a single-field two-stage training entrypoint and production config:
  `scripts/train_exchange_reference_v2.py` and `configs/train/graph_exchange_reference_v2.yaml`.
- Stage 0 starts from random initialization and retains one checkpoint per epoch.
- Stage 1 reuses the same velocity network, fixes GT+fresh-GP banks once per task, mixes 75% causal
  bridge states with 25% on-policy states, and ramps exact analytic exchange weight to 0.6.
- Added deterministic block-level GT endpoint assignment and continuous GP bank progress logging.
- Archived the successful smoke summary under this plan and removed repeated/failed smoke outputs.
- Stopped PID 1712310 before optimizer training because component-level evidence did not justify a full run.
- Fixed the evaluation contract so Stage-0 baseline and Stage-1 adaptation use the exact same 8 held-out tasks.
- Added relative gates: best-R2 gain >= 0.03, population-mean-R2 gain >= 0.03, and valid-rate drop <= 0.02.
- Started `exchange_gate32` in tmux on GPU 0: 32 train tasks, 8 test tasks, 20 Stage-0 epochs, 400 Stage-1 steps.
- Gate completed in about 71 minutes. `gate_passed=false` and `relative_gate_passed=false`.
- Full training remains disabled; no automatic follow-on process was launched.
- Rechecked the user-proposed regression diagnosis against configs and summaries. The old/new
  reference differences and all decisive metrics match the claim.
- Started the unchanged Stage-1 gate from
  `gt_canonical_causal_stratified_native5_1600_full/reference_flow.pt` in tmux session
  `exchange_oldref_isolation_cuda`, using the CUDA-enabled `semflow` environment.
- Audited the rejection code and all 20 Stage-0 relative-loss values. Rejection would never have
  fired, so a reject-only rerun was removed from the causal plan as an uninformative no-op.
- Found that `load_reference_checkpoint` misclassified the legacy runner's `reference` config
  mapping as weights and silently ignored it under `strict=False`; the true `model` weights were
  never loaded. Fixed the format detection and added a passing regression test.
- Stopped the now-proven random-init old-reference isolation and restarted it after the loader fix
  in tmux session `exchange_oldref_loaderfix`.
- Read the corrected run's first 50-step checkpoint. Directional alignment and bridge loss improve
  substantially over the broken-loader control, while ESS does not move; allowed the 400-step run
  to continue for final per-task R2/validity evidence.
- Moved the known loader-invalidated Stage-1 runs under
  `results/graph_flow/_invalidated/legacy_reference_loader_20260726/` and added an invalidation
  manifest. Direct Stage-0 artifacts were retained because they were evaluated in memory.
- Added checkpoint path/hash, selected weight field, and loaded-key count audit records to future
  on-policy Stage-1 outputs. Loader/epoch-checkpoint focused tests pass (2/2), as do compilation and
  diff checks.
- Corrected old-reference isolation completed. It improved best-R2 mean and produced two successful
  tasks, but failed population-mean and validity gates. Added a verified manual checkpoint audit
  because the run began just before automatic provenance emission was patched in.
- Added a fail-fast guard preventing analytic exchange in `full_field`, because that mode discarded
  the already-computed finite-support edge statistics.
- Added and tested the support-conditioned head input path. Perturbing support statistics now
  changes the simplex velocity; focused checkpoint and geometry tests pass.
- Made route-length normalization explicit and propagated its derivative consistently through
  finite-support covariance, pushforward velocity, and the Stage-1 analytic objective.
- Added weighted/local span, effective-rank, uniform-ESS, and active-only alignment diagnostics.
- Completed A-only and A+B 100-step gates on physical GPU 1. A+B passed all configured gates and
  dominates A-only on ESS, rank, population success, population mean R2, and validity.
- Archived the A-only run, incomplete launches, stale PID/log records, and redundant periodic
  checkpoints. The active v3 directory now contains one promoted gate and one formal run.
- Added `scripts/audit_exchange_reference_workflow.py`; the promoted config passes with legacy
  weight source `model`, 89 loaded parameter keys, and the expected semantic checkpoint.
- Started full1600 Stage-1-only training as PID 1015922 using the retained canonical reference.
  It is building fresh GP-augmented banks before GPU optimization; periodic models will be isolated
  under `checkpoints/`, with only `reference_flow.pt` at the run root.
