# Progress

## 2026-07-19

- Read repository agent instructions and the planning-with-files skill.
- Confirmed the current dirty worktree and isolated ownership boundary.
- Started a read-only explorer for semantic endpoint/anchor/evaluation API mapping.
- Began reusable API inspection; no production code changes yet.
- Read the full semantic endpoint-law and functional semantic-anchor implementations
  and recorded their reusable contracts.
- Inspected the existing clean semantic-anchor construction/centering path and
  endpoint-law tests, plus the concurrent discrete-flow branch for non-overlap.
- Inspected semantic cooling mode-bank construction, vectorized clean features,
  current configs, cache loader, and task-token implementation.
- Inspected real supervised/GP/test endpoint JSON schemas and cache directory layout.
- Locked the corrected empirical-bank CFM contract: uniform bank source versus
  independently sampled Gibbs target; no Gaussian source.
- Added isolated latent endpoint-bank primitives, local task encoder/Euclidean
  velocity model, deterministic bank builder, CFM trainer, midpoint rollout,
  nearest-bank evaluation, finite task-token weighted-CFM refinement, and
  isolated checkpoint/summary schemas.
- Added the standalone training/evaluation CLI, full and CPU smoke configs, and
  focused tests for the empirical CFM contract, interpolation, decoding,
  permutation invariance, cache fallback, and gradient-local refinement.
- Started the verification pass and a parallel read-only correctness review.
- Detached evaluation task tokens before local refinement so adaptation gradients
  remain confined to the task-local delta and cannot accumulate on the model.
- Python compilation passed for the package, CLI, and focused tests.
- Focused test suite passed: `6 passed in 7.57s`.
- CPU smoke launch completed in 16.94 seconds with four supported training tasks,
  one supported test task, finite losses, checkpoint/sample/summary outputs, and
  `gt_inference: false`.
- Eval-only checkpoint reload completed successfully in 14.38 seconds and
  reproduced the deterministic one-task smoke evaluation.
- Inspected the smoke checkpoint: schema/algorithm/model/anchor/bank/source-law/
  target-law metadata are present; `gt_inference` is false and the semantic
  anchor is affine- and sign-invariant.
- Scoped `git diff --check` completed without whitespace errors.
- Audit pass added a reward/task-independent uniform transport key and inverse-CDF
  Gibbs sampling, allowing repeated discrete source atoms to branch without any
  Gaussian source while nearest-bank decoding remains latent-only.
- Added requested baseline result paths, optional train/test gplearn solver
  caches, pooled population mean/median R2 and flow-over-uniform deltas.
- Added graph-match, empty-support, strict-improvement, eval-only output,
  provenance/GT-supervision disclosure, source-aligned refinement, and model
  gradient restoration safeguards; checkpoint schema advanced to v2.
- Audit-version compilation passed and the expanded focused suite passed:
  `9 passed in 9.48s`, including inverse-CDF frequency, same-state key
  branching, and pre-cache graph mismatch rejection.
- Revised 4x1 CPU smoke passed in 20.28 seconds with checkpoint v2, 4/4 train
  and 1/1 test support, explicit GT-supervision provenance, pooled population
  metrics, zero no-op acceptance, and `gt_inference: false`.
- Eval-only checkpoint v2 reload passed in 15.84 seconds and wrote separate
  `eval_summary.json`/`eval_samples.jsonl` without replacing training outputs.
- Verified checkpoint metadata and manifest, preserved training summary, scoped
  whitespace hygiene, absence of stale v1/experimental-path references, and
  the final formal launch command.
