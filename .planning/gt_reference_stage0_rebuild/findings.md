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
