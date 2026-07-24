# Findings

## 2026-07-20 Initial Audit

- The full register-DFM configuration compiles 1463/1600 training programs and attaches reward modes to all compiled tasks, but it does not impose an absolute fitted-R2 support threshold.
- The current corruption masks event blocks independently.  In a 120-task diagnostic, 73.85% of corrupted states contained a revealed block after a hidden earlier block, and 28.53% of revealed blocks referenced a register whose producer was hidden.
- The current tau-leap refreshes any eligible masked block independently, so reverse trajectories do not form a causal program prefix.
- The denoiser architecture itself is appropriate for the branch: it reads the current register execution, task condition, block position, operator and argument state, and produces STOP/arity-aware block distributions.
- The Eq. 24 compressed block CTMC rate implementation is algebraically valid; the failure is the state path and update eligibility, not the rate formula.
- A two-step profile showed one-time startup cost around 3.15 seconds and steady optimizer cost around 0.48 seconds, so the branch is computationally viable after the mechanism is repaired.

## 2026-07-20 First Repair

- The former terminal whole-program redraw was a separate route-breaking bug: it discarded every causal prefix produced by tau-leaping.  Terminal completion now reuses the denoiser on the first unresolved block until STOP.
- Reward candidates below the configured absolute fitted-R2 threshold are now excluded before risk weighting; tasks without qualifying candidates remain GT-anchor-only rather than receiving a low-quality pseudo-target.
- The first repaired 32/8 run used only 120 updates, so its zero success is not yet evidence against the causal objective.  It did establish a 1.0 valid endpoint rate after prefix-preserving completion; the next gate must separate undertraining from representation failure using shuffled-condition and depth diagnostics.

## 2026-07-20 500-Step Gate

- The 500-step gate reached 12.5% unseen best-of-8 success, 1.56% population success, valid rate 1.0, mean 3.42 operations, and a correct-minus-shuffled best-R2 gap of 0.269.  This is positive conditional DFM evidence but remains far below promotion.
- Fixed frontier reconstruction isolates the bottleneck.  Complete block accuracy on unseen tasks was 0% at t=0.2, 25% at t=0.5, and 100% at t=0.8.  Early operator accuracy was 12.5% while arguments were 87.5%; the branch can continue a semantic register prefix but cannot yet choose the first structural operation reliably.
- The result rules out the former legality/path bug as the remaining primary failure.  The next repair is explicit early/mid/late time coverage, followed by a larger task corpus if the small gate retains a condition gap.
- A 200-step cyclic time-strata control did not improve the mechanism: unseen success stayed zero, condition gap fell to 0.039, and mean operations fell to 2.13.  Stratification remains an optional diagnostic and is not the formal default.  The positive 500-step random-time result is the current anchor.
- Scaling pure causal training to 186 compiled tasks increased correct-vs-shuffled best-R2 gap to 0.322, but generated programs used 14.33 operations on average and had zero high-R2 success.  STOP undertraining, not syntax validity, was overwriting useful early prefixes.  The next gate explicitly assigns one in four training batches to the true STOP frontier.
- Teacher-forced STOP probability was actually 0.996 with 100% argmax accuracy.  Long programs came from off-prefix exposure: a wrong early block could never be deleted, so the model never revisited a state where STOP was appropriate.
- Per-block reward CEM on executable prefixes produced 25% success with shuffled success zero.  Absorbing successful prefixes increased success to 37.5%; legal three-block suffix deletion improved mean best R2 but not support count.
- With 1000 shared-training steps and K=32 reward-guided particles, the final 200-task mechanism gate reached 50% unseen best success, 50% population success, mean best R2 0.683, and mean 10.12 operations.  Successful tasks terminated in 4--7 blocks; unsupported tasks still reached the maximum length.
