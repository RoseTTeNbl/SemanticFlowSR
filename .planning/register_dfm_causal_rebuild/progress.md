# Progress

## 2026-07-20

- Isolated register-DFM from the concurrently edited simplex mainline.
- Completed implementation and runtime audit.
- Quantified the causal corruption violation and selected prefix corruption plus frontier-only reverse updates as the first repair.
- Implemented prefix corruption with an explicit frontier mask; training and task adaptation supervise only the next causal block.
- Changed tau-leaping and terminal rollout completion to preserve the existing prefix and update one frontier at a time.
- Added absolute fitted-R2 reward support filtering (default 0.80) and support-failure diagnostics.
- Added focused tests for prefix causality, frontier progression, and causal tau-leaping.
- The 32/8, 120-step pure-GT gate completed with valid rate 1.0 but zero best-R2 success; it is an execution/legality pass, not a promotion.  Condition-shuffle and operation-depth diagnostics are now added before the longer gate.
- Started the 500-step 32/8 extension gate with pure GT anchors and no adaptation; this is the current active validation process.
- Added deterministic cyclic time strata (early/mid/late) so empty-prefix operator decisions are not diluted by the cubic scheduler's late-prefix mass.
- Rejected cyclic time stratification after it reduced condition gap and structural depth.
- Added commutative register GT families, actual-prefix state clocks, executable-prefix reward CEM, successful-prefix absorption, and legal suffix revision.
- Passed the scaled K=32 unseen mechanism gate at 50% task success with shuffled controls previously at zero; prepared the isolated 1600-task formal run.
- Launched the 1600-task/20k-step formal run in tmux `semflow_register_dfm_causal_full` on physical GPU1.  Step 0 completed normally; checkpoints are written every 500 steps under the new run tag.
