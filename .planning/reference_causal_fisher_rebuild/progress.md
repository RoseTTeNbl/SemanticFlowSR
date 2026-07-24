# Progress

## 2026-07-20

- Selected the canonical top-down causal Fisher reference as the only active
  rebuild route.
- Recorded rejected alternatives and promotion gates before code changes.
- Began auditing the compiler, geometry, runner and tests.
- Confirmed the canonical candidate and causal row metadata already exist;
  implementation can remain local to geometry/runner/config/tests.
- Implemented the analytic causal row schedule and Fisher sphere bridge.
- Wired `canonical_causal` endpoint selection and frontier-balanced FM into the
  runner; condition shuffle is now available as a diagnostic without adding a
  hinge to the training objective.
- Added endpoint/order/tangent/training-entry tests; the focused graph suite
  passes 35/35.
- Ran the first 32/8 disjoint-causal gate.  It improved low-time fitting and
  seen condition sensitivity but failed unseen success and produced excessive
  inactive drift.  The result is retained as a rejected mechanism diagnostic.
- Began replacing disjoint stages with a nested causal schedule; no new model,
  loss, endpoint law, or auxiliary component is being added.
- Completed the nested 32/8 gate and retained it as positive mechanism evidence
  but not a promoted reference.
- Added deterministic time-strata coverage and corrected depth/time metrics to
  measure only the currently supervised causal rows.
- Launched the unchanged algorithm on a 96-train/24-unseen, 12-epoch gate.
- Completed the 96/24 gate.  It established real condition sensitivity but
  rejected root-first ordering because confident roots remained shallow and
  complete-route realization stayed zero.
- Began the bottom-up semantic-causal ordering change using the same endpoint,
  geometry, loss and GNN.
- Completed and rejected the pure bottom-up gate: complexity improved strongly
  but task alignment and validity regressed.
- Began the final bidirectional causal-order gate (root intent + lowest semantic
  layer first, intermediate layers bottom-up).
- Completed and rejected the bidirectional gate.  Selected nested top-down plus
  stratified time as the reference bridge.
- Began the final trace-coherent weakest-row objective gate on that bridge.
- Completed and rejected trace-coherent risk as the formal objective.
- Restored the best-performing nested top-down/layer-balanced configuration,
  updated checkpoint provenance/run tags, and blocked full-scale training until
  the conditional graph representation is repaired.
- At user direction, added safe semantic-only probability thresholding, passed
  focused activation/equivalence tests and a runtime smoke, then launched the
  full 1600-task/20-epoch run in tmux `semflow_ref_canonical_full` on GPU0.
