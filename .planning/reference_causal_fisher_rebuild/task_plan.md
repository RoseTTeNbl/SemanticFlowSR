# Canonical Causal Fisher Reference Rebuild

## Objective

Build one falsifiable GT-supervised conditional reference field that can leave
the diffuse source, construct a complete deep DAG coherently, and preserve
validity under free rollout.  The chosen route is deliberately narrow:

\[
\boxed{\text{canonical complete GT DAG}\;\to\;\text{bottom-up semantic-causal Fisher bridge}\;\to\;\text{existing conditional GNN}}
\]

This phase does not add OT, CFG, posterior endpoint geometry, hidden source
keys, solver endpoints, reward refinement, or reaction modules.

## Why this route

- Family-marginal FM leaves the diffuse source with a multi-route conditional
  mean and failed at source/low time.
- A source fingerprint did not provide a persistent, learnable mode variable.
- Solver-anchored bridge correction fit on-bridge states but damaged free
  rollout validity through covariate shift.
- Mid/high-time deep-row losses are already learnable; the unresolved failure
  is coherent causal construction from the source.
- A single canonical target removes route ambiguity, while a top-down bridge
  exposes only the next causal frontier instead of requiring every deep row to
  move simultaneously.

## Phases

- [completed] P0: audit canonical compiler ordering, current Fisher bridge,
  active-row/layer metadata, loss dispatch, and checkpoint/eval interfaces.
- [completed] P1: implement deterministic canonical-target selection and a
  row-wise causal Fisher bridge with analytic tangent targets.
- [completed] P2: wire the new endpoint law and bridge into the reference runner,
  add depth/time/frontier diagnostics, and preserve the old laws only as
  explicit diagnostics.
- [completed] P3: add unit tests for endpoint exactness, tangent legality,
  inactive hold, causal ordering, and deterministic target selection.
- [completed] P4: run strict small gates, inspect source/low-time learning and
  free-rollout route realization, then either promote or diagnose one concrete
  failure mechanism.
- [completed] P5: run 96/24 and decide whether multi-basin conditioning or
  on-policy reflow is justified.  The mechanism improved but did not pass;
  expansion and reaction remain blocked.

## Gate

The first gate is mechanism evidence, not a formal benchmark:

- source and low-time relative Fisher losses must fall materially below the
  rejected family/source-key baselines;
- root and successive active layer probabilities must rise in causal order;
- inactive drift must decrease rather than being hidden by active averaging;
- free rollout must produce nonzero complete-family hits and materially more
  deep expressions without lowering validity;
- shuffled task condition must be worse than the correct condition.

If on-bridge loss improves but free rollout does not, stop and diagnose
off-trajectory states.  Do not add another module or scale the dataset.

## Final decision

Keep `canonical_causal + causal_top_down + stratified time + layer_balanced`
as the sole configured reference rebuild.  It is not promoted to the formal
1600-task reference.  The next work item is a separately gated task/graph
representation audit, not another reference objective variant.

## Explicit exclusions

- no Hungarian, Sinkhorn, minibatch OT, or endpoint posterior in this phase;
- no classifier-free guidance or prior warming;
- no reward, solver cache, reaction, semantic latent, or auxiliary planner;
- no shortest-route/min-active-row canonicalization;
- no changes to external or RLFM baseline results.

## Error log

| Date | Error | Attempt | Resolution |
|------|-------|---------|------------|
