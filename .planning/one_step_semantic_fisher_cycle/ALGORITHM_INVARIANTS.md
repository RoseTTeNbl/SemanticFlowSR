# SemanticFlowSR algorithm invariants

These constraints are causal requirements, not ablation options. Any mainline
change must state how it preserves them before a new experiment is launched.

1. **Active and inactive coordinates are different objects.** Endpoint,
   realization, drift, trace-hit, and loss diagnostics are computed on active
   decisions. Inactive arguments retain source state and never decide whether
   a trace was realized.
2. **Equivalent traces are not random labels.** For fixed `(D, theta0)`, target
   trace selection is deterministic and source-local. Pure coordinate symmetry
   (for example commutative argument exchange) is canonicalized; genuinely
   different DAGs (power expansion, association, CSE reuse/recomputation) are
   retained.
3. **No incompatible supervision at the same condition-state-time.** Before FM
   training, measure bridge collisions. If nearly identical `(theta,D,t)` states
   have materially different velocities, repair the chart/coupling instead of
   expecting a larger network to undo conditional averaging.
4. **Condition identifiability is a gate.** A task encoder must distinguish
   tasks using the joint relation between `X` and `y`, including signed cross
   moments or an equally explicit mechanism. Shuffled-condition evaluation is
   mandatory before scaling.
5. **Construction is causal.** A layer decision may use the semantics and
   ancestry of registers already constructed. The mainline must not ask one
   flat prediction to resolve many unordered future blocks without prefix/state
   information.
6. **The chart represents skeletons, not coefficient shortcuts.** There is one
   last-write output, no learned readout bypass, no free zero/one source, and
   typed constants are restricted. Final affine coefficients are fitted outside
   the structural chart and reported consistently.
7. **Failure is structural until disproved.** Inspect every failed sample:
   expression trajectory, first divergent active block, target rank/margin,
   last-write layer, argument routing, constant/shallowness collapse, and
   reference/correction norms. Do not add losses, searches, or modules before
   identifying this first causal error.
8. **Scale follows realization.** Required order is small single-task
   multi-trace realization, small multi-task condition separation, unseen-task
   generalization, then residual outer updates. A failed gate blocks all later
   experiments.
9. **Runtime is part of correctness.** ODE steps contain only batched smooth
   register semantics. Hard decode, expression execution, coefficient fitting,
   and trace lookup occur once at endpoints.
10. **Result hygiene.** Each causal question gets one named result directory.
    Failed or superseded sweeps are not multiplied into new parameter grids;
    external baselines are never cleaned with mainline diagnostics.
