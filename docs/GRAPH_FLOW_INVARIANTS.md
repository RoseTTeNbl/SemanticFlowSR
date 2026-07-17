# Graph Flow Mainline Invariants

This document records constraints learned from failed experiments. A new
experiment must satisfy them before it is treated as a mainline result.

## One representation and one geometry

- The symbolic state is the packed edge probability vector from
  `semflow_sr.graph_flow.GraphSpec`.
- Every row is a categorical simplex and training/rollout use only the
  square-root Fisher sphere parameterization.
- Hard decode returns one root-pruned expression. ODE steps never decode,
  execute hard expressions, fit coefficients, or query GT.
- The public field input is `(state, task_context, time)`. Source IDs, routes,
  task IDs, GT traces, assignments, and population state are forbidden.

## One staged mainline

- A train-only GT reference provides the coordinated operator/argument/root
  construction signal; the public reference field is still conditioned only on
  `(q, D, t)`.
- Complete-DAG RLFM refinement changes the target graph law without projecting
  it to independent edge marginals.
- Reaction training is support-gated. Only observed complete DAGs with fitted-R2
  above 0.95 define semantic action advantages and corrected bridges.
- The advantage score is mapped through a shared PSD Fisher preconditioner.
  A new task may update only a fresh bounded rank adapter; the shared checkpoint
  remains immutable.

## Failures that must not be repeated

1. **Hidden coupling variables.** Capacity matching, Hungarian, Sinkhorn, and
   source-local archive decisions are not inputs to the field. Training on them
   creates conditional-mean directions that cannot be reproduced at inference.
2. **Fixed-pair pseudo-RLFM.** If the same source always maps to the same graph
   for every task, reward changes only gradient magnitude and cannot change the
   task-conditioned endpoint law.
3. **Dense historical graph skips.** Connecting every layer to all earlier
   nodes creates large rows and repeatedly recreates shallow unary expressions.
   The canonical graph uses local layer transitions with controlled variable
   access.
4. **Root shortcut collapse.** A root over all layers makes shallow expressions
   cheap. Every run must report root-layer frequencies and the first wrong
   root/edge. High fitted-R2 alone is not evidence of complex construction.
5. **Inactive domination.** Inactive rows preserve source at bridge endpoints.
   Losses average active and inactive rows separately. Free-rollout inactive FR
   drift is still reported; terminal cleanup must not hide it.
6. **Two coordinate systems.** Euclidean probability RK2 and Fisher sphere RK2
   must not coexist in the mainline.
7. **Expensive semantics in the ODE.** Only batched soft node curves and bounded
   statistics are allowed. Hard prefixes, pair enumeration, coefficient fitting,
   and expression execution occur at endpoints only.
8. **Unsupported reward updates.** A bad-only endpoint population does not define
   a useful semantic direction. It is recorded as `support_failure`, not converted
   into a best-of-bad pseudo-target.

## Current diagnostic conclusion

The faithful independent-noise RLFM run at
`results/graph_flow/rlfm/rlfm_independent_noise_512` achieved 16% task success,
below the matched grammar prior at 18%. Correct and shuffled conditions were
nearly equal. Outputs concentrated on one-to-three-operation expressions such
as `sqrt(x0)`, `square(x0)`, `sin(x0)`, `x0`, and `cube(x0)`. The first GT
divergence was most often the root or a layer-0 edge. Therefore RLFM weighting
alone does not solve coordinated deep-edge construction in the current graph.
