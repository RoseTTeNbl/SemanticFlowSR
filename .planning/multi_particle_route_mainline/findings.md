# Findings

## Baseline evidence
- GT reference: 200-task learned success 0.195, best-R2 mean 0.394, adapted result unchanged, GT active argmax match 0.285, inactive drift 0.50.
- Finite support route mixture: initial strict success 0.485; refined strict success 0.68 with mean R2 0.882-0.904 and median 0.982. This includes support search and terminal candidate selection.
- Finite support local mechanism: pushforward cosine 0.849 and relative error 0.0135; task-121 high-reward route mass 0.75 -> 1.0.
- Direct simplex Fisher FM: 64-task strict success 0.0469, best-R2 mean 0.241, population success 0.0078, valid 0.941.

## Algorithmic diagnosis
- A single product categorical q cannot represent the correlated tilted route law. Row-wise semantic mirror updates reinforce shared edges and do not increase complete-route mass.
- The finite semantic map is many-to-one; matching latent velocity does not uniquely determine route probabilities.
- A particle mixture can represent multiple route basins while retaining the same semantic flow and row-wise Fisher geometry.
- Diffuse source loss remains high because the conditional bridge target averages over incompatible endpoints near the uniform source.

## Particle gate evidence
- Single-law GT-free reference+CEM with one uniform exploration particle: population success 0.25, supported-task recovery 1.0, mean unique expressions 1.0.
- Eight particle GT-free reference+CEM with source-conditioned priors and one uniform exploration particle: population success 0.25, particle population success 0.21875, mean unique expressions 3.125. Supported-task recovery is 1.0 and supported quality mass is preserved/improved; coverage gate fails.
- Eight particle fast-GP + reference+CEM support: population success 0.625, particle population success 0.484375, mean unique expressions 3.125, supported-task recovery 1.0, supported quality mass improvement 0.8. This is a support-assisted diagnostic, not a zero-search claim.
- Per-particle ESS-calibrated reward tilt yields finite per-particle beta values and preserves the exact prior-tilt law. On supported tasks, latent distance and expected reward generally improve together; on support-starved tasks the flow cannot invent an absent route and remains at low R2.
- The route mechanism gate passes (`all_edge_marginals_normalized`, supported recovery, support mass preservation), while the population coverage gate remains below the required 0.75 in both GT-free and fast-GP 8-task runs.

## Support search ablation (2026-07-23)
- Archive ranking originally compared rewards computed in different GPU batch
  shapes, then re-evaluated the truncated bank.  Adding candidates could
  therefore evict a genuinely better route.  The archive now receives one
  final batched re-score before truncation; this is a correctness fix, not a
  new objective.
- Random one/two-row route mutation was tested and disabled: the fixed
  fast-GP gate was `0.500` task / `0.406` particle success versus `0.625` /
  `0.500` without it.
- Deterministic one-row complete-route coordinate search around each CEM best
  route was tested with the same endpoint population.  On task 7 support best
  improved `0.1713 -> 0.7871`; on task 2 `0.8795 -> 0.9584`.  The 8-task gate
  reached `0.625` task and `0.53125` particle population success, with
  supported recovery `1.0` and mechanism gate passing.  It does not yet meet
  the population coverage gate `0.75`, so it is a support improvement, not a
  final-method promotion.
- The final mainline keeps one coordinate sweep (`route_coordinate_alternatives=2`)
  and removes random mutation from the runtime code.  Remaining failures are
  support-starved tasks (task 0/1, with task 7 improved but still below 0.95),
  not evidence that the semantic route law is mathematically invalid.
