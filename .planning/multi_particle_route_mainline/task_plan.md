# Multi-Particle Route Mainline

## Objective
Improve the retained simplex semantic mainline by representing the endpoint law as a mixture of particle-local factorized simplexes. Preserve the semantic endpoint flow and exact finite-support pushforward; fix route realization and diffuse-source basin selection without adding a stack of auxiliary losses.

## Phases
- [completed] P0: audit current finite-support and evaluation interfaces.
- [completed] P1: add particle-local state/update utilities with source warm-start and diversity diagnostics.
- [completed] P2: run fixed-support small gate against single-q baseline.
- [pending] P3: integrate only if route-mass/population gates improve; otherwise report algorithmic failure.

## Invariants
- Semantic endpoint embeddings and reward Gibbs law are unchanged.
- No GT endpoint is accepted during ordinary evaluation.
- No terminal route assignment is used as the learned field target.
- Every simplex row remains normalized and tangent updates conserve row mass.
- Particle mixture statistics are reported separately from per-particle hard decode results.

## Gates
- fixed-support semantic pushforward cosine must remain >= 0.80;
- high-reward route mass must increase for a majority of particles/tasks;
- population R2 > 0.95 must improve over the single-q control;
- inactive drift must not increase;
- if only best-of-particles improves while population does not, do not promote.

## Support policy
- The promoted support path is fast-GP endpoint candidates plus frozen-reference
  factorized CEM and one deterministic complete-route coordinate sweep.
- Random route mutation remains an opt-in diagnostic only; it reduced the fixed
  gate and is disabled in the mainline configuration.
