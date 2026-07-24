# Semantic Atomic Route Lift

## Objective

Simplify and validate the simplex semantic mainline without changing its upper theory:

\[
\text{reference support}
\rightarrow
\text{reward-tilted semantic endpoint law}
\rightarrow
\text{particle-level atomic route coupling}
\rightarrow
\text{coherent simplex flow}.
\]

## Constraints

- Keep the semantic metric encoder, GT-free support search, and analytic consequence projector.
- Disable the learned projector residual in the promoted path.
- Change one mechanism at a time; first compare mean lift against atomic route lift with all other quantities frozen.
- Do not modify Register-DFM, external baselines, RLFM baselines, or the retained reference checkpoint.
- Stop and report if the atomic coupling cannot preserve semantic displacement while increasing complete-route likelihood.

## Phases

- [completed] P0: inventory and clean obsolete simplex-mainline results/interfaces with a keep/delete manifest.
- [completed] P1: implement the minimal finite-support atomic coupling and particle route lift as an A/B option.
- [completed] P2: run deterministic known-support fixed-window diagnostics with per-sample semantic, likelihood, margin, and inactive-drift metrics.
- [completed] P3: run a small unseen multi-particle gate and diagnose support-failure versus route-realization regimes.
- [completed] P4: promote atomic Fisher-geodesic realization after hard-route and population metrics improve without inactive drift.
- [completed] P5: improve only GT-free support coverage with a larger multi-particle/CEM budget; do not alter the promoted semantic coupling.
- [completed] P6: refine every task below strict success, optimizing raw/clipped R2 mean while preserving the best known candidate.
- [completed] P6b: run a second GT-free expanded-support pass only on residual very-low-R2 tasks, adding rejected-but-compilable GP modes and independent proposal banks.
- [completed] P7: add structural/complexity/population metrics with the same scorecard fields used for baseline comparison.
- [completed] P8: generate a protected keep/delete manifest, verify baseline hashes, and remove superseded mainline/reference result artifacts only.

## Gates

- atomic and mean lifts use the identical reference endpoints, support bank, Gibbs law, trust budget, and semantic target;
- assigned complete-route log likelihood and weakest active-edge margin must rise;
- population diversity is represented across particles, while each particle keeps one route responsibility per local window;
- inactive rows remain fixed;
- no learned residual or new loss is introduced in the first A/B;
- full training is forbidden until the small gate is understood sample by sample.
- all refinements are GT-free and monotone: a candidate replaces the incumbent only when fitted R2 improves;
- the formal scorecard reports every task and uses fitted R2 > 0.95 as strict success, but P6 also targets the full sub-threshold population to improve mean R2.

## Error Log

| Date | Error | Resolution |
|---|---|---|
| 2026-07-20 | Standard largest-remainder assigned both particles to the 0.75 mode for weights 0.75/0.25. | Guarantee one particle to modes with expected quota at least 0.5 before distributing the remainder. |
| 2026-07-22 | Full sub-threshold run stopped at task 17 because an incumbent expression produced no compilable current-graph family and the script assumed one anchor. | Make incumbent anchors optional and persist every completed refinement in the progress checkpoint for resumable runs. |
