# Progress

## 2026-07-20

- Created an isolated simplex-mainline plan; the active Register-DFM plan and formal run remain untouched.
- Began P0 inventory. Cleanup will preserve external/RLFM baselines, retained reference/metric checkpoints, and the final diagnostics needed to compare mean and atomic lifts.
- Completed P0 cleanup: removed 54 superseded run directories and 23 raw/epoch artifacts (2.04 GiB). External/RLFM/feasibility baseline snapshots were unchanged.
- Reduced the public mainline namespace to reference, semantic metric, finite support, analytic projector, and support search. Historical modules remain directly importable only where experimental baselines still depend on them.
- Removed stale semantic-posterior/cooling configuration and disabled the learned projector residual (`residual_fraction: 0.0`) in the promoted configuration.
- Implemented the first atomic route-lift A/B option with fixed complete-route assignments, shared semantic coupling weights, and per-round semantic diagnostics.
- The first unit test caught a deterministic quota-collapse edge case; the allocator now preserves material modes across particles rather than hiding diversity inside a single factorized simplex.
- P1 implementation passed 6 semantic/refinement tests; the broader reference/support subset passed 50 tests.
- Strict one-step A/B ran on identical task-3 inputs. Atomic route likelihood and margin increased, while semantic exchange and hard R2 remained slightly worse/unchanged. P2 remains open for fixed-window per-round diagnosis.
- Completed the fixed-window diagnosis. The old atomic trust/retraction path was limited by a global minimum coordinate, not by the graph Fisher norm.
- Added an exact source-to-route Fisher geodesic integrator. Its structural unit test verifies row normalization, monotone target-edge growth, and exact inactive-row preservation.
- Strict eight-round task-3 A/B crossed all assigned route argmax thresholds and produced 50% high-R2 population success. Started the four-task unseen gate separating support-failure and route-realization regimes.
- The first four-task unseen gate completed: bad-only support tasks were unchanged, the 0.935-support task recovered its support ceiling, and the 0.989-support task reached 100% population success. Started tasks 4--7 to complete the eight-task mechanism gate.
- Tasks 4--7 completed. All supported tasks recovered their discovered ceiling, while the only >0.95 support task reached 100% population success. Promoted atomic geodesic realization and moved the next gate to support-search coverage only.

## 2026-07-22

- Completed the GT-free fast-GP + frozen-reference/CEM 200-task evaluation: 97/200 strict successes, raw R2 mean 0.7672, median 0.9355, valid rate 1.0.
- Targeted progressively larger complete-route searches on the 16 initial near misses. Fifteen crossed fitted R2 > 0.95; the merged score reached 112/200 strict successes, mean 0.7724, median 0.9628.
- The remaining near miss task 51 evaluated 60,624 unique fibers at the largest budget and saturated at R2 0.9299. Repeating the same local search is not justified.
- User changed the optimization target from near-miss threshold crossing to all tasks below 0.95, with structural metrics and baseline-compatible reporting. P6--P8 added.
- Audited baseline result schemas and current disk use. Baseline directories are small and protected; obsolete reference gates dominate retained clutter but are individually modest (largest obsolete gates are 28 MB and 14 MB).
- Located existing expression structure metrics in `support_search.py`; no new parser or approximate complexity estimator is needed.
- Confirmed the GP cache exposes multiple graph-compatible modes and that the support search uses exact complete decoder fibers with held-out affine R2. Generalized refinement will add these modes to proposals and use adaptive budgets by incumbent R2 band.
- Replaced the near-miss-only script with `refine_route_mixture_subthreshold.py`. It refines every incumbent at or below 0.95, includes all compatible cached GP modes, adds a uniform exploration proposal, chooses adaptive budgets by R2 band, records structure before/after, and accepts only fitted-R2 improvements.
- Added `report_graph_flow_comparison.py`, which computes best-per-task expression structure for retained RLFM, Register-DFM, and latent-RLFM artifacts rather than imputing missing structural values.
- Full 88-task sub-threshold refinement started from the 112/200 merged score. First 7 tasks all improved and one crossed the strict threshold.
- Updated cleanup policy and dry-ran its manifest: about 50 MB of obsolete reference gates will be removed while preserving the complete baseline tree, final metric, semantic condition model, formal reference, and current full-200 result.
- First full refinement attempt improved all first 16 tasks and produced four new strict successes, then stopped on a non-recompilable incumbent anchor. Added optional-anchor handling and full per-task resumable progress; the first attempt's aggregate evidence remains diagnostic but must be recomputed in the formal run.
- Added a separate expanded-support mode for the residual low-R2 population. It broadens proposal coverage with rejected-but-compilable GP expressions, extra independent reference rollouts, and random structured simplex proposals; it will run only after the current standard pass so the incremental effect remains measurable.
- Completed the resumable standard pass: 84/88 tasks improved, 24 new strict successes, full score 136/200, raw mean 0.8822, median 0.9818, p25 0.8969.
- Completed expanded support on 14 residual low tasks: 12 improved; raw mean reached 0.9039 and clipped mean 0.9045. Strict success remained 68%.
- Generated baseline-aligned `comparison.json` with structure recomputed from retained best-per-task expressions. Dataset differences are explicitly recorded.
- Ran 69 semantic/reference tests successfully; py_compile and git diff checks passed.
- Applied protected cleanup: deleted 52.8 MB of superseded runs/intermediate outputs and verified all protected tree hashes unchanged.
