# Progress

## 2026-07-23
- Started multi-particle route realization investigation from retained mainline artifacts.
- Confirmed the primary failure is joint route representation, not semantic metric arithmetic.
- Added complete decoder-fiber likelihood, source-conditioned particle priors, and base-prior-preserving reward tilt.
- First targeted test run had one test-only dtype assertion mismatch because support embeddings define the route-law dtype; corrected the assertion without changing runtime code.
- Implemented source-conditioned complete-route priors from decoder-fiber likelihood, adaptive source ESS temperature, distinct basin seeds, and uniform exploration particles.
- Implemented per-particle reward-Gibbs beta calibration relative to each particle prior; recorded `gibbs_beta_particles` and post-tilt ESS diagnostics.
- GPU gate `source_basin_particles8`: population success 0.25; route mechanism gate passed but coverage gate failed.
- GPU gate `fastgp_source_basin_particles8`: population success 0.625 and particle population success 0.484375; route mechanism gate passed but coverage gate failed. This confirms fast-GP support improves endpoint coverage, while the multi-particle route flow is effective when high-quality routes are present.
- The fast-GP per-task view is bimodal: tasks 2/3/4/5/6 have support best R2 `0.959-1.0` and all are recovered at the task-best level; tasks 0/1/7 have support best R2 `-1/0.15/0.298` and cannot be rescued by route flow. This is a direct support-coverage diagnosis, not a route-mass failure.
- Final diagnostics now distinguish source-prior ESS from post-tilt ESS (`gibbs_base_ess_ratio` vs `gibbs_ess_ratio`) so future runs cannot hide over-concentration.
- Added final archive re-scoring to make support ranking invariant to batch
  shape; targeted route/search tests pass.
- Tested random route mutation, found a fixed-gate regression, and disabled it.
- Added deterministic one-row complete-route coordinate support search.  The
  fixed fast-GP gate remains task-success `0.625` but particle-success rises
  to `0.53125`; task-level coverage is still below promotion threshold.
