# Findings

## Starting Evidence

- The current semantic metric reaches held-out distance correlation 0.744 and is not the immediate bottleneck.
- GT-free reference-support search finds fitted-R2 above 0.95 on roughly half of the initial eight-task gate; the successful modes are depth 4--5 and use 6--18 active rows.
- The analytic route-consequence projector has held-out relative exchange error mean 0.454 and beats the zero field on all 16 audited tasks.
- Learned projector residuals do not improve mean exchange error and are not justified in the promoted path.
- In supported tasks, probability L1 can move 0.10--0.59 while elite route mass moves only 0.001--0.005. The current mean lift spreads signal across shared edges rather than realizing one complete route.
- The minimal theoretical correction is to sample complete route atoms from the same finite semantic coupling across particles, not to add a separate route-likelihood objective.

## Cleanup Evidence Retained in Text

- Historical `conditional_rlfm_stage2`: unseen best-of-8 success 0.34, mean best fitted-R2 0.430, valid rate 0.991, condition gap 0.108. The checkpoint and summary are retained.
- Current causal depth-balanced reference: success 0.195, mean best fitted-R2 0.394, valid rate 0.971, condition gap 0.258. The final checkpoint, resolved config, summary, compact diagnostics, best/latest checkpoints are retained.
- Warm-start depth-balanced reference: success 0.17, mean best fitted-R2 0.343, valid rate 0.993. Its final checkpoint/config/summary are retained; the 190 MB sample dump is not.
- Route-basis diagnostic: held-out median cosine 0.669, semantic span ceiling 0.898. The route basis/chord/semantic ceiling summaries are retained.
- Deleted reference variants were failed or superseded bridge/coupling gates. Their repeated epoch checkpoints and raw sample streams are not needed because train curves and retained summaries capture the reusable findings.

## Atomic Lift A/B

- Strict same-input task-3 A/B used one endpoint population, one reward support bank, one Gibbs law, one semantic target, and residual_fraction=0.
- Mean lift semantic exchange error was 0.923; atomic lift was 0.980.
- Atomic assigned complete-route log likelihood improved from -17.133 to -17.085 and minimum assigned margin from -0.2555 to -0.2547 in one step. Hard population R2 did not change.
- Therefore atomic lift produces a correctly signed but currently weak joint-route signal. It is not yet a promoted algorithm, and no second objective or new network should be added before the fixed-window trajectory gate.
- The quota allocator initially collapsed a 0.75/0.25 two-particle distribution to one mode; material-mode minimum allocation fixed this and its unit test now passes.

## Trust and Integration Diagnosis

- The failed trust-retraction atomic step was coordinate-limited on 100% of particles. Its mean graph-norm scale was about 0.40, while the global coordinate scale was about 0.02. A tiny non-target sphere coordinate therefore throttled every active row in the complete route.
- Replacing only that numerical realization with an exact positive Fisher-geodesic fraction preserved the same support bank, Gibbs endpoint law, semantic route assignment, and complete-route atom.
- On strict task 3, eight geodesic rounds raised assigned route log likelihood from -21.832 to -9.197, weakest active margin from -0.277 to +0.077, and complete-route hit from 0% to 100%.
- The atomic population reached best fitted-R2 0.989, median 0.924, mean 0.957, success 50%, valid 100%. The identical mean branch remained at 0% success with best fitted-R2 below zero.
- Inactive drift ratio was below 1e-6. The improvement is therefore coherent active-route motion, not probability leakage.
- This supports the existing semantic endpoint-law theory. The immediate failure was the global minimum-coordinate trust implementation, not the semantic coupling objective.

## Four-Task Unseen Gate

- Tasks 0 and 1 had support best fitted-R2 0.266 and 0.213. The support gate made no update and exactly preserved their reference populations.
- Task 2 had support best fitted-R2 0.935. Atomic geodesic realization reached 100% assigned complete-route hit and population median fitted-R2 0.913, but could not exceed its support ceiling.
- Task 3 had support best fitted-R2 0.989. Assigned complete-route hit reached 100%; all 4 particles became high-R2 solutions, with population median 0.970 and best 0.989.
- Aggregate reference population success was 0%; refined population success was 25%, and mean best fitted-R2 rose from 0.068 to 0.486. Only one of four tasks had support above 0.95, so the remaining system bottleneck is support coverage rather than route realization.

## Eight-Task Mechanism Gate

- Across tasks 0--7, five tasks had support best fitted-R2 at least 0.5. Their refined best values exactly recovered the available support ceilings: 0.935, 0.989, 0.963, 0.853, and 0.847.
- The two tasks with support above 0.95 both reached 100% high-R2 population success. Assigned complete-route hit rates ended at 100%, 100%, 100%, 75%, and 50% across supported tasks.
- Three bad-only support tasks were unchanged. This isolates support discovery from route realization and prevents pseudo-target degradation.
- Aggregate eight-task mean best fitted-R2 rose from about 0.164 to 0.535; population high-R2 success rose from 0% to 25%.
- Atomic geodesic realization is promoted. The next single-variable experiment increases particles/CEM support budget; no projector, semantic metric, or endpoint-law change is warranted.

## Full-200 and Near-Miss Refinement

- The initial GT-free fast-GP/reference proposal run achieved 97/200 strict task successes, mean fitted R2 0.7672, median 0.9355, and 100% valid outputs in 44.1 minutes.
- High-budget complete-route refinement converted 15/16 initial tasks in the 0.90--0.95 band into strict successes. The merged result is 112/200, mean 0.7724, median 0.9628.
- Success was genuine hard fitted-R2 improvement rather than soft mass movement. Examples include task 13: 0.9383 to 0.9986, task 17: 0.9307 to 1.0, task 23: 0.9042 to 0.9951, and task 128: 0.9024 to 1.0.
- Search budget matters strongly near the solution basin, but task 51 saturated below threshold after 110,592 evaluations / 60,624 unique fibers. Further work should broaden proposals rather than repeat identical CEM.
- The retained baseline tree contains latent-RLFM, Register-DFM, and RLFM reference/adaptation reports. RLFM already reports validity, constants, diversity, route confidence and a separate structure summary; Register-DFM reports mean operation count and population metrics. The mainline scorecard must expose compatible fields rather than only best fitted R2.
- Reusable structural metrics already exist in `mainline/support_search.py`: depth, expression complexity, weighted complexity, protected-operator count, protected-chain count, and exact cancellation count. They can be computed from every final hard expression without rerunning search.
- The original full-200 support search used 3x64 CEM samples with bank 32. Refining all 88 sub-threshold tasks at the near-miss maximum would be unnecessarily expensive; the next run should use an adaptive banded budget and preserve incumbents monotonically.
- Cached gplearn records contain up to several structurally distinct solutions per task, but the previous near-miss refiner reused only the current best expression plus reference rollouts. The generalized refiner should compile all cache-compatible GP modes as additional endpoint proposals; this broadens low-R2 search without test GT.
- The support search scores batches with held-out affine-fitted R2, canonicalizes decoder fibers by marginalizing inactive rows, and can apply structural penalties. Its archive therefore supports a clean mean-R2 optimization without introducing block-marginal or edge-independent pseudo-targets.
- Baseline headline comparison targets are: RLFM velocity adaptation success 0.46 / best-R2 mean 0.5421 / valid 0.9394; Register-DFM adapted success 0.395 / valid 1.0 / mean operations 12.12; latent-RLFM success 0.21 / best-R2 mean 0.4001 / valid 1.0. The current route-mixture result is already 0.56 / 0.7724 / valid 1.0 before all-subthreshold refinement.

## Final Mean-R2 Refinement

- Standard adaptive refinement processed all 88 sub-threshold tasks. Eighty-four improved and 24 became new strict successes. Full-200 strict success rose from 112 to 136 (68%), raw mean from 0.7724 to 0.8822, median to 0.9818, and p25 from 0.5873 to 0.8969.
- Expanded support on the remaining 14 tasks at or below R2 0.5 improved 12/14. It raised raw mean again to 0.9039 and clipped mean to 0.9045 without changing strict success.
- Expanded support was especially useful in the tail: task 45 -1.0 to 0.196, task 46 0.293 to 0.887, task 122 0.275 to 0.750, and task 152 0.413 to 0.678. Tasks 38 and 138 saturated after roughly 36k unique fibers each.
- Final hard-expression structure: mean 5.97 operators, depth 4.115, active rows 10.1, protected-chain count 0.395, cancellation count 0.085, deep-expression rate 0.60. Strict successes are simpler than failures (5.43 vs 7.13 operators; depth 3.85 vs 4.69).
- On the same retained depth-balanced dataset, final success 0.68 exceeds Register-DFM 0.395 and latent-RLFM 0.21. The retained RLFM comparison uses a different mixed-variable dataset and is explicitly labeled rather than treated as directly paired.
- Protected cleanup removed 52.8 MB of superseded gates/intermediate reports. Baseline, RLFM, feasibility and clean-benchmark file counts and SHA256 digests were identical before and after cleanup.
