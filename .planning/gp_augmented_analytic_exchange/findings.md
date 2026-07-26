# Findings

## Initial Evidence
- The finite-bank analytic pushforward matches finite differences in focused tests.
- Epoch-8 reference+CEM smoke had bank semantic variance about 0.00238 per latent dimension,
  ESS 3.21-3.64, exchange active fraction 0, and semantic cosine about 0.062.
- The analytic estimator removed the MC amplitude explosion but did not repair a low-rank or
  biased finite chart.
- A finite-bank derivative is exact only for the conditional bank chart, not automatically for
  the full grammar pushforward.

## Code Audit
- Existing `route_mixture.py` uses cached fast-GP routes as answer-support material; that path
  cannot be reused unchanged because the new protocol requires fresh GP and forbids bank-index
  selection as the final answer.
- `build_endpoint_cache.py` contains a reusable gplearn restart implementation, but it returns
  fitted symbolic programs rather than graph `CandidateEndpoint` objects. A conversion/compilation
  boundary is required.
- `on_policy_semantic_reference.py` already decodes validation outputs directly from simplex q.
- `search_analytic_endpoint_family` is the current fresh analytic-CEM generator and is the correct
  integration point for combining reference, CEM, and GP proposal sources before `_support_for_task`.
- `gplearn` 0.4.3 is installed in the active environment, so a fresh no-cache gate is feasible.
- Existing gplearn cache code disables numeric constants and can produce graph-compatible programs,
  but returns at most four restart winners. The new chart needs population-level unique programs,
  so a module-level fresh search function is preferable.
- Existing candidate embeddings are affine/sign invariant and shared between target and expressions
  within a task. Semantic diversity should therefore operate on normalized embedding cosine.
- Raising variance alone is insufficient: a diverse but irrelevant bank can worsen `Phi_B`. Add a
  target-direction span ceiling diagnostic alongside variance and ESS.

## Final Smoke
- A random-init 8-task Stage-0 epoch produced a loadable reference checkpoint; Stage 1 then built
  usable GT+fresh-GP banks for all 8 tasks and wrote intermediate checkpoints and per-task samples.
- The original `minimum_bank_semantic_variance=0.01` gate compared against the mean coordinate
  variance. For approximately unit-normalized 128-D embeddings, that statistic is bounded near
  `1/128=0.0078`; exchange was therefore mathematically disabled regardless of bank quality.
- Replacing it with the covariance trace yielded semantic variance 0.222, effective rank 5.60,
  target-span ceiling 1.0, and exchange active fraction 0.3125, matching sampled on-policy graphs.
- The two held-out smoke tasks remained low-R2 after only one Stage-0 epoch and two Stage-1 updates;
  this is not a performance claim. It verifies the loss path, not convergence.
- GP diversity is used only to define the semantic chart. Validation decodes expressions from the
  final simplex state, so GP candidates are not selected as reported answers.

## 32-Task End-to-End Gate
- The gate failed: no held-out task reached R2 > 0.95 and population success was zero.
- Best-R2 mean improved from 0.2539 to 0.3251 (+0.0712), but population-mean R2 changed only
  from -0.17113 to -0.17089 (+0.00024), far below the +0.03 requirement.
- Valid rate fell from 0.9375 to 0.9102. Relative and absolute gates both failed.
- Improvement was concentrated in tasks 28 and 29 (0.554 -> 0.944 and 0.522 -> 0.947).
  Four of the other six tasks regressed and two were unchanged.
- The finite chart was not the immediate bottleneck: target-span ceiling was 0.985, covariance
  trace 0.204, effective rank 5.12, and exchange was active on 33.5% of logged graphs.
- The learned pushforward remained weak and unstable: mean cosine 0.233, relative error 1.07;
  cosine rose only from 0.195 in steps 1-100 to 0.297 in steps 301-400.
- Stage 0 itself was poor: held-out best-R2 mean 0.055, zero GT-family hits, and inactive Fisher
  drift ratio 4.81. Thus deployment states remained far from complete-route basins.

## Stage-0 Regression Audit
- The retained 1600-task canonical-causal reference is a genuinely healthier field, not merely a
  stronger score: learned-minus-prior best R2 is +0.240 versus -0.059, valid rate is 0.971 versus
  0.938, and inactive Fisher drift is 0.500 versus 4.811.
- The failed Stage 0 changed three causal variables at once: 1600 tasks to 32, canonical-causal to
  six-mode source-keyed endpoints, and rejection after epoch 4 to rejection disabled. It also
  removed the historical warm start.
- `reject_after_epoch` is only an epoch-level abort when relative Fisher loss exceeds 1.0; it does
  not reject inactive-row updates. Every failed Stage-0 epoch was below 1.0, so changing this flag
  alone would produce the identical model. The drift difference must come from the changed
  training distribution/initialization, while rejection remains only a safety fuse.
- With 32 tasks, 20 epochs and task batches of eight, Stage 0 received only about 80 optimizer
  updates, versus about 4,000 updates for 1,600 tasks at the same epoch count. It is not a scaled
  reproduction of the old training; calling this simply "overfitting 32 tasks" misses the more
  immediate 50x optimization-budget reduction.
- The retained checkpoint records a nonempty historical `initial_checkpoint`, while the failed
  Stage 0 records none. Thus the two 20-epoch runs also differ by an entire pretrained lineage.
- Stage 1 in `full_field` mode computes support-conditioned edge features but a base checkpoint
  without a correction head does not consume those features. The field is therefore asked to
  amortize the analytic direction from `(q,X,y,t)` alone. This remains a second-order issue to
  test only after replacing the regressed input field.

## Legacy Loader Regression
- Runner checkpoints contain `reference` as configuration metadata and `model` as the actual
  state dict. `load_reference_checkpoint` previously preferred any `reference` key and used
  `strict=False`, silently ignoring every configuration key and leaving a random network.
- This explains the exact repetition across purported reference replacements: old-reference and
  failed-Stage-0 isolation curves had bitwise-identical step-1 metrics, and their step-50 saved
  model states were exactly equal despite source checkpoint relative L2 difference 1.30.
- The loader now recognizes a state dict by tensor-valued entries, falls back to legacy `model`
  weights, and rejects a checkpoint if no model keys load. A dedicated regression test passes.
- Therefore all earlier Stage-1/reference evaluations that loaded a legacy runner checkpoint via
  this helper must be treated as random-initialization evidence, not evidence about the stored
  reference field.
- After the fix, the first 50 old-reference steps improve mean semantic cosine from 0.170 to 0.389,
  strong-target cosine from 0.123 to 0.353, and bridge loss from 2.30 to 1.46 relative to the old
  random-loader run. This is direct positive evidence that a healthy reference state distribution
  helps analytic exchange alignment.
- Bank ESS remains essentially unchanged (2.70 versus 2.72). The prior claim that low ESS was
  primarily caused by inactive drift is therefore falsified; route likelihood/complexity bias is
  an independent remaining issue.

## Corrected Old-Reference Isolation Result
- The corrected 400-step isolation still fails the formal gate. Best-R2 mean improves from 0.361
  to 0.446 (+0.086), and 2/8 tasks reach R2 > 0.95, but population mean worsens from -0.081 to
  -0.129 and valid rate falls from 1.000 to 0.973.
- Mean semantic cosine is 0.335 (versus 0.233 in the invalid random-loader run), while relative
  error remains 1.19. A healthy reference materially improves direction but does not fix amplitude
  or population stability.
- Per-task gains are highly concentrated: tasks 28 and 29 reach 0.990 and 1.000; task 30 improves
  by +0.572 and task 26 by +0.256, but task 31 regresses by -0.219 and population means remain poor.
- Training bridge loss falls much faster than semantic alignment improves. Because `full_field`
  ignores the computed support-conditioned features when no correction head exists, the network
  is still asked to infer the analytic latent direction indirectly from `(X,y)` while bridge and
  exchange gradients overwrite the same parameters.
- The retained reference is adequate to diagnose Stage 1; retraining Stage 0 now would not address
  this independent interface/objective mismatch.

## Support Conditioning And Route-Length Gates
- The A-only gate replaced `full_field` with `support_edge_mlp` while retaining product route
  likelihood. All 8 held-out tasks improved in best R2; best mean rose 0.361 -> 0.997 and
  population mean -0.081 -> 0.282. Population success reached 0.297, but validity fell to 0.973,
  so the strict relative gate remained false.
- Product likelihood remained ill-conditioned: mean ESS 2.33, uniform-chart ESS 3.32, and weighted
  effective rank 2.34, despite the old unweighted rank/ceiling reporting 5.12/0.985.
- The A+B gate used geometric-mean active-route likelihood and applied the matching `1/active_rows`
  factor to every analytic occurrence contribution and route log-growth rate. Focused finite-
  difference tests confirm this Jacobian is exact for the configured law.
- A+B raised active-only semantic cosine to 0.821, active relative error to 0.771, ESS to 5.98,
  weighted rank to 5.12, population success to 0.508, population mean R2 to 0.505, and validity to
  0.980. The formal gate passed.
- Per-task population mean improved on 7/8 held-out tasks. Task 25 remained the one population
  regression (-0.093 -> -0.108), although its best R2 rose 0.243 -> 1.000.
- The old `semantic_cosine` mixed exchange-enabled and skipped graphs. New runs additionally record
  active-only cosine/error; this resolves false negative diagnostics such as step 21, where the
  full-batch cosine was 0.017 but the sole active graph had cosine 0.997.
- A workflow audit now enforces canonical Stage 0, support-conditioned Stage 1, analytic-bank
  exchange, geometric-mean route likelihood, checkpoint provenance, and semantic-checkpoint
  existence before a formal launch.
