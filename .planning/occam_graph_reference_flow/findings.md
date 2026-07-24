# Findings

## 2026-07-19 quotient-flow architecture audit

- `execute_soft_graph` is a mean-field computation and cannot define the semantic
  quotient: nonlinear operators violate execution-of-expectation equivalence.
- The retained implementation already has an `a_D`-conditioned y-blind pullback
  head, but it lacks a distributional semantic state and an explicit
  `J velocity = semantic velocity` commutation loss.
- The reference condition gap cannot be reinterpreted after the fact.  The current
  Stage-0 field has not been projected through `(I-HJ)`, so it is not yet a proven
  vertical syntax field.  The required gate is measured semantic pushforward norm.
- The active source package is small, but `preconditioned_tilt.py` and
  `train_reaction_from_cache.py` retain multiple superseded experimental operators.
  New code should live in one independent semantic-geometry module, then replace
  call sites before old classes are removed.
- Result roots contain dozens of one-off solver-reaction and middle-temperature
  gates.  Cleanup must preserve external/RLFM baselines, the promoted conditional
  reference, the running Stage-0 run and a compact set of decisive diagnostics.
- `GraphBatch` retains its constituent `GraphSpec`s, and the executor already has
  a vectorized `execute_hard_choice_batch(spec, choices, X)` primitive.  A packed
  distributional encoder can therefore sample each graph's categorical rows and
  execute K coherent complete DAGs without adding a symbolic differentiation path.
- The exact score derivative can be formed in sphere/Fisher coordinates from the
  sampled one-hot choices and row probabilities; no reachability factor is needed,
  so full-support dormant routes remain observable.

- 2026-07-15 audit of the new `docs/draft` against the current atom-ITM code found
  the main implementation mismatch: the draft response is
  `Delta(q,D,t,{(q1_i,y_i)},v(q,D,t))`, shared across tasks and trained offline.
  The current eval path instead creates a free per-edge/time residual for each
  unseen task and optimizes it from scratch.  This validates local realizability
  but does not learn a transferable reward-response mechanism.
- The draft reward-clock changes both endpoint sampling mass and the conditional
  path schedule.  Its residual CFM is therefore not identical to the fixed-path
  ETM/ITM target already implemented.  A faithful implementation must build the
  closed-form reward-clocked Fisher bridge from the cached endpoint set and train
  the response against `u_clocked - v_current`.
- Existing experiments constrain exploration design: the atom law has only about
  1.06% R2>0.95 support despite non-shallow graphs, more tilt stages do not help,
  and independent row updates destroy graph coherence.  Exploration must operate
  on complete executable DAGs, use a small bounded budget, preserve proposal
  provenance, and feed endpoint-set evidence to a shared response model.
- Stable-cache audit: the legacy full train/test caches themselves are identity
  consistent (1996/1996 train and 200/200 test).  The discovered bug is specific
  to sliced/offset loading, where an index filename can refer to another task.
  Apparent full-run/targeted differences were additionally amplified by resetting
  the task-local source seed after slicing.  Stable task-hash cache paths and
  global-index-preserving seeds now make targeted diagnostics reproducible.
- Reward-clock direct edge response final gate: shared training reached relative
  response loss 0.966 and active direction cosine 0.187, but 8-task success stayed
  37.5%.  Analytic endpoint log-ratio raised a supported target root edge from
  probability 0.053/rank 5 to 0.321/rank 1 and best R2 0.439 -> 0.486, yet complete
  route edges did not close on the same particle.  This rejects direct per-edge
  endpoint-set statistics as algorithm one's main parameterization.
- The replacement theory is materially cleaner: a task-independent effect map
  `phi(q;G,X)` must not read y/reward; endpoint rewards define the low-dimensional
  projected tilt coefficient `a_D=C^dagger[-Cov(phi,y)]`; a shared tangent reaction
  operator `B_t(q)` maps this coefficient to a legal Fisher velocity correction.
  The task dependence is only `a_D` (plus an optional tiny latent adapter), so the
  model learns a response mechanism rather than a task codebook or route table.
- Effect-reaction feasibility gate passed narrowly.  On 32 train / 8 unseen,
  87.5% of tasks have positive projected descent.  A single response step changes
  no hard endpoint, confirming that `B_t a_D` must be integrated over the tilt
  parameter.  Three reward/reaction rounds solve one previously unsolved task:
  success 0% -> 12.5% and mean best fitted R2 0.2940 -> 0.3081.  The solved task
  improves 0.8528 -> 0.9656 without GT or network updates at evaluation.
- The result validates the mechanism, not performance.  Reaction/target cosine is
  only about 0.07 after 32-task training, and several tasks expose high-reward
  support without realization.  The next justified changes are more cross-task
  reaction training and a measured horizontal-lift consistency gate, not another
  direct endpoint predictor or per-task edge table.

- 2026-07-15 conditional-completion exact gate passed. On the 1,458-state exact
  small graph, K=16 raw score has exact-gradient cosine 0.599 and cross-seed
  cosine 0.338; shared-context conditional completion reaches 0.885 and 0.773.
  At K=32 these become 0.964 and 0.929. The compatible whole-path ridge control
  remains poor (0.373/0.134 at K=16), so merely regressing complete trace scores
  in a low-rank span does not solve the variance problem.
- The deterministic deep-target gate also passed. For `(x0+x0^2)^2`, one small
  negative semantic-gradient step increases complete compiled-trace probability
  from 0.0915 to 0.1258 (1.374x); every learnable root/operator/argument target
  edge rises, and rows never active in any shared context have exactly zero
  gradient. This verifies the probability-edge parameterization can express a
  coherent semantic correction locally without block-marginal projection.
- Cost is the remaining constraint: the strict deep gate used 1,583 hard graph
  executions for 64 contexts because it expanded every action of every reachable
  row. Deployment must rank a few bottleneck rows and amortize their conditional
  consequences; the all-row estimator is an endpoint-only oracle/teacher.
- The first 8-task endpoint adaptation improves mean expected fitted R2 by 0.0249
  versus the frozen reference and by 0.0191 versus raw score, and raises population
  R2>0.95 rate from 2.25% to 3.03%. Best-of-particle R2 and task solve rate do not
  change, so this is a semantic-geometry pass but not an algorithmic solve gate.
- A targeted unsolved task (`sqrt(x5) - (1+x5)^2`) isolates bridge realization.
  With 8 outer particles and 16 inner contexts, coherent local exploration finds
  an R2=0.9852 complete DAG. The task-local correction loss falls 0.316 -> 0.022,
  but free rollout remains unchanged and is reverted. The first implementation
  omitted zero-correction anchoring for the six unsupported particles; this repeats
  an earlier global-correction failure and must be fixed before judging the bridge.
- Zero anchoring alone does not fix the lightweight residual. Broadcasting the two
  discovered high-R2 modes to all sources by deterministic nearest-FR selection
  removes contradictory supported/unsupported supervision, yet the correction head
  still fails free rollout (bridge loss 1.24 -> 0.096). This is a correction-capacity
  or off-bridge realization failure, not endpoint support.
- Full task-specific field adaptation succeeds on the same exact source/target set:
  task 7 best R2 rises 0.8178 -> 0.9721 and expected fitted R2 0.0265 -> 0.1245.
  This validates algorithm one's revised role: initialize from the conditional
  reference, estimate task-local semantic support, then fine-tune the single field.
- The 8-unseen-task formal gate also passes but only modestly: task solve rate
  25% -> 37.5%, mean best R2 0.5780 -> 0.5973, expected fitted R2 -0.1953 ->
  -0.1786. Conditional endpoint descent alone improves expected R2 to -0.1728 and
  high-R2 population mass 0.98% -> 1.32%, but does not add a solved task.
- Probe support is now the dominant split. Two tasks were already solved; one
  unsolved task exposed a >0.95 coherent mode and was solved by full-field adaptation;
  the other five unsolved tasks had probe ceilings only 0.41--0.73 and correctly
  received no field update. Each task required roughly 6k--9k hard executions at
  K=8, contexts=16, six selected rows, so the exact estimator is not deployable.
- Results cleanup removed obsolete denoising, register/trace diffusion, SDDS,
  annealed-Poisson, initial-temperature, historical construction gates, old density
  smokes, and redundant endpoint-tilt diagnostics. Preserved `clean_benchmark`, all
  external baselines, all three RLFM result trees, the current reference checkpoint,
  graph representation gate, exact semantic-gradient gate, algorithm-one formal
  gate, and algorithm-two formal gate. Mainline results now occupy about 3.8 MB.
- Algorithm two's shared GNN correction remains insufficient even with packed RK2
  collocation: on supported task 7 its loss stays 0.669 -> 0.440 and free rollout
  does not change. The failure is the frozen-feature scalar head, not endpoint
  geometry or time sampling.
- A disposable task-local edge/time residual fixes this while retaining the field
  decomposition. It assigns four smooth time-basis coefficients per graph edge,
  projects them onto every current Fisher sphere tangent, and adds the result to the
  frozen conditional reference. It does not take GT, source ID, route ID, or endpoint
  labels as inference inputs; its parameters are fitted from task reward and removed
  after evaluation.
- Formal algorithm-two 8-task gate passes: success 25% -> 50%, mean best fitted R2
  0.5780 -> 0.7302, expected fitted R2 -0.1953 -> -0.0701, and population R2>0.95
  rate 0.98% -> 5.37%. Two new tasks reach best R2 0.9998 and 0.9994. Runtime is
  250.1 seconds total / 31.3 seconds per task on CPU.
- The improvement is reward accuracy, not yet symbolic recovery. The two new fitted
  expressions are semantically strong approximations/fibers but not clean symbolic
  matches to GT; one uses cancellation through an irrelevant variable. Larger
  evaluation must report symbolic equivalence, effective variables and structure.
- Of the six initially unsolved tasks, only two expose R2>0.95 modes under the fixed
  probe budget and both are realized by the adapter. The other four remain proposal-
  support failures. Extra 32 on-policy particles and standard graph escalation do
  not solve a representative deep task, so the next gain must come from a learned
  consequence/proposal model rather than more residual optimization.

- 2026-07-15 density-bridge smoke (32 train / 64 unseen) is an algorithmic failure,
  not a support or legality failure. Grammar K=576 has 32.81% R2>0.95 support, but
  learned best-of-8 success is 3.125%, population success 0.586%, and fitted-R2 mean
  is negative. Validity is 100% and constants are absent.
- The learned field is effectively stationary: mean root max probability changes
  0.129653 -> 0.129655 and decoded active-edge probability 0.163364 -> 0.163386.
  Outputs fall back to prior-favored `add/sub` expressions such as `sub(x0,x0)`.
- Numeric diagnostics are decisive: critic gradient cosine is -0.0008, potential/IPS
  cosine is -0.0154, and potential/IPS relative error is 315.6. The first potential
  epoch has kinetic energy 2.1e4, then collapses to about 2 while reward covariance
  remains around 1e-8. Loss reduction therefore reflects velocity shrinkage rather
  than reward-aligned transport.
- The optimized training step is no longer the primary blocker: GPU p95 is about
  0.71/0.78/1.12 s for compact/standard/full. A 32-task train completes in about
  84 seconds; the 64-task multi-budget endpoint evaluation costs about 12.5 minutes.

- 2026-07-15 representation audit: the existing five-layer, one-copy-per-primitive
  graph compiles only 28/119 locally materialized SRBench formulas (23.5%); raising
  depth to 12 improves this only to about 26.7%. The limitation is graph width,
  internal constants, and missing primitives rather than depth alone.
- Across all 133 SRBench metadata files, 129 formulas parse with the current parser.
  The four missing cases require asin, acos, and cot normalization. Formula depth
  reaches nine, variable count reaches nine, 74 tasks use non-unit internal
  constants, and individual formulas require up to 10 mul or 8 square nodes.
- A task-specific graph-template predictor is not justified by current condition
  generalization. Use one universal graph family with nested compact/standard/full
  induced views, escalating only from task-local reward evidence.
- The current semantic-annealing implementation is not the draft method: it evaluates
  one argmax expression per soft state and uses root-correlation times reachability
  as scalar mobility. The correct mainline needs E[d(C)] under complete categorical
  samples, its score-function Fisher gradient, and rank-one residual mobility.
- The implemented universal full graph has roughly 9.3k edges for a two-variable
  task, versus 1.6k in compact. Nested views are therefore not cosmetic: training
  and early test probing must use compact/standard, reserving full for support failure.

- OccamNet uses one categorical incoming edge per primitive argument slot and DenseNet-style access to all prior image layers.
- A five-layer, one-node-per-primitive schedule covers about 98.7% of parsable formulas in the current max-depth-4 SymbolicGPT dataset.
- Current `edge_flow` is unsuitable as the new implementation base: it contains historical trainer branches and imports missing modules.
- The existing large SymbolicGPT dataset always stores three input columns, so a genuine variable-shape validation requires a mixed-variable generated dataset rather than GT-based column cropping.
- Packed candidate-edge arrays plus segment reductions avoid a PyG dependency and padded dense adjacency tensors.
- The first formal 3-epoch run did not train three annealing generations. It only
  exposed 12/16 cached source pairs per task and remained far from convergence.
- Its root rows sharpened (mean max probability 0.173 -> 0.705), while compiled-GT
  ancestry probability and argmax match stayed at 0.119 and 0.117. The field learned
  output-node selection, not internal graph construction.
- Free-rollout inactive/active Fisher drift was 0.739. Soft reachability alone does
  not make inactive rows invariant.
- Shuffled conditions outperformed correct conditions (mean best fitted R2 0.260
  vs 0.208): the network reacted to D but its direction was not reward-aligned.
- The direct SDDS reverse-KL experiment was rejected. SDDS differentiates the log
  probability of sampled discrete solutions; our learned object is a continuous
  vector field on a product probability manifold. Mixing the two makes the sampled
  solution score and Fisher transport velocity an inconsistent objective.
- Numeric diagnosis found `protected_sqrt` had an infinite/NaN derivative at zero,
  even though its forward values were finite. This could silently corrupt soft graph
  semantic gradients.
- The former `p * (score - E_p score)` output is simplex-tangent, but it is not the
  unconstrained Fisher-Flow sphere parameterization: it suppresses rare-edge motion
  by p and Euclidean RK2+renormalization distorts Fisher geometry.
- Mainline now uses s=sqrt(p), ambient edge scores projected by
  `w = a - <s,a>s`, great-circle bridge targets, and product-sphere RK2 retractions.
- Every candidate edge now carries low-cost counterfactual output semantics (mean,
  scale, target correlation, affine residual, delta from current node, finite flag).
- Sphere-FM profile with 8 tasks x 8 sources: mean 0.169 s/update, p95 0.190 s.
- A second architecture bug was found in the edge GNN: outgoing messages were
  summed over every candidate destination without degree/mass normalization.
  One optimizer step changed the sphere prediction norm from 0 to 4.83 and the
  relative loss from 1 to 23.2. Probability-weighted mean aggregation plus
  LayerNorm removes this graph-size-dependent gain.
- A third cross-task bug was raw semantic scale: task/node mean, std and NMSE were
  fed directly to MLPs. Across cached tasks |y|max spans 0.37 to 12224. Signed-log,
  log1p, normalized-curve clipping and global LayerNorm make the field insensitive
  to target units while preserving semantic shape.
- After both fixes, a 64-task/50-step check stayed finite and reduced relative
  Fisher loss from 1.00 to as low as 0.49; the formal first epoch reached 0.473.
- The completed capacity-coupled sphere run reached relative loss 0.243 but still
  failed generation: learned/shuffled mean best R2 were identical (0.25028/0.25030),
  GT active probability/match stayed near 0.119, and inactive drift rose to 13.20.
- Capacity assignment is not representable by v(theta,D,t): a source target depends
  on which quota slots other particles already occupied, yet those particles are not
  field inputs. Conditional FM therefore averages the hidden group assignment.
- Post-hoc edge analysis found first GT divergence overwhelmingly in layers 0/1;
  target edge probabilities barely changed over ODE time. Outputs remained dominated
  by shallow unary expressions such as square(x0), x0, exp(x0), log(x0), cube(x0).
- A deterministic source-local reward/path MAP coupling raises selected-target high-R2
  rate from 5.4% to 18.0%, target mean R2 to 0.437, and preserves 3.61 target modes/task.
- Shared candidate banks recover a measurable condition gap, proving hidden task-specific
  candidate randomness was another averaging source, but complete graph realization remains
  weak: assigned-target edge match is only 0.237 and deeper layers are near random.
- The present dense-history graph structurally privileges shallow expressions. Layer-l rows
  contain variables plus every earlier node, so candidate counts grow to roughly 50--60;
  a correct deep edge starts near probability 0.02 while `square(x0)` can be recreated in
  every layer. Root restricted to the final layer then further rewards these shortcuts.
- New graph decision: layer 0 reads raw variables; later layers use the immediately previous
  layer with controlled raw-variable skips, and at least one argument must advance depth.
  Root selects meaningful nodes across all layers, excluding repeated deep identity copies.
- The attached theory correctly separates global Gibbs marginal transport from source-local
  semantic descent. Global OT cannot create support and introduces hidden population state;
  the practical mainline should use root-semantic gradients, a simplex mirror step, a
  source-conditioned active-row lift, and Fisher FM distillation.
- Current candidate edge semantics are local-node counterfactuals. They do not measure the
  downstream effect on the final root, which is the required semantic teacher.
- The external RLFM implementation does not alter the FM target. It multiplies each
  ordinary conditional-flow regression error by `exp(alpha * reward)` (or by an
  advantage against an optional learned value baseline) and clips the weight at 20.
- For the graph feasibility test a learned value baseline would introduce a second
  network unnecessarily. Use a detached within-task reward baseline and normalized,
  clipped exponential weights while keeping a single direct GraphVelocity model.
- The analytic semantic mirror prototype can reduce its probe-set soft-root energy,
  but preliminary query fitted-R2 became worse. It is therefore not justified as a
  training teacher and must remain disconnected from the RLFM feasibility test.
- The first RLFM adaptation fixed each shared source to the same candidate for every
  task. Reward then changed only gradient magnitude, never the task-specific endpoint
  law. Correct and shuffled conditions were consequently identical by construction.
- Faithful RLFM/CFM must sample a fresh independent source for each target sample,
  exactly as the external implementation draws fresh Gaussian noise for each action.
- Matched fixed-pair results are diagnostic only: control success 20%, RLFM 21%,
  correct-minus-shuffled mean best R2 approximately 0.001 for both. They demonstrate
  that weighting a non-task-varying coupling cannot recover conditional generation.
- The draft theory defines a separate valid branch: a single scalar potential trained
  by a self-normalized weak-Poisson objective and deployed through its Fisher gradient.
  It must not be mixed with RLFM weights or endpoint bridge assignments.
- Restricting root to the final layer and sharing exactly the same source bank across
  eight one-variable deterministic-target tasks recovered genuine condition control:
  exact hit 48.4% versus 14.1% under shuffled conditions. The remaining bottleneck is
  joint deep-edge realization, especially layer 1 (target probability 0.397).
- A uniform-over-active-layers Fisher loss did not help (28.1% hit versus 31.25% in
  the earlier mixed-source run). The main issue is not row-count normalization.
- A full-root scalar potential cannot replace the reference field: active relative
  loss stayed near 1 and inactive gradients were unstable. As a residual on the
  direct conditional reference it gave only a small improvement (48.4% to 50.0%).
- A cheap linear downstream consequence feature worsened exact hits to 35.9% and
  layer-1 target probability to 0.274. Nonlinear soft graphs invalidate that local
  root counterfactual; the feature was reverted rather than tuned.
- A depth-aligned top-down demand pass diffused at the high-entropy source end and
  did not improve the route (42.2% exact hit, layer 1 = 0.272); it was reverted.
- A mean-field pair compatibility factor for binary argument rows reduced FM loss
  but collapsed complete route realization (6.25% exact hit, layer 1 = 0.111); it
  was reverted. Lower row-wise loss is not evidence of joint graph correctness.
- A parameter-free gate computed from the model's own score-induced root ancestry
  also collapsed realization: 6.25% exact hit and layer-1 probability 0.106. At the
  high-entropy source end, an early wrong proposal suppresses the correct deep path
  and becomes self-reinforcing. Current predicted ancestry must not gate learning.
- The deterministic diagnostic incorrectly selected the checkpoint with the lowest
  instantaneous loss at one time value. Loss scales differ across bridge time, so
  this comparison was invalid. Using the final state after 512 steps gives the fair
  row-FM baseline: 51.56% exact hit, 14.06% shuffled, layer-1 probability 0.384.
- A single trace-coherent FM risk, defined as the smooth maximum of active-row
  Fisher errors for each complete target graph, improves exact hit to 57.81% and
  raises layer 1/2/3 target probabilities to 0.508/0.571/0.600. Shuffled-condition
  hit remains low at 12.5%. Root probability falls slightly (0.766 to 0.741), so the
  gain comes from deeper joint construction rather than sharper output selection.
- Trace-coherent FM is a useful structural correction but not yet a full solution.
  Four simple tasks are solved reliably, while the three most nested targets still
  have zero exact hits. Larger reward-only or unseen-task experiments remain gated.
- The apparent nested-target failure was partly an undertraining artifact. With 96
  complete bridge-time cycles, one complex target reaches 8/8 source hits and three
  complex conditioned targets reach 24/24, while shuffled conditions reach 0/24.
  The simplex graph, Fisher sphere field, and free ODE can therefore realize complex
  complete expressions without a planner or route input.
- A strict eight-task set (at least four real operations and depth at least four)
  does not yet pass the stability gate: 57.81% exact target hits and 68.75% fitted-R2
  successes after the same 1536 steps. Layer 1/2 remain the bottleneck at 0.667/0.653.
- Several apparent route misses are semantically equivalent fibers, e.g. reversing
  a subtraction under cosine; exact trace hit must therefore be reported beside
  fitted-R2 success, not used alone as the semantic gate.
- Failed targeted repairs were rejected rather than accumulated: Fisher-neighborhood
  recovery (single-task hit 50%), five GNN message layers (50%), direct variable
  edges (75%, no gain), endpoint epsilon 0.3 (75%, no gain), risk temperature 0.03
  (75%, no gain), and a nonlinear joint task-token fuse (eight-task exact 50%, high
  R2 64.06%).
- Low-t-focused sampling improves the hardest single task from 6/8 to 7/8 at 1024
  steps, but reduces the eight-task exact rate to 40.63%. It reallocates capacity
  rather than solving shared conditional construction and is not retained.
- The eight-task full batch consumes nearly a full 24GB GPU and can take 9--17
  minutes under contention. Formal scaling must use task microbatches/gradient
  accumulation while preserving shared-source construction; full-batch diagnostics
  are not an acceptable large-data trainer.
- The formal trainer still packs every task x source graph in one autograd graph.
  Its task batch option is not a memory microbatch, and evaluation recomputes the
  fixed task encoding at every ODE step.
- Current conditioning is not a true set encoder: it samples eight ordered probes,
  encodes y separately, averages variable curve tokens, then adds both embeddings.
  This is a weak representation for unseen-task X-to-y relations and cannot be
  cached independently of the changing graph state.
- The first 2000-task (1996 available) profile after adding DeepSets and exact task
  microbatching still costs 1.876 s p95 per 8-task x 8-source optimizer update.
  Ten epochs would take about 78 minutes, so compute remains above the accepted gate.
- The uniform 64-graph grammar bank has only 9.87% task support with fitted R2>0.95;
  mean best R2 is 0.472. This is a hard support ceiling: RLFM weighting cannot teach
  high-reward behavior that is absent from the sampled target graphs.
- Cost reduction should come from online semantic probes 8->4 and sources/task 8->4;
  the new all-point DeepSets token retains task information outside the ODE graph
  executor. Candidate support must be repaired with a GT-free structured grammar
  sampler before any formal RLFM optimization.
- Formal 1996/200 RLFM completed in 794 s training plus 277 s evaluation. It failed:
  learned success 1.0% versus structured prior 5.5%, and mean best R2 0.121 versus
  0.147. Root max probability sharpened 0.172->0.631, but reward-best complete-graph
  active match remained 0.158. The field learned a sharper grammar, not reward modes.
- Failure is strongly variable-count dependent. One-variable learned mean best R2
  improves over prior (0.397 vs 0.320), while 2/3/4-variable learned means are
  0.036/0.000/0.020 and underperform prior. Generated diversity is maximal rather
  than collapsed. The global DeepSets pool discards variable identity and must emit
  variable-specific (x_j,y) tokens for source nodes.
- Adding variable-specific DeepSets tokens is mathematically equivariant and passes
  unit tests, but the 512/100 gate still fails: learned success 1% versus prior 6%,
  and reward-best active match remains 0.156. Representation is not the immediate
  bottleneck.
- Standard exponential RLFM keeps every sampled low-reward graph active. With only
  four samples/task and about 0.15--0.25% absolute successes, maximum normalized
  weights stay near 2. The conditional FM optimum is therefore still an average of
  unrelated bad complete graphs. The next valid test is DSR-style top-25% support,
  with all non-top bridge weights exactly zero.
- DSR-style top-25% weighting does not repair the target-law problem. On the 512/100
  gate it obtains 1% task success and mean best fitted R2 0.133, below the identical
  structured grammar prior at 6% and 0.174. Correct-minus-shuffled mean best R2 is
  only 0.0066, so task conditioning remains negligible.
- The risk run is not a classic mode collapse: 800 endpoint samples decode to 799
  distinct expressions. It is an over-dispersed, task-agnostic grammar. Sharpening
  raises root max probability from 0.172 to 0.410, while the reward-best complete
  graph has only 0.155 active-edge probability and 0.155 active argmax match.
- The reward signal itself is too sparse for the present finite candidate law. In
  the final risk epoch only 0.049% of sampled targets exceed R2 0.95 and mean sampled
  reward is -0.289. Top-1-of-4 therefore usually means "least bad random graph", not
  a useful semantic endpoint. Zeroing non-top weights cannot manufacture absent
  high-reward support.
- Variable-specific tokens are correct infrastructure, not an empirical solution.
  Risk-seeking learned/prior mean best R2 by variable count is 0.404/0.435 (1 var),
  -0.019/0.123 (2), -0.020/-0.049 (3), 0.071/0.182 (4), and 0.043/0.009 (5).
  Multi-variable argument routing remains the dominant failure.
- Inactive drift is still structurally uncontrolled in free rollout: the risk run's
  inactive/active FR drift ratio is 5.50 even though inactive bridge regression loss
  is small. A row that is inactive for one sampled target is not globally invariant
  under a field trained on many incompatible targets; bridge loss alone cannot make
  target-specific ancestry an inference-time gate.
- Gate conclusion: do not run the 1996-task risk-seeking variant. The next repair
  must change how a reward-supported complete graph supplies a coherent conditional
  direction to all of its root and deep argument rows; it must not be another scalar
  reweighting, temperature tweak, or larger random candidate batch.
- Package audit found that one obsolete register-trace helper kept the whole register
  stack reachable from data generation, and two paper-result scripts kept the whole
  old edge-flow stack reachable for symbolic metrics. Removing those two accidental
  dependencies made it possible to delete the historical implementations cleanly.
- The runnable package now has one graph representation. RLFM and semantic annealing
  share state/model/geometry/rollout but live under explicit `baselines` and
  `mainline` namespaces with separate CLIs and checkpoint algorithm checks.
- The revised RLFM target law applies reward before FM: it samples one complete DAG
  from the full task-level top posterior and then draws fresh source noise. This does
  not average block marginals and does not multiply the same reward a second time.
- GT is limited to a declared train-cache warm-start candidate. Test caches set
  `bootstrap_candidate=None`; evaluation uses GT strings only for diagnostic metrics.
- The first 128/32 complete-posterior gate fails after ten epochs: learned/prior
  success is 3.1%/12.5% and mean best R2 is 0.205/0.290. Correct conditioning does
  beat shuffled by 0.054, so warm-start restores some task signal, but complete
  route realization remains weak (reward-best active match 0.160).
- Warm-start targets are sound (86.7% cache coverage, 87.9% sampled success, mean
  reward about 0.90), whereas the subsequent random-bank posterior has only 5.7%
  successful targets and mean reward about 0.33. The immediate root-cause test is
  therefore the warm-start boundary itself, not another reward temperature sweep.
- The warm-start-only boundary also fails on 128/32: unseen success is 0%, mean best
  R2 is 0.118, and correct conditions do not beat shuffled. Its terminal relative
  loss is still 0.395, so this experiment is underfit and cannot distinguish training
  realization from conditional generalization without a train free-rollout metric.
- The 512/100 complete-posterior run raises mean best R2 above prior (0.193 vs 0.174)
  and correct above shuffled by 0.043, but success is only 4% versus prior 6%.
  Seen-task free rollout is also poor (6.25% success, GT active match 0.127), proving
  that the final field does not preserve its own supervised complete DAGs.
- The 512-task warm-start-only field is the first useful RLFM baseline: unseen
  success is 21% versus prior 6%, mean best R2 is 0.356 versus 0.174, and shuffled
  success is 10%. Thus graph and task conditioning are learnable at this scale;
  indiscriminate reward refinement, not bootstrap, caused the earlier regression.
- Reward refinement must respect the project's success criterion. Complete-DAG
  candidates below R2 0.95 are now excluded entirely; tasks without supported good
  DAGs contribute no gradient instead of supplying a misleading least-bad target.
- Strict supported-only fine-tuning still catastrophically forgets the reference:
  unseen success drops from 21% to 2% after five small-LR epochs, despite residual
  relative loss near 0.09. A shared network update on 18.9% of task conditions is
  unconstrained on the remaining conditions; low local bridge loss is therefore not
  evidence that the global conditional field is preserved.
- Two-epoch expert replay preserves the useful reference: unseen success is 20%
  versus prior 6%, mean best R2 is 0.387 versus 0.174, and correct-minus-shuffled is
  +0.104. This is the first reward-refined RLFM baseline that does not collapse.
- The remaining weakness is structural rather than diversity: 800 samples contain
  677 unique expressions but average only 0.75 operators. One-variable mean best R2
  is 0.736, while 2/3/4/5-variable means are 0.274/0.163/0.239/0.342. Deep argument
  routing remains underlearned and the apparent overall gain is dominated by simple
  one-variable tasks.
- Scaling the canonical two-stage baseline to all 1996 available train tasks changes
  the conclusion materially: 200-task unseen success reaches 30% versus prior 5.5%
  and shuffled 10%; mean best R2 is 0.458 versus 0.147/0.214. Correct conditioning
  contributes +0.244 mean R2, so task averaging is no longer the dominant failure.
- More data improves every variable-count group over prior. Success for 1/2/3/4/5
  variables is 44.4/30.0/31.4/13.3/27.8 percent. Four-variable routing is the clear
  remaining weak group.
- Expression structure is still shallow: 1600 samples contain 1249 unique strings
  but average only 0.82 operators, with x0 and unary transforms most frequent. The
  baseline is now condition-sensitive and reward-useful, but it has not solved deep
  graph construction and must not be presented as the research mainline result.
- Pure amortized evaluation has no task-local reward feedback. When the encoded
  condition lands in the wrong basin, all K sources can follow the same wrong field;
  increasing K does not estimate the task condition more accurately. A bounded
  adaptation may therefore optimize only cached task/variable condition tokens using
  fitted-R2-ranked complete DAG bridges while freezing every field parameter.
- Unconstrained 4-step token adaptation is unsafe: it lowers mean best R2 by 0.061
  and success from 35% to 30% on the 20-task gate. The required controller skips
  solved tasks, requires a candidate reward gain of 0.05, and accepts a task-level
  adapted condition only when its population best R2 improves.
- The retained 8-step trust-region adaptation raises mean best R2 from 0.512 to
  0.604 with no success-rate regression (35% both), accepts 7/20 tasks, and costs
  0.56 s/task. It materially reduces some low-quality errors (for example 0.239 to
  0.843) but does not create an additional R2>0.95 solution.
- Increasing token steps to 16, adapting the full edge head, and differentiating
  through terminal FR rollout all fail to improve exact success; terminal training
  also costs 3.91 s/task. These variants were removed rather than retained as modes.
- Adaptation therefore remains an explicitly optional parameter-estimation step,
  not a claimed algorithmic success. It freezes GraphVelocity, uses no GT or expert
  cache, selects one task-level condition (not per-particle outputs), and reports
  both amortized and adapted metrics plus the acceptance/runtime budget.
- Freezing `GraphVelocity` was an implementation boundary, not a requirement of the
  single-field theory. A task-local copy of the velocity network is still one
  deterministic field shared by all particles for fixed D. It is admissible when
  the copy is updated only from observed task reward, anchored to the amortized
  field, evaluated as one whole population, and discarded after the task.
- A fair 8-step task-local field gate changes the field parameters by only about
  0.2% in relative norm, yet underperforms token-only adaptation: mean best R2 gains
  0.026 versus 0.092 and neither adds an R2>0.95 task. Small field changes can still
  flip unconstrained graph-edge argmaxes because a complete DAG requires several
  independent simplex decisions. This agrees with inactive/active FR drift near
  2.95 and shows why full-field adaptation is currently less stable.
- Whole-task acceptance prevents reported aggregate regression, but it is a safety
  controller rather than evidence of better field learning. The field option should
  remain explicit and reported separately until reward-supported complete DAGs or
  inactive-edge control improve.
- The 20-task gate has only one clean reward-supported realization case that the
  amortized field has not already solved: task_000017 has base best R2 0.896 and a
  cached complete DAG at 0.962. Adaptation fails to reproduce it. Other unsolved
  tasks have candidate ceilings below 0.95, so mixing support expansion into this
  diagnosis would hide the field-realization error.
- The current velocity adaptation redraws complete targets and sources at every
  gradient step and sets `inactive_weight=0`; its small global MSE anchor is not
  row-balanced. The mathematically coherent correction target is the corrected
  bridge velocity on target-active rows and the frozen reference velocity on all
  inactive rows, using one fixed source-target coupling throughout finite adaptation.
- After fixing the coupling, token-only midpoint loss on task_000017 moves only
  0.1289 to 0.1251 and field adaptation moves 0.1289 to 0.1283 in eight steps.
  A 64-step, top-1, same-source capacity diagnostic still lowers fixed midpoint
  loss only 0.1600 to 0.1417 and worsens free-rollout best R2 from 0.635 to 0.317.
- The adaptation schedule trains only t in [0.05, 0.95], while four-step RK2 first
  queries the field at exactly t=0 and then at eighth-grid collocation points. The
  wrong amortized initial velocity can therefore leave the teacher bridge before
  any supervised time is reached. Adaptation times must match rollout collocation.
- Including t=0 alone does not fix realization. Eight optimizer updates currently
  visit the eight RK2 times sequentially, once each; the last update optimizes only
  the last time and midpoint loss can increase. A finite adaptation objective must
  average the fixed bridge over all solver collocation times in every update. The
  time axis should be packed into the graph batch to avoid serial GNN overhead.
- Packing all eight RK2 query times into every update repairs the capacity gate.
  On task_000017 with one reward-best DAG and the same eight evaluation sources,
  64 updates lower midpoint loss 0.1600 to 0.0337 and reproduce R2 0.9625; 32
  updates already lower it to 0.0716 and produce best R2 0.9889. The graph and
  field can realize a deep task-specific target when the finite objective is coherent.
- The formal 20-task proposal/adaptation gate raises success from 35% to 55%.
  Frozen-flow K=32 proposals have 50% task support, only four unresolved supported
  tasks run field adaptation, and all four are accepted. Validity rises 90.6% to
  93.1%; proposal and adaptation cost 0.41 and 0.73 seconds/task respectively.
- On task_000017 the proposal finds `protected_log(x0)` without GT. Across all eight
  evaluation sources its six target rows move from 1--2/6 correct argmax and mean
  target probability 0.22--0.27 to 6/6 and 0.86--0.92. All eight endpoints decode
  to the target with R2=1. This is the first strict complete-edge realization gate.
- On all 200 unseen tasks, amortized/adapted success is 30%/42% and mean best R2 is
  0.459/0.533. Frozen K=32 proposals expose a high-R2 complete DAG for 40 unsolved
  tasks; all 40 are adapted, 24 succeed, and 16 remain realization failures. Thus
  current support ceiling is exactly 50%, and the next bottleneck is finite target
  realization rather than proposal coverage or threshold logic.
- Extending coherent adaptation to 64 maximum updates with exact active-row early
  stopping raises 200-task success to 44%; choosing the shortest graph fiber inside
  the R2>=0.95 support raises it to 44.5%, mean best R2 to 0.538, and lowers runtime
  from 709 to 627 seconds. A redundant 0.05 gain guard then incorrectly skips two
  already-qualified targets (base/target 0.947/0.996 and 0.932/0.963); the reward
  threshold itself is the sufficient gate.
- The final stable-fiber run removes that redundant gain guard and reaches 46%
  success (92/200), up from 30% amortized and 44.5% in the preceding gate. Mean
  best R2 is 0.542, validity is 93.9%, and accepted-population inactive drift falls
  from 2.28 to 2.02. Runtime is 530 seconds total on a shared GPU.
- Of 40 supported unsolved tasks, 32 now succeed and eight run the full 64 updates
  without realizing the target. Remaining examples include x2^2, yet the candidate
  bank supplies only a nine-row R2=0.973 approximation rather than direct square(x2).
  This is a GT-free grammar-proposal coverage/fiber-quality defect. The next change
  should guarantee canonical primitive fibers, not add more field steps or losses.
- The 512-task warm-start-only checkpoint is a meaningful lower baseline: unseen
  success 21% versus prior 6%, mean best R2 0.356 versus 0.174, and correct-minus-
  shuffled gap 0.105. Thus the graph and conditional GNN can generalize reward-aligned
  structure when high-quality complete DAG demonstrations are present.
- Posterior-only continuation increases mean generated operation count from 4.30 to
  7.39 while degrading R2. This directly matches the user's over-complexity diagnosis:
  low-quality structured-bank DAGs replace semantic expert paths with gratuitous deep
  operations. The appropriate RLFM baseline repair is expert replay in the complete-
  DAG posterior, not a complexity penalty.
- Ten epochs of fixed-bank expert replay still degrade success to 7%. Although expert
  targets occupy 20.8% of posterior samples, the remaining fixed random graphs are
  unrelated to the current policy. This is still not faithful RLFM sampling.
- The final baseline correction must collect complete DAGs from the warm-start field
  itself, score those task-conditioned samples, form the posterior over that on-policy
  set plus demonstrations, and pair selected DAGs with fresh independent sources.
- The universal graph was not the limiting factor: every one of the 133 known-GT
  formulas compiles and executes exactly. A separate numerical audit was necessary,
  because single-start coefficient refinement initially solved only 122/133 tasks.
  Fixed-budget deterministic multistart LM raises this to 133/133 while leaving the
  12-step reward evaluator unchanged.
- A graph envelope must not implicitly define the grammar prior. Per-edge weights
  made wide previous layers and duplicated primitives receive excess probability,
  producing gratuitously deep graphs and weak reward support. Assigning total mass
  by source category and primitive type fixes this structural bias and more than
  doubles the K=32 high-reward support rate.
- In sqrt-probability coordinates the categorical Fisher metric is four times the
  Euclidean metric. The potential branch originally omitted the resulting 1/4 in
  grad_F(phi), whereas the residual critic included it. Aligning this factor is
  required before interpreting temperature, mobility, IPS, or velocity norms.
- Reward escalation across graph budgets must preserve the probability state. Fresh
  random sources at every budget confound graph capacity with resampling luck; exact
  row/edge migration keeps common decisions and initializes only genuinely new rows.
- Search-time SRBench reward computation cannot repeatedly fit every graph on tens
  of thousands of rows. Fixed condition/reward subsets plus one final full-training
  refinement preserve the protocol while bounding adaptation cost.
- `to_string(..., simplify=False)` is still not a lossless protected-expression
  serializer because SymPy constructors can produce zoo/oo before simplify is called.
  Synthetic GT must use the structural protected AST string, and the parser must
  accept those primitive names directly.
- The 1--9-variable depth-6 distribution is meaningfully harder than the old
  depth-4 set. Its K=32 support failure occurs despite high validity, no constants,
  and high diversity, so the cause is sparse high-reward mass rather than collapse.
  K=64 crosses the 30% ceiling gate without changing the training estimator.
- Exact formula deduplication changes the problem materially. Repeated shallow
  formulas had inflated prior support and made the nominal unseen split easier.
  Support conclusions must be recomputed after leakage removal, not copied from
  the earlier generated corpus.
- A task-independent canonical primitive basis alone does not solve sparse support;
  K=128 remains near 20%. The accepted ceiling is an explicit union of independent
  grammar restarts, cached once, not a hidden increase of the K=8 residual estimator.
- 2026-07-15 numerical audit: independent K=8 complete-choice score gradients have
  cosine about 0.00--0.05 and norm about 7.4 times a K=1024 estimate. Residual value
  ordering is usable, but the high-dimensional direction label is not.
- The critic and weak-Poisson formula both pass analytic identity/square checks
  (gradient cosine about 0.999996 and potential/IPS cosine about 0.96). On the real
  compact graph, however, four empirical source particles do not identify a local
  velocity: weak loss falls while the direction stays nearly orthogonal to IPS.
- RLFM is the positive control. GT-reference training reaches 21% unseen success at
  512 tasks and 30% around 2000 tasks; on-policy replay reaches 33% and bounded
  task adaptation 46%. Fixed/off-policy reward refinement destroys the reference.
- The simplified compact reference passes a strict bottom gate: eight multi-variable
  tasks, 32 fixed sources/task, epsilon=0.3, and 800 updates yield 7/8 seen success
  and mean best fitted R2 0.896.
- The 128-train/16-unseen compact gate reaches 12.5% success and mean best R2 0.230,
  versus 0%/0.121 for the identical K=16 grammar prior and 6.25%/0.219 after target
  shuffling. Condition learning is real but still weak.
- Every first GT error in that gate is an argument row, mostly layer 2. Root sharpens
  while complete GT-edge probability remains low; root selection is no longer the
  primary failure.
- Success-supported shared correction still lowers unseen success to 6.25%, even
  with zero-correction anchors. It is disabled by default. A task-local correction
  is allowed only when that task itself supplies an R2>0.95 on-policy DAG.
- Layer-staged triangular flow failed the eight-task seen gate (87.5% -> 25%) and was
  fully reverted. Mixed compact/standard/full continuation also caused catastrophic
  budget forgetting and 0% unseen success; full-view training remains gated.

## 2026-07-15 multi-task endpoint-tilt correction

- The earlier algorithm-two result is task-local search/adaptation evidence, not
  evidence that a multi-task endpoint-reward-tilted conditional field was trained.
- The first shared implementation incorrectly used a second randomly initialized
  full GraphVelocity as the residual. Its final score layer moved only about 0.006
  in norm and changed no hard expression despite a falling bridge loss.
- The corrected model reuses the frozen reference task/graph semantic features and
  trains only a zero-initialized additive score head. This represents a velocity
  increment rather than a second unrelated conditional field.
- Stage-k rollout, endpoint correction and bridge targets must exclude the head
  currently being optimized. Otherwise the target moves with the optimizer and
  inactive rows self-copy instead of constraining the new correction to zero.
- On the corrected 32/8 gate, the constructed endpoint step raises selected active
  edge probability from 0.189 to 0.345; the learned correction/reference norm is
  0.036 and 6.25% of complete hard graphs change. The head is still rejected because
  task success does not improve with only eight optimizer updates.
- The corrected 512-task shared field passes the amortized gate. Starting from the
  same conditional reference and K=8 eval sources, stage one raises unseen solve
  rate 17% -> 32% and mean best fitted R2 0.311 -> 0.410. The shuffled-condition
  control reaches only 17% / 0.266.
- A second on-policy temperature stage raises the endpoint proposal success rate
  2.92% -> 5.44%, then improves unseen solve rate 32% -> 34% and mean best R2
  0.410 -> 0.430. Validity reaches 99.1%, constant rate falls to 0.9%, and K=8
  diversity remains 6.24 unique expressions per task.
- The second-stage shuffled control rises to 21%, so further cooling is not automatic:
  the conditional gap narrows and every additional head must remain gated.
- Low-cost task adaptation with K=16 and two complete-DAG samples per endpoint finds
  no new R2>0.95 support on the 20-task gate. It therefore performs zero updates and
  preserves the 50% K=16 amortized success rate. The remaining adaptation bottleneck
  is reward support, not residual realization under this bounded proposal budget.
- The official stage-two field reaches 43% success and mean best fitted R2 0.548 at
  K=16, versus 34% / 0.468 for the shuffled-condition control. More particles reduce
  the negative-R2 tail but also increase unconditional lucky hits, so K=8 remains the
  cleaner conditional-field diagnostic and both populations must be reported.
- A reward-only third stage raises correct-condition success 34% -> 36%, but shuffled
  success rises 21% -> 28%, the condition-success gap collapses 0.13 -> 0.08, mean
  diversity falls 6.24 -> 5.28, and on-policy operation count falls to 1.29. This is
  shallow unconditional cooling, not an acceptable conditional-field improvement.
- Promotion now requires both reward improvement and preservation of the
  correct-minus-shuffled success gap within 0.02. Stage three is explicitly rejected;
  stage two remains the official checkpoint.

## 2026-07-15 Tilt Matching theory audit

- The previous endpoint-target method is not Tilt Matching. It resamples a preferred
  hard DAG, moves the endpoint toward that atom and fits the corrected bridge. ETM/ITM
  instead keep samples from the current endpoint law and modify the conditional
  velocity through reward-weighted future-velocity residuals.
- The correct manifold analogue uses the current Fisher interpolant and its tangent
  `u`, the frozen current field `b_a`, and either
  `b_a + h r (u-b_a)` (ETM) or the ITM fixed-point target
  `b_a + (exp(h r)-1)(u-stopgrad(b_new))`.
- Formal eval currently performs no per-task temperature iteration. The bounded
  adapter only updates after already seeing R2>0.95 support and therefore cannot
  realize gradual cooling from medium-reward samples.
- Implemented Fisher ETM/ITM. Reusing the ODE source for the interpolant makes the
  conditional velocity residual nearly vanish; product coupling with an independent
  source is required by the stochastic-interpolant derivation.
- Treating the soft graph probability state itself as the rewarded endpoint also
  loses structural credit. The effective endpoint variable must be a complete graph
  atom sampled from that state, with reward attached to that atom and all inactive
  fibers retained source-wise.
- The 512-task complete-atom population has mean operation count 5.47 but only 1.06%
  R2>0.95 support. This removes shallow-graph bias while exposing sparse semantic
  support as the current bottleneck.
- Two task-specific risk-ITM steps on complete atoms improve the 20-task sampled
  success rate 25% -> 35%, mean best R2 0.491 -> 0.592, population mean R2
  -0.114 -> -0.086, and hard success 30% -> 35%. This is the first direct evidence
  that sampled reward can iteratively modify one task field and create new solves,
  but it remains far below the requested 90% gate.
- Four smaller (h=0.25) atom-ITM stages preserve the same total tilt but finish at
  35% sampled success and mean best R2 0.568, below the two-step (h=0.5) result
  35% / 0.592. Thus the remaining failure is not first-order annealing step size.
- The exact task-level conclusion is now clear: reward-response updates can create
  new high-R2 modes when a good complete atom is already sampled, but cannot solve
  tasks whose endpoint atom population has no high-R2 support. This is a support and
  structured-consequence problem, not a missing covariance formula.

## 2026-07-15 shared effect and horizontal-lift audit

- Jointly training the effect chart and reaction basis is degenerate: the old loss
  fell while projected-score magnitude and explained reward descent both fell. A
  flat effect chart can make its own reaction target disappear.
- Two-stage training removes that degeneracy. On the retained 32-task population,
  the y-free chart raises held-out explained reward-variance fraction from 0.145 to
  0.297 (0.368 with single-task micro-batches) while retaining nonzero effect
  variance and effective rank. The shared effect representation itself is feasible.
- The finite-difference lift fails independently: `J_phi U` diagonal stays near
  zero and free rollout does not change. This is a lift failure, not effect collapse.
- The active task signal is now the attachment's finite complete-endpoint shift
  `d_D=E_tilt[phi]-E_base[phi]`; the horizontal lift no longer receives the natural
  parameter `C^-1 c`, which belongs to a different statistical parameterization.
- The lift teacher is now the analytic minimum-Fisher map
  `U*=J_phi^*(J_phi J_phi^*)^dagger`. Local Jacobian rank, analytic `J_phi U*`, and
  GNN distillation error are measured separately before any larger experiment.
- Root-ancestry layer pooling improves the 16-task held-out explained fraction from
  0.321 to 0.386, but an unnormalised effect displacement still fails to cross hard
  DAG cells.  The analytic lift is locally correct while almost every argmax stays
  unchanged, showing that local coordinate inversion alone cannot reweight modes.
- Raw effect displacement is not coordinate-scale invariant.  Separating its unit
  direction from the annealing gain changes the 16/4 result from 0% to 25% unseen
  success and realizes one new R2=0.9656 expression from a 0.8528 reference sample.
- The solved task has R2≈1 endpoint support.  Unsupported tasks remain unchanged;
  the remaining ceiling is complete-DAG support/exploration, not a missing local
  Fisher tangent or coefficient-fit bug.
- A 32/8 probe-8 run confirms the same pattern: 25% success, mean best R2 0.334,
  with two of three high-support tasks solved.  More training tasks do not remove
  the support ceiling and can lower the shared response cosine (0.078), so this is
  not a simple data-size cure.
- Closed-form per-task coefficient fitting inside the pretrained response span was
  tested and rejected: active target cosine stayed 0.05--0.38 and success fell to
  12.5%.  The learned basis span, not only the estimated task direction, is missing
  some complete DAG transitions.
- Fixed root-curve effects were also rejected: affine-invariant output shape alone
  has insufficient structural information for route construction.  The active
  representation remains ancestry-aware complete-graph pooling.
- Coherent 4-row/2-sweep proposals raise explored high-R2 support from 9.4% to 25%
  on 32 tasks at 3024 graph evaluations.  The 32/8 field reaches 25% success and
  mean best R2 0.367, solving two R2≈1 support tasks and improving another task
  from 0.280 to 0.545.  This proposal is retained.
- Adding an explicit pooled root-source fingerprint to the basis only changes
  active cosine 0.1608 -> 0.1619 and leaves 16/4 success at 25%.  The coupling
  average is not explained solely by a missing root-state summary; do not keep
  expanding local features without a new operator-learning argument.

## 2026-07-16 projected covariance response

- Replaced normalized endpoint mean displacement with the formal projected score
  `a_D=C^dagger[-Cov(phi,error)]` and replaced reassigned endpoint targets with the
  complete conditional covariance operator target
  `B_t=E[(u-b)(phi(Q1)-m)^T|I_t]`.
- Directly supervising every column of `B_t` is more faithful than supervising only
  a few task contractions.  On 16/4 it solves `x0 -> cube(x0)`, fitted R2
  `0.8528 -> 0.9996`, but the amortized operator still has relative loss near one.
- Per-edge diagnostics localize the `exp(x2)` failure: five of six active rows are
  correct while the final layer input edge stays rank two.  The old feature path
  computed full candidate curves and then discarded their shape in y-free geometry.
- Adding affine-normalized candidate action curves and reachability to the reaction
  basis raises the formal 16/4 mean best R2 from 0.3473 to 0.5235 with 25% success.
  The target exp edge moves in the correct direction (`0.1192 -> 0.1398`, and up to
  `0.1752` in the nearest-route diagnostic), although it does not cross rank one.
- A five-step GT-free task adapter updating the pretrained basis improves reachable
  tasks, but does not fix the exp route.  Full-basis adaptation therefore rules out
  the last linear layer as the sole bottleneck.
- Two variants are rejected: hybrid root-curve effects collapse to 0% success, and
  the hand-written `root + reach * local_delta` consequence approximation worsens
  mean R2 because it ignores nonlinear downstream derivatives.
- Expanding covariance-operator training to 32/8 regresses to 12.5% success with
  relative loss 0.995.  Do not scale to medium; the remaining issue is correct,
  affordable downstream consequence information and joint active-edge coherence.
- 2026-07-16 continuation: off-bridge recovery replay was rejected. Pulling a
  free state to a distant GT endpoint caused active recovery losses 6--13 and
  inactive drift about 50; a public field without `theta0` cannot reconstruct a
  hidden inactive source value.
- Added a graph-level current-state token, deterministic shared source banks by
  graph signature, raw task-token edge conditioning, and small nonzero edge-head
  initialization. These are representation fixes, not new networks.
- Uniform-time 32/8 dense training reached a correct-vs-shuffled gap about 0.096
  but zero family hit and zero unseen success. Fixed RK2 steps 4/8/16/32 gave
  the same endpoint, ruling out ODE discretization as the main bottleneck.
- The cause was time-state leakage: almost every FM state already contains route
  evidence, so the field can learn an unconditional denoiser and never learn the
  task-conditioned direction at the common source. Training now assigns explicit
  mass to `t=0` and `[0,0.1]` while retaining the rest of the interval.
- After this correction, 8-task seen success reached 33% after 200 effective
  updates (mean seen best R2 0.359, condition gap 0.234, GT active argmax 0.343).
  A 32/8 run reached 12.5% train/test success with shuffled success 0 and test
  correct-shuffled gap 0.242. Condition sensitivity is now real, but complete
  early-to-root structural control is still not learned; reaction remains gated.
- Evaluation now separates `gt_choice_family_hit_rate` from
  `gt_expression_family_hit_rate`; exact choices alone wrongly reject equivalent
  graph fibers.
- 2026-07-16 historical-line audit: the accepted conditional RLFM stage-two field
  was not overwritten. It remains at
  `results/graph_flow/reference/conditional_rlfm_stage2/conditional_residual_flow.pt`
  with SHA256 `7e15678d660c48c076ed4041b42ae94b867bceedb3c8e5d565bd1a20deb2750c`.
  Its K=8 100-task result is 34% success / 0.430 mean best fitted R2, versus 3%
  grammar prior and 21% shuffled condition; the retained K=16 audit reached 43%
  success / 0.548 mean best fitted R2.
- The later 32/8 `t0_mass_v20` result (12.5% / 0.202) is a from-scratch
  universal-graph GT-family replacement experiment, not a regression of the
  promoted stage-two field. Treating that replacement failure as a reason to block
  all reward/reaction work incorrectly rewound the research line.
- Current config already points `reaction_stage.reference_checkpoint` at the
  promoted stage-two field. The real reproducibility gap is that the public
  `reference -> rlfm` defaults do not reconstruct the accepted two-stage iterative
  RLFM lineage. Preserve the accepted field as the performance anchor; migrate it
  to a larger graph only through an explicit gated distillation/replay experiment.
# 2026-07-17 projected tilt reaction correction

## Source-key finite endpoint tilt correction

- The projected basis initially still used the current deterministic source-to-
  endpoint bridge. Its residual (U-v_{ref}) was nearly zero, so query cosine
  stayed around zero even when endpoint rewards varied. This mismatched Tilt
  Matching, whose covariance requires multiple possible endpoints in the same
  intermediate region.
- The reaction target now uses a source-key systematic endpoint
  reparameterization: uniform weights are exactly identity, tilted weights
  duplicate/drop complete endpoint routes, and a small Fisher endpoint step
  produces the corrected bridge. No Hungarian/Sinkhorn or block marginal is
  used. The target is the finite bridge variation relative to the identity
  assignment, projected into the shared tangent basis.
- The new 16-task/K=16 profile has bridge-delta RMS 0.034, assignment changes
  around 0.22/0.16 for support/query, and query cosine 0.104 before training.
  A 32-step run reached query cosine 0.48 on high-signal batches (final sampled
  step 0.13), confirming that reward response is learned rather than averaged
  to zero.
- GT-free eval with the same frozen reference accepted 3/4 task adaptations;
  best-R2 mean improved 0.2715 -> 0.3764 and one task improved 0.019 -> 0.439.
  Success stayed 25% and samples remained mostly shallow variables/unary forms.
  Reaction is locally effective but cannot create a deep route absent from the
  reference endpoint support. The next bottleneck is reference basin coverage
  and source-key exploration, not another reaction loss.

## 2026-07-17 transfer diagnostic

- K=32 on four unseen tasks produced 3 no-support, 1 isolated-support and no
  distributed-support task in the first source bank. A second independent bank
  exposed high-R2 support for task_000003, proving that one small probe bank can
  misclassify support and reinforce a shallow surrogate.
- On the isolated `cube(x0)` support, the reaction improved mean minimum route
  margin from -0.203 to -0.090 but changed complete-hit rate from 1/32 to 0/32.
  The high-reward source itself was reassigned by systematic resampling, so the
  update destroyed the only exact mode while pulling other sources toward its
  shallow shared component `x0`.
- This is a coupling bug before a network-capacity problem. Source-key tilt must
  preserve every positive-advantage endpoint at its originating source and use
  the remaining source mass only to duplicate it into other basins.
- Support discovery also needs one bounded second source bank when the first
  bank has no high-R2 endpoint. It remains GT-free and is accepted only through
  measured endpoint reward; it does not create a symbolic target or block
  marginal.

- The previous critic -> PSD path was not an endpoint Tilt Matching estimator. It
  used per-edge counterfactual advantages and could not preserve joint route
  covariance.
- The projected reaction path now uses a task-independent Fisher tangent frame
  and solves only an r-dimensional task coefficient from centered endpoint
  rewards and bridge residuals. Evaluation performs fixed-source rollout,
  coefficient solve, line search, and re-rollout for up to three rounds.
- A bilinear scale degeneracy was found: unconstrained basis columns and task
  coefficients both shrank toward zero under ridge/MSE. Per-graph Fisher
  orthonormalization removes this gauge freedom. The same 16-task run changed
  coefficient norms from ~0.01 to O(1), and query cosine from ~0 to 0.26.
- Before orthonormalization, 4-task eval accepted no adaptation and had base =
  adapted best-R2 mean 0.2715. After it, the same frozen reference and K=8
  eval accepted 3/4 task updates and adapted best-R2 mean rose to 0.3764;
  population success remained 3.125%, so this is a mechanism signal, not a
  passed SR gate.
- One unseen task already had a probe candidate with fitted R2=0.984, but the
  fixed evaluation source bank improved only to 0.439. This separates support
  coverage/source-basin mismatch from coefficient fitting: the response frame
  can tilt an existing basin but does not yet transfer an isolated good route
  to a new source basin.
- Endpoint collection also exposed pathological LM/Jacobian cost for some
  coefficient-bearing random graphs. Collection now uses a bounded reverse-mode
  coefficient fit; long LM refinement remains for final candidates.
# 2026-07-17 reaction correction findings

- The projected reaction implementation had drifted from the stated algorithm:
  it trained on every reward level rather than only successful complete DAGs.
  This averaged shallow low-reward routes into the target and explained why
  margins could improve while complete hits decreased.
- A finite endpoint correction must be regressed at the corrected bridge state.
  Comparing `u(q_eta)` with `v(q)` is not a vector-field residual. Dividing the
  finite correction by eta is also wrong unless deployment multiplies the
  learned increment by eta.
- Inactive control must constrain the deployed combination `B(q)c`, not merely
  the basis columns. A direction can be accurate on every target row and still
  destroy hard decode through larger changes on unrelated rows.
- Strict support filtering gives strong evidence that endpoint reward tilt is
  viable when the shared reaction covers the route: one isolated cube support
  was amplified across all evaluation sources. After correcting inactive drift,
  the honest gain is smaller (2/16 -> 3/16) but still positive.
- The accepted reference has a 38% K=16 support rate on 100 train tasks, but the
  successful expressions are overwhelmingly one-variable unary/affine forms
  with 6--7 active rows. Scaling task count alone does not provide complex-route
  reaction supervision.
- For `x2*exp(x2)`, the reward support is the fitted surrogate `exp(x2)` with
  R2 about 0.99. The shared reaction represents its independent-source bridge
  only approximately (cosine about 0.70), and free rollout never crosses the
  final argument margin. This is now a reaction realization problem, not a
  missing reward or graph coverage problem.
# 2026-07-17 full-dimensional reaction findings

- The low-rank basis was removed from the active path. A two-layer full edge
  reaction GNN now reuses frozen reference task/node semantics and regresses the
  exact same-state corrected-bridge residual `u_eta-v_ref(q_eta,D,t)`.
- Independent support/query source banks expose a real transfer signal: after 32
  small meta updates, query active cosine reaches roughly 0.46--0.51. This is
  better than the retired low-rank mapping but still below the 0.85 mechanism gate.
- The old inactive metric was misleading because it averaged over inactive edges.
  Summing per complete graph and normalizing by route correction distance exposed
  cumulative irrelevant drift. An explicit inactive/active feasibility constraint
  can push the velocity ratio below 0.02 temporarily, but competes with active-route
  fitting and requires best-feasible checkpoint selection.
- On unseen `-x0^3+x0`, GT-free support-guided adaptation increased independent
  population success from 0--6.25% to 25--37.5% and raised median fitted R2 to
  about 0.85. The update was correctly rejected because endpoint inactive drift
  remained 0.12--0.25 rather than below 0.02.
- On unseen `x2*exp(x2)`, the available fitted surrogate `exp(x2)` improves route
  margins but never becomes a complete route on independent sources. This remains
  the joint-route realization failure.
- Frozen-reference support is sparse: only about 5/16 tasks at K=16, and one
  additional K=16 exploration bank raises this only to about 6/16. No-support tasks
  continue to contribute no pseudo-target.
- Exploration originally consumed a shared RNG and changed later tasks' fixed
  banks. Support/query/exploration seeds are now derived independently per task.

# 2026-07-17 middle-temperature reference and determinism findings

- The proposed Stage-0 endpoint law is numerically healthy: ESS is controlled at
  0.60, mean high-reward mass is 0.319, and 13/32 tasks contain positive deep
  high-reward mass. The failure is therefore not a missing target distribution.
- CUDA atomic graph reductions made the nominally deterministic ODE differ by
  about 1.1e-3 on repeated rollout and flipped hard choices near row boundaries.
  Replacing packed sums with stable `segment_reduce` makes repeated endpoints
  bitwise identical and restores 16/16 hard-choice determinism.
- The accepted frozen reference on the universal compact graph has 31.25% K=16
  task support, 5.27% population success, 0% deep support, condition best-R2 gap
  0.0966, and deterministic rate 1.0. It has real but task-heterogeneous condition
  signal and remains dominated by shallow successful basins.
- A frozen-trunk edge-MLP middle-temperature head did not change free rollout and
  reduced support to 28.125%. A graph-message residual head also produced no new
  support. These heads cannot rewrite the accepted reference's shallow codebook.
- Directly fitting the whole conditional field to the same fixed middle-temperature
  bridge pairs produced the first Stage-0 mechanism signal: on eight hard train
  tasks, support changed 0/8 -> 1/8, mean best R2 0.024 -> 0.143, and the correct-
  condition gap changed -0.167 -> +0.147. This stage was still rejected because
  deep support stayed zero and cumulative inactive FR drift increased.
- Post-hoc soft-reachability gating of an ungated accepted checkpoint is invalid:
  it changes the base dynamics before training and immediately reduced the fixed
  eight-task test success from 2/8 to 0/8. Reachability must be part of reference
  training from initialization or constrain only a newly trained increment.
- The next Stage-0 change must address multi-basin FM realization and inactive
  transport together. Adjusting beta, epochs, or reaction losses cannot fix this.
  The strict `phi -> a_D -> B_phi a_D` reaction remains disabled until support and
  deep-mode coverage gates pass.

## Attribution correction

- The accepted `conditional_rlfm_stage2` checkpoint was trained on the legacy
  five-layer graph. The middle-temperature experiments above forced it onto the
  `srbench_universal/compact` graph. Although the shared GNN can execute, row and
  edge meanings, primitive multiplicities and root candidates are different.
  Those experiments test graph migration, not the quality of the accepted
  reference, and must not be used to require reference retraining.
- Historical native-graph evidence remains valid: 34% task success on 100 tasks
  at K=8, 99.125% valid rate, 0.875% constant rate, and a 0.3066 mean-best-R2
  gain over the grammar prior. A fixed 20-task run reached 40% success versus
  20% with shuffled conditions. The K=16 support pool contains 38/100 tasks.
- The correct next step is to train the strict independent-source covariance
  reaction on those support-bearing tasks. Reference coverage enhancement may
  continue later, but only on the checkpoint's native graph and without blocking
  the reaction mechanism gate.
- 2026-07-19 implementation audit: the packed graph already retains each local `GraphSpec`, and `execute_hard_choice_batch` can evaluate a coherent batch of complete DAG choices. The distributional quotient implementation therefore does not require another graph representation or decoder; it can be isolated as a semantic geometry module over the existing simplex state.
- The currently running Stage-0 checkpoint is only a conditional syntax reference candidate. Until `J_\Phi v_ref` is measured and removed, it is not justified to call it vertical. A small condition gap is neither a pass nor a failure by itself.
- 2026-07-19 theory refinement: the RKHS is an ambient semantic space, while the realizable semantic object is the possibly stratified image `Z_X = Phi_X(Q)`. A learned latent is justified only as a local chart/tangent model of this image; it must be constrained by reconstruction, local metric preservation, and pushforward/commutation tests. Ambient Hilbert straight lines are not generally liftable because the product-categorical family is non-convex.
- Functional Flow Matching supplies a measure-theoretic FM construction in a separable Hilbert space, but it does not guarantee invariance of `Phi_X(Q)`, finite-probe identifiability, or a horizontal lift. Its role is upper-level motivation, not a proof that the proposed semantic path is realizable.
- A discrete-flow branch can fairly test the lower transport only if it shares `GraphSpec`, endpoint law, task condition, budgets, and evaluation. Its hard-DAG CTMC semantic pushforward is the generator `L phi`, and its reachable set is a positive jump cone, not the linear image `Im J` used by the simplex branch.
- External endpoint samples should estimate the reward-tilted semantic law offline. They reduce online variance but introduce a proposal distribution; solver-assisted samples require explicit provenance and either importance correction or an explicit solver-augmented base law.
- The first real reachability diagnostic exposed a false-positive failure mode: independent online KME samples gave mean reachable energy 0.993 and commutation error 1.9e-4, yet the cross-seed Fisher-lift cosine was only 0.043 and the raw Jacobian condition number was 1e4--1e5. High `kappa_reach` alone is meaningless when near-null singular directions are retained.
- A fixed five-component completion proposal, importance reweighting, ESS tracking and rank truncation improved the K=320 cross-bank lift cosine to 0.481, ESS to 0.653 and condition numbers to roughly 40--85. Mid/high-time cosine was 0.47--0.76, while low-time cosine remained 0.13--0.32. Therefore the continuous semantic lift is locally plausible but not stable enough for full-time deployment; the reference must own early structure and exact MC lifts remain teachers only.
- 2026-07-19 live audit: `gt_family_marginal_stage0_warm1600x20` is healthy at the process level and has reached epoch 9/20 after about 3.17 h. Epoch time is roughly 19--20 min. Its logged `condition_bridge_gap` rose from 0.157 to 0.750, but active/relative Fisher losses are non-monotone and low-time relative loss remains about 0.82, so this is condition-separation evidence on teacher bridges, not yet free-rollout success.
- The discrete 32/8 mechanism gate completed after the CTMC row-mass fix: valid rate 0.9375, mean unique expressions 8/8, best-of-8 success 0.125 and population success 0.015625. This proves the isolated backend runs and remains diverse, but not that its task condition or semantic transport is effective.
- Static audit shows semantic endpoint laws, a semantic velocity module and an exact Fisher lift exist, but the public `train_graph_mainline.py` does not yet wire tilted semantic endpoint pairs into a trained semantic velocity and then into rollout. The continuous semantic mainline is therefore geometry/diagnostic infrastructure, not yet a completed formal training pipeline.
- Focused regression after the audit passes 65 tests in 95.23 s across reference, KME/Jacobian/lift, endpoint-law, local-chart, semantic-field and discrete-flow modules.
- Fresh small-graph reward-tilt test: for four formulas and five times, four independent K=256 complete-DAG banks gave `Cov[psi,R]` cross-seed cosine about 0.992--0.999 with norm CV mostly below 0.10. The upper semantic reward direction can be estimated stably when the proposal has broad reward variance. This does not establish correctness under missing reward modes.
- Fresh small-graph semantic image test: 16 ambient RFF dimensions had participation rank 1.43 and 95% variance rank 2; at t=0.9 task 1-NN accuracy was 91.7% and between/within distance ratio 5.26. This is evidence of low-dimensional, task-separated branches in the toy image, not evidence of literally disconnected manifolds.
- Native five-layer probe using the completed depth-balanced reference on four held-out tasks: semantic participation rank 3.86, 95% variance rank 7, high-t task 1-NN 68.75%, and between/within ratio only 1.39. Reward-tilt direction remained numerically stable (mean cross-seed cosine 0.901), but reference best fitted R2 averaged only 0.039 on those four tasks. Thus signal variance is not the main issue there; endpoint support bias/quality is.
- Mathematical correction to the "separated submanifolds" intuition: the interior product simplex is connected and the KME map is continuous, so its full image is connected. The defensible object is a stratified/branched semantic image with narrow low-temperature basins and nonuniform local rank, not a disjoint union of manifolds. Current data supports local low rank and late-time clustering, but not topological disconnection.
- The current semantic FM loss is plain Euclidean MSE. Exact equivalence to Fisher horizontal FM requires the quotient metric `delta_u^T (J J^T)^dagger delta_u` (or an explicitly whitened/isometric chart). Until this is wired, semantic-space and simplex-space losses are not formally equivalent.
- 2026-07-19 semantic-definition correction: executing complete DAGs sampled from a diffuse intermediate simplex is a formally valid expectation but not a stable local semantic label; sampled routes jump across unrelated syntax basins.  The formal map must instead be endpoint anchored: corrupt a clean complete-DAG atom with a known Fisher kernel and train a y-blind denoiser `E_omega(Q_t,X,t)` against the clean expression's functional kernel feature.  Squared denoising regression then estimates the posterior KME `E[zeta_X(C_1)|Q_t,X]`, including the correct prior mean at pure noise, without assigning execution semantics to the corrupted graph itself.
- The old `semantic_training.py` objective is a single selected endpoint chord and therefore cannot define a reward-tilted semantic law.  It must leave the public mainline.  The replacement keeps all expression/reward pairs, constructs Gibbs weights at adjacent temperatures, uses an exact maximal-diagonal coupling between the finite marginals, and tests the resulting semantic velocity through the learned map's Jacobian before any amortized semantic field is trained.
- The learned semantic map should be a graph-shaped neural denoising executor, not the fixed numerical soft executor.  It reads only `(q, GraphSpec, X, t)`, propagates probability-weighted candidate-node tokens through primitive/layer-aware learned updates, pools the root simplex and predicts the clean endpoint functional feature.  `y` and reward are forbidden inputs.
- 32-task endpoint-anchor audit: 30 tasks have compilable clean families and 98 clean endpoint records.  After subtracting the fixed train-corpus feature mean, the target semantic anchors have effective rank 8.75, mean between-task distance 1.115, and exactly zero within-task equivalent-family spread.  Therefore the target semantic space is neither collapsed nor inconsistent; a failed denoiser gate must be attributed to the learned map/training support, not the clean functional anchors.
- Tilt Matching does not require assigning an intrinsic semantic value to an intermediate state.  Its intermediate interpolant is only the conditioning variable in `b_{t,a}(q)=E[U_t^a|Q_t^a=q]`; endpoint reward enters through the exact Esscher reweighting or the covariance/ITM regression target.  On the graph simplex this can be applied directly to deterministic complete-DAG endpoints and independent fresh sources, eliminating the learned intermediate semantic map from the formal path.
- A fuzzy simplex has no unique task-independent semantic distribution.  `C~product(q)` defines one model-induced pushforward law, while `P(C_1|Q_t=q)` is a different posterior that depends on a specified endpoint prior, source law and corruption kernel.  A reference rollout probability state is not automatically calibrated as either one.  Deterministic complete expressions have unambiguous functional semantics; intermediate states may remain conditioning variables without being semantically executed.
- The proposed finite-bank formula needs correction: a Bayesian endpoint posterior is `alpha_i(q,t) proportional pi_i K_t(q|e_i)` only when `K_t` is the actual corruption likelihood and `pi_i` is the endpoint prior.  Multiplying `pi_q(C_i)` by an arbitrary Fisher similarity double-uses q and is not a derived posterior.  An analytic barycentric chart is defined everywhere but does not by itself remove semantic covariate shift or bank-coverage error.
- Discrete Flow Matching likewise avoids intermediate semantic execution: it learns the endpoint posterior `p_{1|t}(x_1|z)` and obtains a legal CTMC probability velocity by marginalizing conditional paths.  This makes DFM especially natural for joint symbolic routes, but it is not logically forced; continuous Fisher FM/Tilt Matching is still valid if exact deterministic-endpoint regression realizes complete routes.  The fair decision is a matched continuous-TM versus coherent-corruption CTMC gate with the same endpoint law, rewards and budgets.
- 2026-07-19 latent baseline correction: a deterministic ODE whose source is only
  one of finitely many semantic atoms cannot split an atom's `1/N` mass into an
  arbitrary Gibbs target. Independent CFM targets without retained source entropy
  regress toward conditional means. The implemented baseline therefore carries an
  independent `U(0,1)` source fingerprint through the field; inverse-CDF Gibbs
  assignment makes the target deterministic conditional on that key while leaving
  the transported state in the audited semantic coordinate space.
- Register DFM has a materially different and testable inductive bias: complete
  construction blocks are refreshed by a legal CTMC while the denoiser observes
  the numerical curves of currently written registers. This preserves joint
  operator/argument decisions and exposes intermediate symbolic semantics without
  assigning a function to a diffuse product-simplex state.
- Formal register-DFM profiling found 91.44% compiler coverage (1463/1600), 3084
  extra reward-weighted modes, about 0.35--0.50 seconds per steady GPU step, and a
  healthy initial loss decline from 5.17 to roughly 1--2. The result is not yet a
  quality claim; free-rollout R2 and population success remain the deciding metrics.
