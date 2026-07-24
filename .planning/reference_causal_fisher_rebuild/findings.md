# Findings

## 2026-07-20 starting evidence

- The completed GT-family marginal Stage-0 reference has valid rate about
  0.951 but only 0.000625 GT-family hit, mean generated operator count 1.856
  versus GT 4.735, and 71.4% of outputs have at most two operators.  This is a
  coherent-route failure, not merely insufficient training time.
- Layer-balanced training reduced mid/high deep-row loss to roughly 0.25 while
  source/deep-low loss stayed near 0.83.  The GNN can refine an exposed route;
  it cannot select and open a deep route from the diffuse source under the
  current target law.
- Deterministic source-keyed family assignment did not solve the problem:
  source loss remained about 0.77--0.97 and family hit remained zero.  The
  arbitrary source fingerprint is not a reliable persistent mode variable.
- SACB solver-oracle bridge imitation reduced bridge loss but reduced free
  rollout R2 and validity.  That objective is excluded from the rebuild.
- The canonical target must preserve the compiler's original AST/depth.  A
  minimum-active-row or shortest-fiber rule would recreate the observed shallow
  bias even if optimization succeeded.
- The causal bridge is a training-path change, not a new planner.  At a given
  time it moves only a causally valid active frontier (root, then upper
  arguments, then lower ancestry), while inactive rows remain exactly at the
  source.
- The current data cache already exposes `bootstrap_candidate` as the first
  compiled GT-family member, so the rebuild can use a deterministic canonical
  endpoint without adding a new planner or target cache.
- The active runner only accepts `family_marginal` and
  `source_keyed_family`; the new law must be explicit so old diagnostics cannot
  silently remain active through a default.
- `GraphSpec` and packed batches already carry `row_layer`, `row_is_root` and
  `root_row(s)`, which is sufficient to define a top-down causal frontier
  without expression-specific heuristics.
- The existing loss API can use the current causal frontier as its active set.
  All completed, future, and truly inactive rows then share an explicit zero
  velocity target through the inactive term, preventing future layers from
  moving prematurely without adding an auxiliary loss.
- The reference wrapper was overwriting checkpoint provenance with the old
  family-marginal labels.  Provenance must be derived from the configured
  endpoint law/bridge or the new run would be indistinguishable from a rejected
  historical objective.

## 2026-07-20 disjoint causal gate

- The 32/8 gate passed execution and conditioning diagnostics but failed
  promotion.  Train diagnostic success reached 31.25% with a learned-minus-
  shuffled best-R2 gap of 0.214; unseen mean best R2 improved over prior by
  0.161 and over shuffled by 0.118, but unseen exact success remained zero.
- Low-time relative Fisher loss fell from about 0.81 to 0.32 and train
  GT-expression-family hit became nonzero (4.69%).  This is evidence that
  causal target exposure helps; it is not enough for deployment.
- The disjoint schedule allocated roughly one sixth of generation time to the
  root on deep routes.  Its analytic target speed was therefore amplified by
  the number of stages, while completed route rows were subsequently treated
  as zero-velocity rows.  Root terminal max probability stayed about 0.39 and
  inactive drift rose to 7.57.
- The next correction is structural: nested causal activation.  Root remains
  active for the whole trajectory; successive layers join later, and the
  lowest active layer joins by t=0.5.  This keeps causal information ordering
  without imposing short, irreversible decision windows.

## 2026-07-20 nested causal gate

- Nested activation reduced inactive drift from 7.57 to 0.85, increased root
  terminal max probability from 0.39 to 0.58, doubled the train family-hit
  rate to 8.59%, and increased generated expressions with at least five
  operators from 1.6% to 10.9%.
- Train success remained 31.25%, but shuffled success fell from 18.75% to
  6.25%; the learned-minus-shuffled mean-best-R2 gap rose to 0.357.  The field
  is using the task condition rather than behaving as a purely grammatical
  flow.
- Unseen 8-task exact success remained zero.  With only 32 tasks and random
  time draws, this does not justify a formal run, but it also does not falsify
  the mechanism: all structural and conditioning diagnostics moved in the
  predicted direction.
- Random time sampling omitted source or entire causal frontiers in some
  epochs and made depth/time metrics incomparable.  Formal causal training now
  cycles fixed source/early/mid/late strata; this is coverage of the defined
  path, not an additional objective.

## 2026-07-20 96/24 stratified top-down result

- The larger gate reached 16.7% unseen success versus 8.3% shuffled, a
  learned-minus-shuffled mean-best-R2 gap of 0.253, valid rate 0.979, root max
  probability 0.608 and inactive drift 0.613.  Stable task-conditioned signal
  exists, but the reference is not promotable.
- GT active argmax match remained 0.28 and complete GT-family hit remained
  zero.  About 74.5% of samples still had at most two operators; variables and
  one-step unary expressions dominated.
- Root-first ordering is therefore causally wrong for this graph: it commits
  to a final-layer node before that node's argument choices and semantics have
  formed.  The field learns a confident but shallow root, and later layers
  cannot repair the discrete choice.
- The same canonical endpoint and nested Fisher bridge will now use bottom-up
  semantic construction: lower active rows start first, upper rows join later,
  and root joins last after final-node semantic curves are available.  This is
  a path-order correction, not a new network or objective.

## 2026-07-20 bottom-up gate

- Bottom-up ordering restored structural complexity: mean generated operator
  count rose to 3.66, 28.1% of samples used at least five operators, and only
  40.6% used at most two.  It therefore fixes the shallow-construction symptom.
- It did not preserve task direction: unseen success stayed zero, learned-minus-
  shuffled mean-best-R2 gap fell to 0.043, validity fell to 0.953 and inactive
  drift rose to 1.75.  The field generated diverse complex graphs without a
  reliable target.
- The final bridge-order experiment starts both root intent and the lowest
  active input layer at t=0, keeps both moving, and introduces intermediate
  layers bottom-up.  It directly combines the two independently verified
  effects.  If it cannot preserve both condition gap and complexity, bridge
  ordering is no longer the primary repair target.

## 2026-07-20 bidirectional gate and final route choice

- Bidirectional ordering recovered train condition sensitivity (31.25%
  success versus 6.25% shuffled) but unseen success remained zero, inactive
  drift was 1.55, and 84.4% of outputs still used at most two operators.
- Any schedule that activates root at t=0 retains task intent but leaves weak
  deep edges below argmax; delaying root restores complexity but loses task
  direction.  Further bridge-order variants are not justified.
- The selected reference path is nested top-down activation with deterministic
  time strata.  It gave the best 96/24 result: 16.7% unseen success versus
  8.3% shuffled, mean-best-R2 gap 0.253, validity 0.979 and inactive drift
  0.613.
- The remaining complete-route bottleneck will be tested once with the existing
  trace-coherent Fisher risk, replacing (not augmenting) layer-balanced MSE.
  This is the final reference-objective gate before stopping structural search.

## 2026-07-20 trace-risk result and selected implementation

- Trace-coherent risk increased train GT-family hit from 8.6% to 10.2% and
  retained a strong seen condition gap, but unseen success stayed zero and
  inactive drift worsened from 0.85 to 1.13.  It is not the formal objective.
- The selected implementation is canonical GT endpoint + nested top-down
  causal Fisher bridge + deterministic time strata + layer-balanced FM.  It is
  selected by actual 96/24 free-rollout performance, not on-bridge loss.
- This reference remains a mechanism-level improvement, not a passed strong
  reference: 16.7% unseen success is far below the required support gate and
  complete GT-family hit is zero.  Do not launch the 1600-task formal run yet.
- The next bottleneck is representation: the task encoder/root and edge message
  path must coordinate complete deep routes.  Further endpoint laws, bridge
  orderings or auxiliary losses would now confound that diagnosis.

## 2026-07-20 full-run numerical sparsification

- The formal run uses a semantic-execution threshold of `1e-4`.  Probabilities
  below the threshold are omitted only when aggregating soft node/root curves;
  the simplex state, Fisher geometry, raw edge features, message scores and
  output tangent remain dense.
- Every row retains at least its maximum-probability edge, so semantic execution
  remains normalized and finite even under an overly large threshold.
- Focused tests confirm that dropping a `1e-8` semantic contribution changes
  the root curve by less than `1e-5`, and a dropped edge in a nontrivial simplex
  can still receive nonzero velocity.  This avoids the historical dead-route
  failure of reachability/output gating.
- The 8-task threshold smoke passed with p95 9.49 seconds/step and 100% compiled
  GT endpoints.  The requested 1600-task/20-epoch run was then launched on GPU0.
