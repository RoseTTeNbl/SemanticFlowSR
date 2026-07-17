# GT Reference Stage-0 Rebuild

## Objective

Train a native five-layer conditional Fisher reference field that provides
reward-bearing, structurally nontrivial endpoint populations for the later
cross-task tilt-reaction stage. GT is train-only supervision; evaluation and
adaptation never read GT traces.

## Decisions

- Reference targets are complete GT-family DAG atoms only. Grammar and
  on-policy reward targets are excluded from Stage 0.
- Each source fingerprint is deterministically assigned to one of 1--4
  genuinely distinct equivalent GT traces. Assignment never changes across
  epochs and uses no global matching.
- The endpoint keeps inactive rows equal to the source and uses fixed
  `epsilon=0.20` on active rows.
- Training uses one complete-bridge Fisher FM objective, split into active and
  inactive diagnostics. Reward and complexity do not enter this objective.
- Soft reachability is an input feature, not a hard output mask, until an
  end-to-end trained gated model proves it does not suppress deep routes.
- The accepted historical RLFM checkpoint remains a baseline and rollback
  anchor; it is not overwritten.

## Phases

- [in_progress] R0: add honest reward/structural/GT-family support auditing and
  cache validation for genuine trace-family diversity.
- [complete] R1: implement the isolated GT-reference target collector and
  deterministic source-to-family assignment.
- [complete] R2: implement depth/operator/variable-balanced task replay and the
  low-time conditional FM schedule without adding auxiliary objectives.
- [in_progress] R3: run mechanism gates, then 100/32 native-graph training and
  promote only if reward, structural, condition and inactive gates pass.
- [pending] R4: freeze the promoted reference and build offline covariance
  reaction data with independent source/product coupling and leave-one-out
  reward coordinates.
- [pending] R5: validate annealed reaction on held-out tasks before scaling.

## Promotion Gates

- valid rate >= 0.98 and constant/invalid rate <= 0.05;
- K=16 unseen reward-support task rate >= 0.70;
- unseen population R2>0.95 rate >= 0.10;
- successful non-shallow support fraction >= 0.25;
- deep-GT structural support is reported separately and must improve materially
  over the historical native checkpoint;
- correct-minus-shuffled best-R2 gap >= 0.15;
- inactive FR drift ratio < 0.02 and deterministic rollout rate = 1.0.

## Failure Rules

- Low bridge loss with weak free rollout is a realization failure, not success.
- High fitted R2 from a shallow surrogate is reward support but not deep
  structural support; never merge these metrics.
- If train family hit is high but condition shuffle is unchanged, fix task
  conditioning/low-time information flow rather than adding reward refinement.
- If train family hit itself fails, fix graph-message representation or bridge
  realization before increasing dataset size.
- Do not train reaction until the reference support gate passes.
