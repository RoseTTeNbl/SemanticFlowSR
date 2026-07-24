# GT Reference Stage-0 Rebuild

## Objective

Train a native five-layer conditional Fisher reference field that provides
reward-bearing, structurally nontrivial endpoint populations for the later
cross-task tilt-reaction stage. GT is train-only supervision; evaluation and
adaptation never read GT traces.

## Decisions

- Reference targets are complete GT-family DAG atoms only. Grammar and
  on-policy reward targets are excluded from Stage 0.
- Stage 0 samples complete endpoints from each task's GT-family law and trains
  the conditional marginal Fisher velocity. It does not expose route IDs and
  does not freeze a source onto one permanent endpoint route.
- The endpoint keeps inactive rows equal to the source and uses fixed
  `epsilon=0.20` on active rows.
- Training uses one complete-bridge Fisher FM objective, split into active and
  inactive diagnostics. Reward and complexity do not enter this objective.
- Soft reachability is an input feature, not a hard output mask, until an
  end-to-end trained gated model proves it does not suppress deep routes.
- The accepted historical RLFM checkpoint remains a baseline and rollback
  anchor; it is not overwritten.

## Phases

- [complete] R0: add honest reward/structural/GT-family support auditing and
  cache validation for genuine trace-family diversity.
- [complete] R1: implement the isolated GT-reference target collector and
  deterministic source-to-family assignment.
- [complete] R2: implement depth/operator/variable-balanced task replay and the
  low-time conditional FM schedule without adding auxiliary objectives.
- [complete] R3: run mechanism gates and depth-balanced native-graph training.
  The rebuilt reference was rejected: low-time/deep realization, condition gap
  and inactive drift all failed promotion.
- [in_progress] R4: build a provenance-locked multi-solution endpoint cache,
  train a cache-conditioned reference and the y-blind reaction in parallel,
  then perform a short Phase-2 residual alignment. The old single-edge basis
  has been rejected by an analytic span gate; the coherent route-chord basis
  passed its 32-task representation/convergence gate. The next blocking check
  is semantic mode selection with good and decoy complete DAGs, not more steps
  on the same clean family.
  The task coordinate is now fitted from mode rewards in the frozen semantic
  coordinates; per-source QR rotations and bridge-target coefficient fitting
  have been removed from the active route-basis gate.
- [pending] R5: validate annealed reaction on held-out tasks before scaling.
- [complete] R6: remove superseded result runs and isolate the active
  solver-reaction implementation from historical mainline dispatchers.
- [pending] R7: implement the 3--5 round task-time endpoint-pool adaptation
  loop and report zero-shot separately from solver-assisted adaptation.
- [complete] R8: replace the direct-residual diagnostic with the endpoint
  consequence SLFM estimator: reward-ridge task direction, centered semantic
  scores, per-endpoint weighted residual targets and Fisher MSE.  Validate on
  fixed train/held-out tasks.  The corrected implementation failed the
  cross-task gate, so GT-free free-rollout and formal scaling remain blocked.
- [complete] R9: separate fixed executor consequence coordinates from an
  independent y-blind semantic pullback operator; use independent source and
  endpoint product samples plus OAS-stabilized task-direction inference.  The
  representation ceiling passed, but the conditional-covariance regression did
  not generalize, so formal scaling remains blocked.
- [complete] R10: directly audit conditional-covariance signal strength and
  stability across generation time, then compare no-reference, historical
  reference and solver/oracle endpoint pools before deciding whether the
  continuous simplex flow or the reference construction is the bottleneck.
- [in_progress] R11: restore a strong condition-sensitive reference using
  train-only GT plus high-quality external-solver modes, then train the
  reaction against the kernel-conditioned covariance only at mid/high time.
- [in_progress] R12: retire SACB bridge-correction training after its
  covariate-shift failure; implement pure GT-family marginal FM for Stage 0,
  add bridge-vs-free first-deviation diagnostics, run a small gate, and only
  then launch the full 1600-task reference. Keep parameterized reward-linear
  semantics and a_D-conditioned ETM/ITM as an isolated Stage-1 option.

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
- A route-basis run that is given only correct modes measures representation,
  not reward-conditioned mode discovery. Scaling is blocked until mixed-mode
  gating transfers to held-out sources/tasks.
