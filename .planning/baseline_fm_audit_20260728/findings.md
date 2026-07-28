# Findings

Evidence and implementation findings for the isolated FM baselines.

## Current implementation audit

- `configs/baselines/graph_rlfm_simplex_depthbal.yaml` is not a semantic-FM
  baseline.  It calls `runner.run_rlfm`, trains a Fisher-sphere graph field,
  enables ten epochs of GT warm-start, and injects the GT bootstrap candidate
  into the reward posterior.  It is both mislabeled and incompatible with the
  requested leakage-free online protocol.
- `configs/baselines/graph_rlfm.yaml` has the same leakage paths
  (`warm_start_epochs: 10`, `include_bootstrap_in_posterior: true`).
- `semflow_sr/graph_flow/experimental/discrete_flow/runner.py` implements the
  correct DFM Eq. 24 sampling form, but `_target_pair` selects a compiled GT
  endpoint and training loads caches with `allow_gt_bootstrap=True`.  It cannot
  serve as the requested online DFM baseline without replacement of its data
  law.
- `experimental/register_dfm` is a different register-program baseline.  It
  compiles train expressions and optionally reads a reward cache; it is not the
  requested DFM on the existing construction graph and will not be reused.
- The protected CPU jobs 2268677/2268678 are evaluation-only historical runs;
  they remain untouched and their outputs must not be used as corrected
  Semantic-FM evidence.

## DFM paper contract

- For the convex categorical path, the learned object is the endpoint-token
  posterior `p1|t`; the generating probability velocity is
  `kappa_dot/(1-kappa) * (p1|t - delta_current)` (paper Eq. 24).
- Training is tokenwise posterior cross-entropy (paper Eq. 28), and sampling is
  a CTMC/tau-leap update whose per-token probability increment remains a valid
  PMF.  This is categorically different from a continuous simplex ODE.

## Clean comparison contract

- Semantic-FM: online self-sampled hard graph endpoints, observed-task reward
  weights, and Fisher-sphere bridge regression on the graph simplex.
- RLFM: the same online self-sampled/reward-weighted endpoint law, but bridge
  regression occurs in a continuous construction-token embedding sequence and
  decoding is nearest-token, not simplex integration.
- DFM: the same online endpoint/reward law, with Eq. 28 reward-weighted token
  posterior CE and Eq. 24 CTMC sampling on hard construction decisions.
- None of the three may call solver caches, support search, GP, compile a train
  expression, or expose a test expression.  This holds the task/reward budget
  fixed while changing only the flow state space and dynamics.

## Verification evidence

- Static/unit tests: 3/3 passed, including the Eq. 24 row-conservation and
  non-negative off-diagonal generator checks and a forbidden-import audit.
- Two-step GPU profiles produced finite losses and gradients for all arms:
  Semantic-FM `1.040 -> 0.953`, token RLFM `0.326 -> 0.307`, graph DFM
  posterior CE `2.415 -> 2.218`.
- Four-step end-to-end gates wrote checkpoints, leakage audits, summaries, and
  per-task samples.  These gates are plumbing checks, not quality claims; as
  expected at four online updates, none reached R2 > .95.
- The existing supervised direct-Fisher checkpoint remains a separate baseline
  and may be reused under that label.  It is not relabeled Semantic-FM because
  its train endpoint law is GT-supervised rather than online reward-weighted.
