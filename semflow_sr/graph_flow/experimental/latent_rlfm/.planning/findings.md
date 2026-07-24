# Findings

- The worktree contains extensive concurrent changes, including an untracked
  `experimental/discrete_flow` branch. Preserve it and do not reuse its owned
  files directly.
- The latent RLFM implementation must remain entirely inside the assigned paths.
- `mainline.semantic_endpoint_law.SemanticEndpointBank` is a finite bank with
  `[candidate, feature]` anchors, rewards, provenance, optional proposal/reference
  log probabilities, and `.tilt(beta, empirical_base=...)` returning normalized
  Gibbs weights, mean/covariance, ESS, normalizer, and base-measure label.
- `empirical_temperature_weights(rewards, beta, base_weights=None)` is the direct
  deterministic finite Gibbs-law helper suitable for source/target laws.
- `FunctionalSemanticAnchor(FunctionalSemanticConfig)` is fixed and deterministic:
  `forward(curves [N, probe_count]) -> features [N, feature_dim]`; it canonicalizes
  clean curves, supports affine/sign invariance, deterministic RFF seed, optional
  center fitting, and exposes `config_dict()`.
- The anchor is explicitly intended only for clean complete-expression curves,
  matching the new baseline requirement. It does not consume rewards or `y`.
- `semantic_posterior_training._clean_feature` is the exact clean-anchor recipe:
  construct candidate choices, optionally pass fitted internal coefficients,
  run `execute_hard_choice_batch` on `GraphTaskContext.probe_x`, then call the
  anchor. `_fit_anchor_center` centers raw anchors over the training corpus.
- Existing clean records use task index + `GraphCandidate` + `GraphSpec`, and
  deduplicate candidate choice tuples. The new branch can reproduce this logic
  locally without importing private training helpers.
- A concurrent `experimental/discrete_flow` branch already defines hard-choice
  DFM machinery and a `GraphVelocity`-backed denoiser. The latent RLFM branch
  must not edit or depend on that concurrent experimental implementation; its
  Euclidean latent CFM can remain much smaller and independent.
- Semantic endpoint-law tests establish the required empirical-base contract:
  external solver banks without reference/proposal probabilities must opt into
  `empirical_base=True` and report the solver-augmented empirical measure.
- `semantic_cooling._mode_bank` provides the right deterministic endpoint-bank
  policy to reproduce locally: union cached candidates/on-policy candidates and
  compiled solver modes, deduplicate by complete choices keeping best fitted R2,
  sort by reward, and preserve both high and low modes when truncating.
- `semantic_cooling._mode_features` is the vectorized version of clean anchor
  construction and correctly supplies fitted coefficient vectors to
  `execute_hard_choice_batch`.
- Existing cache loading is reachable through `mainline.data_loading`, but that
  module imports private shared runner helpers. Because shared/mainline edits are
  forbidden, the isolated branch may call it read-only while keeping all new
  algorithm code and schemas local.
- `GraphTaskContext` is reusable, but task-token encoding is embedded in
  `GraphVelocity`. To avoid coupling latent CFM to the simplex velocity backbone,
  implement a small local task set encoder with the same `(X,y)` invariant/equivariant
  aggregation pattern rather than instantiating the full graph velocity model.
- Existing endpoint JSONs use `semantic_flow_endpoint_cache_v1` with exact task
  IDs, `num_vars`, `top_solutions`, validation `r2`, `solver_role`, `solver`, and
  provenance. Training examples are `reaction_train`; test-time solver records
  are explicitly marked `test_time_adaptation` and must never supervise eval.
- Supervised endpoint caches explicitly disclose `train_only_known_expression`;
  GP caches may contain high and lower reward modes. The baseline must preserve
  solver/provenance fields in its own bank/checkpoint metadata.
- The shared graph cache has persisted `TaskCandidateCache` objects under split
  subdirectories; endpoint JSON banks and graph candidate caches are separate
  inputs and should be merged deterministically by task ID.
- Correct source/target contract: for each task, sample `z0` uniformly from the
  same finite endpoint bank (reward-independent empirical base) and sample `z1`
  independently from the high-temperature Gibbs law `softmax(beta * R)` on that
  bank. Do not use a Gaussian latent source.
- Preferred immediate training bank is the existing 1600-task
  `gt_depthbalanced_conditional_native5_v1`: combine valid 32-candidate grammar
  banks with train-only bootstrap families for training; test has no bootstrap
  and uses only candidates plus optional `test_time_adaptation` solver modes.
- Audit correction: a deterministic field keyed only by a discrete source atom
  cannot split that atom's mass across arbitrary Gibbs targets. Preserve the
  required bank-valued uniform source and independent Gibbs target by sampling
  an auxiliary `u ~ Uniform(0,1)`, choosing the Gibbs endpoint by inverse CDF,
  and conditioning both training and rollout on `u`.
- Existing optional solver banks are
  `data/solver_cache/train_gplearn_noconst4x250_1600` (`reaction_train`) and
  `data/solver_cache/test_gplearn_noconst4x250` (`test_time_adaptation`).
- Eval-only must reject graph mismatch against the checkpoint before cache
  loading, use separate output filenames, fail on empty endpoint support, and
  disclose train bootstrap supervision independently of `gt_inference=false`.
