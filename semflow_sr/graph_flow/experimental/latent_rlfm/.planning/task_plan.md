# Independent Latent RLFM Baseline

## Goal

Implement an isolated experimental latent-space RLFM baseline using existing
endpoint records and functional semantic anchors, with Euclidean conditional
flow matching, nearest-bank decoding, finite reward-driven adaptation, tests,
smoke config/CLI, and no long run.

## Ownership Boundary

- `semflow_sr/graph_flow/experimental/latent_rlfm/**`
- `scripts/train_graph_latent_rlfm.py`
- `configs/train/graph_latent_rlfm*.yaml`
- `tests/test_latent_rlfm.py`

No shared/mainline edits without prior approval.

## Phases

- [complete] Inspect reusable endpoint-law, semantic-anchor, task encoding,
  cache, and evaluation APIs; record contracts and concurrent-work hazards.
- [complete] Design isolated data/model/flow/adaptation/checkpoint interfaces.
- [complete] Implement latent RLFM package and CLI/configs.
- [complete] Add focused unit/integration tests.
- [complete] Apply audit corrections: stochastic transport key, output path,
  optional gplearn caches, population metrics, graph/refinement/eval safeguards,
  and provenance disclosure.
- [complete] Re-run compile/tests and a tiny smoke command only; fix failures.
- [complete] Produce launch command and final handoff.

## Errors Encountered

| Error | Attempt | Resolution |
|---|---:|---|
| Explorer spawn rejected because a full-history fork cannot override agent type | 1 | Respawned without `agent_type` |
| Combined endpoint/cache inspection returned before the final `torch.load` probe produced output | 1 | Retry one exact cache file with a narrow command |
| Read-only review found deterministic atom-only rollout cannot split uniform source mass into arbitrary Gibbs weights | 1 | Add an explicit uniform auxiliary transport key and inverse-CDF Gibbs sampling while keeping `z0` bank-valued and Gaussian-free |
