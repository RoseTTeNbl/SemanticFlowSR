# Progress

- 2026-07-28: Created scoped plan. Confirmed protected CPU jobs 2268677 and
  2268678 are running and must remain untouched.
- 2026-07-28: Audited existing simplex RLFM, direct Fisher FM, graph DFM, and
  register DFM.  Confirmed all existing train paths use GT endpoints and/or
  cached candidate laws and therefore cannot satisfy the requested online
  leakage-free comparison.
- 2026-07-28: Extracted the local DFM paper equations.  Locked the three-way
  comparison contract: continuous simplex Fisher FM, continuous token-embedding
  RLFM, and hard-token CTMC DFM under the same online reward-weighted endpoint
  sampler.
- 2026-07-28: Added the isolated online baseline module, one common CLI, three
  configs, leakage-audit artifacts, per-step checkpoints, full test summaries,
  and per-task population records.  No paper or mainline file was edited.
- 2026-07-28: Passed unit/static tests, two-step GPU profiles, and four-step
  end-to-end gates for all three algorithms.
- 2026-07-28: Launched reduced-cost full-data jobs without monitoring:
  Semantic-FM PID 2531058 (GPU0), token RLFM PID 2531059 (GPU1), graph DFM
  PID 2531060 (GPU1), native SymbolicGPT-200 parent PID 2531061 (GPU1), and
  reused supervised direct-Fisher eval-200 PID 2554885 (GPU0).
- Protected CPU ablations 2268677/2268678 were not modified.
