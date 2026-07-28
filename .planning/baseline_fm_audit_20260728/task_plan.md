# Baseline FM Audit and Rebuild

## Objective
Audit and correct the isolated Semantic-FM and RLFM baselines, add an isolated
discrete-flow-matching (DFM) baseline over the same construction graph, verify
each with leakage audits and small gates, then launch reduced-cost full runs.

## Hard boundaries
- Do not modify `paper/` or the active SLFM/mainline training and deployment path.
- Do not touch PIDs 2268677 or 2268678 or their output files.
- Evaluation and online training must not use GP, solver caches, GT endpoints,
  test expressions, or support-bank answer selection.
- Train-only synthetic task observations/rewards are allowed; all baseline
  outputs must come from their own sampled flow.
- Keep algorithms in isolated baseline modules, entrypoints, configs, and result roots.

## Phases
- [completed] Audit current Semantic-FM, RLFM, DFM-related code and leakage paths.
- [completed] Specify the three baseline objectives and metric contract.
- [completed] Correct Semantic-FM and RLFM implementations without touching mainline.
- [completed] Implement isolated construction-graph DFM baseline.
- [completed] Add leakage/static/unit tests and run small CPU/GPU gates.
- [completed] Launch full reduced-cost Semantic-FM, RLFM, and DFM runs in background.
- [completed] Launch missing SymbolicGPT-table baseline jobs that are locally runnable.
- [completed] Record PIDs, commands, result roots, and validation evidence.

## Success criteria
- No GP/solver/support-bank code is reachable from baseline train/eval entries.
- Semantic-FM is direct Fisher/simplex flow matching, not reward-posterior RLFM.
- RLFM uses reward-weighted FM in discrete token-embedding state, not simplex FM.
- DFM uses a CTMC/discrete FM objective over construction decisions.
- Smoke runs produce finite losses, checkpoints, per-epoch metrics, and sampled
  expressions with R2/validity/structure records.
- Full jobs start under distinct tags without modifying protected jobs.

## Errors
| Error | Attempt | Resolution |
|---|---:|---|
