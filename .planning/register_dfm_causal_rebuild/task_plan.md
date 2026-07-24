# Register-DFM Causal Rebuild

## Objective

Repair and validate the isolated register-based discrete flow matching branch:

\[
\boxed{\text{clean register program}\to\text{causal prefix corruption}\to\text{frontier CTMC denoising}\to\text{reward-guided task adaptation}}
\]

This plan does not modify the simplex/reference mainline.

## Phases

- [completed] P0: audit the current register-DFM implementation, runtime, data coverage, and corruption semantics.
- [completed] P1: replace independent block masking with an exactly specified STOP-aware prefix corruption and frontier-only denoising/tau-leaping.
- [completed] P2: prevent low-quality reward-cache candidates from supervising the branch and audit compile/support coverage.
- [completed] P3: run focused tests and scaled unseen mechanism gates with condition-shuffle and route diagnostics.
- [in_progress] P4: launch and monitor the formal register-DFM run after the K=32 mechanism gate passed.

## Mechanism Gates

- no revealed block may depend on a hidden producer register;
- each reverse step may update only the current causal frontier;
- STOP is canonical and block zero cannot terminate an empty program;
- clean reconstruction and event accuracy must improve on held-out tasks;
- free decode valid rate must be at least 95%;
- correct task condition must outperform shuffled condition;
- reward training must ignore tasks without an absolute-quality support candidate.

## Explicit Exclusions

- no edits to simplex graph-flow/reference code;
- no semantic-image CTMC revival;
- no planner, block marginals, OT, Hungarian, or Sinkhorn;
- no full 20k-step run before the 32/8 mechanism gate;
- no low-quality "best available" reward pseudo-targets.

## Error Log

| Date | Error | Attempt | Resolution |
|------|-------|---------|------------|
