# Progress

## 2026-07-17

- Read the proposed GT-reference analysis, current reference trainer, generic
  RLFM warm-start path, current config and the 100/32 native-reference audit.
- Confirmed the historical checkpoint is compatible but shallow-biased.
- Defined the isolated GT-only Stage-0 training boundary and later covariance
  reaction boundary. No training or model mutation was started.
- Cleaned 71 superseded mainline result runs (35.5 MiB) while preserving the
  canonical reaction gate, native-reference audit, external/RLFM baselines and
  reference checkpoints; hashes were unchanged.
- Added native five-layer GT-reference config, deterministic distinct-family
  selection, structure-balanced replay, rotating shared source-bank coverage,
  once-per-task condition encoding and honest time-binned metrics.
- Added and visually checked a reusable multi-checkpoint 2D visualizer for
  Fisher edge-state trajectories, decoded semantic trajectories, probability
  density and probability change.
- Focused graph tests pass (31 tests). Launched the corrected 10-epoch formal
  reference run on GPU0 as PID 3924645.
