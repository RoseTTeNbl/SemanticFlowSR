# Result cleanup manifest — 2026-07-12

## Protected

- `results/clean_benchmark/external_baselines/`
- `results/clean_benchmark/paper_complete_20260702/`
- every `results/_baseline_*` directory
- `results/benchmark_plans/`
- `results/README.md`

## Retained mainline evidence

Move into `results/risk_residual/diagnostics_20260712/`:

- `collision_layer3_algebraic_nearest.json`
- `collision_layer3_canonical_nearest.json`
- `collision_layer3_variants_nearest.json`
- `collision_layer3_variants_random.json`
- `plain_fm_equiv8_layer3.json`
- `plain_fm_equiv8_layer3_no_constants.json`
- `plain_fm_equiv8_layer3_canonical_validated.json`
- `plain_fm_equiv8_layer3_algebraic.json`

## Delete

- all subdirectories directly under `results/risk_residual/`
- other superseded JSON files directly under `results/risk_residual/`
- `results/clean_benchmark/semantic_flow/`
- `results/clean_benchmark/semantic_poisson_residual_fisher_v5/`
- `results/clean_benchmark/semantic_poisson_residual_fisher_v5_1_bootstrap/`
- `results/clean_benchmark/ablations/complete_expression_semantic_fm_20260707/`

Deletion guard: abort if any selected deletion path contains the substring `baseline`.
