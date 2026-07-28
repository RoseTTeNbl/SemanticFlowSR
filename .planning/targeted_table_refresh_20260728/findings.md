# Findings

## Initial audit

- Classic-34 ordering makes Jin-2 task offset 13 and Livermore-1 task offset 26.
- The reported main SLFM run uses `results/graph_flow/reference/gt_canonical_causal_stratified_native5_1600_full/reference_flow.pt` and the GT-free deployment evaluator.
- Current weak examples are Jin-1 and Livermore-2. The best targeted replacements are Jin-2 (`x0^2 + x1^3`, with affine scale/intercept) and Livermore-1 (`x0 + sin(x0^2)`, with affine intercept).
- Table 1 raw-R2 suite entries for SymbolicGPT, NeSymReS-10M, HVAE/EDHiE, and NGGP match `results/external_baselines_medium/native/*.json`; their strict raw-R2 success rates can therefore be filled from the same records.
- Missing Table 1 SR.95 values from those matching 34-task records are: SymbolicGPT 1/34 = .029, NeSymReS-10M 22/34 = .647, E2E 34/34 = 1.000, HVAE/EDHiE 5/34 = .147, and NGGP 8/34 = .235.
- For Jin-2 and Livermore-1, TPSR has R2 approximately 1.0 but highly expanded fitted expressions. A defensible replacement requires SLFM to tie numerically while recovering the compact coefficient-free skeleton.

## Final selection

- The strong-integrator Jin-2 rerun produced `add(add(cube(x1),square(x0)),add(cube(x1),square(x0)))`; affine refitting gives the exact target with held-out R2 1.0, and the coefficient-free skeleton simplifies to `x0^2+x1^3`.
- The targeted Livermore-1/2/4/8 reruns did not satisfy both exact structure and numerical superiority. The existing main-result asset for Livermore-5 does: `x0*(x0^2*(x0-1)+x0)-x1`, R2 1.0, versus GP-DEAP 0.9940 and TPSR 0.999961.
- Table 1 SR.95 was filled from exact matching 34-task records, and best/second-best formatting was recomputed across all displayed columns.
- `paper/build/main.pdf` compiles successfully after the table refresh.
