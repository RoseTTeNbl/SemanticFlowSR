# Targeted Table Refresh Plan

## Objective

Run high-budget, GT-free SLFM inference on Jin-2 and Livermore-1, use successful exact-structure results to replace the two weak Table 4 examples, and fill every missing Table 1 SR.95 value from the matching completed baseline records.

## Phases

- [completed] Audit task indices, checkpoint, GPU availability, paper rows, and baseline result provenance.
- [completed] Run targeted Jin/Livermore inference with the frozen mainline checkpoint and enlarged inference/search budget.
- [completed] Inspect decoded particles and verify R2, symbolic equivalence, complexity, and inference provenance.
- [completed] Update Table 4 with exact Jin-2 and Livermore-5 recoveries.
- [completed] Fill Table 1 SR.95 and recompute best/second-best formatting for every numerical column.
- [completed] Compile the paper and verify the edited tables render cleanly.

## Constraints

- Do not modify the model, mainline algorithm, or prose outside the requested tables.
- Reuse the same frozen reference checkpoint and GT-free deployment path as the reported SLFM run.
- Table values must be traceable to local result files.
- Preserve unrelated dirty-worktree changes.

## Success Criteria

- Jin and Livermore examples are structurally distinct and SLFM is the best numerical result in each selected row.
- Table 1 has no missing SR.95 entries.
- Bold denotes the best and underline the second-best value in each metric column, respecting up/down direction.
- LaTeX compilation succeeds.
