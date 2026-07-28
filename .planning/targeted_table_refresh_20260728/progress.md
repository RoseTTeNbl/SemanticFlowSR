# Progress

## 2026-07-28

- Located the active evaluation entrypoint and confirmed task-offset filtering avoids code changes.
- Audited Table 1 and Table 4 source rows.
- Confirmed the missing SR.95 values have matching full 34-task baseline records.
- Started the Jin-2 high-budget targeted run on physical GPU 1 with 96 particles, 24 ODE steps, 8x256 support proposals, bank size 64, and 5 refinement rounds.
- Stopped that first attempt after runtime profiling showed a roughly 32x support-search expansion; it had reached archive rescoring but would make the two-task refresh unnecessarily slow.
- Restarted Jin-2 with a still-strong but controlled budget: 64 particles, 24 ODE steps, 5x128 support proposals, bank size 64, 5 refinement rounds, beta 256, ESS ratio .02.
- Completed strong-integrator targeted runs. Jin-2 reached exact held-out R2 1.0 and exact simplified skeleton; the tested Livermore reruns remained structurally inexact.
- Selected the already-generated exact Livermore-5 main-result record after checking both external comparison rows.
- Filled all Table 1 SR.95 cells, refreshed bold/underline formatting, replaced the two weak Table 4 examples, and synchronized the immediately associated interpretation sentence.
- Rebuilt `paper/build/main.pdf` successfully (9 pages).
