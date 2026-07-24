# Progress

## 2026-07-22

- Created an isolated experiment/paper plan after completing the route-mixture full-200 evaluation.
- Selected Python/matplotlib as the persisted publication-figure backend based on the repository workflow.
- Began auditing existing direct-simplex FM implementations, paper requirements, retained datasets, and manuscript TeX.
- Extracted metric/figure conventions from the provided DSR, Diffusion-Based SR, and DiffuSR papers.
- Confirmed that the existing runner's GT-only warm-start is the correct computational core for the requested direct Fisher FM baseline; implementation work is an algorithm-contract separation rather than a new geometric loss.
- Added the independent `direct_simplex_fisher_fm` runner contract, CLI, gate and medium configs. The branch uses train-only GT bridge supervision for every epoch, disables reward-posterior training and test-time adaptation, and records epoch/latest/best checkpoints.
- Added contract tests for algorithm isolation and GT-only direct-FM training; selected tests pass (4/4).
- Started a 64-task gate on GPU 2 after removing two accidentally duplicated profile processes. Cache construction completed; the gate is currently loading/profiling/training.
- Audited retained external benchmark tables and confirmed that numerical and structural metrics must distinguish same-split graph-flow comparisons from the separate Nguyen/Jin/Constant/Livermore clean benchmark suite.
- Completed the 64-task/3-epoch direct-Fisher gate on CUDA. Bridge regression improved (relative Fisher 0.891 -> 0.520; mid/high-time 0.790 -> 0.340), but free rollout failed the behavioral gate: 1/16 strict success, best-R2 mean 0.212, valid 0.887, learned-minus-prior -0.108, and no condition advantage over shuffled.
- Read all 256 gate samples. The dominant failure is not a single shallow-expression collapse: particles remain highly diverse (16 unique/task) but decode into unrelated, often deeply nested protected nonlinear chains. Correct components are not assembled into the task GT route.
- Started the required medium scaling run (`depthbalanced_500x8_seed20260722`) on GPU PID 982513. It is retained as a direct-FM comparison measurement despite the small gate failure, not presented as a promoted successful model.
- Extended optional route-mixture trajectory recording so the final simplex/latent figure can use real route weights, latent states and edge marginals rather than synthetic paths.
- Added a paper artifact freezer that emits source-hashed graph-flow and external-suite CSV/JSON tables with explicit metric contracts.
- Added held-out materialized-suite loading and exported all retained external formula proposals into the common endpoint-cache schema. Exact active-grammar recompilation supports 12/34 tasks and supplies strict high-R2 support for 11; all unsupported tasks use frozen-reference CEM fallback.
- Fixed the first cross-suite failure: CEM now evaluates reward on all task observations but returns semantic curves on the coordinate's fixed probe set. A targeted test verifies the two sample axes remain separate.
- Completed the 34-task Nguyen/Jin/Constant/Livermore solver-assisted evaluation: strict success 27/34 (0.794), mean R2 0.9529, supported-task recovery 1.0, all edge marginals normalized. Suite success rates are Nguyen 0.917, Jin 0.167, Constant 1.0, Livermore 0.875.
- Generated retained representative-expression records for one best task per suite, including external baseline expressions and the high-reward semantic support variants.
- Recorded the actual task-121 SLFM trajectory: high-reward route mass 0.75 -> 1.0 and latent distance 0.14048 -> 2.1e-7, with every recorded semantic velocity cosine essentially 1.0.
- Completed medium direct Fisher FM training on CUDA (500 train tasks, 8 epochs); the final checkpoint has relative Fisher loss 0.582 and source relative loss 0.924. A long 200-task test continuation exited at 70/200 without a summary, so it is explicitly excluded.
- Completed the runtime-capped medium control evaluation on CUDA (64 tasks, 8 particles, 4 ODE steps): strict task success 0.0469, raw best-R2 mean/median 0.2414/0.1538, population success 0.0078, valid 0.9414, constant 0.0586, mean unique expressions 7.77, mean operator/depth 3.38/2.77.
- Added a direct-root override to the comparison reporter and regenerated source-hashed paper artifacts with the 64-task direct control labeled separately from the 200-task mainline.
- Added publication scorecard and recorded simplex/latent trajectory scripts with editable SVG/PDF and 600-dpi TIFF/PNG output, source hashes, and static preflight/visual QA passes.
- Replaced the obsolete pilot experiment section with numerical, formula-suite, mechanism, and representative-expression tables. `latexmk -pdf` and XeLaTeX are blocked by the local AAAI style requiring unavailable pdfTeX; brace lint, Python compilation, tests, and figure QA pass.
