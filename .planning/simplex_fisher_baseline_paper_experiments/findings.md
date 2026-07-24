# Findings

## Figure Contract

- Core conclusion: semantic-guided complete-route flow improves numerical recovery while maintaining simpler, valid expressions compared with direct simplex FM and retained baselines.
- Archetype: quantitative grid for aggregate comparison; asymmetric mixed-modality figure for trajectory behavior.
- Backend: Python/matplotlib.
- Target: editable PDF/SVG plus 600-dpi TIFF/PNG preview, paper-column compatible.
- Reviewer risks: dataset mismatch, solver assistance, best-of-N inflation, unsupported structure-recovery claims, and synthetic trajectory visualization.

## Starting Mainline Result

- Depth-balanced 200-task test split, strict success 0.68, raw mean R2 0.9039, median 0.9818, valid 1.0.
- Mean 5.97 operators, depth 4.115, active rows 10.1, protected-chain count 0.395, cancellation count 0.085.
- GT inference is false; final method uses cached fast-GP/reference support and complete-route refinement.

## Code and Manuscript Audit

- The repository already contains all primitives needed for a direct Fisher FM baseline: `GraphVelocity`, product-simplex square-root coordinates, analytic Fisher geodesic bridges, GT family compilation, layer-balanced/trace-coherent losses, rollout evaluation, condition-shuffle diagnostics, and epoch checkpointing.
- The shared runner currently labels the whole path `rlfm_complete_graph`; its GT warm-start phase is mathematically direct Fisher conditional flow matching, but the checkpoint/CLI/config contract does not isolate it as a baseline. The clean implementation should add a distinct `direct_simplex_fisher_fm` algorithm that always uses GT bridge supervision and never enters reward posterior training or task adaptation.
- The current experiment TeX is an obsolete 32-train/8-unseen pilot and explicitly says it is not a benchmark comparison. It must be replaced after the direct baseline result and unified tables are frozen.
- The retained paper already has an AAAI structure with `sections/05_experiments.tex`; quantitative figures can be added under `paper/figures` with generated source data under `paper/generated`.

## Reference-Paper Metric Conventions

- Diffusion-Based Symbolic Regression reports symbolic solution rate, accuracy (`R2 > 0.999`), and SymPy-simplified token complexity across noise levels. Its Table 1 includes DDSR, DSR variants, GP-GOMEA and TPSR; Figure 2 shows the full method comparison with 95% confidence intervals.
- DiffuSR Table 3 reports average test R2 and expression-tree node count C for Nguyen, Livermore, Constant and Jin. DiffuSR-GP reaches average R2 0.992 with C 21.12; top-20 diffusion sampling reaches R2 0.923 with C 10.61.
- DSR defines strict recovery by symbolic equivalence and reports per-Nguyen recovery rates; its Figure 2 visualizes reward distributions over training and separates full-population, top-fraction and best-expression behavior.
- Paper tables should therefore separate numerical accuracy (raw/clipped R2, strict task success) from structural/generation metrics (operator/node count, depth, validity, diversity, exact/symbolic recovery where legitimately available).

## Direct Fisher FM Contract

- Algorithm/checkpoint name: `direct_simplex_fisher_fm`.
- State: product categorical simplex in square-root Fisher coordinates.
- Target: analytic source-to-train-GT Fisher geodesic velocity; no latent semantic field.
- Conditioning: `(X,y)` task context is visible to the single graph velocity network.
- Inference: random graph sources integrated by the learned field; test GT, reward posterior, fast-GP support and task adaptation are all absent.
- Initial controlled medium protocol: 500 depth-balanced training tasks, 8 epochs, 16 particles, 8 ODE steps, 200 held-out tasks. This follows a measured 12.44-second GPU training step and stays well below the five-hour ceiling including evaluation.

## Comparison Boundaries

- Mainline, direct Fisher FM, Register-DFM and latent-RLFM can be compared on the same depth-balanced 200-task split once the direct baseline finishes.
- The retained RLFM baseline uses a different mixed-variable split and must be labeled rather than silently pooled.
- The clean Nguyen/Jin/Constant/Livermore external table is a separate benchmark suite. It can support suite-level R2/complexity and representative-expression comparisons, but not a single undifferentiated leaderboard with the depth-balanced synthetic split.

## Direct Fisher FM Gate

- Training geometry is numerically learnable away from the source: relative Fisher loss fell from 0.891 to 0.520 in three epochs and mid/high-time loss reached 0.340.
- The diffuse-source conditional field did not become task-specific: source relative Fisher loss ended at 1.124; endpoint FR distance between correct and shuffled conditioning was only 0.010 and only 3.9% of row argmaxes changed.
- Free rollout became more certain (root entropy 2.377 -> 1.745) without becoming correct. Strict success was 0.0625, best-R2 mean 0.212, prior mean 0.320, and valid rate 0.887.
- All 16 tasks retained near-maximal particle diversity, but expressions were unrelated nested nonlinear chains rather than one repeated shallow mode. This supports the interpretation that direct edgewise Fisher FM learns denoising/determinization without stable task-conditioned joint-route construction.

## Standard Formula Suites

- Protocol: 34 held-out Nguyen/Jin/Constant/Livermore tasks, frozen reference and semantic metric, retained external proposal cache when graph-compilable, reference+CEM fallback otherwise; no GT expression enters inference.
- Overall strict success is 27/34 (0.7941) and mean fitted R2 is 0.9529.
- Per-suite mean R2 / strict success: Nguyen 0.9911 / 0.9167; Jin 0.7761 / 0.1667; Constant 0.9928 / 1.0; Livermore 0.9883 / 0.875.
- Every task with a strict support route is recovered by the final route law. Thus the remaining seven failures are support/grammar coverage failures, not loss of an available elite during semantic transport.
- On task 121, the exact recorded route flow moves high-reward mass from 0.75 to 1.0 and latent distance from 0.14048 to 2.1e-7. This is a suitable real trajectory for the direct-FM comparison figure.
