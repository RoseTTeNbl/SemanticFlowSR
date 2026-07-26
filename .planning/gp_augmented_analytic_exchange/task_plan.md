# GP-Augmented Analytic Exchange Plan

## Objective
Validate and implement a GT-free deployment chart built from reference rollout,
analytic CEM, and fresh fast-GP candidates, while preserving the mainline:
simplex velocity is trained by its exact finite-bank latent pushforward and final
answers are decoded from simplex states rather than selected from the bank.

## Constraints
- GP may improve the semantic chart but must not directly choose the reported answer.
- Keep the analytic Theorem-6 pushforward; do not return to MC finite differences.
- Do not change the reference GNN or the main semantic-flow theory in this task.
- Use per-task and source-stratified diagnostics before any full retraining.
- Preserve unrelated user changes in the dirty worktree.

## Phases
- [complete] Audit fast-GP interfaces, bank construction, semantic encoder, and from-q decode path.
- [complete] Implement fresh GP candidate generation and source-aware semantic-diversity bank merge.
- [complete] Add chart diagnostics: source counts, semantic variance/rank, ESS, active fraction, cosine, and quality coverage.
- [complete] Add focused tests proving diversity selection behaves as intended and preserve from-q evaluation.
- [complete] Run an isolated two-stage smoke from a random Stage-0 initialization.
- [complete] Fix the dimensionally invalid semantic-variance gate and verify analytic exchange activates.
- [complete] Stop the superseded reference/evaluation jobs and remove their task-local failed artifacts.
- [complete] Stop the premature 1600-task run before optimizer training.
- [complete] Run a falsifiable 32-task end-to-end gate with matched Stage-0/Stage-1 held-out evaluation.
- [complete] Reject the current algorithm configuration: the R2/validity gate failed.
- [complete] Identify and fix legacy reference checkpoint loading: Stage 1 was silently loading config metadata instead of trained weights.
- [complete] Quarantine loader-invalidated Stage-1 artifacts and add checkpoint provenance to the training entrypoint.
- [complete] Rerun the unchanged Stage-1 exchange gate from the retained healthy 1600-task canonical-causal checkpoint with the corrected loader.
- [complete] Wire the finite-support statistics into a support-conditioned correction head and reject silent `full_field` exchange runs.
- [complete] Run the A-only product-likelihood gate and isolate the remaining route-length bias.
- [complete] Implement the geometric-mean route law with its exact occurrence-scaled Jacobian and pass the A+B gate.
- [complete] Audit the promoted workflow and launch Stage-1-only full1600 training from the retained healthy checkpoint.

## Success Criteria
- Analytic exchange remains numerically finite and exact on unit tests.
- GP augmentation materially raises semantic variance without collapsing quality coverage.
- Exchange active fraction becomes nonzero on deployment states.
- Direction cosine improves over the reference+CEM chart.
- Final decoded expressions come from q and GP-only wins are reported separately.

## Errors
| Error | Attempt | Resolution |
|---|---:|---|
| New PyTorch jobs could not access CUDA from the current shell | 1 | Use CPU for small gates; do not disturb the active GPU reference job. |
| Earlier gate runs reused a shared task output directory | 1 | Isolated task outputs under each requested summary directory. |
| A GP program serialized a non-finite constant and aborted bank construction | 1 | Reject non-finite/uncompilable GP programs per candidate rather than aborting a task. |
| Exchange was disabled for every graph despite a rank-5.6 bank | 1 | The gate used mean coordinate variance; for unit 128-D embeddings 0.01 was impossible. Use covariance trace. |
| The first isolation launch used the base Python 3.13 CPU-only PyTorch | 1 | Restarted with `/home/ywj/miniconda3/envs/semflow/bin/python` (CUDA 12.6). |
| Retained old reference has no `samples.jsonl` for direct expression comparison | 1 | Use its summary/diagnostic artifacts; do not fabricate missing per-sample evidence. |
| Cleanup plus launch command was rejected because `rm -f` is prohibited | 1 | Left the explicitly invalid task-local artifact in place and launched under a fresh run suffix. |
