# Simplex Fisher Baseline and Paper Experiments

## Objective

Implement a direct simplex Fisher flow-matching baseline, run a reproducible medium configuration, assemble baseline/mainline numerical and structural comparisons, create publication figures including simplex-versus-semantic-flow trajectories, and revise the paper experiment section using only completed artifacts.

## Constraints

- Direct simplex baseline must not use semantic latent coordinates, fast-GP test support, test GT, or mainline route-mixture refinement.
- Its source distribution, graph grammar, task conditioning, Fisher geometry, success threshold, and test split must be recorded explicitly.
- Every reported number must link to a retained JSON/JSONL artifact; no table placeholders may be presented as completed results.
- Preserve external, RLFM, Register-DFM, latent-RLFM and current mainline artifacts.
- Python/matplotlib is the exclusive figure backend.
- Modify TeX only after metric tables and figure source data are frozen.

## Phases

- [completed] P0: audit existing direct-simplex FM code, paper experiment requirements, reference papers, available benchmark/task datasets, and current TeX structure.
- [completed] P1: implement and unit-test a clean direct simplex Fisher FM baseline with intermediate checkpoints and strict evaluation output.
- [completed] P2: run a small gate, diagnose source/mid/high-t behavior and sample expressions, then launch medium training if valid.
- [completed] P3: complete the medium training checkpoint and produce a runtime-capped 64-task control evaluation; the attempted 200-task continuation was retained as incomplete and excluded.
- [completed] P4: assemble external/basic/mainline tables for numerical accuracy and structural/generation recovery metrics.
- [completed] P5: select representative Nguyen, Jin, Constant, and Livermore tasks from available benchmark artifacts and build expression-recovery examples.
- [completed] P6: generate two publication figures: aggregate accuracy/structure comparison and simplex-FM versus mainline simplex/latent trajectory visualization.
- [completed] P7: validate figures at final size, update TeX experiment section/table/figure references, and lint the manuscript; PDF compilation remains environment-blocked because the AAAI style requires unavailable pdfTeX.

## Gates

- smoke: finite loss, normalized simplex rows, tangent mass conservation, valid rate >= 0.9;
- medium promotion: direct simplex FM must show nonzero condition gap and improve over uniform source on hard fitted R2;
- evaluation: fitted R2 > 0.95 is the only strict task success definition;
- trajectory figure: use recorded model trajectories, never synthetic motion;
- paper: dataset differences and solver-assisted versus solver-free settings must be labeled.

## Error Log

| Date | Error | Resolution |
|---|---|---|
