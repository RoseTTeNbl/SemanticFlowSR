# Multi-Agent Handoff Documentation Plan

## Objective

Create `HANDOFF.md` as the shared, role-partitioned source of truth for agents
working on SemanticFlowSR. Ground every claim in the current code, current
results, and the paper's semantic-pullback formulation. Update `AGENT.md` so a
new agent reads the handoff before changing code or prose.

## Phases

- [complete] Inspect repository instructions, active files, and dirty-worktree state.
- [complete] Audit the current graph mainline, losses, task adaptation, and recent evidence.
- [complete] Reconcile code objects with the paper theory and list known mismatches.
- [complete] Write the role-partitioned `HANDOFF.md` and update `AGENT.md`.
- [complete] Verify links, terminology, tests/document checks, and final diff.

## Constraints

- Preserve all unrelated user changes in the dirty worktree.
- Do not describe a paper-only construction as implemented code.
- Keep each agent role in a strict writable section with explicit ownership.
- Treat `HANDOFF.md` as shared state and `AGENTS.md` as repository invariants.
- Use the `semflow` environment for code checks.

## Errors

| Error | Attempt | Resolution |
|---|---:|---|
| `git status` from `/home/ywj/wyh` failed because it is outside the Git root | 1 | Run Git commands from `/home/ywj/wyh/SFSR/SemanticFlowSR`. |
