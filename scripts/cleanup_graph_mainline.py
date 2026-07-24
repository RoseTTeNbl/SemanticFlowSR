#!/usr/bin/env python3
"""Remove superseded simplex-mainline runs while preserving canonical evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
MAINLINE = Path("results/graph_flow/mainline")
REFERENCE = Path("results/graph_flow/reference")
PRESERVE_ROOTS = (
    Path("results/clean_benchmark"),
    Path("results/graph_flow/baselines"),
    Path("results/graph_flow/rlfm"),
    Path("results/graph_flow/rlfm_feasibility"),
)
KEEP_MAINLINE_RUNS = (
    Path("semantic_metric/sorted_projective_jl_r128_p80"),
)
KEEP_REFERENCE_RUNS = (
    Path("finite_route_mixture_fastgp_full200"),
    Path("gt_canonical_causal_stratified_native5_1600_full"),
    Path("semantic_condition_full1600x200"),
)
PRUNE_FILES = (
    Path("results/graph_flow/reference/target_corpus_audit_original.json"),
    Path("results/graph_flow/reference/target_corpus_audit_depthbalanced.json"),
)
FINAL_RUN = REFERENCE / "finite_route_mixture_fastgp_full200"
SUPERSEDED_FINAL_RUN_FILES = (
    "task_eval_refined_nearmiss.json",
    "task_eval_refined_nearmiss_progress.json",
    "task_eval_refined_nearmiss_v2.json",
    "task_eval_refined_nearmiss_v2_progress.json",
    "task_eval_refined_nearmiss_v3.json",
    "task_eval_refined_nearmiss_v3_progress.json",
)


def _tree_snapshot(relative: Path) -> dict:
    root = ROOT / relative
    digest = hashlib.sha256()
    count = 0
    size = 0
    if root.exists():
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            rel = path.relative_to(root).as_posix()
            file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            length = path.stat().st_size
            digest.update(f"{rel}\0{length}\0{file_hash}\n".encode())
            count += 1
            size += length
    return {
        "root": str(relative), "files": count, "bytes": size,
        "digest": digest.hexdigest(),
    }


def _run_rows(root_relative: Path, keep_runs: tuple[Path, ...]) -> list[dict]:
    root = ROOT / root_relative
    keep = {path.as_posix() for path in keep_runs}
    runs = []
    if not root.exists():
        return runs
    if root_relative == REFERENCE:
        candidates = sorted(path for path in root.iterdir() if path.is_dir())
    else:
        candidates = [
            run
            for family in sorted(path for path in root.iterdir() if path.is_dir())
            for run in sorted(path for path in family.iterdir() if path.is_dir())
        ]
    for run in candidates:
        relative = run.relative_to(root)
        size = sum(path.stat().st_size for path in run.rglob("*") if path.is_file())
        runs.append({
            "path": str(root_relative / relative),
            "bytes": size,
            "action": "keep" if relative.as_posix() in keep else "delete",
        })
    return runs


def build_manifest() -> dict:
    runs = _run_rows(MAINLINE, KEEP_MAINLINE_RUNS) + _run_rows(
        REFERENCE, KEEP_REFERENCE_RUNS,
    )
    prune_files = []
    for relative in PRUNE_FILES:
        path = ROOT / relative
        if path.exists():
            prune_files.append({
                "path": str(relative), "bytes": path.stat().st_size,
                "action": "delete",
            })
    checkpoint_root = (
        ROOT / REFERENCE / "gt_canonical_causal_stratified_native5_1600_full/checkpoints"
    )
    if checkpoint_root.exists():
        for path in sorted(checkpoint_root.glob("epoch_*.pt")):
            prune_files.append({
                "path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
                "action": "delete",
            })
    final_report = ROOT / FINAL_RUN / "task_eval_refined_all_subthreshold.json"
    if final_report.exists():
        for name in SUPERSEDED_FINAL_RUN_FILES:
            path = ROOT / FINAL_RUN / name
            if path.exists():
                prune_files.append({
                    "path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
                    "action": "delete",
                })
        smoke = ROOT / FINAL_RUN / "diagnostics/subthreshold_smoke_task47.json"
        smoke_progress = ROOT / FINAL_RUN / "diagnostics/subthreshold_smoke_task47_progress.json"
        comparison_smoke = ROOT / FINAL_RUN / "diagnostics/comparison_smoke.json"
        completed_progress = (
            ROOT / FINAL_RUN / "task_eval_refined_all_subthreshold_progress.json",
            ROOT / FINAL_RUN / "task_eval_refined_expanded_low_support_progress.json",
        )
        for path in (smoke, smoke_progress, comparison_smoke, *completed_progress):
            if path.exists():
                prune_files.append({
                    "path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
                    "action": "delete",
                })
    return {
        "protected_before": [_tree_snapshot(path) for path in PRESERVE_ROOTS],
        "keep_mainline_runs": [str(MAINLINE / path) for path in KEEP_MAINLINE_RUNS],
        "keep_reference_runs": [str(REFERENCE / path) for path in KEEP_REFERENCE_RUNS],
        "runs": runs,
        "prune_files": prune_files,
        "delete_bytes": sum(
            row["bytes"] for row in runs + prune_files if row["action"] == "delete"
        ),
    }


def apply_cleanup(manifest: dict) -> dict:
    protected_before = {
        row["root"]: row for row in manifest["protected_before"]
    }
    for row in manifest["runs"]:
        if row["action"] != "delete":
            continue
        path = ROOT / row["path"]
        if path.exists():
            shutil.rmtree(path)
    for row in manifest.get("prune_files", []):
        path = ROOT / row["path"]
        if path.exists():
            path.unlink()
    for result_root in (ROOT / MAINLINE, ROOT / REFERENCE):
        for family in result_root.iterdir():
            if family.is_dir() and not any(family.iterdir()):
                family.rmdir()
    protected_after = {
        str(path): _tree_snapshot(path) for path in PRESERVE_ROOTS
    }
    if protected_before != protected_after:
        raise RuntimeError("protected baseline/reference tree changed during cleanup")
    result = {
        **manifest,
        "applied": True,
        "protected_after": list(protected_after.values()),
    }
    output = ROOT / FINAL_RUN / "cleanup_manifest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    manifest = build_manifest()
    result = apply_cleanup(manifest) if args.apply else manifest
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
