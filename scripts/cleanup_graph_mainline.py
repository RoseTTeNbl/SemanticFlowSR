#!/usr/bin/env python3
"""Remove superseded graph-mainline runs while preserving canonical evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
MAINLINE = Path("results/graph_flow/mainline")
PRESERVE_ROOTS = (
    Path("results/clean_benchmark"),
    Path("results/graph_flow/baselines/rlfm"),
    Path("results/graph_flow/rlfm"),
    Path("results/graph_flow/rlfm_feasibility"),
    Path("results/graph_flow/reference"),
)
KEEP_RUNS = (
    Path("semantic_preconditioned_rlfm/gate_16x4"),
    Path("semantic_tilt_reaction_flow/native_reference_audit_100x32_k16"),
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


def build_manifest() -> dict:
    mainline = ROOT / MAINLINE
    keep = {path.as_posix() for path in KEEP_RUNS}
    runs = []
    if mainline.exists():
        for family in sorted(path for path in mainline.iterdir() if path.is_dir()):
            for run in sorted(path for path in family.iterdir() if path.is_dir()):
                relative = run.relative_to(mainline)
                size = sum(path.stat().st_size for path in run.rglob("*") if path.is_file())
                runs.append({
                    "path": str(MAINLINE / relative),
                    "bytes": size,
                    "action": "keep" if relative.as_posix() in keep else "delete",
                })
    return {
        "protected_before": [_tree_snapshot(path) for path in PRESERVE_ROOTS],
        "keep_runs": [str(MAINLINE / path) for path in KEEP_RUNS],
        "runs": runs,
        "delete_bytes": sum(row["bytes"] for row in runs if row["action"] == "delete"),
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
    for family in (ROOT / MAINLINE).iterdir():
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
    output = ROOT / MAINLINE / "cleanup_manifest_20260717.json"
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
