#!/usr/bin/env python3
"""Export exact SemanticFlowSR task splits for solver-only environments."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import yaml

from semflow_sr.data.symbolicgpt_subset import load_symbolicgpt_subset_tasks
from semflow_sr.graph_flow.runner import _ensure_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--out", default="data/solver_tasks")
    parser.add_argument("--max-tasks", type=int)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    data_cfg = cfg.get("data", {})
    root = _ensure_dataset(data_cfg)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 0))
    tasks = load_symbolicgpt_subset_tasks(
        root, splits=tuple(args.splits), limit=args.max_tasks,
        rng=random.Random(seed),
    )
    records = []
    for task in tasks:
        safe = str(task.name).replace("/", "__").replace("\\", "__")
        path = out / f"{safe}.npz"
        np.savez_compressed(
            path,
            X_train=np.asarray(task.X_train, dtype=np.float64),
            y_train=np.asarray(task.y_train, dtype=np.float64),
            X_validation=np.asarray(task.X_test, dtype=np.float64),
            y_validation=np.asarray(task.y_test, dtype=np.float64),
        )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        role = (
            "reaction_train"
            if str(task.metadata.get("split", "")) != "test"
            else "test_time_adaptation"
        )
        record = {
            "task_id": str(task.name), "file": path.name,
            "num_vars": int(task.X_train.shape[1]),
            "data_sha256": digest,
            "source_split": str(task.metadata.get("split", "")),
            "solver_role": role,
        }
        # Train-only supervised endpoint construction is explicit provenance,
        # not an oracle available to evaluation code.
        if role == "reaction_train" and task.expression:
            record["training_expression"] = str(task.expression)
        records.append(record)
    manifest = {
        "format": "semantic_flow_solver_tasks_v1",
        "source_root": str(root), "seed": seed,
        "splits": list(args.splits), "task_count": len(records),
        "tasks": records,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"out": str(out), "task_count": len(records)}, indent=2))


if __name__ == "__main__":
    main()
