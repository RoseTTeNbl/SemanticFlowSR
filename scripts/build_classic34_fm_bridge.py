#!/usr/bin/env python3
"""Materialise Classic-34 into the JSON layout the online-FM loader expects.

The online FM baselines read ``{split}/*.json`` with ``formula``/``points``/
``properties`` keys (see semflow_sr/data/symbolicgpt_subset.py).  Classic-34
ships as per-task CSVs under data/materialized/<suite>/<Name>/.  This script
writes a read-only bridge directory so the FM baselines can be scored on
Classic-34 without touching either data source.

Every task is emitted into the ``test`` split: the FM baselines are already
trained on the depth-balanced corpus, so Classic-34 is purely held out.
x-vectors are zero-padded to a common width because the shared construction
graph is built for a fixed variable count.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

SUITES = ("nguyen", "jin", "constant", "livermore")


def _read_csv(path: Path) -> tuple[list[list[float]], list[float], list[str]]:
    with path.open() as fh:
        rows = list(csv.reader(fh))
    header = rows[0]
    var_cols = [i for i, name in enumerate(header) if name != "target"]
    y_col = header.index("target")
    xs, ys = [], []
    for row in rows[1:]:
        if not row:
            continue
        xs.append([float(row[i]) for i in var_cols])
        ys.append(float(row[y_col]))
    return xs, ys, [header[i] for i in var_cols]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--materialized-root", default="data/materialized")
    ap.add_argument("--out", default="data/generated/classic34_fm_bridge")
    ap.add_argument("--seed-tag", default="seed_0")
    ap.add_argument("--pad-vars", type=int, default=5)
    args = ap.parse_args()

    src = Path(args.materialized_root)
    out = Path(args.out) / "test"
    out.mkdir(parents=True, exist_ok=True)

    written = 0
    manifest = []
    for suite in SUITES:
        suite_dir = src / suite
        if not suite_dir.is_dir():
            continue
        for task_dir in sorted(p for p in suite_dir.iterdir() if p.is_dir()):
            meta_path = task_dir / "metadata.json"
            tr = task_dir / f"{args.seed_tag}_train.csv"
            te = task_dir / f"{args.seed_tag}_test.csv"
            if not (meta_path.exists() and tr.exists()):
                continue
            meta = json.loads(meta_path.read_text())

            xs, ys, names = _read_csv(tr)
            if te.exists():
                xs2, ys2, _ = _read_csv(te)
                xs, ys = xs + xs2, ys + ys2

            width = args.pad_vars
            points = [
                {"x": (row + [0.0] * width)[:width], "y": y}
                for row, y in zip(xs, ys)
            ]

            rec = {
                "formula": meta.get("expression", ""),
                "points": points,
                "properties": {
                    "split": "test",
                    "num_vars": width,
                    "native_num_vars": len(names),
                    "num_points": len(points),
                    "suite": suite,
                    "task_name": meta.get("name", task_dir.name),
                },
            }
            stem = f"{suite}__{task_dir.name}"
            (out / f"{stem}.json").write_text(json.dumps(rec))
            manifest.append({"stem": stem, "suite": suite,
                             "name": meta.get("name", task_dir.name),
                             "expression": rec["formula"],
                             "native_num_vars": len(names)})
            written += 1

    (Path(args.out) / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {written} tasks -> {out}")
    by_suite: dict[str, int] = {}
    for m in manifest:
        by_suite[m["suite"]] = by_suite.get(m["suite"], 0) + 1
    print("per suite:", by_suite)


if __name__ == "__main__":
    main()
