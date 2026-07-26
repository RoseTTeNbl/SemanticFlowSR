#!/usr/bin/env python
"""Aggregate independent dataset-noise recovery result files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results/external_baselines_reduced/noise_recovery"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.root.glob("*.json")):
        payload = json.loads(path.read_text())
        records = list(payload.values())
        if not records:
            continue
        ok = [row for row in records if row.get("status") == "ok"]
        values = [float(row.get("r2", 0.0)) for row in ok]
        budget = records[0].get("budget", {})
        rows.append({
            "method": str(records[0].get("method", "")).split(":", 1)[0],
            "noise_level_rms": float(budget.get("noise_level_rms", 0.0)),
            "n_records": len(records),
            "n_ok": len(ok),
            "r2_mean": float(np.mean(values)) if values else 0.0,
            "r2_median": float(np.median(values)) if values else 0.0,
            "recovery_r2_gt_0_95": float(np.mean([value > 0.95 for value in values])) if values else 0.0,
            "valid_rate": float(len(ok) / len(records)),
            "source_file": str(path),
        })
    rows.sort(key=lambda row: (row["method"], row["noise_level_rms"]))
    out = args.out or args.root.parent / "noise_recovery_summary.json"
    out.write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
