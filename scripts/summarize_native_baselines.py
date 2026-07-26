#!/usr/bin/env python
"""Summarize independent native baseline outputs without rewriting raw files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from statistics import median

import numpy as np

from semflow_sr.eval.paper_metrics import weighted_complexity
from semflow_sr.eval.symbolic_metrics import with_skeleton_metrics


def _canonical_expression(expression: str, method: str) -> str:
    expression = str(expression or "")
    if method.startswith("NeSymReS"):
        return re.sub(r"\bx_(\d+)\b", lambda match: f"x{int(match.group(1)) - 1}", expression)
    if method.startswith("HVAE"):
        return re.sub(r"\bX_(\d+)\b", lambda match: f"x{int(match.group(1))}", expression)
    # SymGPT and NGGP adapters canonicalize before writing. Plain ``x1`` is
    # ambiguous here (first variable in upstream notation, or second in the
    # benchmark notation), so a summary pass must never shift it heuristically.
    return expression


def _mean(rows: list[dict], key: str) -> float:
    values = [float(row[key]) for row in rows if row.get(key) is not None and np.isfinite(float(row[key]))]
    return float(np.mean(values)) if values else 0.0


def summarize(path: Path) -> tuple[dict, list[dict]]:
    payload = json.loads(path.read_text())
    records = []
    for task_id, raw in payload.items():
        row = dict(raw)
        row.setdefault("task_id", task_id)
        method = str(row.get("method", path.stem))
        row["raw_native_expression"] = str(row.get("expression", ""))
        row["expression"] = _canonical_expression(row["raw_native_expression"], method)
        row["num_vars"] = int(row.get("n_vars", row.get("num_vars", 0)))
        row["solved"] = bool(row.get("status") == "ok" and float(row.get("r2", 0.0)) > 0.95)
        row["complexity"] = weighted_complexity(row["expression"]) if row["expression"] else 0
        records.append(with_skeleton_metrics(row))

    ok = [row for row in records if row.get("status") == "ok"]
    r2_values = [float(row.get("r2", 0.0)) for row in ok]
    all_r2_values = [float(row.get("r2", 0.0)) if row.get("status") == "ok" else 0.0 for row in records]
    summary = {
        "method": str(records[0].get("method", path.stem)) if records else path.stem,
        "source_file": str(path),
        "n_records": len(records),
        "n_ok": len(ok),
        "completion_fraction": float(len(records) / 34.0),
        "r2_mean": float(np.mean(all_r2_values)) if all_r2_values else 0.0,
        "r2_median": float(median(all_r2_values)) if all_r2_values else 0.0,
        "r2_mean_valid_only": float(np.mean(r2_values)) if r2_values else 0.0,
        "r2_median_valid_only": float(median(r2_values)) if r2_values else 0.0,
        "success_r2_gt_0_95": float(np.mean([value > 0.95 for value in all_r2_values])) if all_r2_values else 0.0,
        "r2_affine_refit_mean_valid_only": _mean(ok, "r2_affine_refit"),
        "valid_expression_rate": float(np.mean([bool(row.get("expression")) for row in records])) if records else 0.0,
        "skeleton_accuracy": float(np.mean([bool(row.get("skeleton_match")) for row in ok])) if ok else 0.0,
        "symbolic_equivalence_rate": float(np.mean([bool(row.get("simplified_symbolic_equivalence")) for row in ok])) if ok else 0.0,
        "operator_dependency_accuracy": float(np.mean([bool(row.get("operator_dependency_match")) for row in ok])) if ok else 0.0,
        "formula_bleu_mean": _mean(ok, "formula_bleu"),
        "formula_token_accuracy_mean": _mean(ok, "formula_token_accuracy"),
        "complexity_mean": _mean(ok, "complexity"),
        "runtime_sec_total": _mean(records, "runtime_sec") * len(records),
    }
    return summary, records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/external_baselines_reduced/native_summary"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for path in args.inputs:
        summary, records = summarize(path)
        summaries.append(summary)
        stem = path.stem
        (args.out / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2))
        with (args.out / f"{stem}_records.jsonl").open("w") as handle:
            for row in records:
                handle.write(json.dumps(row, default=str) + "\n")
    (args.out / "comparison.json").write_text(json.dumps(summaries, indent=2))
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
