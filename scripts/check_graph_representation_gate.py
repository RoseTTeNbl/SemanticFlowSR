#!/usr/bin/env python3
"""Reproducible 133-task parser/compiler/numerical graph coverage gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import yaml

from semflow_sr.graph_flow.compiler import compile_expression
from semflow_sr.graph_flow.data import evaluate_candidate
from semflow_sr.graph_flow.executor import decode_choices
from semflow_sr.graph_flow.spec import build_graph_spec
from semflow_sr.sr.ast import eval_expr
from semflow_sr.sr.parser import parse_formula


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="external/pmlb/datasets")
    parser.add_argument("--out", default="results/graph_flow/mainline/representation_gate")
    parser.add_argument("--max-points", type=int, default=256)
    args = parser.parse_args()
    rows = []
    for dataset_dir in sorted(path for path in Path(args.root).iterdir() if path.is_dir()):
        metadata = yaml.safe_load((dataset_dir / "metadata.yaml").read_text())
        variables = [str(item["name"]) for item in metadata.get("features", [])]
        equations = [line.strip() for line in metadata["description"].splitlines() if "=" in line]
        formula = equations[0].split("=", 1)[1].strip()
        item = {"task_id": dataset_dir.name, "num_vars": len(variables), "formula": formula}
        try:
            expression = parse_formula(formula, variables)
            item["parsed"] = True
        except Exception as exc:
            item.update({"parsed": False, "compiled": False, "error": repr(exc)})
            rows.append(item); continue
        spec = build_graph_spec(len(variables), template="srbench_universal", budget="full")
        compiled = compile_expression(spec, expression)
        item["compiled"] = compiled is not None
        if compiled is None:
            rows.append(item); continue
        files = list(dataset_dir.glob("*.tsv.gz"))
        if files:
            frame = pd.read_csv(files[0], sep="\t", compression="gzip")
            if len(frame) > int(args.max_points):
                indices = torch.linspace(0, len(frame) - 1, int(args.max_points)).round().long().numpy()
                frame = frame.iloc[indices]
            x = torch.tensor(frame[variables].to_numpy(), dtype=torch.float32)
            y = torch.tensor(frame["target"].to_numpy(), dtype=torch.float32)
            item["data_source"] = str(files[0])
        else:
            generator = torch.Generator().manual_seed(sum(map(ord, dataset_dir.name)))
            x = 2.0 * torch.rand((int(args.max_points), len(variables)), generator=generator) - 1.0
            y = eval_expr(expression, x)
            item["data_source"] = "deterministic_safe_domain"
        oracle = evaluate_candidate(
            decode_choices(spec, compiled.choices), spec, x, y,
            coefficient_steps=0,
            coefficient_initializers=compiled.coefficient_initializers,
        )
        fitted = evaluate_candidate(
            decode_choices(spec, compiled.choices), spec, x, y,
            coefficient_steps=48,
        )
        item.update({
            "oracle_fitted_r2": oracle.fitted_r2,
            "oracle_raw_r2": oracle.raw_r2,
            "oracle_pass": oracle.fitted_r2 > 0.999,
            "lm_fitted_r2": fitted.fitted_r2,
            "lm_pass": fitted.fitted_r2 > 0.999,
        })
        rows.append(item)
    summary = {
        "task_count": len(rows),
        "parse_count": sum(bool(row.get("parsed")) for row in rows),
        "compile_count": sum(bool(row.get("compiled")) for row in rows),
        "oracle_count": sum(bool(row.get("oracle_pass")) for row in rows),
        "lm_count": sum(bool(row.get("lm_pass")) for row in rows),
        "parse_gate": len(rows) == 133 and all(row.get("parsed") for row in rows),
        "compile_gate": len(rows) == 133 and all(row.get("compiled") for row in rows),
        "oracle_gate": sum(bool(row.get("oracle_pass")) for row in rows) / max(len(rows), 1) >= 0.95,
        "coefficient_fit_gate": sum(bool(row.get("lm_pass")) for row in rows) / max(len(rows), 1) >= 0.95,
    }
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    with (out / "tasks.jsonl").open("w") as handle:
        for row in rows: handle.write(json.dumps(row) + "\n")
    print(json.dumps(summary, indent=2))
    if not all(summary[key] for key in (
        "parse_gate", "compile_gate", "oracle_gate", "coefficient_fit_gate",
    )):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
