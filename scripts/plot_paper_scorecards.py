#!/usr/bin/env python3
"""Plot paper scorecards from frozen CSV artifacts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.0,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


COLORS = ("#3E5C76", "#8F3F3F", "#6B705C", "#555555", "#9C755F", "#7678A8")


def _rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict, key: str):
    value = row.get(key, "")
    return None if value in (None, "", "None") else float(value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _label(method: str) -> str:
    return {
        "semantic_route_mixture_fastgp": "SLFM + support",
        "direct_simplex_fisher_fm": "Direct Fisher FM",
        "register_dfm_adapted": "Register DFM",
        "latent_rlfm_adapted": "Latent RLFM",
        "rlfm_velocity_adapted": "RLFM",
    }.get(method, method.replace("_", " "))


def _style_axis(axis):
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color("#777777")
    axis.spines["bottom"].set_color("#777777")
    axis.tick_params(labelsize=7, colors="#333333", width=0.5)
    axis.grid(axis="y", color="#E5E5E5", linewidth=0.5, zorder=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.input_root)
    graph = _rows(root / "graph_flow_scorecard.csv")
    external = _rows(root / "external_suite_macro.csv")

    same_split = [
        row for row in graph
        if "depthbalanced" in str(row.get("dataset", ""))
        and row.get("method") in {
            "semantic_route_mixture_fastgp", "direct_simplex_fisher_fm",
            "register_dfm_adapted", "latent_rlfm_adapted",
        }
    ]
    figure, axes = plt.subplots(2, 2, figsize=(7.1, 5.15))

    axis = axes[0, 0]
    success_rows = [row for row in same_split if _float(row, "strict_success_r2_gt_0_95") is not None]
    labels = [_label(row["method"]) for row in success_rows]
    values = [_float(row, "strict_success_r2_gt_0_95") for row in success_rows]
    bars = axis.bar(range(len(values)), values, color=COLORS[:len(values)], width=0.68, zorder=2)
    if bars:
        bars[0].set_hatch("//")
        bars[0].set_edgecolor("#333333")
        bars[0].set_linewidth(0.5)
    axis.set_ylim(0, 1.0)
    axis.set_ylabel("Task success (best $R^2>0.95$)", fontsize=8)
    axis.set_xticks(range(len(labels)), labels, rotation=18, ha="right")
    axis.set_title("a  Numerical recovery", loc="left", fontsize=9)
    _style_axis(axis)

    axis = axes[0, 1]
    points = [
        row for row in same_split
        if _float(row, "raw_r2_mean") is not None
        and _float(row, "mean_operator_count") is not None
    ]
    for index, row in enumerate(points):
        x = _float(row, "mean_operator_count")
        y = _float(row, "raw_r2_mean")
        axis.scatter(x, y, s=34, color=COLORS[index], edgecolor="white", linewidth=0.5, zorder=3)
        axis.annotate(_label(row["method"]), (x, y), xytext=(4, 3), textcoords="offset points", fontsize=6.5)
    axis.set_xlabel("Mean operator count", fontsize=8)
    axis.set_ylabel("Mean best $R^2$", fontsize=8)
    axis.set_title("b  Accuracy-complexity tradeoff", loc="left", fontsize=9)
    _style_axis(axis)

    axis = axes[1, 0]
    structural_methods = {"DSO", "GP-DEAP", "PySR", "TPSR", "SLFM + external support"}
    structural_rows = [row for row in external if row.get("method") in structural_methods]
    labels = [
        row["method"].replace("SLFM + external support", "SLFM + support")
        for row in structural_rows
    ]
    symbolic = [_float(row, "symbolic_equivalence_rate") or 0.0 for row in structural_rows]
    skeleton = [_float(row, "skeleton_recovery_rate") or 0.0 for row in structural_rows]
    positions = list(range(len(labels)))
    axis.bar(
        [position - 0.18 for position in positions], symbolic,
        color="#456A8A", width=0.34, label="Equivalent", zorder=2,
    )
    axis.bar(
        [position + 0.18 for position in positions], skeleton,
        color="#A0A0A0", width=0.34, label="Skeleton", zorder=2,
    )
    axis.set_ylim(0, 0.4)
    axis.set_ylabel("Recovery rate", fontsize=8)
    axis.set_xticks(positions, labels, rotation=18, ha="right")
    axis.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper right")
    axis.set_title("c  Structural recovery", loc="left", fontsize=9)
    _style_axis(axis)

    axis = axes[1, 1]
    selected_external = {
        "DSO", "GP-DEAP", "PySR", "TPSR", "LocalDiffusionProposal",
        "SLFM + external support",
    }
    points = [
        row for row in external
        if row.get("method") in selected_external
        and _float(row, "r2_mean") is not None
        and _float(row, "mean_simplified_complexity") is not None
    ]
    for index, row in enumerate(points):
        x = _float(row, "mean_simplified_complexity")
        y = _float(row, "r2_mean")
        color = COLORS[index % len(COLORS)]
        marker = "s" if row["method"].startswith("SLFM") else "o"
        axis.scatter(x, y, s=31, marker=marker, color=color, edgecolor="white", linewidth=0.5, zorder=3)
        axis.annotate(row["method"].replace("LocalDiffusionProposal", "Diffusion proposal"), (x, y), xytext=(4, 2), textcoords="offset points", fontsize=6.2)
    axis.set_xlabel("Mean simplified complexity", fontsize=8)
    axis.set_ylabel("Mean test $R^2$", fontsize=8)
    axis.set_title("d  Standard formula suites", loc="left", fontsize=9)
    _style_axis(axis)

    figure.tight_layout(pad=1.0, h_pad=1.3, w_pad=1.2)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    figure.savefig(output.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    figure.savefig(output.with_suffix(".png"), dpi=400, bbox_inches="tight", facecolor="white")
    figure.savefig(output.with_suffix(".tiff"), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    sources = (root / "graph_flow_scorecard.csv", root / "external_suite_macro.csv")
    output.with_suffix(".sources.json").write_text(json.dumps({
        "figure": "experiment_scorecards",
        "source_data": [
            {"path": str(path.resolve()), "sha256": _sha256(path)} for path in sources
        ],
        "missing_values": "Not plotted; no metric values are imputed.",
    }, indent=2))


if __name__ == "__main__":
    main()
