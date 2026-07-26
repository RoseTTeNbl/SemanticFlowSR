import json
from pathlib import Path
import importlib.util
import sys

from semflow_sr.eval.paper_metrics import (
    MethodSpec,
    bleu_score,
    load_method_records,
    paired_comparison,
    plot_structural_metrics,
    plot_metric_summary,
    summarize_method,
    tokenize_expression,
    write_archive,
)
from scripts.summarize_sr_method_comparison import STRICT_COLUMNS


def test_strict_comparison_columns_hide_coverage_and_failure_rate():
    lowered = {str(column).lower() for column in STRICT_COLUMNS}

    assert "coverage" not in lowered
    assert "failure rate" not in lowered
    assert "valid rate" in lowered
    assert "unique rate" in lowered


def test_diffsr_token_metrics_convention(tmp_path):
    assert tokenize_expression("x0**2 + sin(x1)") == ["x0", "*", "*", "2", "+", "sin", "(", "x1", ")"]
    assert bleu_score(["x0", "+", "x1"], ["x0", "+", "x1"]) > bleu_score(["x0", "+", "x1"], ["sin", "x0"])

    samples = [
        {
            "task_id": "toy/1",
            "suite": "toy",
            "r2": 0.0,
            "expression": "x0 + x2",
            "ground_truth": "x0 + x1",
        }
    ]
    path = tmp_path / "diffsr_metrics.json"
    path.write_text(json.dumps({"toy/1": samples[0]}))
    records = load_method_records(MethodSpec("toy", "toy", "external_comparison", path, "baseline_json"))
    summary = summarize_method(records, bootstrap_samples=10, seed=0)
    assert abs(summary["token_similarity_mean"] - 2 / 3) < 1e-9
    assert summary["edit_distance_mean"] == 1.0


def test_loads_sfsr_jsonl_and_computes_comparable_metrics(tmp_path):
    samples = tmp_path / "ours_samples.jsonl"
    samples.write_text(
        json.dumps(
            {
                "task_id": "nguyen/N1",
                "suite": "nguyen",
                "r2": 1.0,
                "nmse": 0.0,
                "solved": True,
                "skeleton_match": True,
                "simplified_symbolic_equivalence": True,
                "operator_dependency_match": True,
                "expression": "x0 + x0",
                "ground_truth": "2*x0",
                "runtime_sec": 2.0,
            }
        )
        + "\n"
        + json.dumps(
            {
                "task_id": "nguyen/N2",
                "suite": "nguyen",
                "r2": 0.9,
                "nmse": 0.1,
                "solved": False,
                "skeleton_match": False,
                "simplified_symbolic_equivalence": False,
                "operator_dependency_match": False,
                "expression": "sin(x0)",
                "ground_truth": "cos(x0)",
                "runtime_sec": 4.0,
            }
        )
        + "\n"
    )

    records = load_method_records(MethodSpec("Ours", "SFSR", "sfsr_method", samples, "samples_jsonl"))
    summary = summarize_method(records, bootstrap_samples=200, seed=0)

    assert [record.task_id for record in records] == ["nguyen/N1", "nguyen/N2"]
    assert summary["method"] == "Ours"
    assert summary["role"] == "sfsr_method"
    assert summary["coverage"] == 2
    assert summary["r2_mean"] == 0.95
    assert summary["r2_median"] == 0.95
    assert summary["accuracy_rate"] == 0.5
    assert summary["solution_rate"] == 0.5
    assert summary["skeleton_accuracy"] == 0.5
    assert summary["simplified_symbolic_equivalence_rate"] == 0.5
    assert summary["operator_dependency_accuracy"] == 0.5
    assert summary["runtime_sec_mean"] == 3.0
    assert 0.0 <= summary["formula_bleu_mean"] <= 1.0
    assert 0.0 <= summary["token_similarity_mean"] <= 1.0
    assert summary["edit_distance_mean"] >= 0.0
    assert summary["weighted_complexity_mean"] > 0.0
    assert summary["r2_ci_low"] <= summary["r2_mean"] <= summary["r2_ci_high"]


def test_loads_baseline_json_and_uses_solution_fallback(tmp_path):
    baseline = tmp_path / "gplearn.json"
    baseline.write_text(
        json.dumps(
            {
                "constant/C1": {
                    "status": "ok",
                    "suite": "constant",
                    "r2": 1.0,
                    "nmse": 0.0,
                    "expression": "x0",
                    "ground_truth": "x0",
                    "runtime_sec": 1.0,
                },
                "constant/C2": {
                    "status": "failed",
                    "suite": "constant",
                    "r2": 0.2,
                    "expression": "",
                    "ground_truth": "x0*x0",
                    "runtime_sec": 0.5,
                },
            }
        )
    )

    records = load_method_records(MethodSpec("gplearn", "GP", "external_comparison", baseline, "baseline_json"))
    summary = summarize_method(records, bootstrap_samples=100, seed=1)

    assert summary["coverage"] == 2
    assert summary["failure_rate"] == 0.5
    assert summary["solution_rate"] == 0.5
    assert summary["accuracy_rate"] == 0.5
    assert summary["valid_rate"] == 0.5


def test_paired_comparison_uses_matched_tasks_and_sign_test(tmp_path):
    ours_path = tmp_path / "ours.jsonl"
    ours_path.write_text(
        json.dumps({"task_id": "a", "r2": 1.0, "expression": "x0", "ground_truth": "x0"}) + "\n"
        + json.dumps({"task_id": "b", "r2": 0.8, "expression": "x0", "ground_truth": "x0"}) + "\n"
        + json.dumps({"task_id": "c", "r2": 0.7, "expression": "x0", "ground_truth": "x0"}) + "\n"
    )
    base_path = tmp_path / "base.json"
    base_path.write_text(
        json.dumps(
            {
                "a": {"r2": 0.5, "expression": "x0", "ground_truth": "x0"},
                "b": {"r2": 0.7, "expression": "x0", "ground_truth": "x0"},
                "z": {"r2": 0.9, "expression": "x0", "ground_truth": "x0"},
            }
        )
    )

    ours = load_method_records(MethodSpec("ours", "SFSR", "sfsr_method", ours_path, "samples_jsonl"))
    base = load_method_records(MethodSpec("base", "GP", "external_comparison", base_path, "baseline_json"))
    comparison = paired_comparison(ours, base, metric="r2")

    assert comparison["method_a"] == "ours"
    assert comparison["method_b"] == "base"
    assert comparison["n_matched"] == 2
    assert comparison["mean_delta"] == 0.3
    assert comparison["wins"] == 2
    assert comparison["losses"] == 0
    assert comparison["ties"] == 0
    assert comparison["sign_test_p"] == 0.5


def test_reference_records_are_archived_but_excluded_from_comparable_summary(tmp_path):
    reference = tmp_path / "local_diffusion_reference.json"
    reference.write_text(
        json.dumps(
            [
                {
                    "task_id": "toy/1",
                    "suite": "native",
                    "expression": "x0 + 1",
                    "ground_truth": "x0 + 2",
                    "bleu": 0.25,
                    "token_similarity": 0.6,
                    "edit_distance": 2,
                    "native_r2": 0.9,
                    "native_loss": 0.1,
                }
            ]
        )
    )

    records = load_method_records(
        MethodSpec("local-diffusion", "Reference", "native_protocol_reference", reference, "reference_json")
    )
    summary = summarize_method(records, bootstrap_samples=50, seed=2)

    assert summary["role"] == "native_protocol_reference"
    assert summary["coverage"] == 1
    assert summary["comparable"] is False
    assert summary["r2_mean"] == ""
    assert summary["formula_bleu_mean"] == 0.25
    assert summary["token_similarity_mean"] == 0.6
    assert summary["edit_distance_mean"] == 2.0
    assert summary["native_r2_mean"] == 0.9


def test_archive_writes_tables_and_plots(tmp_path):
    ours_path = tmp_path / "ours.jsonl"
    ours_path.write_text(
        json.dumps(
            {
                "task_id": "nguyen/N1",
                "suite": "nguyen",
                "r2": 1.0,
                "expression": "x0",
                "ground_truth": "x0",
                "runtime_sec": 1.0,
            }
        )
        + "\n"
    )
    base_path = tmp_path / "base.json"
    base_path.write_text(
        json.dumps(
            {
                "nguyen/N1": {
                    "suite": "nguyen",
                    "r2": 0.5,
                    "expression": "x0 + 1",
                    "ground_truth": "x0",
                    "runtime_sec": 2.0,
                }
            }
        )
    )
    ref_path = tmp_path / "ref.json"
    ref_path.write_text(
        json.dumps(
            [
                {
                    "task_id": "native/1",
                    "suite": "native",
                    "expression": "x0",
                    "ground_truth": "x0",
                    "bleu": 1.0,
                    "token_similarity": 1.0,
                    "edit_distance": 0,
                }
            ]
        )
    )

    specs = [
        MethodSpec("ours", "SFSR", "sfsr_method", ours_path, "samples_jsonl"),
        MethodSpec("base", "GP", "external_comparison", base_path, "baseline_json"),
        MethodSpec("ref", "Reference", "native_protocol_reference", ref_path, "reference_json"),
    ]
    out = tmp_path / "archive"
    manifest = write_archive(specs, out, bootstrap_samples=50, seed=0, suites=["nguyen"])
    plot_metric_summary(manifest["summary_rows"], out)
    plot_structural_metrics(manifest["summary_rows"], out)

    assert (out / "method_summary.csv").exists()
    assert (out / "method_summary.json").exists()
    assert (out / "suite_summary.csv").exists()
    assert (out / "paired_significance.csv").exists()
    assert (out / "reference_summary.csv").exists()
    assert (out / "manifest.json").exists()
    assert (out / "metric_summary.png").exists()
    assert (out / "structural_metrics.png").exists()
    assert manifest["comparable_methods"] == ["ours", "base"]
    assert manifest["reference_methods"] == []
    assert manifest["summary_rows"][0]["coverage"] == 1
    assert manifest["summary_rows"][1]["coverage"] == 1
    assert manifest["summary_rows"][2]["coverage"] == 0


def _load_archive_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "archive_paper_metrics.py"
    spec = importlib.util.spec_from_file_location("archive_paper_metrics", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_archive_cli_builds_metrics_and_plots(tmp_path):
    samples = tmp_path / "ours.jsonl"
    samples.write_text(
        json.dumps({"task_id": "a", "suite": "nguyen", "r2": 1.0, "expression": "x0", "ground_truth": "x0"})
        + "\n"
    )
    baseline = tmp_path / "gp.json"
    baseline.write_text(json.dumps({"a": {"suite": "nguyen", "r2": 0.2, "expression": "x0+1", "ground_truth": "x0"}}))
    out = tmp_path / "paper_metrics"

    script = _load_archive_script()
    script.main(
        [
            "--out",
            str(out),
            "--bootstrap_samples",
            "25",
            "--suite",
            "nguyen",
            "--method",
            "ours",
            "SFSR",
            "sfsr_method",
            "samples_jsonl",
            str(samples),
            "--method",
            "gp",
            "GP",
            "external_comparison",
            "baseline_json",
            str(baseline),
        ]
    )

    assert (out / "method_summary.csv").exists()
    assert (out / "metric_summary.png").exists()
    assert (out / "pareto_r2_complexity.png").exists()
    assert (out / "structural_metrics.png").exists()
