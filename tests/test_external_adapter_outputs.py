import json
from pathlib import Path

import pytest

from semflow_sr.eval.external_adapters import (
    LocalDiffusionRunStatus,
    build_local_diffusion_reference_records,
    normalize_tpsr_result,
    write_json,
)


def test_normalize_tpsr_result_maps_predictions_to_baseline_record():
    row = normalize_tpsr_result(
        task_id="nguyen/N1",
        suite="nguyen",
        expression="add(x_0, 1)",
        ground_truth="x0 + 1",
        y_train=[1.0, 2.0, 3.0],
        train_pred=[1.0, 2.0, 3.0],
        y_test=[2.0, 4.0],
        test_pred=[2.0, 3.0],
        runtime_sec=1.5,
        mode="mcts",
        extra={"sample_times": 7},
    )

    assert row["task_id"] == "nguyen/N1"
    assert row["suite"] == "nguyen"
    assert row["method"] == "TPSR"
    assert row["status"] == "ok"
    assert row["r2"] == 0.5
    assert row["nmse"] == pytest.approx(0.5)
    assert row["runtime_sec"] == 1.5
    assert row["tpsr_mode"] == "mcts"
    assert row["sample_times"] == 7


def test_build_local_diffusion_reference_records_uses_available_artifacts(tmp_path):
    root = tmp_path / "diffusion"
    data = root / "Approach1" / "Data"
    data.mkdir(parents=True)
    (data / "diffusion_performance_metrics_DICT.json").write_text(
        json.dumps({"train_loss_list": [0.03], "val_loss_list": [0.006]})
    )
    (data / "embeddings_performance_metrics_DICT.json").write_text(
        json.dumps({"train_loss_list": [0.0]})
    )

    records, status = build_local_diffusion_reference_records(root)

    assert isinstance(status, LocalDiffusionRunStatus)
    assert status.approach1_metrics_available is True
    assert status.approach2_direct_runnable is False
    assert records[0]["task_id"] == "local_diffusion/approach1_embedding_diffusion"
    assert records[0]["native_loss"] == 0.006
    assert records[1]["task_id"] == "local_diffusion/approach2_self_attention"
    assert records[2]["task_id"] == "local_diffusion/approach3_text_diffusion"
    assert records[2]["bleu"] == 0.25


def test_write_json_creates_parent_directories(tmp_path):
    path = tmp_path / "nested" / "out.json"
    write_json(path, {"ok": True})
    assert json.loads(path.read_text()) == {"ok": True}
