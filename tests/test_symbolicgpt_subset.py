import json
import random

from semflow_sr.data.symbolicgpt_subset import (
    SymbolicGPTSubsetConfig,
    generate_symbolicgpt_subset,
    load_symbolicgpt_subset_tasks,
)


def test_generate_and_load_symbolicgpt_style_subset(tmp_path):
    root = tmp_path / "symbolicgpt_subset"
    manifest = generate_symbolicgpt_subset(
        SymbolicGPTSubsetConfig(
            root=root,
            train_count=2,
            val_count=1,
            test_count=1,
            num_vars=3,
            num_points=20,
            max_depth=3,
            seed=3,
        )
    )

    assert manifest["splits"] == {"train": 2, "val": 1, "test": 1}
    item_path = root / "train" / "task_000000.json"
    raw = json.loads(item_path.read_text())
    assert set(raw) >= {"formula", "points", "properties"}
    assert len(raw["points"]) == 20
    assert set(raw["points"][0]) == {"x", "y"}
    assert len(raw["points"][0]["x"]) == 3

    tasks = load_symbolicgpt_subset_tasks(root, splits=["train", "val"], limit=3, rng=random.Random(0))

    assert len(tasks) == 3
    assert tasks[0].metadata["suite"] == "symbolicgpt_subset"
    assert tasks[0].X_train.shape[1] == 3
    assert tasks[0].X_train.shape[0] > tasks[0].X_test.shape[0]
    assert tasks[0].expression


def test_generate_mixed_variable_symbolicgpt_subset(tmp_path):
    root = tmp_path / "mixed"
    generate_symbolicgpt_subset(SymbolicGPTSubsetConfig(
        root=root,
        train_count=20,
        val_count=2,
        test_count=2,
        num_vars=5,
        num_vars_min=1,
        num_vars_max=5,
        num_points=12,
        max_depth=2,
        seed=13,
    ))

    tasks = load_symbolicgpt_subset_tasks(root, splits=["train"], rng=random.Random(0))
    widths = {int(task.X_train.shape[1]) for task in tasks}

    assert widths.issubset({1, 2, 3, 4, 5})
    assert len(widths) >= 2
    assert {task.metadata["suite"] for task in tasks} == {"symbolicgpt_mixedvars"}
