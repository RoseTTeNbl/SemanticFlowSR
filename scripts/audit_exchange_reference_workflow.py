#!/usr/bin/env python3
"""Fail-fast audit for the promoted exchange-reference workflow."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow.mainline.reference import (
    load_reference_checkpoint,
    sha256_file,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/train/graph_exchange_reference_v2.yaml",
    )
    parser.add_argument(
        "--stage0-checkpoint",
        default=(
            "results/graph_flow/reference/"
            "gt_canonical_causal_stratified_native5_1600_full/reference_flow.pt"
        ),
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    cfg = yaml.safe_load(config_path.read_text())
    reference = cfg.get("reference", {})
    stage = cfg.get("on_policy_reference_stage", {})
    checkpoint = Path(args.stage0_checkpoint)
    semantic_checkpoint = Path(str(stage.get("semantic_checkpoint", "")))
    errors: list[str] = []

    if reference.get("training_endpoint_law") != "canonical_causal":
        errors.append("Stage 0 must use canonical_causal endpoint law")
    if stage.get("train_mode") != "correction_head":
        errors.append("Stage 1 must use correction_head")
    if stage.get("correction_kind") != "support_edge_mlp":
        errors.append("Stage 1 must use support_edge_mlp")
    if not bool(stage.get("require_support_conditioning", False)):
        errors.append("require_support_conditioning must be enabled")
    if not bool(stage.get("support_length_normalize", False)):
        errors.append("promoted Stage 1 must use geometric-mean route likelihood")
    if stage.get("exchange_estimator") != "analytic_bank":
        errors.append("promoted Stage 1 must use analytic_bank exchange")
    validation_source = str(stage.get(
        "validation_support_source", "reference_cem_gp",
    ))
    if validation_source in {"bootstrap", "bootstrap_gp"}:
        errors.append(
            "validation_support_source must be observation-only; GT bootstrap "
            "fibers in held-out charts make every gate an oracle score"
        )
    if bool(stage.get("allow_gt_validation", False)):
        errors.append(
            "allow_gt_validation must stay disabled for promoted workflows"
        )
    if not checkpoint.is_file():
        errors.append(f"missing Stage-0 checkpoint: {checkpoint}")
    if not semantic_checkpoint.is_file():
        errors.append(f"missing semantic checkpoint: {semantic_checkpoint}")

    model = None
    if checkpoint.is_file():
        try:
            model = load_reference_checkpoint(checkpoint, torch.device("cpu"))
        except Exception as error:  # audit must report the checkpoint failure
            errors.append(f"Stage-0 checkpoint failed to load: {error}")

    report = {
        "status": "passed" if not errors else "failed",
        "config": str(config_path),
        "stage0_checkpoint": str(checkpoint),
        "stage0_sha256": sha256_file(checkpoint) if checkpoint.is_file() else None,
        "stage0_weight_source": getattr(model, "checkpoint_weight_source", None),
        "stage0_loaded_key_count": int(
            getattr(model, "checkpoint_loaded_key_count", 0)
        ) if model is not None else 0,
        "semantic_checkpoint": str(semantic_checkpoint),
        "stage0_endpoint_law": reference.get("training_endpoint_law"),
        "stage1_train_mode": stage.get("train_mode"),
        "stage1_correction_kind": stage.get("correction_kind"),
        "stage1_exchange_estimator": stage.get("exchange_estimator"),
        "stage1_support_length_normalize": stage.get("support_length_normalize"),
        "stage1_validation_support_source": validation_source,
        "errors": errors,
    }
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
