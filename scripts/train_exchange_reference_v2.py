#!/usr/bin/env python3
"""Train the single-field bridge-warmup plus analytic-exchange reference."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import yaml

from semflow_sr.graph_flow.mainline.on_policy_semantic_reference import (
    train_on_policy_semantic_reference,
)
from semflow_sr.graph_flow.mainline.reference import train_reference


def _write_status(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/train/graph_exchange_reference_v2.yaml",
    )
    parser.add_argument("--device")
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--test-limit", type=int)
    parser.add_argument("--run-suffix", default="")
    parser.add_argument("--stage0-epochs", type=int)
    parser.add_argument("--stage1-steps", type=int)
    parser.add_argument("--stage0-only", action="store_true")
    parser.add_argument("--stage1-only", action="store_true")
    parser.add_argument("--stage0-checkpoint")
    parser.add_argument(
        "--support-length-normalize", action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.device:
        cfg.setdefault("runtime", {})["device"] = args.device
    if args.train_limit is not None:
        cfg.setdefault("data", {})["train_limit"] = int(args.train_limit)
    if args.test_limit is not None:
        cfg.setdefault("data", {})["test_limit"] = int(args.test_limit)
    if args.run_suffix:
        suffix = str(args.run_suffix)
        cfg["run_tag"] = f"{cfg.get('run_tag', 'exchange_reference_v2_stage0')}_{suffix}"
        cfg.setdefault("reference_stage", {})["run_tag"] = cfg["run_tag"]
        stage1_cfg = cfg.setdefault("on_policy_reference_stage", {})
        stage1_cfg["run_tag"] = f"{stage1_cfg.get('run_tag', 'exchange_reference_v2_stage1')}_{suffix}"
    if args.stage0_epochs is not None:
        cfg.setdefault("train", {})["epochs"] = int(args.stage0_epochs)
        cfg["train"]["warm_start_epochs"] = int(args.stage0_epochs)
        cfg.setdefault("reference_stage", {})["epochs"] = int(args.stage0_epochs)
    if args.stage1_steps is not None:
        cfg.setdefault("on_policy_reference_stage", {})["steps"] = int(args.stage1_steps)
    if args.support_length_normalize is not None:
        cfg.setdefault("on_policy_reference_stage", {})[
            "support_length_normalize"
        ] = bool(args.support_length_normalize)

    stage1 = cfg.setdefault("on_policy_reference_stage", {})
    status_path = Path(stage1.get("results_root", "results/graph_flow/v3")) / str(
        stage1.get("run_tag", "exchange_reference_v2_stage1")
    ) / "pipeline_status.json"
    _write_status(status_path, {"status": "starting", "config": args.config})

    stage0_checkpoint = Path(args.stage0_checkpoint) if args.stage0_checkpoint else None
    stage0_result = None
    if not args.stage1_only:
        _write_status(status_path, {"status": "stage0_running"})
        stage0_result = train_reference(copy.deepcopy(cfg), profile_only=args.profile_only)
        if args.profile_only:
            print(json.dumps({"stage0": stage0_result}, indent=2))
            return
        stage0_checkpoint = Path(stage0_result["out"]) / "reference_flow.pt"
        if not stage0_checkpoint.exists():
            raise FileNotFoundError(f"stage-0 checkpoint missing: {stage0_checkpoint}")
    if args.stage0_only:
        _write_status(status_path, {
            "status": "stage0_complete", "checkpoint": str(stage0_checkpoint),
        })
        print(json.dumps({"stage0": stage0_result}, indent=2))
        return
    if stage0_checkpoint is None or not stage0_checkpoint.exists():
        raise FileNotFoundError("--stage1-only requires --stage0-checkpoint")

    stage1["initial_checkpoint"] = str(stage0_checkpoint)
    _write_status(status_path, {
        "status": "stage1_running", "stage0_checkpoint": str(stage0_checkpoint),
    })
    stage1_result = train_on_policy_semantic_reference(
        cfg, profile_only=args.profile_only,
    )
    result = {
        "status": "complete",
        "stage0": stage0_result,
        "stage0_checkpoint": str(stage0_checkpoint),
        "stage1": stage1_result,
    }
    _write_status(status_path, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
