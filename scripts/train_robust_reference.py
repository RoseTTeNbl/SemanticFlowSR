#!/usr/bin/env python3
"""Stable CLI for the production GT-anchor plus train-only proposal reference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from semflow_sr.graph_flow.mainline.reference import train_reference


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/train/graph_robust_reference_v1.yaml",
    )
    parser.add_argument("--run-tag")
    parser.add_argument("--device")
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--test-limit", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.run_tag:
        cfg["run_tag"] = args.run_tag
        cfg.setdefault("reference_stage", {})["run_tag"] = args.run_tag
    if args.device:
        cfg.setdefault("runtime", {})["device"] = args.device
    if args.train_limit is not None:
        cfg.setdefault("data", {})["train_limit"] = int(args.train_limit)
    if args.test_limit is not None:
        cfg.setdefault("data", {})["test_limit"] = int(args.test_limit)
    if args.epochs is not None:
        cfg.setdefault("train", {})["epochs"] = int(args.epochs)
        cfg.setdefault("train", {})["warm_start_epochs"] = int(args.epochs)
        cfg.setdefault("reference_stage", {})["epochs"] = int(args.epochs)
    result = train_reference(cfg, profile_only=args.profile_only)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
