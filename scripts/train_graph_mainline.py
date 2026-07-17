#!/usr/bin/env python3
"""Run one stage of the semantic-preconditioned RLFM graph mainline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

from semflow_sr.graph_flow.mainline import run_pipeline_stage


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/graph_mainline.yaml")
    parser.add_argument("--stage", required=True, choices=("reference", "rlfm", "reaction", "eval"))
    parser.add_argument("--run-tag")
    parser.add_argument("--device")
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--test-limit", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--particles", type=int)
    parser.add_argument("--adaptation", action="store_true")
    parser.add_argument("--checkpoint")
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.run_tag:
        cfg["run_tag"] = args.run_tag
        cfg.setdefault(f"{args.stage}_stage", {})["run_tag"] = args.run_tag
        if args.stage == "eval":
            cfg.setdefault("reaction_stage", {})["run_tag"] = args.run_tag
    if args.device:
        cfg.setdefault("runtime", {})["device"] = args.device
    if args.train_limit is not None:
        cfg.setdefault("data", {})["train_limit"] = int(args.train_limit)
    if args.test_limit is not None:
        cfg.setdefault("data", {})["test_limit"] = int(args.test_limit)
    if args.steps is not None:
        cfg.setdefault(f"{args.stage}_stage", {})["steps"] = int(args.steps)
    if args.particles is not None:
        cfg.setdefault(f"{args.stage}_stage", {})["particles"] = int(args.particles)
        if args.stage == "eval":
            cfg.setdefault("eval", {})["particles"] = int(args.particles)
    if args.adaptation:
        cfg.setdefault("eval", {}).setdefault("adaptation", {})["enabled"] = True
    if args.checkpoint:
        cfg.setdefault("eval", {})["checkpoint"] = args.checkpoint
    result = run_pipeline_stage(cfg, args.stage, profile_only=args.profile_only)
    print(json.dumps(result, indent=2))
    if result.get("status") in {"profile_rejected", "support_rejected"}:
        sys.exit(2)


if __name__ == "__main__":
    main()
