#!/usr/bin/env python3
"""Train/evaluate the isolated fixed-register Discrete Flow Matching branch."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from semflow_sr.graph_flow.experimental.register_dfm import run_register_dfm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/graph_register_dfm_smoke.yaml")
    parser.add_argument("--run-tag")
    parser.add_argument("--device")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.run_tag:
        cfg["run_tag"] = str(args.run_tag)
    if args.device:
        cfg.setdefault("runtime", {})["device"] = str(args.device)
    if args.steps is not None:
        cfg.setdefault("train", {})["steps"] = int(args.steps)
    result = run_register_dfm(cfg, profile_only=bool(args.profile_only))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

