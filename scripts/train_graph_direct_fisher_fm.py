#!/usr/bin/env python3
"""Train or evaluate the direct conditional Fisher FM baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from semflow_sr.graph_flow.runner import (
    evaluate_direct_fisher_fm_checkpoint,
    run_direct_fisher_fm,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/baselines/graph_direct_fisher_fm_medium.yaml",
    )
    parser.add_argument("--run-tag")
    parser.add_argument("--device")
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.run_tag:
        cfg["run_tag"] = args.run_tag
    if args.device:
        cfg.setdefault("runtime", {})["device"] = args.device
    result = (
        evaluate_direct_fisher_fm_checkpoint(cfg)
        if args.eval_only
        else run_direct_fisher_fm(cfg, profile_only=args.profile_only)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
