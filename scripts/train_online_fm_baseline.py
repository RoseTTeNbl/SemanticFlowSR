#!/usr/bin/env python
"""Train one of the isolated leakage-free online FM baselines."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semflow_sr.graph_flow.baselines.online_reward_fm import run_online_baseline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--algorithm", choices=("semantic_fm", "rlfm_token", "dfm_graph"), required=True)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--particles", type=int, default=None)
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.run_tag:
        cfg["run_tag"] = args.run_tag
    if args.device:
        cfg.setdefault("runtime", {})["device"] = args.device
    if args.steps is not None:
        cfg.setdefault("train", {})["steps"] = args.steps
        cfg["train"]["eval_every"] = max(args.steps, 1)
        cfg["train"]["checkpoint_every"] = max(args.steps, 1)
    for key, value in (
        ("train_limit", args.train_limit),
        ("val_limit", args.val_limit),
        ("test_limit", args.test_limit),
    ):
        if value is not None:
            cfg.setdefault("data", {})[key] = value
    if args.particles is not None:
        cfg.setdefault("eval", {})["particles"] = args.particles
        cfg.setdefault("train", {})["proposal_particles"] = args.particles
    if args.rollout_steps is not None:
        cfg.setdefault("eval", {})["steps"] = args.rollout_steps
        cfg.setdefault("train", {})["proposal_steps"] = args.rollout_steps
    result = run_online_baseline(cfg, args.algorithm, profile_only=args.profile_only)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
