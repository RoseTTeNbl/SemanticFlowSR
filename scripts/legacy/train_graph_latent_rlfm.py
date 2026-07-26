#!/usr/bin/env python3
"""Train or evaluate the isolated empirical-bank latent RLFM baseline.

Smoke (safe to run locally):

    PYTHONPATH=. /home/ywj/miniconda3/envs/semflow/bin/python \
      scripts/train_graph_latent_rlfm.py \
      --config configs/train/graph_latent_rlfm_smoke.yaml

The larger config is intentionally not launched by this script automatically.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from semflow_sr.graph_flow.experimental.latent_rlfm.runner import (
    evaluate_latent_rlfm_checkpoint,
    run_latent_rlfm,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/graph_latent_rlfm.yaml")
    parser.add_argument("--run-tag")
    parser.add_argument("--device")
    parser.add_argument("--train-steps", type=int)
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.run_tag:
        cfg["run_tag"] = str(args.run_tag)
    if args.device:
        cfg.setdefault("runtime", {})["device"] = str(args.device)
    if args.train_steps is not None:
        cfg.setdefault("latent_rlfm", {}).setdefault("train", {})["steps"] = int(args.train_steps)
    result = (
        evaluate_latent_rlfm_checkpoint(cfg)
        if args.eval_only
        else run_latent_rlfm(cfg, profile_only=args.profile_only)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
