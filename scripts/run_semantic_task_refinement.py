#!/usr/bin/env python3
"""Evaluate the direct semantic-conditioned simplex field on unseen tasks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from semflow_sr.graph_flow.mainline.inference import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--semantic-metric", required=True)
    parser.add_argument("--semantic-field", default="")
    parser.add_argument(
        "--projector", choices=("learned", "analytic", "route_tilt"),
        default="learned",
    )
    parser.add_argument("--teacher-ridge", type=float, default=0.001)
    parser.add_argument("--balance-route-rows", action="store_true")
    parser.add_argument("--exact-replicator-step", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--task-limit", type=int, default=8)
    parser.add_argument("--task-offset", type=int, default=0)
    parser.add_argument("--particles", type=int, default=4)
    parser.add_argument("--ode-steps", type=int, default=8)
    parser.add_argument("--support-threshold", type=float, default=0.01)
    parser.add_argument("--support-rounds", type=int, default=2)
    parser.add_argument("--support-samples", type=int, default=32)
    parser.add_argument("--support-elites", type=int, default=8)
    parser.add_argument("--support-size", type=int, default=16)
    parser.add_argument("--importance-chart-samples", type=int, default=0)
    parser.add_argument("--minimum-support-r2", type=float, default=0.50)
    parser.add_argument("--reward-beta", type=float, default=16.0)
    parser.add_argument("--target-ess-ratio", type=float, default=0.35)
    parser.add_argument("--terminal-ess", type=float, default=0.0)
    parser.add_argument("--anneal-power", type=float, default=1.0)
    parser.add_argument("--refinement-rounds", type=int, default=2)
    parser.add_argument("--refinement-step", type=float, default=0.05)
    parser.add_argument("--trust-radius", type=float, default=0.05)
    parser.add_argument("--support-prior-mass", type=float, default=0.0)
    parser.add_argument("--particle-local-law", action="store_true")
    parser.add_argument("--responsibility-temperature", type=float, default=1.0)
    parser.add_argument("--noise-level", type=float, default=0.0)
    parser.add_argument("--noise-seed", type=int, default=0)
    args = parser.parse_args()
    result = run(args)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
