#!/usr/bin/env python3
"""Score an already-trained online-FM checkpoint on a held-out task set.

Rebuilds the model exactly as run_online_baseline does, loads the stored
weights, and calls evaluate_online_baseline. No optimizer, no training step,
so the evaluated field is byte-identical to the released checkpoint.

Used to fill the Classic-34 cells for the RLFM / DFM rows without retraining.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semflow_sr.graph_flow.baselines.online_reward_fm import (  # noqa: E402
    ObservationTask,
    TokenEmbeddingVelocity,
    TokenFlowConfig,
    _task_observations,
    evaluate_online_baseline,
)
from semflow_sr.graph_flow.experimental.discrete_flow.core import (  # noqa: E402
    ConvexPathScheduler,
)
from semflow_sr.graph_flow.experimental.discrete_flow.model import (  # noqa: E402
    DiscreteGraphDenoiser,
)
from semflow_sr.graph_flow.model import GraphVelocity, GraphVelocityConfig  # noqa: E402


def build_model(cfg: dict, algorithm: str, device):
    if algorithm == "semantic_fm":
        mc = GraphVelocityConfig(**cfg.get("model", {}))
        return GraphVelocity(mc).to(device), None
    if algorithm == "rlfm_token":
        tc = TokenFlowConfig(**cfg.get("token_model", {}))
        return TokenEmbeddingVelocity(tc).to(device), None
    mc = GraphVelocityConfig(**cfg.get("model", {}))
    sched = ConvexPathScheduler(str(cfg.get("dfm", {}).get("scheduler", "linear")))
    return DiscreteGraphDenoiser(mc).to(device), sched


def add_training_target_noise(
    tasks: list[ObservationTask], *, level: float, seed: int,
) -> list[ObservationTask]:
    """Corrupt only observed training targets; test targets remain clean."""
    if float(level) == 0.0:
        return tasks
    noisy: list[ObservationTask] = []
    for task in tasks:
        digest = hashlib.sha256(f"{task.task_id}|{seed}|{level:.8g}".encode()).digest()
        task_seed = int.from_bytes(digest[:8], "little") % (2**63 - 1)
        generator = torch.Generator().manual_seed(task_seed)
        rms = task.y_train.square().mean().sqrt().clamp_min(1.0e-12)
        perturbation = torch.randn(task.y_train.shape, generator=generator) * (float(level) * rms)
        noisy.append(replace(task, y_train=task.y_train + perturbation))
    return noisy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True,
                    help="training run dir holding model.pt + resolved_config.json")
    ap.add_argument("--algorithm", required=True,
                    choices=("semantic_fm", "rlfm_token", "dfm_graph"))
    ap.add_argument("--data-root", required=True,
                    help="task corpus root containing <split>/*.json")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--particles", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--noise-level", type=float, default=0.0,
                    help="Gaussian train-target noise as a fraction of RMS(y_train)")
    ap.add_argument("--noise-seed", type=int, default=0)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    cfg = json.loads((run_dir / "resolved_config.json").read_text())
    seed = int(cfg.get("seed", 20260728))
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(args.device)

    if args.particles is not None:
        cfg.setdefault("eval", {})["particles"] = args.particles
    if args.steps is not None:
        cfg.setdefault("eval", {})["steps"] = args.steps

    model, scheduler = build_model(cfg, args.algorithm, device)
    weights = run_dir / "model.pt"
    payload = torch.load(weights, map_location=device)
    if isinstance(payload, dict):
        for key in ("model", "state_dict"):
            if key in payload and isinstance(payload[key], dict):
                stored_alg = payload.get("algorithm")
                if stored_alg is not None and str(stored_alg) != args.algorithm:
                    raise SystemExit(
                        f"checkpoint algorithm {stored_alg!r} != requested {args.algorithm!r}"
                    )
                payload = payload[key]
                break
    # strict: a partial load would silently evaluate a randomly-initialised field
    model.load_state_dict(payload, strict=True)
    model.eval()

    tasks = _task_observations(Path(args.data_root), args.split, args.limit, seed + 3)
    if not tasks:
        raise SystemExit(f"no tasks under {args.data_root}/{args.split}")
    tasks = add_training_target_noise(tasks, level=args.noise_level, seed=args.noise_seed)

    t0 = time.time()
    result = evaluate_online_baseline(
        model, args.algorithm, tasks, cfg, device, scheduler=scheduler,
    )
    elapsed = time.time() - t0

    result["eval_wall_seconds"] = elapsed
    result["eval_seconds_per_task"] = elapsed / max(len(tasks), 1)
    result["eval_task_count"] = len(tasks)
    result["eval_data_root"] = str(args.data_root)
    result["eval_split"] = args.split
    result["checkpoint"] = str(weights)
    result["strict_load"] = True
    result["noise_protocol"] = "iid_gaussian_train_target_only_clean_test"
    result["noise_level_rms"] = float(args.noise_level)
    result["noise_seed"] = int(args.noise_seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items()
                      if not isinstance(v, (list, dict))}, indent=2), flush=True)


if __name__ == "__main__":
    main()
