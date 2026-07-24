#!/usr/bin/env python3
"""Materialize the fixed projective-JL semantic coordinate checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from semflow_sr.graph_flow.mainline.semantic_metric import (
    ProjectiveJLSemanticEncoder,
    ProjectiveSemanticConfig,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--probe-count", type=int, default=100)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260721)
    args = parser.parse_args()
    cfg = ProjectiveSemanticConfig(
        probe_count=int(args.probe_count),
        embedding_dim=int(args.embedding_dim),
        seed=int(args.seed),
    )
    model = ProjectiveJLSemanticEncoder(cfg)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "algorithm": "projective_jl_semantic_metric",
        "encoder_type": "projective_jl",
        "model": model.state_dict(),
        "model_config": cfg.__dict__,
        "training_complete": True,
        "learned_parameters": 0,
        "gt_inference": False,
    }
    torch.save(payload, output)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    summary = {
        "status": "complete",
        "checkpoint": str(output),
        "sha256": digest,
        "probe_count": cfg.probe_count,
        "embedding_dim": cfg.embedding_dim,
        "seed": cfg.seed,
        "learned_parameters": 0,
    }
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
