"""Teacher Gate: check if the analytic semantic mirror has sufficient leverage
at warm canonical-reference rollout states.

This gate does NOT train any network.  It measures a structural property of
the finite-support chart: given q_t^canon (the canonical bridge reference rolled
forward t steps from a random source), does the exact analytic mirror score
induce a latent velocity that aligns with the semantic teacher target?

Key metrics per task per t:
  analytic_cosine  -- cos( J_Phi(q)·v_analytic , u_sem )
  norm_ratio       -- || J_Phi(q)·v_analytic || / || u_sem ||
  ess_ratio        -- effective sample size of the importance weights

Gate passes if analytic_cosine >= cosine_threshold at warm states.

Usage::

    python scripts/gate_teacher_cosine.py \\
        --config configs/train/graph_mainline.yaml \\
        --run-tag teacher_gate_v1

"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow.data import sample_sources
from semflow_sr.graph_flow.geometry import probability_to_sphere, sphere_rk2_step
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.importance_semantic_support import (
    build_importance_semantic_support,
    importance_support_state,
)
from semflow_sr.graph_flow.mainline.reference import (
    load_reference_checkpoint,
    rollout_task_endpoint,
)
from semflow_sr.graph_flow.mainline.semantic_coordinate import task_semantic_coordinate
from semflow_sr.graph_flow.mainline.semantic_metric_training import load_semantic_metric
from semflow_sr.graph_flow.mainline.semantic_refinement import analytic_semantic_mirror_score
from semflow_sr.graph_flow.model import GraphTaskContext
from semflow_sr.graph_flow.spec import build_graph_spec, pack_graphs, uniform_edge_prob
from semflow_sr.graph_flow.geometry import sphere_to_probability


# ── helpers ──────────────────────────────────────────────────────────────────

def _reference_sphere_at_step(reference, cache, spec, source, step, total_steps, device):
    """Roll the canonical reference exactly `step` RK2 steps from `source`."""
    batch = pack_graphs([spec], device=device)
    sphere = probability_to_sphere(batch, source.to(device))
    context = GraphTaskContext.from_tasks(
        [cache.x], [cache.y], probe_count=int(reference.cfg.probe_count),
    ).to(device)
    context = reference.encode_task_context(context)
    dt = 1.0 / max(int(total_steps), 1)
    for idx in range(int(step)):
        t_now = idx * dt
        sphere = sphere_rk2_step(
            batch, sphere,
            lambda s, tt: reference.forward_sphere(batch, s, context, tt),
            t_now, dt,
        )
    return batch, sphere


def _analytic_teacher_cosine(spec, probability, support, target, t):
    """Return (analytic_cosine, norm_ratio, ess_ratio) for one state."""
    current, _weight, ess = importance_support_state(spec, probability, support)
    t_tensor = torch.as_tensor(t, dtype=probability.dtype, device=probability.device)
    denom = (1.0 - t_tensor).clamp_min(0.05)
    target_velocity = (target - current) / denom
    if target_velocity.norm() < 1e-8:
        return float("nan"), float("nan"), float(ess)
    mirror = analytic_semantic_mirror_score(
        spec, probability, support, target_velocity,
    )
    cos = float(torch.nn.functional.cosine_similarity(
        mirror.induced_velocity, target_velocity, dim=0,
    ))
    ratio = float(mirror.induced_velocity.norm() / target_velocity.norm().clamp_min(1e-8))
    return cos, ratio, float(ess)


# ── main gate ─────────────────────────────────────────────────────────────────

def run_teacher_gate(cfg: dict) -> dict:
    stage = cfg.get("teacher_gate_stage", {})

    # checkpoints
    reference_ckpt = stage.get("reference_checkpoint",
        cfg.get("latent_reference_stage", {}).get("task_encoder_checkpoint"))
    semantic_ckpt  = stage.get("semantic_checkpoint",
        cfg.get("latent_reference_stage", {}).get("semantic_checkpoint"))
    if not reference_ckpt or not semantic_ckpt:
        raise ValueError("teacher_gate_stage needs reference_checkpoint and semantic_checkpoint")

    split = str(stage.get("split", "train"))
    seed, device, _root, caches = load_task_caches(
        cfg, split=split,
        limit=int(stage.get("task_limit", 16)) or None,
        allow_gt_bootstrap=True,
    )
    metric, _ = load_semantic_metric(semantic_ckpt, device)
    metric.requires_grad_(False).eval()
    reference = load_reference_checkpoint(reference_ckpt, device).freeze()

    graph_cfg = cfg.get("graph", {})
    usable = [c for c in caches if c.bootstrap_family or c.bootstrap_candidate]
    if not usable:
        raise ValueError("teacher gate needs tasks with GT bootstrap family")

    # time grid: 0 is uniform source, higher t is warmer
    t_values  = [float(v) for v in stage.get("t_values", [0.0, 0.1, 0.3, 0.5, 0.7, 0.9])]
    rollout_steps = int(stage.get("rollout_steps", 8))
    sources_per_task = int(stage.get("sources_per_task", 4))
    cosine_threshold = float(stage.get("cosine_threshold", 0.80))
    support_eps = float(stage.get("support_endpoint_epsilon", 0.05))
    samples_pp  = int(stage.get("support_samples_per_proposal", 16))

    out_path = Path(stage.get("results_root", "results/graph_flow/reference")) / str(
        stage.get("run_tag", "teacher_gate")
    )
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "resolved_config.json").write_text(json.dumps(cfg, indent=2))

    task_records = []
    generator = torch.Generator().manual_seed(seed + 91001)

    for task_idx, cache in enumerate(usable):
        spec = build_graph_spec(cache.num_vars, **graph_cfg)
        coordinate = task_semantic_coordinate(cache, spec, metric, device=device)

        # build importance support from GT bootstrap family
        family = list(cache.bootstrap_family or ())
        if cache.bootstrap_candidate is not None:
            family.append(cache.bootstrap_candidate)
        family = [c for c in family if c.valid]
        if not family:
            continue
        proposals = [uniform_edge_prob(spec)]
        for cand in family:
            from semflow_sr.graph_flow.data import endpoint_for_candidate
            ep, _ = endpoint_for_candidate(spec, proposals[0], cand, epsilon=support_eps)
            proposals.append(ep)

        task_gen = torch.Generator().manual_seed(seed + 91001 + task_idx)
        support = build_importance_semantic_support(
            spec,
            torch.stack(proposals),
            coordinate,
            samples_per_proposal=samples_pp,
            generator=task_gen,
            device=device,
            required_choices=torch.tensor([c.choices for c in family], dtype=torch.long),
        )
        target = coordinate.target  # z_D = metric(X, y)

        sources = sample_sources(spec, sources_per_task, generator)

        t_rows = []
        for t in t_values:
            step = int(round(t * rollout_steps))
            cosines, ratios, esss = [], [], []
            for src in sources:
                batch, sphere = _reference_sphere_at_step(
                    reference, cache, spec, src, step, rollout_steps, device,
                )
                prob = sphere.square()
                cos, ratio, ess = _analytic_teacher_cosine(
                    spec, prob, support, target, t,
                )
                cosines.append(cos); ratios.append(ratio); esss.append(ess)

            def safe_mean(xs):
                xs = [x for x in xs if x == x]  # drop nan
                return float(sum(xs) / len(xs)) if xs else float("nan")

            row = {
                "t": t,
                "rollout_step": step,
                "analytic_cosine_mean": safe_mean(cosines),
                "analytic_cosine_min":  min((x for x in cosines if x == x), default=float("nan")),
                "norm_ratio_mean":      safe_mean(ratios),
                "ess_ratio_mean":       safe_mean(esss),
                "source_count":         sources_per_task,
                "cosines":              [round(x, 4) for x in cosines],
                "norm_ratios":          [round(x, 4) for x in ratios],
            }
            t_rows.append(row)
            print(json.dumps({
                "task": cache.task_id,
                "t": t,
                "cos": round(row["analytic_cosine_mean"], 3),
                "norm": round(row["norm_ratio_mean"], 3),
                "ess": round(row["ess_ratio_mean"], 3),
            }), flush=True)

        task_records.append({"task_id": cache.task_id, "t_rows": t_rows})

    # aggregate: for each t, average cosine across tasks
    summary_by_t = {}
    for t in t_values:
        rows = [
            r for task in task_records
            for r in task["t_rows"] if abs(r["t"] - t) < 1e-6
        ]
        cos_vals = [r["analytic_cosine_mean"] for r in rows if r["analytic_cosine_mean"] == r["analytic_cosine_mean"]]
        norm_vals = [r["norm_ratio_mean"] for r in rows if r["norm_ratio_mean"] == r["norm_ratio_mean"]]
        ess_vals  = [r["ess_ratio_mean"] for r in rows if r["ess_ratio_mean"] == r["ess_ratio_mean"]]
        summary_by_t[str(t)] = {
            "task_count":          len(rows),
            "mean_cosine":         round(float(sum(cos_vals) / max(len(cos_vals), 1)), 4),
            "fraction_above_threshold": round(
                sum(1 for v in cos_vals if v >= cosine_threshold) / max(len(cos_vals), 1), 4
            ),
            "mean_norm_ratio":     round(float(sum(norm_vals) / max(len(norm_vals), 1)), 4),
            "mean_ess":            round(float(sum(ess_vals) / max(len(ess_vals), 1)), 4),
        }

    # find first t where mean_cosine >= threshold
    gate_t = None
    for t in t_values:
        if summary_by_t[str(t)]["mean_cosine"] >= cosine_threshold:
            gate_t = t
            break

    summary = {
        "status": "complete",
        "cosine_threshold": cosine_threshold,
        "gate_pass": gate_t is not None,
        "gate_t":    gate_t,
        "task_count": len(task_records),
        "by_t":      summary_by_t,
        "task_records": task_records,
    }
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({
        "gate_pass":  summary["gate_pass"],
        "gate_t":     summary["gate_t"],
        "by_t_cosines": {t: v["mean_cosine"] for t, v in summary_by_t.items()},
    }, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/graph_mainline.yaml")
    parser.add_argument("--run-tag")
    parser.add_argument("--task-limit", type=int)
    parser.add_argument("--sources", type=int)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.run_tag:
        cfg.setdefault("teacher_gate_stage", {})["run_tag"] = args.run_tag
    if args.task_limit:
        cfg.setdefault("teacher_gate_stage", {})["task_limit"] = args.task_limit
    if args.sources:
        cfg.setdefault("teacher_gate_stage", {})["sources_per_task"] = args.sources

    run_teacher_gate(cfg)
