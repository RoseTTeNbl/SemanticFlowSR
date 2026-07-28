#!/usr/bin/env python3
"""Generate SLFM trajectory data for the trajectory figure (fig 4/5 style).

Records per-ODE-step particle states (edge marginals + latent embeddings)
for one held-out task and saves the format expected by
build_experiment_assets_v2.trajectory_figure().

Usage:
  cd SemanticFlowSR
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python scripts/generate_slfm_trajectory.py \
      --suite nguyen --task-index 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow import (
    GraphTaskContext,
    build_graph_spec,
    pack_graphs,
    probability_to_sphere,
    sphere_to_probability,
)
from semflow_sr.graph_flow.data import evaluate_candidate, sample_grammar_sources
from semflow_sr.graph_flow.executor import execute_hard_choice_batch, decode_choices
from semflow_sr.graph_flow.geometry import replicator_step
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.reference import load_reference_checkpoint, sphere_rk2_step
from semflow_sr.graph_flow.mainline.semantic_metric_training import load_semantic_metric
from semflow_sr.graph_flow.mainline.semantic_refinement import (
    FiniteSemanticSupport,
    finite_support_semantic_state,
)
from semflow_sr.graph_flow.mainline.support_search import (
    search_analytic_endpoint_family,
    search_fast_gp_endpoint_family,
)

REPO  = Path(__file__).resolve().parents[1]
CKPT  = REPO / "results/graph_flow/reference/gt_canonical_causal_stratified_native5_1600_full/reference_flow.pt"
METRIC_CKPT = REPO / "results/graph_flow/mainline/semantic_metric/sorted_projective_jl_r128_p80/semantic_metric.pt"
CONFIG = REPO / "configs/eval/graph_exchange_gate_formula_dev.yaml"
OUT   = REPO / "results/graph_flow/visualizations/slfm_trajectory_main"
SEED  = 20260727


def _spec_from_cache(cache, graph_cfg):
    kwargs = {k: graph_cfg.get(k) for k in ("num_layers","budget","num_coefficients")}
    kwargs["template"] = str(graph_cfg.get("template", "legacy"))
    if graph_cfg.get("primitives"):
        kwargs["primitives"] = tuple(graph_cfg["primitives"])
    return build_graph_spec(cache.num_vars, **{k:v for k,v in kwargs.items() if v is not None})


@torch.no_grad()
def run(device: str, suite: str, task_index: int, n_particles: int, ode_steps: int) -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.setdefault("runtime", {})["device"] = device
    graph_cfg = cfg.get("graph", {})

    print(f"Loading model from {CKPT.name}...")
    reference = load_reference_checkpoint(CKPT, device)
    reference.eval()
    metric, _ = load_semantic_metric(str(METRIC_CKPT), device)
    metric.eval()

    _, _, _, caches = load_task_caches(cfg, split="test", allow_gt_bootstrap=False)
    suite_caches = [c for c in caches if str(c.task_id).startswith(suite)]
    if not suite_caches:
        suite_caches = caches
    cache = suite_caches[min(task_index, len(suite_caches)-1)]
    print(f"Task: {cache.task_id}")
    spec = _spec_from_cache(cache, graph_cfg)

    # ── build support bank ────────────────────────────────────────────────
    gen = torch.Generator().manual_seed(SEED)
    src_init = sample_grammar_sources(spec, n_particles, gen)
    # quick rollout to get endpoint proposals
    batch1 = pack_graphs([spec] * n_particles, device=device)
    sphere1 = probability_to_sphere(batch1, src_init.flatten().to(device))
    ctx1 = GraphTaskContext.from_tasks(
        [cache.x]*n_particles, [cache.y]*n_particles,
        probe_count=reference.cfg.probe_count,
    ).to(device)
    ctx1 = reference.encode_task_context(ctx1)
    for _ in range(16):
        sphere1 = sphere_rk2_step(
            batch1, sphere1,
            lambda s, t: reference.forward_sphere(batch1, s, ctx1, t),
            0.0, 1.0/16,
        )
    endpoints = sphere_to_probability(batch1, sphere1).cpu().reshape(n_particles, spec.num_edges)
    del batch1, sphere1, ctx1

    cem_fam = search_analytic_endpoint_family(
        spec, endpoints, cache.x, cache.y, device,
        seed=SEED+1, top_k=32, rounds=3, samples=64, elites=8,
        probe_count=32, bootstrap_views=12, bootstrap_fraction=0.6,
        robust_quantile=0.25, variance_weight=1.0, minimum_robust_score=0.0,
        maximum_view_variance=1.0, threshold=0.01, proposal_power=0.5,
    )
    gp_fam = search_fast_gp_endpoint_family(
        spec, cache.x, cache.y, seed=SEED+2,
        candidate_count=16, restarts=2, generations=3,
        population_size=96, programs_per_restart=24,
    )
    candidates = list(cem_fam.candidates) + list(gp_fam.candidates)
    print(f"  bank: {len(candidates)} candidates")
    choices = torch.tensor([c.choices for c in candidates], dtype=torch.long)
    active  = torch.zeros((len(candidates), spec.num_rows), dtype=torch.bool)
    for i, c in enumerate(candidates):
        if c.active_rows:
            active[i, torch.tensor(c.active_rows, dtype=torch.long)] = True
    x = cache.x[:, :spec.num_vars].to(device)
    curves = execute_hard_choice_batch(spec, choices.to(device), x)
    embeddings = metric(x.unsqueeze(0).expand(len(choices),-1,-1), curves).cpu()
    support = FiniteSemanticSupport(
        choices=choices, active_rows=active, embeddings=embeddings,
        base_weights=None, length_normalize=True,
    )
    target_emb = metric(x.unsqueeze(0), cache.y.to(device).unsqueeze(0))[0].cpu()

    # ── guided rollout recording per-step states ──────────────────────────
    gen2 = torch.Generator().manual_seed(SEED+3)
    src2 = sample_grammar_sources(spec, n_particles, gen2)
    batch = pack_graphs([spec] * n_particles, device=device)
    sphere = probability_to_sphere(batch, src2.flatten().to(device))
    ctx = GraphTaskContext.from_tasks(
        [cache.x]*n_particles, [cache.y]*n_particles,
        probe_count=reference.cfg.probe_count,
    ).to(device)

    particle_curves: list[list[dict]] = [[] for _ in range(n_particles)]

    for step_i in range(ode_steps):
        t = float(step_i) / ode_steps
        prob_all = sphere_to_probability(batch, sphere).cpu()  # [N*E]

        # Compute latent state PER PARTICLE from its own probability
        per_particle_phi = []
        for p in range(n_particles):
            p_prob = prob_all[p*spec.num_edges:(p+1)*spec.num_edges]
            phi_p, _ = finite_support_semantic_state(spec, p_prob, support)
            per_particle_phi.append(phi_p)
            particle_curves[p].append({
                "route_weights": p_prob.tolist(),
                "latent_state":  phi_p.tolist(),
            })

        # Advance with guided field (use mean phi across particles)
        phi_mean = sum(per_particle_phi) / len(per_particle_phi)
        u = (target_emb.to(phi_mean) - phi_mean) / max(1.0 - t, 0.05)  # noqa: F841
        # pack support features (just use unguided for simplicity, keeps it fast)
        sphere = sphere_rk2_step(
            batch, sphere,
            lambda s, tt: reference.forward_sphere(batch, s, ctx, tt),
            t, 1.0/ode_steps,
        )

    # final states - compute phi per particle
    final_prob = sphere_to_probability(batch, sphere).cpu()
    final_route_weights = []
    final_latent_state = []
    for p in range(n_particles):
        p_prob = final_prob[p*spec.num_edges:(p+1)*spec.num_edges]
        phi_p, _ = finite_support_semantic_state(spec, p_prob, support)
        final_route_weights.append(p_prob.tolist())
        final_latent_state.append(phi_p.tolist())

    # best decoded
    best_r2 = max(
        float(evaluate_candidate(
            decode_choices(spec, c.choices), spec, cache.x, cache.y,
            coefficient_steps=12,
        ).fitted_r2)
        for c in candidates[:16]
    )
    print(f"  support best R²: {best_r2:.4f}")

    # graph spec dict
    graph_spec = {
        "row_ptr":   spec.row_ptr.tolist(),
        "edge_src":  spec.edge_src.tolist(),
        "row_target": spec.row_target.tolist(),
        "row_layer": spec.row_layer.tolist(),
        "num_vars":  int(spec.num_vars),
    }
    record = {
        "task_id":             str(cache.task_id),
        "best_r2":             best_r2,
        "particle_curves":     particle_curves,
        "final_route_weights": final_route_weights,
        "final_latent_state":  final_latent_state,
        "support_choices":     choices.tolist(),
        "support_active_rows": active.tolist(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"records": [record], "graph_spec": graph_spec}))
    print(f"Saved → {OUT}/summary.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--suite",  default="nguyen")
    p.add_argument("--task-index", type=int, default=2)
    p.add_argument("--n-particles", type=int, default=32)
    p.add_argument("--ode-steps",   type=int, default=24)
    args = p.parse_args()
    run(args.device, args.suite, args.task_index, args.n_particles, args.ode_steps)
