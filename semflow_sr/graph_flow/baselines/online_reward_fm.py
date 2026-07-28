"""Leakage-free online FM baselines on the shared construction graph.

The three algorithms in this module deliberately share one endpoint law:

1. sample complete graphs from the current field;
2. score only those samples on the observed task points;
3. form detached, risk-seeking reward weights; and
4. fit a flow path to the self-sampled endpoints.

They differ only in their state space and dynamics:

``semantic_fm``
    continuous Fisher flow matching on the product simplex;
``rlfm_token``
    reward-weighted continuous FM in a fixed construction-token embedding;
``dfm_graph``
    reward-weighted posterior matching with the Eq. (24) CTMC velocity from
    *Discrete Flow Matching*.

There is intentionally no import from support search, endpoint caches, GP,
solver code, expression compilation, or the SLFM mainline.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Literal

import torch
from torch import nn

from ...data.symbolicgpt_subset import load_symbolicgpt_subset_tasks
from ...sr.ast import eval_expr
from ..data import evaluate_candidate, sample_candidate_choices, sample_sources
from ..executor import decode_choices, state_from_choices
from ..geometry import (
    probability_to_sphere,
    sphere_bridge,
    sphere_rk2_step,
    sphere_to_probability,
)
from ..model import GraphTaskContext, GraphVelocity, GraphVelocityConfig
from ..spec import GraphSpec, build_graph_spec, pack_graphs
from ..experimental.discrete_flow.core import (
    ConvexPathScheduler,
    eq24_probability_velocity,
    posterior_denoising_cross_entropy,
    safe_tau_leap,
)
from ..experimental.discrete_flow.model import DiscreteGraphDenoiser
from .rlfm import reward_weighted_sphere_flow_loss


Algorithm = Literal["semantic_fm", "rlfm_token", "dfm_graph"]


@dataclass(frozen=True)
class ObservationTask:
    task_id: str
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor


@dataclass(frozen=True)
class TokenFlowConfig:
    dimension: int = 48
    hidden: int = 128
    layers: int = 3
    heads: int = 4
    max_rows: int = 256
    max_vars: int = 5
    dropout: float = 0.05


class TaskSetEncoder(nn.Module):
    """Small observation-only set encoder shared by the token baseline."""

    def __init__(self, max_vars: int, hidden: int):
        super().__init__()
        self.max_vars = int(max_vars)
        self.point = nn.Sequential(
            nn.Linear(self.max_vars + 2, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.out = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = torch.as_tensor(x).float()
        y = torch.as_tensor(y).float().flatten()
        padded = torch.zeros((len(x), self.max_vars), device=x.device, dtype=x.dtype)
        padded[:, : x.shape[1]] = x
        x_mean = padded.mean(0, keepdim=True)
        x_std = padded.std(0, unbiased=False, keepdim=True).clamp_min(1.0e-5)
        x_norm = (padded - x_mean) / x_std
        y_norm = (y - y.mean()) / y.std(unbiased=False).clamp_min(1.0e-5)
        mask = torch.zeros((len(x), 1), device=x.device, dtype=x.dtype)
        mask[:] = float(x.shape[1]) / max(self.max_vars, 1)
        token = self.point(torch.cat([x_norm, y_norm[:, None], mask], dim=1))
        return self.out(torch.cat([token.mean(0), token.max(0).values], dim=0))


class TokenEmbeddingVelocity(nn.Module):
    """Continuous velocity over fixed structural construction-token codes."""

    def __init__(self, cfg: TokenFlowConfig):
        super().__init__()
        self.cfg = cfg
        self.task_encoder = TaskSetEncoder(cfg.max_vars, cfg.hidden)
        self.state_in = nn.Linear(cfg.dimension, cfg.hidden)
        self.row_embedding = nn.Embedding(cfg.max_rows, cfg.hidden)
        self.time = nn.Sequential(nn.Linear(3, cfg.hidden), nn.SiLU(), nn.Linear(cfg.hidden, cfg.hidden))
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden, nhead=cfg.heads, dim_feedforward=4 * cfg.hidden,
            dropout=cfg.dropout, batch_first=True, activation="gelu", norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=cfg.layers)
        self.out = nn.Sequential(nn.LayerNorm(cfg.hidden), nn.Linear(cfg.hidden, cfg.dimension))

    def task_token(self, task: ObservationTask, device: torch.device) -> torch.Tensor:
        return self.task_encoder(task.x_train.to(device), task.y_train.to(device))

    def forward(self, state: torch.Tensor, task_token: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
        # state: [particle,row,dimension]
        particles, rows, _ = state.shape
        if rows > self.cfg.max_rows:
            raise ValueError("token flow max_rows is smaller than graph row count")
        tt = torch.as_tensor(t, dtype=state.dtype, device=state.device).reshape(1)
        time_feature = torch.stack([tt, torch.sin(math.pi * tt), torch.cos(math.pi * tt)], dim=1)
        row = self.row_embedding(torch.arange(rows, device=state.device))[None]
        value = self.state_in(state) + row + task_token[None, None] + self.time(time_feature)[:, None]
        return self.out(self.transformer(value))


def _task_observations(root: Path, split: str, limit: int | None, seed: int) -> list[ObservationTask]:
    raw = load_symbolicgpt_subset_tasks(
        root, splits=(split,), limit=limit, rng=random.Random(seed),
    )
    # The expression field is deliberately discarded at this boundary.
    return [ObservationTask(
        task_id=task.name,
        x_train=torch.tensor(task.X_train, dtype=torch.float32),
        y_train=torch.tensor(task.y_train, dtype=torch.float32),
        x_test=torch.tensor(task.X_test, dtype=torch.float32),
        y_test=torch.tensor(task.y_test, dtype=torch.float32),
    ) for task in raw]


def _risk_weights(reward: torch.Tensor, *, top_fraction: float, temperature: float) -> torch.Tensor:
    reward = torch.as_tensor(reward).float().detach().clamp(-1.0, 1.0)
    keep = max(1, int(math.ceil(float(top_fraction) * reward.numel())))
    selected = torch.topk(reward, keep).indices
    weights = torch.zeros_like(reward)
    logits = (reward[selected] - reward[selected].max()) / max(float(temperature), 1.0e-5)
    weights[selected] = torch.softmax(logits, 0) * reward.numel()
    return weights


def _choice_rewards(spec: GraphSpec, choices: torch.Tensor, task: ObservationTask) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast affine-fit R2 reward; no expression or external proposal is read."""
    from ..executor import execute_hard_choice_batch

    values = execute_hard_choice_batch(spec, choices.cpu(), task.x_train)
    y = task.y_train[None].expand_as(values)
    yc = y - y.mean(1, keepdim=True)
    vc = values - values.mean(1, keepdim=True)
    covariance = (yc * vc).mean(1)
    denominator = yc.square().mean(1) * vc.square().mean(1)
    reward = covariance.square() / denominator.clamp_min(1.0e-12)
    finite = torch.isfinite(values).all(1) & (values.abs().amax(1) < 1.0e6) & (vc.square().mean(1) > 1.0e-10)
    reward = torch.where(finite, reward.clamp(0.0, 1.0), torch.full_like(reward, -1.0))
    return reward, finite


def _edge_codes(spec: GraphSpec, dimension: int, device: torch.device) -> torch.Tensor:
    """Deterministic, frozen structural token embedding for every legal edge."""
    features = []
    for edge in range(spec.num_edges):
        row = int(spec.edge_row[edge])
        source = int(spec.edge_src[edge])
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        src_type = int(spec.node_type[source])
        src_layer = int(spec.node_layer[source])
        src_primitive = int(spec.node_primitive[source])
        target = int(spec.row_target[row])
        target_primitive = -3 if target < 0 else int(spec.node_primitive[target])
        local = edge - begin
        features.append([
            1.0,
            float(src_type) / 2.0,
            float(src_layer + 1) / max(spec.num_layers, 1),
            float(src_primitive + 3) / 32.0,
            float(spec.row_layer[row] + 1) / (spec.num_layers + 1),
            float(target_primitive + 3) / 32.0,
            float(spec.row_slot[row]),
            float(spec.row_is_root[row]),
            float(local) / max(end - begin - 1, 1),
            float(end - begin) / max(spec.num_nodes, 1),
        ])
    base = torch.tensor(features, dtype=torch.float32)
    digest = hashlib.sha256(spec.graph_signature.encode()).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") % (2**63 - 1))
    projection = torch.randn((base.shape[1], int(dimension)), generator=generator) / math.sqrt(base.shape[1])
    code = base @ projection
    code = code / code.norm(dim=1, keepdim=True).clamp_min(1.0e-8)
    return code.to(device)


def _codes_for_choices(spec: GraphSpec, choices: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    choices = choices.to(codes.device).long()
    begins = spec.row_ptr[:-1].to(codes.device)
    edge = begins[None] + choices
    return codes[edge]


def _nearest_choices(spec: GraphSpec, state: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    output = torch.empty(state.shape[:2], dtype=torch.long, device=state.device)
    normalized = state / state.norm(dim=2, keepdim=True).clamp_min(1.0e-8)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        output[:, row] = (normalized[:, row, None] * codes[begin:end][None]).sum(2).argmax(1)
    return output


@torch.no_grad()
def _rollout_semantic(model, task: ObservationTask, spec: GraphSpec, *, particles: int, steps: int, seed: int, device):
    generator = torch.Generator().manual_seed(seed)
    sources = sample_sources(spec, particles, generator)
    batch = pack_graphs([spec] * particles, device=device)
    sphere = probability_to_sphere(batch, sources.flatten().to(device))
    context = GraphTaskContext.from_tasks(
        [task.x_train] * particles, [task.y_train] * particles,
        probe_count=model.cfg.probe_count,
    ).to(device)
    context = model.encode_task_context(context)
    for step in range(steps):
        t = step / max(steps, 1)
        sphere = sphere_rk2_step(
            batch, sphere, lambda value, tt: model.forward_sphere(batch, value, context, tt),
            t, 1.0 / max(steps, 1),
        )
    probability = sphere_to_probability(batch, sphere)
    choices = []
    for particle in range(particles):
        rb, re = int(batch.graph_row_ptr[particle]), int(batch.graph_row_ptr[particle + 1])
        eb = int(batch.graph_edge_ptr[particle])
        local = []
        for row in range(rb, re):
            begin, end = int(batch.row_ptr[row]), int(batch.row_ptr[row + 1])
            local.append(int(probability[begin:end].argmax()))
        choices.append(local)
    return torch.tensor(choices), sources


@torch.no_grad()
def _rollout_token(model, task: ObservationTask, spec: GraphSpec, *, particles: int, steps: int, seed: int, device):
    generator = torch.Generator().manual_seed(seed)
    source = sample_candidate_choices(spec, particles, generator).to(device)
    codes = _edge_codes(spec, model.cfg.dimension, device)
    state = _codes_for_choices(spec, source, codes)
    token = model.task_token(task, device)
    for step in range(steps):
        t = step / max(steps, 1)
        dt = 1.0 / max(steps, 1)
        k1 = model(state, token, t)
        k2 = model(state + 0.5 * dt * k1, token, t + 0.5 * dt)
        state = state + dt * k2
    return _nearest_choices(spec, state, codes).cpu(), source.cpu()


@torch.no_grad()
def _rollout_dfm(model, task: ObservationTask, spec: GraphSpec, *, particles: int, steps: int, seed: int, device, scheduler):
    generator = torch.Generator().manual_seed(seed)
    source = sample_candidate_choices(spec, particles, generator)
    batch = pack_graphs([spec] * particles, device=device)
    choices = source.flatten().to(device)
    context = GraphTaskContext.from_tasks(
        [task.x_train] * particles, [task.y_train] * particles,
        probe_count=model.backbone.cfg.probe_count,
    ).to(device)
    context = model.encode_task_context(context)
    transition_generator = torch.Generator(device=device).manual_seed(seed + 1)
    for step in range(steps):
        t = min(step / max(steps, 1), 1.0 - 1.0e-5)
        logits = model.forward_logits(batch, choices, context, t)
        velocity = eq24_probability_velocity(batch, choices, logits, t, scheduler)
        choices = safe_tau_leap(
            batch, choices, velocity, 1.0 / max(steps, 1), generator=transition_generator,
        ).choices
    return choices.reshape(particles, spec.num_rows).cpu(), source


def _semantic_loss(model, selected, cfg, device, generator):
    records = []
    proposal_steps = int(cfg["train"].get("proposal_steps", 4))
    particles = int(cfg["train"].get("proposal_particles", 8))
    for task_index, task in enumerate(selected):
        spec = build_graph_spec(task.x_train.shape[1], **cfg["graph"])
        choices, sources = _rollout_semantic(
            model, task, spec, particles=particles, steps=proposal_steps,
            seed=int(cfg["seed"]) + task_index + int(torch.randint(2**30, (), generator=generator)),
            device=device,
        )
        reward, finite = _choice_rewards(spec, choices, task)
        weights = _risk_weights(
            reward, top_fraction=float(cfg["train"].get("top_fraction", 0.25)),
            temperature=float(cfg["train"].get("reward_temperature", 0.15)),
        )
        records.append((task, spec, choices, sources, reward, finite, weights))
    specs = [record[1] for record in records for _ in range(particles)]
    batch = pack_graphs(specs, device=device)
    p0 = torch.cat([record[3].flatten() for record in records]).to(device)
    p1_values = []
    for _task, spec, choices, _sources, _reward, _finite, _weights in records:
        p1_values.extend(state_from_choices(spec, row.tolist(), epsilon=0.02).edge_prob for row in choices)
    p1 = torch.cat(p1_values).to(device)
    t = float(torch.rand((), generator=generator).item()) * 0.96 + 0.02
    sphere, target = sphere_bridge(batch, p0, p1, t)
    contexts = [(record[0].x_train, record[0].y_train) for record in records for _ in range(particles)]
    context = GraphTaskContext.from_tasks(
        [item[0] for item in contexts], [item[1] for item in contexts],
        probe_count=model.cfg.probe_count,
    ).to(device)
    prediction = model.forward_sphere(batch, sphere, context, t)
    all_rows = torch.ones(batch.num_rows, dtype=torch.bool, device=device)
    sample_weight = torch.cat([record[6] for record in records]).to(device)
    loss, metrics = reward_weighted_sphere_flow_loss(
        batch, prediction, target, all_rows, sample_weight, inactive_weight=0.0,
    )
    metrics.update(_proposal_metrics(records))
    return loss, metrics


def _token_loss(model, selected, cfg, device, generator):
    losses = []
    records = []
    particles = int(cfg["train"].get("proposal_particles", 8))
    steps = int(cfg["train"].get("proposal_steps", 4))
    for task_index, task in enumerate(selected):
        spec = build_graph_spec(task.x_train.shape[1], **cfg["graph"])
        target, _ = _rollout_token(
            model, task, spec, particles=particles, steps=steps,
            seed=int(cfg["seed"]) + task_index + int(torch.randint(2**30, (), generator=generator)),
            device=device,
        )
        reward, finite = _choice_rewards(spec, target, task)
        weights = _risk_weights(reward, top_fraction=float(cfg["train"].get("top_fraction", 0.25)),
                                temperature=float(cfg["train"].get("reward_temperature", 0.15))).to(device)
        source = sample_candidate_choices(spec, particles, generator).to(device)
        codes = _edge_codes(spec, model.cfg.dimension, device)
        z0 = _codes_for_choices(spec, source, codes)
        z1 = _codes_for_choices(spec, target.to(device), codes)
        t = float(torch.rand((), generator=generator).item()) * 0.96 + 0.02
        zt = (1.0 - t) * z0 + t * z1
        prediction = model(zt, model.task_token(task, device), t)
        graph_loss = (prediction - (z1 - z0)).square().mean((1, 2))
        losses.append((weights * graph_loss).mean())
        records.append((task, spec, target, source.cpu(), reward, finite, weights.cpu()))
    loss = torch.stack(losses).mean()
    return loss, {"embedding_flow_loss": float(loss.detach().cpu()), **_proposal_metrics(records)}


def _dfm_loss(model, selected, cfg, device, generator, scheduler):
    losses = []
    records = []
    particles = int(cfg["train"].get("proposal_particles", 8))
    steps = int(cfg["train"].get("proposal_steps", 4))
    for task_index, task in enumerate(selected):
        spec = build_graph_spec(task.x_train.shape[1], **cfg["graph"])
        target, _ = _rollout_dfm(
            model, task, spec, particles=particles, steps=steps,
            seed=int(cfg["seed"]) + task_index + int(torch.randint(2**30, (), generator=generator)),
            device=device, scheduler=scheduler,
        )
        reward, finite = _choice_rewards(spec, target, task)
        weights = _risk_weights(reward, top_fraction=float(cfg["train"].get("top_fraction", 0.25)),
                                temperature=float(cfg["train"].get("reward_temperature", 0.15))).to(device)
        source = sample_candidate_choices(spec, particles, generator)
        t = float(torch.rand((), generator=generator).item()) * 0.94 + 0.02
        kappa = float(scheduler.value(t))
        choose_target = torch.rand((particles, spec.num_rows), generator=generator) < kappa
        current = torch.where(choose_target, target, source).to(device)
        batch = pack_graphs([spec] * particles, device=device)
        context = GraphTaskContext.from_tasks(
            [task.x_train] * particles, [task.y_train] * particles,
            probe_count=model.backbone.cfg.probe_count,
        ).to(device)
        logits = model.forward_logits(batch, current.flatten(), context, t)
        row_loss = posterior_denoising_cross_entropy(
            batch, logits, target.to(device).flatten(), reduction="none",
        ).reshape(particles, spec.num_rows).mean(1)
        losses.append((weights * row_loss).mean())
        records.append((task, spec, target, source, reward, finite, weights.cpu()))
    loss = torch.stack(losses).mean()
    return loss, {"posterior_ce": float(loss.detach().cpu()), **_proposal_metrics(records)}


def _proposal_metrics(records) -> dict[str, float]:
    rewards = torch.cat([record[4].detach().cpu() for record in records])
    finite = torch.cat([record[5].detach().cpu() for record in records])
    weights = torch.cat([record[6].detach().cpu() for record in records])
    probability = weights / weights.sum().clamp_min(1.0e-12)
    return {
        "proposal_reward_mean": float(rewards.mean()),
        "proposal_reward_max": float(rewards.max()),
        "proposal_success_rate": float((rewards > 0.95).float().mean()),
        "proposal_valid_rate": float(finite.float().mean()),
        "reward_weight_ess": float(1.0 / probability.square().sum().clamp_min(1.0e-12)),
    }


def _test_r2(decoded, candidate, task: ObservationTask) -> float:
    try:
        coefficient = torch.tensor(candidate.coefficients, dtype=torch.float32)
        value = eval_expr(decoded.expression, task.x_test, coefficient)
        prediction = float(candidate.affine_scale) * value + float(candidate.affine_bias)
        residual = (task.y_test - prediction).square().sum()
        total = (task.y_test - task.y_test.mean()).square().sum().clamp_min(1.0e-12)
        result = 1.0 - residual / total
        return float(torch.nan_to_num(result, nan=-1.0, posinf=-1.0, neginf=-1.0).clamp(-1.0, 1.0))
    except Exception:
        return -1.0


@torch.no_grad()
def evaluate_online_baseline(model, algorithm: Algorithm, tasks, cfg, device, *, scheduler=None) -> dict:
    model.eval()
    particles = int(cfg["eval"].get("particles", 16))
    steps = int(cfg["eval"].get("steps", 8))
    rows = []
    for index, task in enumerate(tasks):
        spec = build_graph_spec(task.x_train.shape[1], **cfg["graph"])
        if algorithm == "semantic_fm":
            choices, _ = _rollout_semantic(model, task, spec, particles=particles, steps=steps,
                                            seed=int(cfg["seed"]) + 100_000 + index, device=device)
        elif algorithm == "rlfm_token":
            choices, _ = _rollout_token(model, task, spec, particles=particles, steps=steps,
                                         seed=int(cfg["seed"]) + 100_000 + index, device=device)
        else:
            choices, _ = _rollout_dfm(model, task, spec, particles=particles, steps=steps,
                                       seed=int(cfg["seed"]) + 100_000 + index, device=device,
                                       scheduler=scheduler)
        train_reward, _ = _choice_rewards(spec, choices, task)
        candidates = []
        test_r2 = []
        decoded_rows = []
        for choice in choices:
            decoded = decode_choices(spec, choice.tolist())
            candidate = evaluate_candidate(decoded, spec, task.x_train, task.y_train, coefficient_steps=8)
            candidates.append(candidate)
            decoded_rows.append(decoded)
            test_r2.append(_test_r2(decoded, candidate, task))
        selected = int(train_reward.argmax())
        rows.append({
            "task_id": task.task_id,
            "selected_train_r2": float(train_reward[selected]),
            "selected_test_r2": float(test_r2[selected]),
            "best_test_r2_oracle_diagnostic": float(max(test_r2)),
            "population_test_r2_mean": float(sum(test_r2) / max(len(test_r2), 1)),
            "population_success": float(sum(value > 0.95 for value in test_r2) / particles),
            "valid_rate": float(sum(candidate.valid for candidate in candidates) / particles),
            "unique_expression_count": len({candidate.expression for candidate in candidates}),
            "selected_expression": candidates[selected].fitted_expression or candidates[selected].expression,
            "selected_active_rows": len(candidates[selected].active_rows),
            "expressions": [candidate.expression for candidate in candidates],
            "train_r2": [float(value) for value in train_reward],
            "test_r2": test_r2,
        })
    selected = [row["selected_test_r2"] for row in rows]
    population = [row["population_test_r2_mean"] for row in rows]
    summary = {
        "algorithm": algorithm,
        "task_count": len(rows),
        "selected_test_r2_mean": sum(selected) / max(len(selected), 1),
        "selected_test_r2_median": float(torch.tensor(selected).median()) if selected else -1.0,
        "task_success_r2_095": sum(value > 0.95 for value in selected) / max(len(selected), 1),
        "population_test_r2_mean": sum(population) / max(len(population), 1),
        "population_success": sum(row["population_success"] for row in rows) / max(len(rows), 1),
        "valid_rate": sum(row["valid_rate"] for row in rows) / max(len(rows), 1),
        "mean_unique_expressions": sum(row["unique_expression_count"] for row in rows) / max(len(rows), 1),
    }
    model.train()
    return {"summary": summary, "samples": rows}


def run_online_baseline(cfg: dict, algorithm: Algorithm, *, profile_only: bool = False) -> dict:
    if algorithm not in {"semantic_fm", "rlfm_token", "dfm_graph"}:
        raise ValueError(f"unknown online baseline {algorithm!r}")
    seed = int(cfg.get("seed", 20260728))
    random.seed(seed)
    torch.manual_seed(seed)
    runtime = cfg.get("runtime", {})
    requested = str(runtime.get("device", "auto"))
    device = torch.device("cuda" if requested == "auto" and torch.cuda.is_available() else requested)
    root = Path(cfg["data"]["root"])
    train_tasks = _task_observations(root, "train", cfg["data"].get("train_limit"), seed + 1)
    val_tasks = _task_observations(root, "val", cfg["data"].get("val_limit"), seed + 2)
    test_tasks = _task_observations(root, "test", cfg["data"].get("test_limit"), seed + 3)
    if not train_tasks:
        raise ValueError("online baseline has no training observations")
    if algorithm == "semantic_fm":
        model_cfg = GraphVelocityConfig(**cfg.get("model", {}))
        model = GraphVelocity(model_cfg).to(device)
        model_payload = asdict(model_cfg)
        scheduler = None
    elif algorithm == "rlfm_token":
        token_cfg = TokenFlowConfig(**cfg.get("token_model", {}))
        model = TokenEmbeddingVelocity(token_cfg).to(device)
        model_payload = asdict(token_cfg)
        scheduler = None
    else:
        model_cfg = GraphVelocityConfig(**cfg.get("model", {}))
        model = DiscreteGraphDenoiser(model_cfg).to(device)
        model_payload = asdict(model_cfg)
        scheduler = ConvexPathScheduler(str(cfg.get("dfm", {}).get("scheduler", "linear")))
    train_cfg = cfg["train"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(train_cfg.get("lr", 1.0e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1.0e-4)),
    )
    steps = 2 if profile_only else int(train_cfg.get("steps", 1000))
    task_batch = int(train_cfg.get("task_batch_size", 4))
    generator = torch.Generator().manual_seed(seed + 17)
    run_root = Path(cfg.get("results_root", "results/graph_flow/baselines/online_fm")) / str(cfg["run_tag"])
    checkpoint_root = run_root / "checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    (run_root / "resolved_config.json").write_text(json.dumps(cfg, indent=2))
    leakage = {
        "algorithm": algorithm,
        "train_endpoint_source": "current_model_online_samples",
        "reward_source": "observed_X_y_only",
        "uses_gp": False,
        "uses_solver": False,
        "uses_support_bank": False,
        "uses_train_expression": False,
        "uses_test_expression": False,
        "uses_gt_endpoint": False,
    }
    (run_root / "leakage_audit.json").write_text(json.dumps(leakage, indent=2))
    curve = []
    best_value = -float("inf")
    started = time.perf_counter()
    for step in range(steps):
        selected = [train_tasks[int(torch.randint(len(train_tasks), (), generator=generator))] for _ in range(task_batch)]
        if algorithm == "semantic_fm":
            loss, metrics = _semantic_loss(model, selected, cfg, device, generator)
        elif algorithm == "rlfm_token":
            loss, metrics = _token_loss(model, selected, cfg, device, generator)
        else:
            loss, metrics = _dfm_loss(model, selected, cfg, device, generator, scheduler)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.get("grad_clip", 1.0))))
        optimizer.step()
        record = {"step": step + 1, "loss": float(loss.detach().cpu()), "grad_norm": grad, **metrics}
        log_every = max(int(train_cfg.get("log_every", 20)), 1)
        if (step + 1) % log_every == 0 or step == 0 or step + 1 == steps:
            curve.append(record)
            print(json.dumps(record), flush=True)
        eval_every = max(int(train_cfg.get("eval_every", 250)), 1)
        validation = None
        if not profile_only and ((step + 1) % eval_every == 0 or step + 1 == steps):
            validation = evaluate_online_baseline(
                model, algorithm, val_tasks[: int(train_cfg.get("val_task_limit", 16))],
                cfg, device, scheduler=scheduler,
            )
            record.update({f"val_{key}": value for key, value in validation["summary"].items() if isinstance(value, (int, float))})
        checkpoint_every = max(int(train_cfg.get("checkpoint_every", 250)), 1)
        if not profile_only and ((step + 1) % checkpoint_every == 0 or step + 1 == steps):
            payload = {
                "algorithm": algorithm, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "model_config": model_payload,
                "graph": copy.deepcopy(cfg.get("graph", {})), "curve": copy.deepcopy(curve),
                "step": step + 1, "leakage_audit": leakage,
            }
            torch.save(payload, checkpoint_root / f"step_{step + 1:06d}.pt")
            torch.save(payload, checkpoint_root / "latest.pt")
            if validation is not None:
                value = float(validation["summary"]["selected_test_r2_mean"])
                if value > best_value:
                    best_value = value
                    torch.save(payload, checkpoint_root / "best.pt")
    if profile_only:
        return {"status": "profiled", "algorithm": algorithm, "curve": curve, "out": str(run_root)}
    evaluation = evaluate_online_baseline(model, algorithm, test_tasks, cfg, device, scheduler=scheduler)
    summary = evaluation["summary"] | {
        "training_seconds": time.perf_counter() - started,
        "train_tasks": len(train_tasks), "val_tasks": len(val_tasks),
        "test_tasks": len(test_tasks), "leakage_audit": leakage,
        "last_train_record": curve[-1] if curve else {},
    }
    (run_root / "summary.json").write_text(json.dumps(summary, indent=2))
    with (run_root / "samples.jsonl").open("w") as handle:
        for row in evaluation["samples"]:
            handle.write(json.dumps(row) + "\n")
    torch.save({
        "algorithm": algorithm, "model": model.state_dict(), "model_config": model_payload,
        "graph": copy.deepcopy(cfg.get("graph", {})), "leakage_audit": leakage,
    }, run_root / "model.pt")
    return {"status": "complete", "out": str(run_root), "summary": summary}


__all__ = [
    "TokenFlowConfig", "TokenEmbeddingVelocity", "evaluate_online_baseline",
    "run_online_baseline",
]
