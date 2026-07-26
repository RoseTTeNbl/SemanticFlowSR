"""Strong conditional reference field and legacy-checkpoint promotion support."""
from __future__ import annotations

import hashlib
import copy
import json
import random
import time
from pathlib import Path

import torch
from torch import nn

from ..data import evaluate_candidate
from ..executor import GraphState, decode_graph, soft_reachability
from ..geometry import (
    probability_to_sphere,
    project_sphere_tangent,
    replicator_sphere_velocity,
    sphere_bridge,
    sphere_rk2_step,
    sphere_to_probability,
)
from ..model import GraphTaskContext, GraphVelocity, GraphVelocityConfig
from ..spec import GraphBatch, build_graph_spec, pack_graphs, segment_sum
from ..data import endpoint_for_candidate, sample_sources
from .endpoint_population import (
    compile_endpoint_family,
    ess_controlled_gibbs_law,
    inverse_cdf_source_targets,
    load_endpoint_cache,
)
from .losses import complete_bridge_residual_loss


REFERENCE_ALGORITHM = "conditional_rlfm_reference"


class ReferenceCorrectionHead(nn.Module):
    """One frozen complete-bridge score increment on shared edge features."""

    def __init__(self, hidden: int, meta_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(3 * int(hidden) + int(meta_dim), int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), 1),
        )
        # A new tilt stage is an increment to an already useful field.  Starting
        # at exactly zero preserves the reference before the first optimizer step
        # and makes promotion/rejection meaningful.
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, edge_features: torch.Tensor) -> torch.Tensor:
        return self.network(edge_features).squeeze(1)


class GraphReferenceCorrectionHead(nn.Module):
    """Graph-coherent reference increment over frozen task/semantic features."""

    correction_type = "graph_message"

    def __init__(self, hidden: int, meta_dim: int, message_layers: int = 2):
        super().__init__()
        hidden = int(hidden)
        meta_dim = int(meta_dim)
        feature_dim = 3 * hidden + meta_dim
        self.meta_dim = meta_dim
        self.message = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feature_dim, hidden), nn.SiLU(),
                nn.Linear(hidden, hidden), nn.SiLU(),
            )
            for _ in range(int(message_layers))
        ])
        self.node_update = nn.ModuleList([
            nn.Sequential(
                nn.Linear(4 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
            )
            for _ in range(int(message_layers))
        ])
        self.node_norm = nn.ModuleList([
            nn.LayerNorm(hidden) for _ in range(int(message_layers))
        ])
        self.network = nn.Sequential(
            nn.Linear(feature_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward_graph(
        self,
        batch: GraphBatch,
        edge_probability: torch.Tensor,
        frozen_features: torch.Tensor,
        node_tokens: torch.Tensor,
        global_tokens: torch.Tensor,
    ) -> torch.Tensor:
        meta = frozen_features[:, -self.meta_dim:]
        normal = ~batch.row_is_root[batch.edge_row]
        for message_layer, update_layer, norm_layer in zip(
            self.message, self.node_update, self.node_norm,
        ):
            source = node_tokens[batch.edge_src]
            target = global_tokens[batch.edge_graph].clone()
            target[normal] = node_tokens[batch.row_target[batch.edge_row[normal]]]
            message = message_layer(torch.cat([
                source, target, global_tokens[batch.edge_graph], meta,
            ], dim=1))
            weighted = message * edge_probability.unsqueeze(1)
            if bool(normal.any()):
                incoming_index = batch.row_target[batch.edge_row[normal]]
                incoming = segment_sum(
                    weighted[normal], incoming_index, batch.num_nodes,
                )
                incoming_mass = segment_sum(
                    edge_probability[normal].unsqueeze(1),
                    incoming_index,
                    batch.num_nodes,
                )
                incoming = incoming / incoming_mass.clamp_min(1.0e-6)
            else:
                incoming = torch.zeros_like(node_tokens)
            outgoing = segment_sum(weighted, batch.edge_src, batch.num_nodes)
            outgoing_mass = segment_sum(
                edge_probability.unsqueeze(1), batch.edge_src, batch.num_nodes,
            )
            outgoing = outgoing / outgoing_mass.clamp_min(1.0e-6)
            node_tokens = norm_layer(node_tokens + update_layer(torch.cat([
                node_tokens,
                incoming,
                outgoing,
                global_tokens[batch.node_graph],
            ], dim=1)))
        source = node_tokens[batch.edge_src]
        target = global_tokens[batch.edge_graph].clone()
        target[normal] = node_tokens[batch.row_target[batch.edge_row[normal]]]
        return self.network(torch.cat([
            source, target, global_tokens[batch.edge_graph], meta,
        ], dim=1)).squeeze(1)


class SupportConditionedReferenceHead(nn.Module):
    """Edge increment conditioned on exact finite-support semantic statistics."""

    correction_type = "support_edge_mlp"
    requires_support_features = True

    def __init__(self, hidden: int, meta_dim: int, support_dim: int = 5):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(3 * int(hidden) + int(meta_dim) + int(support_dim), int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    @staticmethod
    def analytic_score(support_features: torch.Tensor) -> torch.Tensor:
        return support_features[:, 3] + support_features[:, 4]

    def residual_score(
        self, edge_features: torch.Tensor, support_features: torch.Tensor,
    ) -> torch.Tensor:
        return self.network(
            torch.cat([edge_features, support_features], dim=1)
        ).squeeze(1)

    def forward(self, edge_features: torch.Tensor, support_features: torch.Tensor) -> torch.Tensor:
        if tuple(support_features.shape) != (len(edge_features), 5):
            raise ValueError("support-conditioned reference expects [edge,5] statistics")
        # Column three is the exact finite-support Fisher mirror score.  The
        # network learns only the state/structure-dependent residual required
        # to make its finite pushforward match the latent CFM target.
        return self.analytic_score(support_features) + self.residual_score(
            edge_features, support_features,
        )


class ConditionalReferenceField(nn.Module):
    """Frozen task-conditional field used as the structural mainline prior."""

    def __init__(self, cfg: GraphVelocityConfig | None = None):
        super().__init__()
        self.cfg = cfg or GraphVelocityConfig()
        self.reference = GraphVelocity(self.cfg)
        self.corrections = nn.ModuleList()
        self.use_reachability_gate = bool(self.cfg.reachability_gate)

    def add_correction(
        self,
        *,
        kind: str = "edge_mlp",
        message_layers: int = 2,
    ) -> nn.Module:
        if str(kind) == "graph_message":
            head = GraphReferenceCorrectionHead(
                int(self.cfg.hidden),
                int(self.reference.edge_meta_dim),
                message_layers=int(message_layers),
            )
        elif str(kind) == "edge_mlp":
            head = ReferenceCorrectionHead(
                int(self.cfg.hidden), int(self.reference.edge_meta_dim),
            )
            head.correction_type = "edge_mlp"
        elif str(kind) == "support_edge_mlp":
            head = SupportConditionedReferenceHead(
                int(self.cfg.hidden), int(self.reference.edge_meta_dim),
            )
        else:
            raise ValueError(f"unknown reference correction kind: {kind!r}")
        self.corrections.append(head)
        return head

    @staticmethod
    def _head_score(
        head, batch, probability, features, nodes, global_tokens,
        support_features=None,
    ):
        if hasattr(head, "forward_graph"):
            score = head.forward_graph(
                batch, probability, features, nodes, global_tokens,
            )
        elif bool(getattr(head, "requires_support_features", False)):
            if support_features is None:
                score = torch.zeros(
                    len(features), dtype=features.dtype, device=features.device,
                )
            else:
                score = head(features, support_features)
        else:
            score = head(features)
        return float(getattr(head, "output_gain", 1.0)) * score

    def freeze(self) -> "ConditionalReferenceField":
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        return self

    def encode_task_context(self, context: GraphTaskContext) -> GraphTaskContext:
        return self.reference.encode_task_context(context)

    def forward_sphere(
        self,
        batch: GraphBatch,
        sphere: torch.Tensor,
        context: GraphTaskContext,
        t: float | torch.Tensor,
        correction_features: torch.Tensor | None = None,
        residual_cap: float | None = None,
        correction_graph_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        context = self.encode_task_context(context)
        probability, _soft, features, nodes, global_tokens = self.reference._encode_edges(
            batch, sphere, context, t,
        )
        score = self.reference.edge_head(features).squeeze(1)
        mirror_score = torch.zeros_like(score)
        residual_mirror_score = torch.zeros_like(score)
        has_mirror_head = False
        for head in self.corrections:
            if (
                bool(getattr(head, "requires_support_features", False))
                and correction_features is not None
                and hasattr(head, "analytic_score")
                and hasattr(head, "residual_score")
            ):
                gain = float(getattr(head, "output_gain", 1.0))
                mirror_score = mirror_score + gain * head.analytic_score(
                    correction_features,
                )
                residual_mirror_score = residual_mirror_score + gain * head.residual_score(
                    features, correction_features,
                )
                has_mirror_head = True
                continue
            head_score = self._head_score(
                head, batch, probability, features, nodes, global_tokens,
                correction_features,
            )
            if bool(getattr(head, "requires_support_features", False)):
                has_mirror_head = True
                mirror_score = mirror_score + head_score
            else:
                score = score + head_score
        row_gate = (
            soft_reachability(batch, probability)[1]
            if self.use_reachability_gate else None
        )
        velocity = project_sphere_tangent(batch, sphere, score, row_gate=row_gate)
        if has_mirror_head:
            mirror_velocity = replicator_sphere_velocity(batch, sphere, mirror_score)
            residual_velocity = replicator_sphere_velocity(
                batch, sphere, residual_mirror_score,
            )
            if row_gate is not None:
                mirror_velocity = mirror_velocity * row_gate[batch.edge_row]
                residual_velocity = residual_velocity * row_gate[batch.edge_row]
            if correction_graph_mask is not None:
                enabled = torch.as_tensor(
                    correction_graph_mask,
                    dtype=mirror_velocity.dtype,
                    device=mirror_velocity.device,
                )
                mirror_velocity = mirror_velocity * enabled[batch.edge_graph]
                residual_velocity = residual_velocity * enabled[batch.edge_graph]
            if residual_cap is not None:
                analytic_norm = segment_sum(
                    mirror_velocity.square(), batch.edge_graph, batch.num_graphs,
                ).clamp_min(1.0e-12).sqrt()
                learned_norm = segment_sum(
                    residual_velocity.square(), batch.edge_graph, batch.num_graphs,
                ).clamp_min(1.0e-12).sqrt()
                scale = torch.minimum(
                    torch.ones_like(learned_norm),
                    float(residual_cap) * analytic_norm / learned_norm,
                )
                residual_velocity = residual_velocity * scale[batch.edge_graph]
            velocity = velocity + mirror_velocity + residual_velocity
        return project_sphere_tangent(batch, sphere, velocity)

    def forward_sphere_prefix(
        self,
        batch: GraphBatch,
        sphere: torch.Tensor,
        context: GraphTaskContext,
        t: float | torch.Tensor,
        count: int,
        correction_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate the frozen field before the newest correction head."""
        context = self.encode_task_context(context)
        probability, _soft, features, nodes, global_tokens = self.reference._encode_edges(
            batch, sphere, context, t,
        )
        score = self.reference.edge_head(features).squeeze(1)
        mirror_score = torch.zeros_like(score)
        has_mirror_head = False
        for head in list(self.corrections)[: int(count)]:
            head_score = self._head_score(
                head, batch, probability, features, nodes, global_tokens,
                correction_features,
            )
            if bool(getattr(head, "requires_support_features", False)):
                has_mirror_head = True
                mirror_score = mirror_score + head_score
            else:
                score = score + head_score
        row_gate = (
            soft_reachability(batch, probability)[1]
            if self.use_reachability_gate else None
        )
        velocity = project_sphere_tangent(batch, sphere, score, row_gate=row_gate)
        if has_mirror_head:
            mirror_velocity = replicator_sphere_velocity(batch, sphere, mirror_score)
            if row_gate is not None:
                mirror_velocity = mirror_velocity * row_gate[batch.edge_row]
            velocity = velocity + mirror_velocity
        return project_sphere_tangent(batch, sphere, velocity)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_tensor_state_dict(value) -> bool:
    """Distinguish serialized module weights from legacy config mappings."""
    return (
        isinstance(value, dict)
        and bool(value)
        and all(isinstance(key, str) and torch.is_tensor(item) for key, item in value.items())
    )


def load_reference_checkpoint(path: str | Path, device: torch.device | str) -> ConditionalReferenceField:
    """Load promoted or legacy stage-two reference checkpoints without old modules."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    config = GraphVelocityConfig(**payload["model_config"])
    model = ConditionalReferenceField(config).to(device)
    reference_state = payload.get("reference")
    legacy_state = payload.get("model")
    if _is_tensor_state_dict(reference_state):
        weight_source = "reference"
        incompatible = model.reference.load_state_dict(reference_state, strict=False)
        correction_types = list(payload.get("correction_types", ()))
        for index, state in enumerate(payload.get("corrections", [])):
            kind = (
                correction_types[index]
                if index < len(correction_types)
                else ("graph_message" if any(key.startswith("message.") for key in state) else "edge_mlp")
            )
            model.add_correction(kind=kind).to(device).load_state_dict(state)
            if index < len(payload.get("correction_gains", ())):
                model.corrections[-1].output_gain = float(
                    payload["correction_gains"][index]
                )
    elif _is_tensor_state_dict(legacy_state):
        weight_source = "model"
        # Runner checkpoints also contain a `reference` key, but in that
        # format it is the reference *configuration*, not model weights.
        incompatible = model.reference.load_state_dict(legacy_state, strict=False)
    else:
        raise ValueError("unsupported conditional reference checkpoint")
    loaded_keys = set(model.reference.state_dict()) - set(incompatible.missing_keys)
    if not loaded_keys:
        raise ValueError("reference checkpoint did not load any model parameters")
    model.checkpoint_path = str(Path(path))
    model.checkpoint_weight_source = weight_source
    model.checkpoint_loaded_key_count = len(loaded_keys)
    model.use_reachability_gate = bool(payload.get(
        "reference_reachability_gate", config.reachability_gate,
    ))
    return model.freeze()


def train_gt_reference(cfg: dict, *, profile_only: bool = False) -> dict:
    """Train the explicit GT-only conditional reference through canonical FM."""
    from ..runner import run_rlfm

    local = copy.deepcopy(cfg)
    reference_cfg = local.setdefault("reference_stage", {})
    train = local.setdefault("train", {})
    epochs = int(reference_cfg.get("epochs", train.get("warm_start_epochs", 1)))
    train["epochs"] = epochs
    train["warm_start_epochs"] = epochs
    train["include_bootstrap_in_posterior"] = False
    local["run_tag"] = str(reference_cfg.get("run_tag", "gt_conditional_reference"))
    local["results_root"] = str(
        reference_cfg.get("results_root", "results/graph_flow/reference")
    )
    result = run_rlfm(local, profile_only=profile_only)
    if result.get("status") == "complete":
        checkpoint = Path(result["out"]) / "reference_flow.pt"
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        endpoint_law = str(
            local.get("reference", {}).get(
                "training_endpoint_law", "family_marginal",
            )
        )
        training_bridge = str(
            local.get("reference", {}).get(
                "training_bridge", "simultaneous",
            )
        )
        payload.update({
            "reference_role": "gt_conditional_reference",
            "reward_refinement": False,
            "gt_inference": False,
            "family_assignment": endpoint_law,
            "endpoint_law": endpoint_law,
            "training_bridge": training_bridge,
        })
        torch.save(payload, checkpoint)
    return result


def _solver_reference_records(caches, solver_cache, graph, stage_cfg):
    """Compile task-aligned solver endpoint families once before training."""
    records = []
    rejected_role = 0
    missing = 0
    minimum_r2 = float(stage_cfg.get("minimum_r2", 0.80))
    allow_evaluation_cache = bool(stage_cfg.get("allow_evaluation_cache", False))
    for cache in caches:
        payload = solver_cache.get(str(cache.task_id))
        if payload is None:
            missing += 1
            continue
        role = str(payload.get("solver_role", ""))
        if role != "reaction_train" and not allow_evaluation_cache:
            rejected_role += 1
            continue
        spec = build_graph_spec(int(cache.num_vars), **graph)
        family = compile_endpoint_family(
            spec, payload, cache.x, cache.y,
            minimum_r2=minimum_r2,
            max_modes=int(stage_cfg.get("max_modes", 8)),
        )
        if family:
            records.append({
                "cache": cache,
                "spec": spec,
                "family": family,
                "solver_role": role,
            })
    return records, {
        "cache_task_count": len(solver_cache),
        "compiled_task_count": len(records),
        "missing_task_count": missing,
        "rejected_role_count": rejected_role,
    }


def _solver_reference_pairs(records, stage_cfg, *, seed: int):
    """Build deterministic source-preserving complete-DAG bridge pairs."""
    epsilon = float(stage_cfg.get("endpoint_epsilon", 0.10))
    sources_per_task = int(stage_cfg.get("sources_per_task", 16))
    pairs_by_task = {}
    for record in records:
        spec = record["spec"]
        sources = sample_sources(
            spec,
            sources_per_task,
            torch.Generator().manual_seed(
                int(seed) + int(record["cache"].num_vars) * 1009,
            ),
        )
        probability = torch.ones(len(record["family"]), dtype=torch.float32)
        assignment = inverse_cdf_source_targets(probability, sources, spec)
        task_pairs = []
        for source_index, family_index in enumerate(assignment.tolist()):
            candidate = record["family"][int(family_index)]
            endpoint, active = endpoint_for_candidate(
                spec, sources[source_index], candidate, epsilon=epsilon,
            )
            task_pairs.append({
                "cache": record["cache"],
                "spec": spec,
                "source": sources[source_index].cpu(),
                "target": endpoint.cpu(),
                "active": active.cpu(),
                "candidate": candidate,
            })
        pairs_by_task[str(record["cache"].task_id)] = task_pairs
    return pairs_by_task


def _sample_solver_pair_batch(
    pairs_by_task,
    *,
    minimum_r2: float,
    task_batch_size: int,
    pairs_per_task: int,
    seed: int,
):
    rng = random.Random(int(seed))
    eligible = {
        task_id: [
            pair for pair in pairs
            if float(pair["candidate"].fitted_r2) >= float(minimum_r2)
        ]
        for task_id, pairs in pairs_by_task.items()
    }
    eligible = {key: value for key, value in eligible.items() if value}
    if not eligible:
        return []
    task_ids = sorted(eligible)
    chosen_tasks = (
        rng.sample(task_ids, min(int(task_batch_size), len(task_ids)))
        if len(task_ids) > int(task_batch_size)
        else task_ids
    )
    batch = []
    for task_id in chosen_tasks:
        local = eligible[task_id]
        if len(local) >= int(pairs_per_task):
            batch.extend(rng.sample(local, int(pairs_per_task)))
        else:
            batch.extend(local[index % len(local)] for index in range(int(pairs_per_task)))
    rng.shuffle(batch)
    return batch


def train_solver_anchored_reference(cfg: dict, *, profile_only: bool = False) -> dict:
    """Train a solver-anchored conditional Fisher bridge reference (SACB)."""
    from ..runner import _ensure_dataset, _load_or_build_caches, _resolve_device
    from ...data.symbolicgpt_subset import load_symbolicgpt_subset_tasks

    local = copy.deepcopy(cfg)
    stage_cfg = local.setdefault("solver_reference_stage", {})
    initial_path = Path(str(stage_cfg.get("initial_checkpoint", "")).strip())
    if not initial_path.exists():
        raise FileNotFoundError(f"SACB initial checkpoint not found: {initial_path}")
    solver_values = stage_cfg.get("solver_caches")
    if solver_values is None:
        solver_values = [stage_cfg.get("solver_cache", "")]
    solver_paths = [Path(str(value).strip()) for value in solver_values if str(value).strip()]
    missing_solver_paths = [path for path in solver_paths if not path.exists()]
    if not solver_paths or missing_solver_paths:
        raise FileNotFoundError(
            f"SACB solver cache paths missing: {missing_solver_paths or solver_paths}"
        )
    seed = int(local.get("seed", 20260719))
    device = _resolve_device(local.get("runtime", {}).get("device", "auto"))
    payload = torch.load(initial_path, map_location="cpu", weights_only=False)
    graph = copy.deepcopy(stage_cfg.get(
        "graph_override", payload.get("graph", local.get("graph", {})),
    ))
    local["graph"] = graph
    data_root = _ensure_dataset(local.get("data", {}))
    split = str(stage_cfg.get("data_split", "train"))
    tasks = load_symbolicgpt_subset_tasks(
        data_root, splits=(split,), rng=random.Random(seed),
    )
    cache_root = Path(local.get("cache_root", "data/cache/graph_flow")) / str(
        stage_cfg.get("cache_tag", "solver_anchored_reference")
    )
    caches = _load_or_build_caches(
        tasks, split, cache_root, local.get("reference", {}), graph, seed,
        limit=stage_cfg.get("task_limit", local.get("data", {}).get("train_limit")),
        allow_gt_bootstrap=False,
    )
    solver_cache = {}
    for solver_path in solver_paths:
        for task_id, incoming in load_endpoint_cache(solver_path).items():
            if task_id not in solver_cache:
                solver_cache[task_id] = copy.deepcopy(incoming)
                continue
            current = solver_cache[task_id]
            seen = {
                str(solution.get("expression", ""))
                for solution in current.get("top_solutions", ())
            }
            for solution in incoming.get("top_solutions", ()):
                expression = str(solution.get("expression", ""))
                if expression and expression not in seen:
                    current.setdefault("top_solutions", []).append(solution)
                    seen.add(expression)
            current["best_r2"] = max(
                float(current.get("best_r2", -1.0)),
                float(incoming.get("best_r2", -1.0)),
            )
    records, cache_metrics = _solver_reference_records(
        caches, solver_cache, graph, stage_cfg,
    )
    holdout_count = int(stage_cfg.get("holdout_tasks", 8))
    holdout_split = str(stage_cfg.get("holdout_split", "")).strip()
    if holdout_split:
        holdout_tasks = load_symbolicgpt_subset_tasks(
            data_root, splits=(holdout_split,), rng=random.Random(seed + 71),
        )
        holdout_caches_all = _load_or_build_caches(
            holdout_tasks, holdout_split, cache_root,
            local.get("reference", {}), graph, seed + 71,
            limit=stage_cfg.get("holdout_task_limit", holdout_count),
            allow_gt_bootstrap=False,
        )
        holdout_records, holdout_cache_metrics = _solver_reference_records(
            holdout_caches_all, solver_cache, graph,
            {**stage_cfg, "allow_evaluation_cache": bool(
                stage_cfg.get("allow_holdout_evaluation_cache", False)
            )},
        )
        holdout_records = holdout_records[:holdout_count]
        train_records = records
    else:
        holdout_count = min(holdout_count, max(len(records) - 1, 0))
        order = list(range(len(records)))
        random.Random(seed + 71).shuffle(order)
        holdout_index = set(order[-holdout_count:]) if holdout_count else set()
        train_records = [record for index, record in enumerate(records) if index not in holdout_index]
        holdout_records = [record for index, record in enumerate(records) if index in holdout_index]
        holdout_cache_metrics = {}
    if not train_records:
        raise RuntimeError("SACB has no task-aligned solver endpoint families")

    diagnostic_only = bool(
        split == "test"
        or any(record["solver_role"] != "reaction_train" for record in records)
    )
    out = Path(stage_cfg.get("results_root", "results/graph_flow/reference")) / str(
        stage_cfg.get("run_tag", "solver_anchored_reference")
    )
    diagnostics = out / "diagnostics"
    diagnostics.mkdir(parents=True, exist_ok=True)
    (out / "resolved_config.json").write_text(json.dumps(local, indent=2))
    support = {
        **cache_metrics,
        "train_task_count": len(train_records),
        "holdout_task_count": len(holdout_records),
        "holdout_split": holdout_split or split,
        "holdout_cache_metrics": holdout_cache_metrics,
        "diagnostic_only": diagnostic_only,
        "train_min_best_r2": min(
            max(float(item.fitted_r2) for item in record["family"])
            for record in train_records
        ),
    }
    (diagnostics / "solver_support.json").write_text(json.dumps(support, indent=2))
    if profile_only:
        return {"status": "profile_only", "support": support, "out": str(out)}

    field = load_reference_checkpoint(initial_path, device)
    field.use_reachability_gate = bool(stage_cfg.get("reachability_gate", False))
    holdout_caches = [record["cache"] for record in holdout_records]
    baseline_holdout = (
        audit_reference_coverage(
            field, holdout_caches, graph, device,
            seed=seed + 700_000,
            particles=int(stage_cfg.get("holdout_particles", 16)),
            ode_steps=int(stage_cfg.get("holdout_ode_steps", 8)),
            minimum_r2=float(stage_cfg.get("acceptance_r2", 0.80)),
            deep_active_rows=int(stage_cfg.get("deep_active_rows", 8)),
            progress_path=diagnostics / "baseline_holdout_progress.json",
        ) if holdout_caches else {}
    )
    head = field.add_correction(
        kind="graph_message",
        message_layers=int(stage_cfg.get("correction_message_layers", 2)),
    ).to(device)
    for parameter in field.parameters():
        parameter.requires_grad_(False)
    for parameter in head.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=float(stage_cfg.get("lr", 1.0e-4)),
    )
    pairs_by_task = _solver_reference_pairs(train_records, stage_cfg, seed=seed + 1000)
    total_steps = int(stage_cfg.get("steps", 1000))
    first_stage_steps = max(1, int(round(
        float(stage_cfg.get("high_quality_fraction", 0.40)) * total_steps
    )))
    curve = []
    started = time.perf_counter()
    for step in range(total_steps):
        first_stage = step < first_stage_steps
        minimum_r2 = float(
            stage_cfg.get("stage1_minimum_r2", 0.95)
            if first_stage else stage_cfg.get("stage2_minimum_r2", 0.80)
        )
        t_low, t_high = (
            (float(stage_cfg.get("stage1_time_min", 0.30)), 1.0)
            if first_stage else (0.0, 1.0)
        )
        pairs = _sample_solver_pair_batch(
            pairs_by_task,
            minimum_r2=minimum_r2,
            task_batch_size=int(stage_cfg.get("task_batch_size", 8)),
            pairs_per_task=int(stage_cfg.get("pairs_per_task", 2)),
            seed=seed + 10_000 + step,
        )
        if not pairs:
            raise RuntimeError(f"SACB curriculum has no endpoints at R2>={minimum_r2}")
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = _correction_loss(
            field, pairs, local, device,
            seed=seed + 100_000 + step,
            time_range=(t_low, t_high),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            head.parameters(), float(stage_cfg.get("grad_clip", 1.0)),
        )
        optimizer.step()
        row = {
            "step": step + 1,
            "curriculum_stage": 1 if first_stage else 2,
            "minimum_r2": minimum_r2,
            "time_min": t_low,
            **metrics,
        }
        curve.append(row)
        if (step + 1) % int(stage_cfg.get("log_every", 20)) == 0:
            (diagnostics / "train_curve.json").write_text(json.dumps(curve, indent=2))
    (diagnostics / "train_curve.json").write_text(json.dumps(curve, indent=2))

    holdout_audit = (
        audit_reference_coverage(
            field, holdout_caches, graph, device,
            seed=seed + 700_000,
            particles=int(stage_cfg.get("holdout_particles", 16)),
            ode_steps=int(stage_cfg.get("holdout_ode_steps", 8)),
            minimum_r2=float(stage_cfg.get("acceptance_r2", 0.80)),
            deep_active_rows=int(stage_cfg.get("deep_active_rows", 8)),
            progress_path=diagnostics / "holdout_progress.json",
        ) if holdout_caches else {}
    )
    holdout_min_best = min(
        (float(row["best_r2"]) for row in holdout_audit.get("tasks", ())),
        default=-1.0,
    )
    accepted = bool(
        holdout_audit
        and holdout_min_best >= float(stage_cfg.get("acceptance_r2", 0.80))
        and float(holdout_audit.get("mean_best_r2", -1.0))
        >= float(baseline_holdout.get("mean_best_r2", -1.0))
    )
    checkpoint = (
        out / "reference_flow.pt"
        if accepted and not diagnostic_only
        else diagnostics / "rejected_candidate.pt"
    )
    checkpoint_payload = _write_reference_checkpoint(
        field, checkpoint, graph=graph, reference_path=initial_path,
        cfg=local, stage_index=len(field.corrections),
        algorithm="solver_anchored_conditional_bridge",
    )
    checkpoint_payload.update({
        "solver_caches": [str(path) for path in solver_paths],
        "solver_cache_role": "diagnostic_only" if diagnostic_only else "train_only",
        "diagnostic_only": diagnostic_only,
        "curriculum": "high_quality_mid_time_then_full_time",
        "accepted": accepted and not diagnostic_only,
    })
    torch.save(checkpoint_payload, checkpoint)
    summary = {
        "status": "complete",
        "algorithm": "solver_anchored_conditional_bridge",
        "checkpoint": str(checkpoint),
        "diagnostic_only": diagnostic_only,
        "accepted": accepted and not diagnostic_only,
        "support": support,
        "baseline_holdout": baseline_holdout,
        "holdout_min_best_r2": holdout_min_best,
        "holdout": holdout_audit,
        "training_seconds": time.perf_counter() - started,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def train_reference(cfg: dict, *, profile_only: bool = False) -> dict:
    """Train the retained GT-conditional Fisher reference."""
    algorithm = str(
        cfg.get("reference_stage", {}).get("algorithm", "gt_bridge")
    )
    if algorithm in {"gt_bridge", "robust_endpoint_bridge"}:
        return train_gt_reference(cfg, profile_only=profile_only)
    raise ValueError(f"unknown reference algorithm: {algorithm!r}")


def _stage_pairs(
    field,
    caches,
    cfg,
    device,
    *,
    seed: int,
    stage_cfg: dict,
    progress_path: str | Path | None = None,
):
    """Collect an ESS-controlled middle-temperature complete-DAG reference law."""
    particles = int(stage_cfg.get("on_policy_particles", 16))
    ode_steps = int(stage_cfg.get("on_policy_ode_steps", 4))
    epsilon = float(stage_cfg.get(
        "endpoint_epsilon", cfg.get("reference", {}).get("endpoint_epsilon", 0.20),
    ))
    target_ess = float(stage_cfg.get("target_ess_ratio", 0.60))
    grammar_mass = float(stage_cfg.get("grammar_mass", 0.50))
    on_policy_mass = float(stage_cfg.get("on_policy_mass", 0.25))
    gt_anchor_mass = float(stage_cfg.get("gt_anchor_mass", 0.25))
    minimum_r2 = float(stage_cfg.get("posterior_min_reward", 0.95))
    pairs = []
    started = time.perf_counter()
    progress_path = Path(progress_path) if progress_path is not None else None
    if progress_path is not None:
        progress_path.parent.mkdir(parents=True, exist_ok=True)
    collection = {"task_count": len(caches), "particles_per_task": particles,
                  "on_policy_supported_task_count": 0,
                  "candidate_count": 0, "candidate_success_count": 0,
                  "gt_anchor_task_count": 0, "task_laws": []}
    for task_index, cache in enumerate(caches):
        spec = build_graph_spec(cache.num_vars, **cfg.get("graph", {}))
        # Tasks with the same graph shape must share the same source bank.  A
        # task-specific source seed leaks task identity through q0 and lets the
        # field ignore the actual (X,y) condition.
        source_seed = int(seed) + int(cache.num_vars) * 1009 + 1
        source_generator = torch.Generator().manual_seed(source_seed)
        sources = sample_sources(spec, particles, source_generator)
        on_policy, _current_endpoint = rollout_task_population(
            field, cache, spec, sources, device, steps=ode_steps,
        )
        grammar = list(getattr(cache, "candidates", ()))
        gt_family = list(getattr(cache, "bootstrap_family", ())) if bool(
            stage_cfg.get("gt_anchor", True)
        ) else []
        if any(item.valid and item.fitted_r2 > minimum_r2 for item in on_policy):
            collection["on_policy_supported_task_count"] += 1
        if gt_family:
            collection["gt_anchor_task_count"] += 1

        groups = [(grammar, grammar_mass), (on_policy, on_policy_mass), (gt_family, gt_anchor_mass)]
        available_mass = sum(mass for candidates, mass in groups if candidates and mass > 0.0)
        if available_mass <= 0.0:
            continue

        candidate_by_choice = {}
        mass_by_choice = {}
        for candidates, group_mass in groups:
            if not candidates or group_mass <= 0.0:
                continue
            item_mass = (group_mass / available_mass) / len(candidates)
            for candidate in candidates:
                key = candidate.choices
                previous = candidate_by_choice.get(key)
                if previous is None or candidate.fitted_r2 > previous.fitted_r2:
                    candidate_by_choice[key] = candidate
                mass_by_choice[key] = mass_by_choice.get(key, 0.0) + item_mass
        candidates = list(candidate_by_choice.values())
        if not candidates:
            continue
        base_probability = torch.tensor([
            mass_by_choice[candidate.choices] for candidate in candidates
        ])
        reward = torch.tensor([candidate.fitted_r2 for candidate in candidates])
        law = ess_controlled_gibbs_law(
            reward,
            base_probability=base_probability,
            target_ess_ratio=target_ess,
            minimum_base_ess_ratio=float(stage_cfg.get("minimum_base_ess_ratio", 0.85)),
        )
        assignment = inverse_cdf_source_targets(law.probability, sources, spec)
        successful = torch.tensor([
            candidate.valid and candidate.fitted_r2 > minimum_r2 for candidate in candidates
        ], dtype=torch.bool)
        deep_success = torch.tensor([
            candidate.valid and candidate.fitted_r2 > minimum_r2
            and len(candidate.active_rows) >= int(stage_cfg.get("deep_active_rows", 8))
            for candidate in candidates
        ], dtype=torch.bool)
        collection["candidate_count"] += len(candidates)
        collection["candidate_success_count"] += int(successful.sum())
        collection["task_laws"].append({
            "task_id": cache.task_id,
            "candidate_count": len(candidates),
            "beta": law.beta,
            "ess_ratio": law.ess_ratio,
            "base_ess_ratio": law.base_ess_ratio,
            "base_tempering_power": law.base_tempering_power,
            "success_mass": float(law.probability[successful].sum()),
            "deep_success_mass": float(law.probability[deep_success].sum()),
            "mode_count": int((law.probability > 1.0e-6).sum()),
            "assigned_unique_modes": int(torch.unique(assignment).numel()),
        })
        for particle, target_index in enumerate(assignment.tolist()):
            candidate = candidates[int(target_index)]
            atom, active = endpoint_for_candidate(spec, sources[particle], candidate, epsilon=epsilon)
            pairs.append({
                "cache": cache, "spec": spec, "source": sources[particle].detach().cpu(),
                "target": atom.detach().cpu(), "active": active.detach().cpu(),
                "candidate": candidate,
            })
        if progress_path is not None:
            progress_path.write_text(json.dumps({
                "status": "running",
                "completed_tasks": task_index + 1,
                "total_tasks": len(caches),
                "elapsed_seconds": time.perf_counter() - started,
                "pair_count": len(pairs),
                "last_task_law": collection["task_laws"][-1],
            }, indent=2))
    collection["pair_count"] = len(pairs)
    collection["success_rate"] = collection["candidate_success_count"] / max(collection["candidate_count"], 1)
    laws = collection["task_laws"]
    collection["on_policy_support_rate"] = collection["on_policy_supported_task_count"] / max(len(caches), 1)
    collection["mean_beta"] = sum(row["beta"] for row in laws) / max(len(laws), 1)
    collection["mean_ess_ratio"] = sum(row["ess_ratio"] for row in laws) / max(len(laws), 1)
    collection["mean_success_mass"] = sum(row["success_mass"] for row in laws) / max(len(laws), 1)
    collection["mean_deep_success_mass"] = sum(row["deep_success_mass"] for row in laws) / max(len(laws), 1)
    if progress_path is not None:
        progress_path.write_text(json.dumps({
            "status": "complete",
            "elapsed_seconds": time.perf_counter() - started,
            **collection,
        }, indent=2))
    return pairs, collection


def complete_reference_bridge_loss(
    batch: GraphBatch,
    prediction: torch.Tensor,
    target: torch.Tensor,
    active_rows: torch.Tensor,
    *,
    inactive_weight: float = 0.05,
) -> tuple[torch.Tensor, dict]:
    """Normalize complete-route residuals without hiding cumulative inactive drift."""
    active = torch.as_tensor(
        active_rows, device=prediction.device, dtype=torch.bool,
    )
    if int(active.numel()) != batch.num_rows:
        raise ValueError("active row mask must match the packed graph rows")
    row_error = segment_sum(
        4.0 * (prediction - target).square(), batch.edge_row, batch.num_rows,
    )
    row_target = segment_sum(
        4.0 * target.square(), batch.edge_row, batch.num_rows,
    )
    active_scale = segment_sum(
        row_target * active, batch.row_graph, batch.num_graphs,
    ).clamp_min(1.0e-6)
    active_error = segment_sum(
        row_error * active, batch.row_graph, batch.num_graphs,
    ) / active_scale
    inactive_error = segment_sum(
        row_error * (~active), batch.row_graph, batch.num_graphs,
    ) / active_scale
    loss = (active_error + float(inactive_weight) * inactive_error).mean()
    return loss, {
        "loss": float(loss.detach().cpu()),
        "active_loss": float(active_error.mean().detach().cpu()),
        "inactive_loss": float(inactive_error.mean().detach().cpu()),
        "inactive_to_active_ratio": float(
            (inactive_error.mean() / active_error.mean().clamp_min(1.0e-8)).detach().cpu()
        ),
        "target_active_rms": float(
            (active_scale.mean() / 4.0).sqrt().detach().cpu()
        ),
    }


def _correction_loss(
    field, pairs, cfg, device, *, seed: int,
    time_range: tuple[float, float] | None = None,
):
    if not pairs:
        return None, {"pair_count": 0}
    rng = random.Random(int(seed))
    chosen = pairs.copy()
    rng.shuffle(chosen)
    # Keep one scalar t for the packed batch, as in the historical stage.  The
    # same target pairs are reused across epochs; only t is resampled.
    batch = pack_graphs([item["spec"] for item in chosen], device=device)
    p0 = torch.cat([item["source"] for item in chosen]).to(device)
    p1 = torch.cat([item["target"] for item in chosen]).to(device)
    active = torch.cat([item["active"] for item in chosen]).to(device)
    context = GraphTaskContext.from_tasks(
        [item["cache"].x for item in chosen],
        [item["cache"].y for item in chosen],
        probe_count=field.cfg.probe_count,
    ).to(device)
    t = (
        rng.uniform(float(time_range[0]), float(time_range[1]))
        if time_range is not None else rng.random()
    )
    sphere, bridge_velocity = sphere_bridge(batch, p0, p1, t)
    with torch.no_grad():
        reference_velocity = field.forward_sphere_prefix(
            batch, sphere, context, t, max(len(field.corrections) - 1, 0),
        )
        context_encoded = field.encode_task_context(context)
    probability, _soft, features, nodes, global_tokens = field.reference._encode_edges(
        batch, sphere, context_encoded, t,
    )
    # The newly added head is always the last one; optimize only its tangent
    # contribution against the residual bridge velocity.
    head_score = field._head_score(
        field.corrections[-1], batch, probability, features, nodes, global_tokens,
    )
    prediction = project_sphere_tangent(batch, sphere, head_score)
    target = project_sphere_tangent(
        batch, sphere, bridge_velocity - reference_velocity,
    )
    loss, metrics = complete_reference_bridge_loss(
        batch, prediction, target, active,
        inactive_weight=float(cfg.get("train", {}).get("inactive_weight", 0.05)),
    )
    metrics.update({"pair_count": len(chosen), "sample_reward_mean": sum(
        float(item["candidate"].fitted_r2) for item in chosen
    ) / max(len(chosen), 1)})
    return loss, metrics


def _absolute_reference_loss(field, pairs, cfg, device, *, seed: int):
    """Directly fit the whole conditional reference to the middle-temperature bridge."""
    if not pairs:
        return None, {"pair_count": 0}
    rng = random.Random(int(seed))
    chosen = pairs.copy()
    rng.shuffle(chosen)
    batch = pack_graphs([item["spec"] for item in chosen], device=device)
    p0 = torch.cat([item["source"] for item in chosen]).to(device)
    p1 = torch.cat([item["target"] for item in chosen]).to(device)
    active = torch.cat([item["active"] for item in chosen]).to(device)
    context = GraphTaskContext.from_tasks(
        [item["cache"].x for item in chosen],
        [item["cache"].y for item in chosen],
        probe_count=field.cfg.probe_count,
    ).to(device)
    t = rng.random()
    sphere, bridge_velocity = sphere_bridge(batch, p0, p1, t)
    prediction = field.forward_sphere(batch, sphere, context, t)
    loss, metrics = complete_reference_bridge_loss(
        batch,
        prediction,
        bridge_velocity,
        active,
        inactive_weight=float(cfg.get("train", {}).get("inactive_weight", 0.05)),
    )
    metrics.update({
        "pair_count": len(chosen),
        "sample_reward_mean": sum(
            float(item["candidate"].fitted_r2) for item in chosen
        ) / max(len(chosen), 1),
    })
    return loss, metrics


def _write_reference_checkpoint(
    field, path: Path, *, graph, reference_path: Path, cfg, stage_index: int,
    algorithm: str = "middle_temperature_multibasin_reference",
):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "algorithm": str(algorithm),
        "reference": field.reference.state_dict(),
        "corrections": [head.state_dict() for head in field.corrections],
        "correction_types": [
            str(getattr(head, "correction_type", "edge_mlp"))
            for head in field.corrections
        ],
        "model_config": field.cfg.__dict__,
        "graph": graph,
        "reference_checkpoint": str(reference_path),
        "resume_endpoint_tilt_stage": int(stage_index),
        "endpoint_epsilon": float(cfg.get("rlfm_stage", {}).get(
            "endpoint_epsilon", cfg.get("reference", {}).get("endpoint_epsilon", 0.20),
        )),
        "theta0_conditioning": "none",
        "gt_conditioning": "train_only_expert_replay",
        "reference_reachability_gate": bool(field.use_reachability_gate),
    }
    torch.save(payload, path)
    return payload


@torch.no_grad()
def audit_reference_coverage(
    field,
    caches,
    graph,
    device,
    *,
    seed: int,
    particles: int = 16,
    ode_steps: int = 4,
    minimum_r2: float = 0.95,
    deep_active_rows: int = 8,
    progress_path: str | Path | None = None,
):
    """GT-free support, structure, diversity, and condition-sensitivity audit."""
    rows = []
    started = time.perf_counter()
    progress_path = Path(progress_path) if progress_path is not None else None
    if progress_path is not None:
        progress_path.parent.mkdir(parents=True, exist_ok=True)
    by_variables: dict[int, list] = {}
    for cache in caches:
        by_variables.setdefault(int(cache.num_vars), []).append(cache)
    for task_index, cache in enumerate(caches):
        spec = build_graph_spec(cache.num_vars, **graph)
        source = sample_sources(
            spec, int(particles),
            torch.Generator().manual_seed(int(seed) + task_index * 1009 + 1),
        )
        candidates, _endpoint = rollout_task_population(
            field, cache, spec, source, device, steps=int(ode_steps),
        )
        pool = by_variables[int(cache.num_vars)]
        shuffled_cache = pool[(pool.index(cache) + 1) % len(pool)] if len(pool) > 1 else cache
        shuffled, _ = rollout_task_population(
            field, shuffled_cache, spec, source, device, steps=int(ode_steps),
            evaluation_cache=cache,
        )
        repeated_endpoint = rollout_task_endpoint(
            field, cache, spec, source, device, steps=int(ode_steps),
        )
        repeated_choices = [
            decode_graph(GraphState(spec, repeated_endpoint[index])).choices
            for index in range(len(source))
        ]
        successful = [
            item for item in candidates if item.valid and item.fitted_r2 > float(minimum_r2)
        ]
        rows.append({
            "task_id": cache.task_id,
            "supported": bool(successful),
            "deep_supported": any(
                len(item.active_rows) >= int(deep_active_rows) for item in successful
            ),
            "best_r2": max(item.fitted_r2 for item in candidates),
            "shuffled_best_r2": max(item.fitted_r2 for item in shuffled),
            "population_success_rate": sum(
                item.valid and item.fitted_r2 > float(minimum_r2) for item in candidates
            ) / max(len(candidates), 1),
            "valid_rate": sum(item.valid for item in candidates) / max(len(candidates), 1),
            "unique_expression_count": len({item.expression for item in candidates}),
            "successful_count": len(successful),
            "successful_deep_count": sum(
                len(item.active_rows) >= int(deep_active_rows) for item in successful
            ),
            "deterministic": all(
                left.choices == right
                for left, right in zip(candidates, repeated_choices)
            ) and torch.allclose(
                _endpoint, repeated_endpoint, atol=1.0e-6, rtol=1.0e-5,
            ),
            "repeat_endpoint_max_abs": float(
                (_endpoint - repeated_endpoint).abs().max()
            ),
        })
        if progress_path is not None:
            progress_path.write_text(json.dumps({
                "status": "running",
                "completed_tasks": len(rows),
                "total_tasks": len(caches),
                "elapsed_seconds": time.perf_counter() - started,
                "last_task": rows[-1],
            }, indent=2))
    task_count = max(len(rows), 1)
    successful_count = sum(row["successful_count"] for row in rows)
    deep_count = sum(row["successful_deep_count"] for row in rows)
    summary = {
        "task_count": len(rows),
        "task_support_rate": sum(row["supported"] for row in rows) / task_count,
        "deep_task_support_rate": sum(row["deep_supported"] for row in rows) / task_count,
        "successful_support_deep_fraction": deep_count / max(successful_count, 1),
        "population_success_rate": sum(row["population_success_rate"] for row in rows) / task_count,
        "mean_unique_expressions": sum(row["unique_expression_count"] for row in rows) / task_count,
        "valid_rate": sum(row["valid_rate"] for row in rows) / task_count,
        "mean_best_r2": sum(row["best_r2"] for row in rows) / task_count,
        "shuffled_mean_best_r2": sum(row["shuffled_best_r2"] for row in rows) / task_count,
        "condition_best_r2_gap": sum(
            row["best_r2"] - row["shuffled_best_r2"] for row in rows
        ) / task_count,
        "deterministic_rate": sum(row["deterministic"] for row in rows) / task_count,
        "tasks": rows,
    }
    if progress_path is not None:
        progress_path.write_text(json.dumps({
            "status": "complete",
            "elapsed_seconds": time.perf_counter() - started,
            **summary,
        }, indent=2))
    return summary


def train_rlfm_refinement(cfg: dict, *, profile_only: bool = False) -> dict:
    """Fit an ESS-controlled middle-temperature multi-basin reference stage."""
    from ..runner import _ensure_dataset, _load_or_build_caches, _resolve_device, evaluate
    from ...data.symbolicgpt_subset import load_symbolicgpt_subset_tasks

    local = copy.deepcopy(cfg)
    stage_cfg = local.setdefault("rlfm_stage", {})
    initial_path = Path(str(stage_cfg.get("initial_checkpoint", "")).strip())
    if not initial_path.exists():
        raise FileNotFoundError(f"RLFM refinement initial checkpoint not found: {initial_path}")
    payload = torch.load(initial_path, map_location="cpu", weights_only=False)
    graph = copy.deepcopy(
        stage_cfg.get("graph_override", payload.get("graph", local.get("graph", {})))
    )
    local["graph"] = graph
    seed = int(local.get("seed", 20260716))
    device = _resolve_device(local.get("runtime", {}).get("device", "auto"))
    data_root = _ensure_dataset(local.get("data", {}))
    tasks = load_symbolicgpt_subset_tasks(data_root, splits=("train",), rng=random.Random(seed))
    test_tasks = load_symbolicgpt_subset_tasks(data_root, splits=("test",), rng=random.Random(seed + 1))
    cache_root = Path(local.get("cache_root", "data/cache/graph_flow")) / str(
        stage_cfg.get("cache_tag", local.get("cache_tag", "semantic_preconditioned_rlfm"))
    )
    caches = _load_or_build_caches(
        tasks, "train", cache_root, local.get("reference", {}), graph, seed,
        limit=local.get("data", {}).get("train_limit"), allow_gt_bootstrap=bool(stage_cfg.get("expert_replay", True)),
    )
    test_caches = _load_or_build_caches(
        test_tasks, "test", cache_root, local.get("reference", {}), graph, seed + 10_000,
        limit=local.get("data", {}).get("test_limit"), allow_gt_bootstrap=False,
    )
    field = load_reference_checkpoint(initial_path, device)
    field.use_reachability_gate = bool(stage_cfg.get(
        "reachability_gate", field.use_reachability_gate,
    ))
    stages = int(stage_cfg.get("stages", stage_cfg.get("outer_stages", 2)))
    epochs = int(stage_cfg.get("epochs_per_stage", stage_cfg.get("epochs", 2)))
    out_root = Path(stage_cfg.get("results_root", "results/graph_flow/reference"))
    run_tag = str(stage_cfg.get("run_tag", "conditional_rlfm_refinement"))
    out = out_root / run_tag
    diagnostics = out / "diagnostics"
    diagnostics.mkdir(parents=True, exist_ok=True)
    (out / "resolved_config.json").write_text(json.dumps(local, indent=2))
    if profile_only:
        started = time.perf_counter()
        profile_task_limit = int(stage_cfg.get("profile_task_limit", 32))
        profile_caches = caches[: min(profile_task_limit, len(caches))]
        pairs, collection = _stage_pairs(
            field, profile_caches, local, device,
            seed=seed + 9001, stage_cfg=stage_cfg,
            progress_path=diagnostics / "profile_collection_progress.json",
        )
        coverage = audit_reference_coverage(
            field, profile_caches, graph, device,
            seed=seed + 19_001,
            particles=int(stage_cfg.get("coverage_particles", 16)),
            ode_steps=int(stage_cfg.get("on_policy_ode_steps", 4)),
            minimum_r2=float(stage_cfg.get("posterior_min_reward", 0.95)),
            deep_active_rows=int(stage_cfg.get("deep_active_rows", 8)),
            progress_path=diagnostics / "profile_coverage_progress.json",
        )
        elapsed = time.perf_counter() - started
        profile = {
            "status": "profile_only", "pair_count": len(pairs),
            "collection": collection, "coverage": coverage, "seconds": elapsed,
        }
        (diagnostics / "profile.json").write_text(json.dumps(profile, indent=2))
        return profile
    stage_curve = []
    local["algorithm"] = "middle_temperature_multibasin_reference"
    eval_cfg = copy.deepcopy(local)
    eval_cfg["graph"] = graph
    baseline_eval = evaluate(
        field, test_caches, field.cfg, eval_cfg, device, seed=seed + 20_000,
        progress_path=diagnostics / "baseline_eval_progress.json",
    )["summary"]
    coverage_limit = int(stage_cfg.get("coverage_task_limit", 32))
    coverage_caches = caches[: min(coverage_limit, len(caches))]
    baseline_coverage = audit_reference_coverage(
        field, coverage_caches, graph, device,
        seed=seed + 19_001,
        particles=int(stage_cfg.get("coverage_particles", 16)),
        ode_steps=int(stage_cfg.get("on_policy_ode_steps", 4)),
        minimum_r2=float(stage_cfg.get("posterior_min_reward", 0.95)),
        deep_active_rows=int(stage_cfg.get("deep_active_rows", 8)),
        progress_path=diagnostics / "baseline_coverage_progress.json",
    )
    training_started = time.perf_counter()
    for stage_index in range(stages):
        pairs, collection = _stage_pairs(
            field, caches, local, device,
            seed=seed + 9001 + stage_index,
            stage_cfg=stage_cfg,
            progress_path=diagnostics / f"stage_{stage_index + 1}_collection_progress.json",
        )
        if not pairs:
            stage_curve.append({"stage": stage_index, "promoted": False, "reason": "no_complete_pairs", "collection": collection})
            continue
        training_mode = str(stage_cfg.get("training_mode", "full_field"))
        snapshot = copy.deepcopy(field.state_dict())
        if training_mode == "residual_head":
            head = field.add_correction(
                kind=str(stage_cfg.get("correction_kind", "graph_message")),
                message_layers=int(stage_cfg.get("correction_message_layers", 2)),
            ).to(device)
            for parameter in field.parameters():
                parameter.requires_grad_(False)
            for parameter in head.parameters():
                parameter.requires_grad_(True)
            parameters = list(head.parameters())
            loss_fn = _correction_loss
        elif training_mode == "full_field":
            for parameter in field.parameters():
                parameter.requires_grad_(True)
            parameters = list(field.parameters())
            loss_fn = _absolute_reference_loss
        else:
            raise ValueError(f"unknown middle-temperature training mode: {training_mode!r}")
        optimizer = torch.optim.AdamW(
            parameters, lr=float(stage_cfg.get("lr", 1.0e-4)),
        )
        curve = []
        pair_batch_size = int(stage_cfg.get("pair_batch_size", 32))
        for epoch in range(epochs):
            order = list(range(len(pairs)))
            random.Random(seed + stage_index * 100 + epoch).shuffle(order)
            rows = []
            for begin in range(0, len(order), pair_batch_size):
                subset = [pairs[index] for index in order[begin:begin + pair_batch_size]]
                optimizer.zero_grad(set_to_none=True)
                loss, metrics = loss_fn(
                    field, subset, local, device,
                    seed=seed + stage_index * 100_000 + epoch * 1_000 + begin,
                )
                if loss is not None:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(parameters, float(stage_cfg.get("grad_clip", 1.0)))
                    optimizer.step()
                    rows.append({**metrics, "loss": float(loss.detach().cpu())})
            keys = sorted({key for row in rows for key in row})
            mean_row = {
                key: sum(float(row[key]) for row in rows if key in row) / max(sum(key in row for row in rows), 1)
                for key in keys
            }
            curve.append({"epoch": epoch + 1, "optimizer_steps": len(rows), **mean_row})
        candidate_eval = evaluate(
            field, test_caches, field.cfg, eval_cfg, device,
            seed=seed + 20_000,
            progress_path=diagnostics / f"stage_{stage_index + 1}_eval_progress.json",
        )["summary"]
        provisional_path = diagnostics / f"stage_{stage_index + 1}_candidate.pt"
        _write_reference_checkpoint(
            field, provisional_path, graph=graph, reference_path=initial_path,
            cfg=local, stage_index=len(field.corrections),
        )
        candidate_coverage = audit_reference_coverage(
            field, coverage_caches, graph, device,
            seed=seed + 19_001,
            particles=int(stage_cfg.get("coverage_particles", 16)),
            ode_steps=int(stage_cfg.get("on_policy_ode_steps", 4)),
            minimum_r2=float(stage_cfg.get("posterior_min_reward", 0.95)),
            deep_active_rows=int(stage_cfg.get("deep_active_rows", 8)),
            progress_path=diagnostics / f"stage_{stage_index + 1}_coverage_progress.json",
        )
        success_gain = float(candidate_eval["learned_task_success_rate"]) - float(
            baseline_eval["learned_task_success_rate"]
        )
        mean_gain = float(candidate_eval["learned_best_r2_mean"]) - float(
            baseline_eval["learned_best_r2_mean"]
        )
        baseline_gap = float(baseline_eval["learned_task_success_rate"]) - float(
            baseline_eval["shuffled_task_success_rate"]
        )
        candidate_gap = float(candidate_eval["learned_task_success_rate"]) - float(
            candidate_eval["shuffled_task_success_rate"]
        )
        tolerance = float(stage_cfg.get("condition_gap_tolerance", 0.02))
        valid_tolerance = float(stage_cfg.get("valid_rate_tolerance", 0.02))
        constant_tolerance = float(stage_cfg.get("constant_rate_tolerance", 0.02))
        validity_preserved = float(candidate_eval["valid_rate"]) >= float(
            baseline_eval["valid_rate"]
        ) - valid_tolerance
        constants_preserved = float(candidate_eval["constant_rate"]) <= float(
            baseline_eval["constant_rate"]
        ) + constant_tolerance
        coverage_passed = bool(
            candidate_coverage["task_support_rate"]
            >= float(stage_cfg.get("coverage_gate_support_rate", 0.70))
            and candidate_coverage["successful_support_deep_fraction"]
            >= float(stage_cfg.get("coverage_gate_deep_fraction", 0.25))
            and candidate_coverage["mean_unique_expressions"]
            >= float(stage_cfg.get("coverage_gate_unique_expressions", 8.0))
            and candidate_coverage["condition_best_r2_gap"]
            >= float(stage_cfg.get("coverage_gate_condition_gap", 0.10))
            and candidate_coverage["deterministic_rate"]
            >= float(stage_cfg.get("coverage_gate_deterministic_rate", 1.0))
        )
        promoted = bool(
            (success_gain > 0.0 or (success_gain >= 0.0 and mean_gain > 0.0))
            and candidate_gap >= baseline_gap - tolerance
            and validity_preserved
            and constants_preserved
            and float(candidate_eval["inactive_fr_drift_ratio_mean"])
            <= float(stage_cfg.get("coverage_gate_inactive_drift", 0.02))
            and coverage_passed
        )
        if not promoted:
            if training_mode == "residual_head":
                field.corrections = nn.ModuleList(list(field.corrections)[:-1])
            field.load_state_dict(snapshot)
        stage_curve.append({
            "stage": stage_index + 1, "promoted": promoted, "collection": collection,
            "training_mode": training_mode,
            "training": curve, "correction_count": len(field.corrections),
            "baseline": baseline_eval, "candidate": candidate_eval,
            "baseline_coverage": baseline_coverage,
            "candidate_coverage": candidate_coverage,
            "coverage_passed": coverage_passed,
            "success_gain": success_gain, "mean_best_r2_gain": mean_gain,
            "condition_success_gap_before": baseline_gap,
            "condition_success_gap_after": candidate_gap,
            "validity_preserved": validity_preserved,
            "constants_preserved": constants_preserved,
            "inactive_drift_passed": bool(
                float(candidate_eval["inactive_fr_drift_ratio_mean"])
                <= float(stage_cfg.get("coverage_gate_inactive_drift", 0.02))
            ),
        })
        if promoted:
            baseline_eval = candidate_eval
            baseline_coverage = candidate_coverage
        field.freeze()
    checkpoint_path = out / "conditional_residual_flow.pt"
    _write_reference_checkpoint(field, checkpoint_path, graph=graph, reference_path=initial_path, cfg=local, stage_index=len(field.corrections))
    (diagnostics / "stage_curve.json").write_text(json.dumps(stage_curve, indent=2))
    summary = {
        "status": "complete", "algorithm": "middle_temperature_multibasin_reference",
        "checkpoint": str(checkpoint_path), "stages": len(field.corrections),
        "training_seconds": time.perf_counter() - training_started,
        "gt_inference": False, "reference_checkpoint": str(initial_path),
        "evaluation": baseline_eval,
        "coverage": baseline_coverage,
        "stage_curve": stage_curve,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


@torch.no_grad()
def rollout_task_population(
    model: ConditionalReferenceField,
    cache,
    spec,
    source: torch.Tensor,
    device: torch.device | str,
    *,
    steps: int,
    evaluation_cache=None,
    coefficient_steps: int = 12,
):
    """Roll out one condition and optionally score its graphs on another task.

    The separate evaluation cache is used only by condition-shuffle diagnostics;
    it never changes the field input or the decoded complete DAG.
    """
    endpoint = rollout_task_endpoint(model, cache, spec, source, device, steps=steps)
    scored = cache if evaluation_cache is None else evaluation_cache
    candidates = [
        evaluate_candidate(
            decode_graph(GraphState(spec, endpoint[index])), spec, scored.x, scored.y,
            coefficient_steps=int(coefficient_steps),
        )
        for index in range(len(source))
    ]
    return candidates, endpoint


@torch.no_grad()
def rollout_task_endpoint(
    model: ConditionalReferenceField,
    cache,
    spec,
    source: torch.Tensor,
    device: torch.device | str,
    *,
    steps: int,
):
    """Roll out probabilities only, without hard execution or coefficient fitting."""
    batch = pack_graphs([spec] * len(source), device=device)
    sphere = probability_to_sphere(batch, source.flatten().to(device))
    context = GraphTaskContext.from_tasks(
        [cache.x] * len(source), [cache.y] * len(source), probe_count=model.cfg.probe_count,
    ).to(device)
    context = model.encode_task_context(context)
    for step in range(int(steps)):
        sphere = sphere_rk2_step(
            batch,
            sphere,
            lambda state, tt: model.forward_sphere(batch, state, context, tt),
            step / max(int(steps), 1),
            1.0 / max(int(steps), 1),
        )
    return sphere_to_probability(batch, sphere).reshape(
        len(source), spec.num_edges,
    ).cpu()
