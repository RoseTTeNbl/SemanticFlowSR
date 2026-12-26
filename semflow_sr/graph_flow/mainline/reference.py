"""Strong conditional reference field and legacy-checkpoint promotion support."""
from __future__ import annotations

import hashlib
import copy
from pathlib import Path

import torch
from torch import nn

from ..data import evaluate_candidate
from ..executor import GraphState, decode_graph, soft_reachability
from ..geometry import (
    probability_to_sphere,
    project_sphere_tangent,
    replicator_sphere_velocity,
    sphere_rk2_step,
    sphere_to_probability,
)
from ..model import GraphTaskContext, GraphVelocity, GraphVelocityConfig
from ..spec import GraphBatch, pack_graphs, segment_sum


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
        reference_cfg.get("results_root", "runs/slfm")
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


def train_reference(cfg: dict, *, profile_only: bool = False) -> dict:
    """Train the retained GT-conditional Fisher reference."""
    algorithm = str(
        cfg.get("reference_stage", {}).get("algorithm", "gt_bridge")
    )
    if algorithm in {"gt_bridge", "robust_endpoint_bridge"}:
        return train_gt_reference(cfg, profile_only=profile_only)
    raise ValueError(f"unknown reference algorithm: {algorithm!r}")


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
