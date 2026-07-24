"""Fisher geometry for packed categorical edge rows."""
from __future__ import annotations

import torch

from .spec import GraphBatch, segment_normalize, segment_sum


def probability_to_sphere(batch: GraphBatch, edge_prob: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    """Map each categorical row to the positive unit sphere by sqrt(p)."""
    return segment_normalize(edge_prob, batch.edge_row, batch.num_rows, eps).sqrt()


def sphere_to_probability(batch: GraphBatch, sphere: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    return segment_normalize(sphere.square(), batch.edge_row, batch.num_rows, eps)


def project_sphere_tangent(
    batch: GraphBatch,
    sphere: torch.Tensor,
    ambient: torch.Tensor,
    row_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Orthogonally remove every product-sphere radial component."""
    radial = segment_sum(sphere * ambient, batch.edge_row, batch.num_rows)
    tangent = ambient - sphere * radial[batch.edge_row]
    if row_gate is not None:
        tangent = tangent * row_gate[batch.edge_row]
    return tangent


def replicator_sphere_velocity(
    batch: GraphBatch,
    sphere: torch.Tensor,
    score: torch.Tensor,
) -> torch.Tensor:
    """Fisher/Shahshahani replicator velocity in sqrt-probability coordinates.

    If ``q=sphere**2`` and ``a`` is a row score, this returns

    ``dot(q) = q * (a - E_q[a])``

    expressed as ``dot(sphere)``.  It is exactly tangent to every positive
    product-sphere row and gives linear log-odds growth for a fixed score.
    """
    value = torch.as_tensor(sphere)
    raw = torch.as_tensor(score, dtype=value.dtype, device=value.device).flatten()
    if int(value.numel()) != batch.num_edges or int(raw.numel()) != batch.num_edges:
        raise ValueError("sphere and score must contain one value per edge")
    probability = value.square()
    mean = segment_sum(probability * raw, batch.edge_row, batch.num_rows)
    return 0.5 * value * (raw - mean[batch.edge_row])


def replicator_step(
    batch: GraphBatch,
    sphere: torch.Tensor,
    score: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """Exact frozen-score exponential step for categorical replicator flow."""
    value = torch.as_tensor(sphere)
    raw = torch.as_tensor(score, dtype=value.dtype, device=value.device).flatten()
    logits = value.square().clamp_min(1.0e-30).log() + float(dt) * raw
    probability = torch.zeros_like(logits)
    for row in range(batch.num_rows):
        begin, end = int(batch.row_ptr[row]), int(batch.row_ptr[row + 1])
        probability[begin:end] = torch.softmax(logits[begin:end], dim=0)
    return probability.clamp_min(1.0e-30).sqrt()


def sphere_log_map(
    batch: GraphBatch,
    sphere: torch.Tensor,
    endpoint: torch.Tensor,
    eps: float = 1.0e-7,
) -> torch.Tensor:
    """Product-sphere logarithmic map Log_s(endpoint)."""
    dot = segment_sum(sphere * endpoint, batch.edge_row, batch.num_rows).clamp(-1.0 + eps, 1.0 - eps)
    angle = torch.acos(dot)
    direction = endpoint - sphere * dot[batch.edge_row]
    scale = angle / torch.sin(angle).clamp_min(eps)
    return project_sphere_tangent(batch, sphere, direction * scale[batch.edge_row])


def sphere_bridge(
    batch: GraphBatch,
    p0: torch.Tensor,
    p1: torch.Tensor,
    t: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Great-circle bridge and velocity on the product of positive spheres."""
    s0 = probability_to_sphere(batch, p0)
    s1 = probability_to_sphere(batch, p1)
    dot = segment_sum(s0 * s1, batch.edge_row, batch.num_rows).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega).clamp_min(1.0e-7)
    tt = torch.as_tensor(t, dtype=s0.dtype, device=s0.device).flatten()
    if int(tt.numel()) == 1:
        row_time = tt
    elif int(tt.numel()) == batch.num_graphs:
        row_time = tt[batch.row_graph]
    else:
        raise ValueError("bridge time must be scalar or contain one value per graph")
    a = torch.sin((1.0 - row_time) * omega) / sin_omega
    b = torch.sin(row_time * omega) / sin_omega
    da = -omega * torch.cos((1.0 - row_time) * omega) / sin_omega
    db = omega * torch.cos(row_time * omega) / sin_omega
    sphere = a[batch.edge_row] * s0 + b[batch.edge_row] * s1
    velocity = da[batch.edge_row] * s0 + db[batch.edge_row] * s1
    return sphere, project_sphere_tangent(batch, sphere, velocity)


def causal_row_progress(
    batch: GraphBatch,
    active_rows: torch.Tensor,
    t: float | torch.Tensor,
    *,
    order: str = "bottom_up",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return causal row progress, time derivative, and current frontier.

    ``bottom_up`` constructs local node semantics from low to high layers and
    activates the root last. ``bidirectional`` starts root intent and the
    lowest active input layer together, then adds intermediate layers bottom
    up. ``top_down`` is retained for controlled historical comparison. Starts
    are staggered over the first half of generation, but every started row
    keeps moving until the endpoint.
    """
    active = torch.as_tensor(
        active_rows, device=batch.row_layer.device, dtype=torch.bool,
    )
    if active.ndim != 1 or int(active.numel()) != batch.num_rows:
        raise ValueError("active_rows must contain one flag per packed row")
    tt = torch.as_tensor(
        t, dtype=torch.float32, device=batch.row_layer.device,
    ).flatten()
    if int(tt.numel()) == 1:
        graph_time = tt.expand(batch.num_graphs)
    elif int(tt.numel()) == batch.num_graphs:
        graph_time = tt
    else:
        raise ValueError("causal bridge time must be scalar or one value per graph")

    stage = torch.full(
        (batch.num_rows,), -1, dtype=torch.long, device=batch.row_layer.device,
    )
    stage_count = torch.ones(
        batch.num_graphs, dtype=torch.long, device=batch.row_layer.device,
    )
    if order not in {"bottom_up", "top_down", "bidirectional"}:
        raise ValueError(f"unknown causal row order: {order!r}")
    for graph in range(batch.num_graphs):
        root = int(batch.root_rows[graph])
        graph_rows = (batch.row_graph == graph) & active & ~batch.row_is_root
        layers = sorted(
            {int(value) for value in batch.row_layer[graph_rows].tolist()},
            reverse=(order == "top_down"),
        )
        layer_start = 1 if order == "top_down" else 0
        for offset, layer in enumerate(layers, start=layer_start):
            stage[graph_rows & (batch.row_layer == layer)] = offset
        if bool(active[root]):
            stage[root] = (
                len(layers) if order == "bottom_up" else 0
            )
        stage_count[graph] = 1 + len(layers)

    row_time = graph_time[batch.row_graph].clamp(0.0, 1.0)
    last_stage = (stage_count[batch.row_graph] - 1).clamp_min(1).to(row_time.dtype)
    onset = 0.5 * stage.clamp_min(0).to(row_time.dtype) / last_stage
    duration = (1.0 - onset).clamp_min(1.0e-6)
    local = (row_time - onset) / duration
    progress = local.clamp(0.0, 1.0)
    moving = active & (row_time >= onset) & (row_time < 1.0)
    derivative = torch.where(moving, duration.reciprocal(), torch.zeros_like(row_time))
    progress = torch.where(active, progress, torch.zeros_like(progress))
    return progress, derivative, moving


def causal_sphere_bridge(
    batch: GraphBatch,
    p0: torch.Tensor,
    p1: torch.Tensor,
    active_rows: torch.Tensor,
    t: float | torch.Tensor,
    *,
    order: str = "bottom_up",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Causally ordered complete-route bridge on the product Fisher sphere.

    The returned velocity is the analytic derivative with respect to the
    global generation time.  Inactive and not-yet-active rows have exactly
    zero target velocity; ``frontier`` marks the rows moving at this time.
    """
    s0 = probability_to_sphere(batch, p0)
    s1 = probability_to_sphere(batch, p1)
    progress, progress_dt, frontier = causal_row_progress(
        batch, active_rows, t, order=order,
    )
    raw_dot = segment_sum(s0 * s1, batch.edge_row, batch.num_rows).clamp(-1.0, 1.0)
    omega = torch.acos(raw_dot.clamp(-1.0 + 1.0e-7, 1.0 - 1.0e-7))
    sin_omega = torch.sin(omega).clamp_min(1.0e-7)
    a = torch.sin((1.0 - progress) * omega) / sin_omega
    b = torch.sin(progress * omega) / sin_omega
    da = -omega * torch.cos((1.0 - progress) * omega) / sin_omega
    db = omega * torch.cos(progress * omega) / sin_omega
    sphere = a[batch.edge_row] * s0 + b[batch.edge_row] * s1
    velocity = (
        da[batch.edge_row] * s0 + db[batch.edge_row] * s1
    ) * progress_dt[batch.edge_row]

    unchanged = raw_dot > 1.0 - 1.0e-7
    sphere = torch.where(unchanged[batch.edge_row], s0, sphere)
    velocity = torch.where(
        frontier[batch.edge_row] & ~unchanged[batch.edge_row],
        velocity,
        torch.zeros_like(velocity),
    )
    velocity = project_sphere_tangent(batch, sphere, velocity)
    return sphere, velocity, frontier, progress


def sphere_rk2_step(batch: GraphBatch, sphere: torch.Tensor, velocity_fn, t: float, dt: float) -> torch.Tensor:
    """Second-order retraction integrator on each positive sphere row."""
    def retract(value: torch.Tensor) -> torch.Tensor:
        positive = value.clamp_min(1.0e-8)
        norm = segment_sum(positive.square(), batch.edge_row, batch.num_rows).clamp_min(1.0e-12).sqrt()
        return positive / norm[batch.edge_row]

    k1 = velocity_fn(sphere, float(t))
    middle = retract(sphere + 0.5 * float(dt) * k1)
    k2 = velocity_fn(middle, float(t) + 0.5 * float(dt))
    return retract(sphere + float(dt) * k2)


def fisher_distance_sq(batch: GraphBatch, p: torch.Tensor, q: torch.Tensor, row_mask=None) -> torch.Tensor:
    p = segment_normalize(p, batch.edge_row, batch.num_rows)
    q = segment_normalize(q, batch.edge_row, batch.num_rows)
    affinity = segment_sum((p * q).sqrt(), batch.edge_row, batch.num_rows).clamp(-1.0, 1.0)
    distance = (2.0 * torch.acos(affinity)).square()
    if row_mask is not None:
        distance = distance * row_mask.to(distance.dtype)
    return distance
