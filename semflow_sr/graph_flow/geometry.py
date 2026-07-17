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
