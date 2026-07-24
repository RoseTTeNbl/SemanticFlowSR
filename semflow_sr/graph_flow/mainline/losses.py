"""Small shared losses retained by reference and semantic-image training."""
from __future__ import annotations

import torch

from ..spec import segment_sum


def complete_bridge_residual_loss(
    batch,
    prediction: torch.Tensor,
    target: torch.Tensor,
    active_rows: torch.Tensor,
    *,
    inactive_weight: float = 0.05,
):
    row_error = segment_sum(
        4.0 * (prediction - target).square(), batch.edge_row, batch.num_rows,
    )
    active = torch.as_tensor(active_rows, device=row_error.device, dtype=torch.bool)
    inactive = ~active
    active_sum = segment_sum(row_error * active, batch.row_graph, batch.num_graphs)
    active_count = segment_sum(active.to(row_error.dtype), batch.row_graph, batch.num_graphs)
    inactive_sum = segment_sum(row_error * inactive, batch.row_graph, batch.num_graphs)
    inactive_count = segment_sum(inactive.to(row_error.dtype), batch.row_graph, batch.num_graphs)
    active_loss = active_sum / active_count.clamp_min(1.0)
    inactive_loss = inactive_sum / inactive_count.clamp_min(1.0)
    loss = (active_loss + float(inactive_weight) * inactive_loss).mean()
    return loss, {
        "loss": float(loss.detach().cpu()),
        "active_loss": float(active_loss.mean().detach().cpu()),
        "inactive_loss": float(inactive_loss.mean().detach().cpu()),
    }
