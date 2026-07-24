"""One task-local semantic coordinate shared by targets and support atoms.

The semantic chart is deliberately task-local: both observations and every
complete DAG are evaluated on the same selected rows of ``X_D``.  Holding the
metric instance inside this object prevents a support bank from silently using
a different projection, normalization convention, or probe subset than the
observed target.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TaskSemanticCoordinate:
    """Frozen coordinate contract for one task and one semantic metric."""

    metric: object
    x: torch.Tensor
    target: torch.Tensor

    @classmethod
    @torch.no_grad()
    def from_observations(cls, metric, x, y, *, device) -> "TaskSemanticCoordinate":
        inputs = torch.as_tensor(x, dtype=torch.float32, device=device)
        values = torch.as_tensor(y, dtype=torch.float32, device=device).flatten()
        if inputs.ndim != 2 or int(inputs.shape[0]) != int(values.numel()):
            raise ValueError("semantic coordinate requires X [points, variables] and y [points]")
        target = metric(inputs.unsqueeze(0), values.unsqueeze(0))[0]
        return cls(metric=metric, x=inputs, target=target)

    @torch.no_grad()
    def embed(self, curves: torch.Tensor) -> torch.Tensor:
        value = torch.as_tensor(curves, dtype=self.x.dtype, device=self.x.device)
        if value.ndim == 1:
            value = value.unsqueeze(0)
        if value.ndim != 2 or int(value.shape[1]) != int(self.x.shape[0]):
            raise ValueError("semantic curves must have shape [expression, coordinate points]")
        return self.metric(self.x.unsqueeze(0).expand(len(value), -1, -1), value)


def task_semantic_coordinate(cache, spec, metric, *, device) -> TaskSemanticCoordinate:
    """Construct the sole chart used for a cached task.

    Projective encoders retain their configured probe count.  Set encoders do
    not expose one and therefore use all observed rows.  The same selected
    rows are then bound into both the target and every support embedding.
    """
    configured_count = getattr(getattr(metric, "cfg", None), "probe_count", None)
    count = len(cache.x) if configured_count is None else int(configured_count)
    if count <= 0 or len(cache.x) < count:
        raise ValueError(f"task {cache.task_id} has fewer than {count} semantic observations")
    return TaskSemanticCoordinate.from_observations(
        metric,
        cache.x[:count, :spec.num_vars],
        cache.y[:count],
        device=device,
    )


__all__ = ["TaskSemanticCoordinate", "task_semantic_coordinate"]
