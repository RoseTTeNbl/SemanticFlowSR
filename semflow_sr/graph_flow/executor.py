"""Soft graph execution, reachability, and sparse hard decoding."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..sr.ast import Expr
from ..sr.ops import get_op
from .spec import GraphBatch, GraphSpec, GraphState, segment_sum


@dataclass(frozen=True)
class SoftGraphOutput:
    node_values: torch.Tensor  # [probe, packed_node]
    root_values: torch.Tensor  # [probe, graph]
    row_arguments: torch.Tensor  # [probe, packed_row]


@dataclass(frozen=True)
class DecodedGraph:
    expression: Expr
    choices: tuple[int, ...]
    active_rows: tuple[int, ...]
    active_nodes: tuple[int, ...]
    root_node: int
    variable_dependent: bool


def execute_soft_graph(
    batch: GraphBatch,
    edge_prob: torch.Tensor,
    probe_x: torch.Tensor,
    variable_mask: torch.Tensor,
    *,
    probability_threshold: float = 0.0,
) -> SoftGraphOutput:
    """Execute a packed batch.

    `probe_x` is `[graph, probe, max_vars]`; `variable_mask` is
    `[graph, max_vars]`.  Graph-local variable counts still determine topology.
    """
    device = edge_prob.device
    dtype = edge_prob.dtype
    threshold = max(float(probability_threshold), 0.0)
    if threshold > 0.0:
        retained = edge_prob >= threshold
        row_has_retained = segment_sum(
            retained.to(edge_prob.dtype), batch.edge_row, batch.num_rows,
        ) > 0
        if not bool(row_has_retained.all()):
            row_max = torch.full(
                (batch.num_rows,), -torch.inf,
                dtype=edge_prob.dtype, device=edge_prob.device,
            )
            row_max.scatter_reduce_(
                0, batch.edge_row, edge_prob, reduce="amax", include_self=True,
            )
            retained = retained | (edge_prob == row_max[batch.edge_row])
        semantic_prob = torch.where(
            retained, edge_prob, torch.zeros_like(edge_prob),
        )
        semantic_prob = semantic_prob / segment_sum(
            semantic_prob, batch.edge_row, batch.num_rows,
        ).clamp_min(1.0e-12)[batch.edge_row]
    else:
        semantic_prob = edge_prob
    probe_x = probe_x.to(device=device, dtype=dtype)
    variable_mask = variable_mask.to(device=device)
    probes = int(probe_x.shape[1])
    node_values = torch.zeros((probes, batch.num_nodes), device=device, dtype=dtype)
    for graph_id, spec in enumerate(batch.specs):
        start = int(batch.graph_node_ptr[graph_id])
        node_values[:, start:start + spec.num_vars] = probe_x[graph_id, :, :spec.num_vars]
        node_values[:, start + spec.num_vars] = 1.0
        node_values[:, start + spec.num_vars + 1] = -1.0
        if spec.num_coefficients:
            coeff_begin = start + spec.coefficient_start
            coeff_end = coeff_begin + spec.num_coefficients
            node_values[:, coeff_begin:coeff_end] = spec.coefficient_defaults.to(
                device=device, dtype=dtype,
            ).unsqueeze(0)

    row_arguments = torch.zeros((probes, batch.num_rows), device=device, dtype=dtype)
    for layer in range(batch.num_layers):
        layer_rows = torch.nonzero((batch.row_layer == layer) & ~batch.row_is_root, as_tuple=False).flatten()
        if layer_rows.numel() == 0:
            continue
        edge_mask = (batch.row_layer[batch.edge_row] == layer) & ~batch.row_is_root[batch.edge_row]
        edges = torch.nonzero(edge_mask, as_tuple=False).flatten()
        contrib = node_values[:, batch.edge_src[edges]] * semantic_prob[edges].unsqueeze(0)
        args = segment_sum(
            contrib.transpose(0, 1), batch.edge_row[edges], batch.num_rows,
        ).transpose(0, 1)
        row_arguments[:, layer_rows] = args[:, layer_rows]
        targets = torch.nonzero(batch.node_layer == layer, as_tuple=False).flatten()
        for primitive in torch.unique(batch.node_primitive[targets]).tolist():
            primitive_targets = targets[batch.node_primitive[targets] == int(primitive)]
            rows = batch.node_arg_rows[primitive_targets]
            first = row_arguments[:, rows[:, 0]]
            if int(primitive) == -2:
                value = first
            else:
                op = get_op(int(primitive))
                operands = [first]
                if op.arity == 2:
                    operands.append(row_arguments[:, rows[:, 1]])
                value = op.fn(*operands)
            node_values[:, primitive_targets] = torch.nan_to_num(
                value, nan=0.0, posinf=1.0e6, neginf=-1.0e6,
            ).clamp(-1.0e6, 1.0e6)

    root_edges = torch.nonzero(batch.row_is_root[batch.edge_row], as_tuple=False).flatten()
    root_contrib = node_values[:, batch.edge_src[root_edges]] * semantic_prob[root_edges].unsqueeze(0)
    root_values = segment_sum(
        root_contrib.transpose(0, 1), batch.edge_graph[root_edges], batch.num_graphs,
    ).transpose(0, 1)
    return SoftGraphOutput(node_values=node_values, root_values=root_values, row_arguments=row_arguments)


def execute_hard_choice_batch(
    spec: GraphSpec,
    choices: torch.Tensor,
    x: torch.Tensor,
    coefficient_values: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute K complete graph choices together and return [K, point]."""
    choices = torch.as_tensor(choices, dtype=torch.long, device=x.device)
    x = torch.as_tensor(x).float()
    if choices.ndim != 2 or tuple(choices.shape[1:]) != (spec.num_rows,):
        raise ValueError("hard choice batch must be [sample, spec.num_rows]")
    sample_count = int(choices.shape[0])
    point_count = int(x.shape[0])
    values = torch.zeros(
        (sample_count, point_count, spec.num_nodes), dtype=x.dtype, device=x.device,
    )
    values[:, :, :spec.num_vars] = x[:, :spec.num_vars].unsqueeze(0)
    values[:, :, spec.num_vars] = 1.0
    values[:, :, spec.num_vars + 1] = -1.0
    if spec.num_coefficients:
        coefficient = (
            spec.coefficient_defaults.to(x).unsqueeze(0).expand(sample_count, -1)
            if coefficient_values is None
            else torch.as_tensor(coefficient_values, dtype=x.dtype, device=x.device)
        )
        if coefficient.ndim == 1:
            coefficient = coefficient.unsqueeze(0).expand(sample_count, -1)
        if tuple(coefficient.shape) != (sample_count, spec.num_coefficients):
            raise ValueError("coefficient values must be [sample, spec.num_coefficients]")
        values[:, :, spec.coefficient_start:spec.base_count] = coefficient.unsqueeze(1)

    for layer in range(spec.num_layers):
        targets = torch.nonzero(spec.node_layer == layer, as_tuple=False).flatten().to(x.device)
        if targets.numel() == 0:
            continue
        primitives = spec.node_primitive[targets.cpu()].to(x.device)
        for primitive in torch.unique(primitives).tolist():
            selected_targets = targets[primitives == int(primitive)]
            rows = spec.node_arg_rows[selected_targets.cpu()].to(x.device)
            first = _hard_row_argument(spec, choices, values, rows[:, 0])
            if int(primitive) == -2:
                output = first
            else:
                op = get_op(int(primitive))
                operands = [first]
                if op.arity == 2:
                    operands.append(_hard_row_argument(spec, choices, values, rows[:, 1]))
                output = op.fn(*operands)
            values[:, :, selected_targets] = torch.nan_to_num(
                output, nan=0.0, posinf=1.0e6, neginf=-1.0e6,
            ).clamp(-1.0e6, 1.0e6)

    root_begin = int(spec.row_ptr[spec.root_row])
    root_choice = choices[:, spec.root_row]
    root_node = spec.edge_src[root_begin + root_choice.cpu()].to(x.device)
    return torch.gather(
        values, 2, root_node[:, None, None].expand(sample_count, point_count, 1),
    ).squeeze(2)


def _hard_row_argument(spec, choices, values, rows):
    rows = rows.long()
    begins = spec.row_ptr[rows.cpu()].to(choices.device)
    edge = begins.unsqueeze(0) + choices[:, rows]
    source = spec.edge_src[edge.cpu()].to(values.device)
    return torch.gather(
        values, 2, source.unsqueeze(1).expand(-1, values.shape[1], -1),
    )


def soft_reachability(batch: GraphBatch, edge_prob: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    root_edges = torch.nonzero(batch.row_is_root[batch.edge_row], as_tuple=False).flatten()
    node_reach = segment_sum(
        edge_prob[root_edges], batch.edge_src[root_edges], batch.num_nodes,
    )
    row_reach = torch.zeros(batch.num_rows, dtype=edge_prob.dtype, device=edge_prob.device)
    row_reach[batch.root_rows] = 1.0
    for layer in range(batch.num_layers - 1, -1, -1):
        nodes = torch.nonzero(batch.node_layer == layer, as_tuple=False).flatten()
        if nodes.numel() == 0:
            continue
        rows = batch.node_arg_rows[nodes].flatten()
        rows = rows[rows >= 0]
        row_reach[rows] = node_reach[batch.row_target[rows]]
        edge_mask = (batch.row_layer[batch.edge_row] == layer) & ~batch.row_is_root[batch.edge_row]
        edges = torch.nonzero(edge_mask, as_tuple=False).flatten()
        node_reach = node_reach + segment_sum(
            row_reach[batch.edge_row[edges]] * edge_prob[edges],
            batch.edge_src[edges], batch.num_nodes,
        )
    return node_reach.clamp(0.0, 1.0), row_reach.clamp(0.0, 1.0)


def decode_graph(state: GraphState) -> DecodedGraph:
    state = state.normalized()
    spec = state.spec
    choices = []
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        choices.append(int(torch.argmax(state.edge_prob[begin:end]).item()))
    return decode_choices(spec, choices)


def decode_choices(
    spec: GraphSpec,
    choices: tuple[int, ...] | list[int],
    *,
    root_node: int | None = None,
    include_root_row: bool = True,
) -> DecodedGraph:
    if len(choices) != spec.num_rows:
        raise ValueError("hard choice count does not match graph rows")
    if root_node is None:
        root_begin = int(spec.row_ptr[spec.root_row])
        root_node = int(spec.edge_src[root_begin + choices[spec.root_row]])
    active_rows: set[int] = {spec.root_row} if include_root_row else set()
    active_nodes: set[int] = set()
    cache: dict[int, Expr] = {}

    def build(node: int) -> Expr:
        if node in cache:
            return cache[node]
        if node < spec.num_vars:
            out = Expr.var(node)
        elif node == spec.num_vars:
            out = Expr.const(1.0)
        elif node == spec.num_vars + 1:
            out = Expr.const(-1.0)
        elif spec.coefficient_start <= node < spec.base_count:
            index = node - spec.coefficient_start
            out = Expr.coeff(index, float(spec.coefficient_defaults[index]))
        else:
            active_nodes.add(node)
            primitive = int(spec.node_primitive[node])
            rows = spec.node_arg_rows[node]
            children = []
            for row in rows.tolist():
                if row < 0:
                    continue
                active_rows.add(int(row))
                begin = int(spec.row_ptr[row])
                src = int(spec.edge_src[begin + choices[row]])
                children.append(build(src))
            out = children[0] if primitive == -2 else Expr.op(primitive, tuple(children))
        cache[node] = out
        return out

    expression = build(root_node)
    return DecodedGraph(
        expression=expression,
        choices=tuple(int(v) for v in choices),
        active_rows=tuple(sorted(active_rows)),
        active_nodes=tuple(sorted(active_nodes)),
        root_node=root_node,
        variable_dependent=_depends_on_variable(expression),
    )


def state_from_choices(spec: GraphSpec, choices: tuple[int, ...] | list[int], *, epsilon: float = 0.0) -> GraphState:
    values = torch.empty(spec.num_edges, dtype=torch.float32)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        size = end - begin
        values[begin:end] = float(epsilon) / float(size)
        values[begin + int(choices[row])] += 1.0 - float(epsilon)
    return GraphState(spec, values).normalized()


def _depends_on_variable(expr: Expr) -> bool:
    if expr.kind == "var":
        return True
    return any(_depends_on_variable(child) for child in expr.children)
