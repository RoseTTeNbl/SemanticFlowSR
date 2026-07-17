"""Packed product-simplex graph specification.

Each argument row is one categorical simplex over legal source nodes. The
root row selects exactly one node from the final symbolic layer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch

from ..sr.ops import NAME_TO_ID, get_op


DEFAULT_PRIMITIVES = (
    "identity",
    "add",
    "sub",
    "mul",
    "protected_div",
    "sin",
    "cos",
    "square",
    "cube",
    "exp",
    "protected_log",
    "protected_sqrt",
)

UNIVERSAL_PRIMITIVE_ORDER = DEFAULT_PRIMITIVES + (
    "tanh",
    "protected_asin",
    "protected_acos",
)

_FULL_WIDTH_EARLY = {
    "identity": 4, "add": 3, "sub": 3, "mul": 4,
    "protected_div": 2, "square": 6, "cube": 2,
    "sin": 2, "cos": 2, "protected_sqrt": 2, "exp": 2,
    "protected_log": 1, "tanh": 1, "protected_asin": 1,
    "protected_acos": 1,
}
_FULL_WIDTH_MIDDLE = {
    "identity": 4, "add": 2, "sub": 2, "mul": 3,
    "protected_div": 2, "square": 2,
}
_FULL_WIDTH_LATE = {
    "identity": 2, "add": 1, "sub": 1, "mul": 2,
    "protected_div": 2, "square": 1,
}


def primitive_arity(name: str) -> int:
    return 1 if str(name) == "identity" else int(get_op(NAME_TO_ID[str(name)]).arity)


@dataclass(frozen=True)
class GraphSpec:
    num_vars: int
    num_layers: int
    num_coefficients: int
    primitives: tuple[str, ...]
    budget: str
    node_type: torch.Tensor
    node_layer: torch.Tensor
    node_primitive: torch.Tensor
    edge_src: torch.Tensor
    edge_row: torch.Tensor
    row_ptr: torch.Tensor
    row_target: torch.Tensor
    row_slot: torch.Tensor
    row_layer: torch.Tensor
    row_is_root: torch.Tensor
    node_arg_rows: torch.Tensor
    root_row: int
    graph_signature: str
    coefficient_defaults: torch.Tensor

    @property
    def num_nodes(self) -> int:
        return int(self.node_type.numel())

    @property
    def num_rows(self) -> int:
        return int(self.row_target.numel())

    @property
    def num_edges(self) -> int:
        return int(self.edge_src.numel())

    @property
    def base_count(self) -> int:
        return int(self.num_vars) + 2 + int(self.num_coefficients)

    @property
    def coefficient_start(self) -> int:
        return int(self.num_vars) + 2

    @property
    def nodes_per_layer(self) -> int:
        return max((int(self.layer_nodes(layer).numel()) for layer in range(self.num_layers)), default=0)

    def layer_nodes(self, layer: int) -> torch.Tensor:
        return torch.nonzero(self.node_layer == int(layer), as_tuple=False).flatten()

    def to(self, device: torch.device | str) -> "GraphSpec":
        values = {
            key: (value.to(device) if isinstance(value, torch.Tensor) else value)
            for key, value in self.__dict__.items()
        }
        return GraphSpec(**values)


@dataclass
class GraphState:
    spec: GraphSpec
    edge_prob: torch.Tensor

    def normalized(self, eps: float = 1.0e-8) -> "GraphState":
        return GraphState(self.spec, segment_normalize(self.edge_prob, self.spec.edge_row, self.spec.num_rows, eps))

    def to(self, device: torch.device | str) -> "GraphState":
        return GraphState(self.spec.to(device), self.edge_prob.to(device))


@dataclass(frozen=True)
class GraphBatch:
    specs: tuple[GraphSpec, ...]
    node_type: torch.Tensor
    node_layer: torch.Tensor
    node_primitive: torch.Tensor
    node_graph: torch.Tensor
    edge_src: torch.Tensor
    edge_row: torch.Tensor
    edge_graph: torch.Tensor
    row_ptr: torch.Tensor
    row_target: torch.Tensor
    row_slot: torch.Tensor
    row_layer: torch.Tensor
    row_is_root: torch.Tensor
    row_graph: torch.Tensor
    node_arg_rows: torch.Tensor
    root_rows: torch.Tensor
    graph_node_ptr: torch.Tensor
    graph_row_ptr: torch.Tensor
    graph_edge_ptr: torch.Tensor

    @property
    def num_graphs(self) -> int:
        return len(self.specs)

    @property
    def num_nodes(self) -> int:
        return int(self.node_type.numel())

    @property
    def num_rows(self) -> int:
        return int(self.row_target.numel())

    @property
    def num_edges(self) -> int:
        return int(self.edge_src.numel())

    @property
    def num_layers(self) -> int:
        return max((spec.num_layers for spec in self.specs), default=0)

    def to(self, device: torch.device | str) -> "GraphBatch":
        values = {
            key: (value.to(device) if isinstance(value, torch.Tensor) else value)
            for key, value in self.__dict__.items()
        }
        return GraphBatch(**values)


def build_graph_spec(
    num_vars: int,
    *,
    num_layers: int | None = None,
    primitives: Iterable[str] = DEFAULT_PRIMITIVES,
    template: str = "legacy",
    budget: str | None = None,
    num_coefficients: int | None = None,
) -> GraphSpec:
    num_vars = int(num_vars)
    template = str(template)
    if budget is not None or template == "srbench_universal":
        budget = str(budget or "full")
        layer_primitives = _universal_layer_primitives(budget)
        num_layers = len(layer_primitives)
        primitives = UNIVERSAL_PRIMITIVE_ORDER
        num_coefficients = 4 if num_coefficients is None else int(num_coefficients)
    else:
        budget = "legacy"
        num_layers = 5 if num_layers is None else int(num_layers)
        primitives = tuple(str(v) for v in primitives)
        layer_primitives = tuple(primitives for _ in range(num_layers))
        num_coefficients = 0 if num_coefficients is None else int(num_coefficients)
    if num_vars <= 0 or num_layers <= 0 or not primitives:
        raise ValueError("graph requires variables, layers, and primitive nodes")
    if int(num_coefficients) < 0:
        raise ValueError("num_coefficients must be non-negative")
    for name in primitives:
        primitive_arity(name)

    coefficient_defaults = _coefficient_defaults(int(num_coefficients))
    node_type: list[int] = [0] * num_vars + [1, 1] + [1] * int(num_coefficients)
    node_layer: list[int] = [-1] * (num_vars + 2 + int(num_coefficients))
    node_primitive: list[int] = [-1] * (num_vars + 2 + int(num_coefficients))
    edge_src: list[int] = []
    edge_row: list[int] = []
    row_ptr = [0]
    row_target: list[int] = []
    row_slot: list[int] = []
    row_layer: list[int] = []
    row_is_root: list[bool] = []
    arg_rows: list[list[int]] = [[-1, -1] for _ in range(num_vars + 2 + int(num_coefficients))]
    base_count = num_vars + 2 + int(num_coefficients)
    rows = 0
    layer_node_ids: list[list[int]] = []
    for layer, layer_layout in enumerate(layer_primitives):
        previous_layer_nodes = (
            [] if layer == 0 else list(layer_node_ids[layer - 1])
        )
        variables = list(range(num_vars))
        constants = [num_vars, num_vars + 1]
        coefficients = list(range(num_vars + 2, base_count))
        current_layer_nodes: list[int] = []
        for name in layer_layout:
            target = len(node_type)
            current_layer_nodes.append(target)
            node_type.append(2)
            node_layer.append(layer)
            node_primitive.append(-2 if name == "identity" else NAME_TO_ID[name])
            arg_rows.append([-1, -1])
            arity = primitive_arity(name)
            for slot in range(arity):
                if budget == "legacy":
                    if layer == 0:
                        candidates = variables if arity == 1 or slot == 0 else variables + constants
                    elif arity == 1 or slot == 0:
                        candidates = previous_layer_nodes
                    else:
                        candidates = previous_layer_nodes + variables + constants
                else:
                    candidates = variables + previous_layer_nodes
                    if arity == 2:
                        candidates = candidates + constants + coefficients
                if not candidates:
                    raise ValueError(f"row {layer}/{name}/{slot} has no candidates")
                edge_src.extend(candidates)
                edge_row.extend([rows] * len(candidates))
                row_target.append(target)
                row_slot.append(slot)
                row_layer.append(layer)
                row_is_root.append(False)
                arg_rows[target][slot] = rows
                rows += 1
                row_ptr.append(len(edge_src))
        layer_node_ids.append(current_layer_nodes)
    root_nodes = list(range(
        min(layer_node_ids[-1]),
        max(layer_node_ids[-1]) + 1,
    ))
    edge_src.extend(root_nodes)
    edge_row.extend([rows] * len(root_nodes))
    row_target.append(-1)
    row_slot.append(0)
    row_layer.append(num_layers)
    row_is_root.append(True)
    root_row = rows
    row_ptr.append(len(edge_src))
    layout_signature = ";".join(
        ",".join(layer) for layer in layer_primitives
    )
    signature = (
        f"occam-local-final-root-{budget}-L{num_layers}-V{num_vars}-C{num_coefficients}-"
        + layout_signature
    )
    return GraphSpec(
        num_vars=num_vars,
        num_layers=num_layers,
        num_coefficients=int(num_coefficients),
        primitives=primitives,
        budget=budget,
        node_type=torch.tensor(node_type, dtype=torch.long),
        node_layer=torch.tensor(node_layer, dtype=torch.long),
        node_primitive=torch.tensor(node_primitive, dtype=torch.long),
        edge_src=torch.tensor(edge_src, dtype=torch.long),
        edge_row=torch.tensor(edge_row, dtype=torch.long),
        row_ptr=torch.tensor(row_ptr, dtype=torch.long),
        row_target=torch.tensor(row_target, dtype=torch.long),
        row_slot=torch.tensor(row_slot, dtype=torch.long),
        row_layer=torch.tensor(row_layer, dtype=torch.long),
        row_is_root=torch.tensor(row_is_root, dtype=torch.bool),
        node_arg_rows=torch.tensor(arg_rows, dtype=torch.long),
        root_row=root_row,
        graph_signature=signature,
        coefficient_defaults=coefficient_defaults,
    )


def _universal_layer_primitives(budget: str) -> tuple[tuple[str, ...], ...]:
    if budget not in {"compact", "standard", "full"}:
        raise ValueError("universal graph budget must be compact, standard, or full")
    full = []
    for layer in range(9):
        widths = dict(
            _FULL_WIDTH_EARLY if layer < 3 else (
                _FULL_WIDTH_MIDDLE if layer < 6 else _FULL_WIDTH_LATE
            )
        )
        for name in UNIVERSAL_PRIMITIVE_ORDER:
            widths.setdefault(name, 1)
        full.append(tuple(
            name
            for name in UNIVERSAL_PRIMITIVE_ORDER
            for _ in range(int(widths[name]))
        ))
    if budget == "full":
        return tuple(full)
    limit = 5 if budget == "compact" else 7
    fraction = 0.0 if budget == "compact" else 0.5
    selected = []
    for layer in full[:limit]:
        counts: dict[str, int] = {}
        for name in layer:
            counts[name] = counts.get(name, 0) + 1
        selected.append(tuple(
            name
            for name in UNIVERSAL_PRIMITIVE_ORDER
            for _ in range(1 if fraction == 0.0 else max(1, (counts[name] + 1) // 2))
        ))
    return tuple(selected)


def _coefficient_defaults(count: int) -> torch.Tensor:
    if count <= 0:
        return torch.empty(0, dtype=torch.float32)
    seed = (-1.0, -0.5, 0.5, 1.0)
    return torch.tensor([seed[idx % len(seed)] for idx in range(count)], dtype=torch.float32)


def pack_graphs(specs: Iterable[GraphSpec], device: torch.device | str | None = None) -> GraphBatch:
    specs = tuple(specs)
    if not specs:
        raise ValueError("cannot pack an empty graph batch")
    tensors: dict[str, list[torch.Tensor]] = {key: [] for key in (
        "node_type", "node_layer", "node_primitive", "node_graph", "edge_src", "edge_row",
        "edge_graph", "row_target", "row_slot", "row_layer", "row_is_root", "row_graph",
        "node_arg_rows",
    )}
    node_ptr = [0]
    row_graph_ptr = [0]
    edge_graph_ptr = [0]
    root_rows = []
    global_row_ptr = [0]
    node_offset = row_offset = edge_offset = 0
    for graph_id, spec in enumerate(specs):
        tensors["node_type"].append(spec.node_type)
        tensors["node_layer"].append(spec.node_layer)
        tensors["node_primitive"].append(spec.node_primitive)
        tensors["node_graph"].append(torch.full((spec.num_nodes,), graph_id, dtype=torch.long))
        tensors["edge_src"].append(spec.edge_src + node_offset)
        tensors["edge_row"].append(spec.edge_row + row_offset)
        tensors["edge_graph"].append(torch.full((spec.num_edges,), graph_id, dtype=torch.long))
        target = spec.row_target.clone()
        target[target >= 0] += node_offset
        tensors["row_target"].append(target)
        tensors["row_slot"].append(spec.row_slot)
        tensors["row_layer"].append(spec.row_layer)
        tensors["row_is_root"].append(spec.row_is_root)
        tensors["row_graph"].append(torch.full((spec.num_rows,), graph_id, dtype=torch.long))
        rows = spec.node_arg_rows.clone()
        rows[rows >= 0] += row_offset
        tensors["node_arg_rows"].append(rows)
        root_rows.append(spec.root_row + row_offset)
        global_row_ptr.extend((spec.row_ptr[1:] + edge_offset).tolist())
        node_offset += spec.num_nodes
        row_offset += spec.num_rows
        edge_offset += spec.num_edges
        node_ptr.append(node_offset)
        row_graph_ptr.append(row_offset)
        edge_graph_ptr.append(edge_offset)
    values = {key: torch.cat(items, dim=0) for key, items in tensors.items()}
    batch = GraphBatch(
        specs=specs,
        row_ptr=torch.tensor(global_row_ptr, dtype=torch.long),
        root_rows=torch.tensor(root_rows, dtype=torch.long),
        graph_node_ptr=torch.tensor(node_ptr, dtype=torch.long),
        graph_row_ptr=torch.tensor(row_graph_ptr, dtype=torch.long),
        graph_edge_ptr=torch.tensor(edge_graph_ptr, dtype=torch.long),
        **values,
    )
    return batch.to(device) if device is not None else batch


def uniform_edge_prob(spec_or_batch: GraphSpec | GraphBatch, *, device=None, dtype=torch.float32) -> torch.Tensor:
    row_ptr = spec_or_batch.row_ptr.to(device=device)
    lengths = row_ptr[1:] - row_ptr[:-1]
    row = torch.repeat_interleave(torch.arange(len(lengths), device=row_ptr.device), lengths)
    return (1.0 / lengths[row].to(dtype)).to(device=device)


def segment_sum(values: torch.Tensor, index: torch.Tensor, count: int) -> torch.Tensor:
    """Deterministic differentiable sum over packed segments.

    CUDA ``index_add_`` uses atomic additions.  In this graph, reduction-order
    noise was amplified by message passing and RK2 enough to change endpoint
    argmax choices for identical sources.  Stable sorting followed by a segment
    reduction preserves the same aggregation without that source of noise.
    """
    index = torch.as_tensor(index, device=values.device, dtype=torch.long).flatten()
    if int(index.numel()) != int(values.shape[0]):
        raise ValueError("segment index must match the leading value dimension")
    if int(index.numel()) == 0:
        return torch.zeros(
            (int(count),) + tuple(values.shape[1:]),
            dtype=values.dtype,
            device=values.device,
        )
    order = torch.argsort(index, stable=True)
    lengths = torch.bincount(index, minlength=int(count))
    return torch.segment_reduce(values[order], "sum", lengths=lengths)


def segment_normalize(values: torch.Tensor, row: torch.Tensor, count: int, eps: float = 1.0e-8) -> torch.Tensor:
    clean = torch.nan_to_num(values.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(float(eps))
    denom = segment_sum(clean, row, count).clamp_min(float(eps))
    return clean / denom[row]
