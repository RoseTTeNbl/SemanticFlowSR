"""Greedy compiler into the fixed Occam graph for diagnostics and tests."""
from __future__ import annotations

from dataclasses import dataclass

from ..sr.ast import Expr
from ..sr.ops import NAME_TO_ID, get_op
from .spec import GraphSpec


@dataclass(frozen=True)
class CompiledGraph:
    choices: tuple[int, ...]
    root_node: int
    coefficient_initializers: tuple[float, ...] = ()


def compile_expression(
    spec: GraphSpec,
    expression: Expr,
    *,
    variant: int = 0,
) -> CompiledGraph | None:
    expression = _strip_affine_root(expression)
    choices = [0 for _ in range(spec.num_rows)]
    occupied: set[int] = set()
    cache: dict[Expr, tuple[int, int]] = {}
    coefficient_values: dict[float, int] = {}
    primitive_nodes: dict[str, dict[int, list[int]]] = {}
    for node in range(spec.base_count, spec.num_nodes):
        primitive = int(spec.node_primitive[node])
        name = "identity" if primitive == -2 else get_op(primitive).name
        primitive_nodes.setdefault(name, {}).setdefault(int(spec.node_layer[node]), []).append(node)

    def source_for(expr: Expr, preferred_layer: int | None = None) -> tuple[int, int] | None:
        if expr.kind == "var":
            if int(expr.var_index) >= spec.num_vars:
                return None
            return int(expr.var_index), -1
        if expr.kind == "const":
            if abs(float(expr.value) - 1.0) < 1.0e-8:
                return spec.num_vars, -1
            if abs(float(expr.value) + 1.0) < 1.0e-8:
                return spec.num_vars + 1, -1
            if spec.num_coefficients > 0:
                key = round(float(expr.value), 12)
                if key not in coefficient_values:
                    if len(coefficient_values) >= spec.num_coefficients:
                        return None
                    coefficient_values[key] = len(coefficient_values)
                return spec.coefficient_start + coefficient_values[key], -1
            expanded = _expand_small_constant(float(expr.value))
            if expanded is not None and expanded != expr:
                return source_for(expanded, preferred_layer)
            return None
        if expr.kind == "coeff":
            index = int(expr.var_index)
            if index >= spec.num_coefficients:
                return None
            return spec.coefficient_start + index, -1
        if expr in cache:
            cached = cache[expr]
            if preferred_layer is None or int(cached[1]) <= int(preferred_layer):
                return cached
        name = get_op(int(expr.op_id)).name
        if name not in primitive_nodes:
            return None
        minimum = max(int(expr.depth) - 1, 0)
        maximum = spec.num_layers - 1 if preferred_layer is None else min(
            int(preferred_layer), spec.num_layers - 1,
        )
        layers = list(range(maximum, minimum - 1, -1))
        # The family compiler must explore legal layer placements as well as
        # duplicate primitive nodes.  Previously ``variant`` only rotated a
        # node list; with one node per late layer every family collapsed to one
        # route even when the chart had valid earlier placements and identity
        # carries.  Rotating the layer order preserves the greedy compiler's
        # semantics while exposing those distinct graph fibers.
        if len(layers) > 1 and int(variant) > 0:
            shift = int(variant) % len(layers)
            layers = layers[shift:] + layers[:shift]
        for layer in layers:
            candidates = primitive_nodes[name].get(layer, [])
            if candidates:
                offset = (int(variant) + layer + sum(ord(char) for char in name)) % len(candidates)
                candidates = candidates[offset:] + candidates[:offset]
            for node in candidates:
                if node in occupied:
                    continue
                occupied_before = set(occupied)
                choices_before = list(choices)
                cache_before = dict(cache)
                coefficients_before = dict(coefficient_values)
                children = [source_for(child, layer - 1) for child in expr.children]
                if any(child is None for child in children):
                    occupied.clear(); occupied.update(occupied_before)
                    choices[:] = choices_before
                    cache.clear(); cache.update(cache_before)
                    coefficient_values.clear(); coefficient_values.update(coefficients_before)
                    continue
                if name in {"add", "mul"} and len(children) == 2:
                    if children[1][1] > children[0][1] or (
                        children[0][1] == children[1][1]
                        and children[0][0] in {spec.num_vars, spec.num_vars + 1}
                        and children[1][0] not in {spec.num_vars, spec.num_vars + 1}
                    ):
                        children = [children[1], children[0]]
                aligned = []
                success = True
                for slot, child in enumerate(children):
                    row = int(spec.node_arg_rows[node, slot])
                    if _has_source(spec, row, int(child[0])):
                        aligned.append(child)
                        continue
                    carried = carry_to(child, layer - 1)
                    if carried is None or not _has_source(spec, row, int(carried[0])):
                        success = False
                        break
                    aligned.append(carried)
                if success:
                    for slot, child in enumerate(aligned):
                        row = int(spec.node_arg_rows[node, slot])
                        if not _set_source_choice(spec, choices, row, int(child[0])):
                            success = False
                            break
                if not success:
                    occupied.clear(); occupied.update(occupied_before)
                    choices[:] = choices_before
                    cache.clear(); cache.update(cache_before)
                    coefficient_values.clear(); coefficient_values.update(coefficients_before)
                    continue
                occupied.add(node)
                cache[expr] = (node, layer)
                return node, layer
        return None

    def carry_to(source: tuple[int, int], target_layer: int) -> tuple[int, int] | None:
        node, layer = source
        if layer == target_layer:
            return source
        if "identity" not in primitive_nodes or layer > target_layer:
            return None
        for next_layer in range(layer + 1, target_layer + 1):
            if next_layer < 0:
                return None
            identity = next((
                candidate
                for candidate in primitive_nodes["identity"].get(next_layer, [])
                if candidate not in occupied
                and _has_source(spec, int(spec.node_arg_rows[candidate, 0]), node)
            ), None)
            if identity is None:
                return None
            row = int(spec.node_arg_rows[identity, 0])
            if not _set_source_choice(spec, choices, row, node):
                return None
            occupied.add(identity)
            node, layer = identity, next_layer
        return node, layer

    root = source_for(expression, spec.num_layers - 1)
    if root is None:
        return None
    root_node, root_layer = root
    if root_layer < 0:
        carried = carry_to(root, 0)
        if carried is None:
            return None
        root_node, root_layer = carried
    if root_layer < spec.num_layers - 1:
        carried = carry_to((root_node, root_layer), spec.num_layers - 1)
        if carried is None:
            return None
        root_node, root_layer = carried
    if not _set_source_choice(spec, choices, spec.root_row, root_node):
        return None
    initializers = [float(value) for value, _index in sorted(
        coefficient_values.items(), key=lambda item: item[1],
    )]
    initializers.extend(
        float(spec.coefficient_defaults[index])
        for index in range(len(initializers), spec.num_coefficients)
    )
    return CompiledGraph(tuple(choices), int(root_node), tuple(initializers))


def compile_expression_family(
    spec: GraphSpec,
    expression: Expr,
    *,
    max_variants: int = 8,
    attempts: int = 64,
) -> tuple[CompiledGraph, ...]:
    """Compile choice-distinct equivalent graph fibers under copy symmetry."""
    out = []
    seen: set[tuple[int, ...]] = set()
    for variant in range(max(int(attempts), int(max_variants))):
        compiled = compile_expression(spec, expression, variant=variant)
        if compiled is None or compiled.choices in seen:
            continue
        seen.add(compiled.choices)
        out.append(compiled)
        if len(out) >= int(max_variants):
            break
    return tuple(out)


def _strip_affine_root(expr: Expr) -> Expr:
    if expr.kind != "op":
        return expr
    name = get_op(int(expr.op_id)).name
    if name == "mul" and len(expr.children) == 2:
        left, right = expr.children
        if left.kind == "const":
            return right
        if right.kind == "const":
            return left
    if name in {"add", "sub"} and len(expr.children) == 2:
        left, right = expr.children
        if right.kind == "const":
            return left
        if name == "add" and left.kind == "const":
            return right
    return expr


def _expand_small_constant(value: float) -> Expr | None:
    rounded = int(round(value))
    if abs(value - rounded) < 1.0e-8 and 2 <= abs(rounded) <= 4:
        unit = Expr.const(1.0 if rounded > 0 else -1.0)
        out = unit
        for _ in range(abs(rounded) - 1):
            out = Expr.op(NAME_TO_ID["add"], (out, unit))
        return out
    squared = value * value
    rounded_sq = int(round(squared))
    if value > 0 and abs(squared - rounded_sq) < 1.0e-6 and 2 <= rounded_sq <= 4:
        inside = _expand_small_constant(float(rounded_sq))
        if inside is not None:
            return Expr.op(NAME_TO_ID["protected_sqrt"], (inside,))
    return None


def _set_source_choice(spec: GraphSpec, choices: list[int], row: int, source: int) -> bool:
    begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
    candidates = spec.edge_src[begin:end].tolist()
    try:
        choices[row] = candidates.index(int(source))
    except ValueError:
        return False
    return True


def _has_source(spec: GraphSpec, row: int, source: int) -> bool:
    begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
    return int(source) in spec.edge_src[begin:end].tolist()
