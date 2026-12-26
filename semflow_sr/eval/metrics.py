"""SR metrics: R², NMSE, accuracy-rate-style threshold, complexity.

Aligned with SRBench (R², solution rate, simplicity) and TPSR/NeSymReS
(r2_zero, pointwise accuracy_l1 with relative tolerance).
"""
from __future__ import annotations
import numpy as np


def r2_score(y_true, y_pred) -> float:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot < 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def r2_zero(y_true, y_pred) -> float:
    """max(0, R²) — TPSR/NeSymReS convention, robust to wildly wrong predictions."""
    return max(0.0, r2_score(y_true, y_pred))


def nmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    return float(np.mean((y_true - y_pred) ** 2) / (np.var(y_true) + 1e-12))


def accuracy_tau(y_true, y_pred, tau: float = 0.05, point_frac: float = 0.95) -> float:
    """Pointwise relative-tolerance hit rate ≥ point_frac (TPSR accuracy_l1)."""
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    rel = np.abs(y_pred - y_true) / (np.abs(y_true) + 1e-9)
    return float(np.mean(rel < tau) >= point_frac)


def simplicity(num_components: int) -> float:
    """SRBench simplicity: -log_5(#components). Higher (less negative) is simpler."""
    return float(-np.round(np.log(max(num_components, 1)) / np.log(5), 3))


def accuracy_rate(r2: float, threshold: float = 0.999) -> bool:
    return r2 >= threshold


def energy_decrease_ratio(trace: list[float]) -> float:
    """Fraction of initial residual energy removed: (E0-Ef)/E0."""
    if not trace or trace[0] < 1e-12:
        return 0.0
    return float((trace[0] - trace[-1]) / trace[0])


def expression_structure_metrics(expression) -> dict[str, float]:
    """Measure the pathologies seen in decoded multi-layer expressions."""
    from ..sr.ops import get_op

    protected = {
        "protected_div", "protected_log", "protected_sqrt",
        "protected_asin", "protected_acos",
    }

    def visit(node, parent_protected: bool = False):
        if node.kind != "op":
            return 0.0, 0, 0, 0
        op = get_op(int(node.op_id))
        weighted = float(op.cost)
        protected_count = int(op.name in protected)
        protected_chain = int(parent_protected and op.name in protected)
        cancellation = int(
            op.name in {"sub", "protected_div"}
            and len(node.children) == 2
            and node.children[0] == node.children[1]
        )
        for child in node.children:
            child_values = visit(child, op.name in protected)
            weighted += child_values[0]
            protected_count += child_values[1]
            protected_chain += child_values[2]
            cancellation += child_values[3]
        return weighted, protected_count, protected_chain, cancellation

    weighted, protected_count, protected_chain, cancellation = visit(expression)
    return {
        "depth": float(expression.depth),
        "complexity": float(expression.complexity),
        "weighted_complexity": float(weighted),
        "protected_operator_count": float(protected_count),
        "protected_chain_count": float(protected_chain),
        "cancellation_count": float(cancellation),
    }
