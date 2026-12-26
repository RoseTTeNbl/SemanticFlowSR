"""Symbolic structure, operator dependencies and token metrics."""
from __future__ import annotations

from collections import Counter
import math
import re
import signal
from typing import Any

import sympy as sp


def with_skeleton_metrics(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    gt = str(out.get("ground_truth", "") or "")
    pred = str(out.get("expression", "") or out.get("raw_expression", "") or "")
    structural_status = "ok"
    if _too_large_for_structural_metrics(gt) or _too_large_for_structural_metrics(pred):
        gt_skeleton = ""
        pred_skeleton = ""
        symbolic_eq = False
        gt_dep = ""
        pred_dep = ""
        structural_status = "skipped_complex_expression"
    else:
        gt_skeleton = _with_metric_timeout(lambda: expression_skeleton(gt), default="")
        pred_skeleton = _with_metric_timeout(lambda: expression_skeleton(pred), default="")
        symbolic_eq = bool(simplified_symbolic_equivalence(gt, pred))
        gt_dep = _with_metric_timeout(lambda: operator_dependency_signature(gt), default="")
        pred_dep = _with_metric_timeout(lambda: operator_dependency_signature(pred), default="")
        if not pred_skeleton and pred:
            structural_status = "parse_failed_or_timeout"
    out["gt_skeleton"] = gt_skeleton
    out["pred_skeleton"] = pred_skeleton
    out["skeleton_match"] = bool(gt_skeleton and pred_skeleton and gt_skeleton == pred_skeleton)
    out["simplified_symbolic_equivalence"] = bool(symbolic_eq)
    out["operator_dependency_gt"] = gt_dep
    out["operator_dependency_pred"] = pred_dep
    out["operator_dependency_match"] = bool(gt_dep and pred_dep and gt_dep == pred_dep)
    out["structural_metric_status"] = structural_status
    out.update(token_sequence_metrics(gt, pred))
    return out


def skeleton_match(ground_truth: str, generated: str) -> bool:
    gt = expression_skeleton(ground_truth)
    pred = expression_skeleton(generated)
    return bool(gt and pred and gt == pred)


class _SymbolicEquivalenceTimeout(Exception):
    pass


def _symbolic_equivalence_timeout(_signum, _frame) -> None:
    raise _SymbolicEquivalenceTimeout()


def _too_large_for_structural_metrics(expr_text: str, *, max_chars: int = 4000, max_tokens: int = 800) -> bool:
    text = str(expr_text or "")
    if len(text) > int(max_chars):
        return True
    return len(_formula_tokens(text)) > int(max_tokens)


def _with_metric_timeout(fn, *, default: Any, seconds: float = 1.0) -> Any:
    old_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _symbolic_equivalence_timeout)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        return fn()
    except Exception:
        return default
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)


def simplified_symbolic_equivalence(ground_truth: str, generated: str) -> bool:
    try:
        gt = sp.sympify(str(ground_truth or ""), locals={"Abs": sp.Abs})
        pred = sp.sympify(str(generated or ""), locals={"Abs": sp.Abs})
        if gt == pred:
            return True
        diff = gt - pred
        if sp.count_ops(diff) > 250 or len(str(diff)) > 5000:
            return False
        diff = sp.expand(diff)
        if diff == 0:
            return True
        if sp.count_ops(diff) > 250 or len(str(diff)) > 5000:
            return False
        old_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _symbolic_equivalence_timeout)
        signal.setitimer(signal.ITIMER_REAL, 1.0)
        try:
            return bool(sp.simplify(diff) == 0)
        except _SymbolicEquivalenceTimeout:
            return False
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, old_handler)
    except Exception:
        return False


def operator_dependency_signature(expr_text: str) -> str:
    text = str(expr_text or "").strip()
    if not text:
        return ""
    try:
        expr = sp.sympify(text, locals={"Abs": sp.Abs})
    except Exception:
        return ""
    ops: Counter[str] = Counter()
    vars_seen: set[str] = set()
    _collect_operator_dependency(expr, ops, vars_seen)
    if not ops and not vars_seen:
        return "ops[]|vars[]"
    op_text = ",".join(f"{key}:{ops[key]}" for key in sorted(ops))
    var_text = ",".join(sorted(vars_seen))
    return f"ops[{op_text}]|vars[{var_text}]"


def token_sequence_metrics(ground_truth: str, generated: str) -> dict[str, float]:
    gt = _formula_tokens(ground_truth)
    pred = _formula_tokens(generated)
    if not gt or not pred:
        return {
            "formula_bleu": 0.0,
            "formula_token_accuracy": 0.0,
            "formula_edit_distance": float(len(gt) or len(pred)),
        }
    correct = sum(1 for a, b in zip(gt, pred) if a == b)
    token_acc = float(correct / max(len(gt), 1))
    edit = float(_levenshtein(gt, pred))
    bleu = _simple_bleu(gt, pred)
    return {
        "formula_bleu": float(bleu),
        "formula_token_accuracy": float(token_acc),
        "formula_edit_distance": edit,
    }


def _formula_tokens(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*|[()+\-*/]|\d+\.?\d*", str(text or ""))


def _simple_bleu(reference: list[str], candidate: list[str], max_n: int = 4) -> float:
    """Sentence BLEU with DiffSR/NLTK-method1-style smoothing."""
    if not reference or not candidate:
        return 0.0
    precisions = []
    for n in range(1, int(max_n) + 1):
        ref_counts = _ngram_counts(reference, n)
        cand_counts = _ngram_counts(candidate, n)
        total = max(sum(cand_counts.values()), 1)
        overlap = sum(min(count, ref_counts.get(key, 0)) for key, count in cand_counts.items())
        precisions.append((float(overlap) if overlap > 0 else 0.1) / float(total))
    brevity = 1.0 if len(candidate) >= len(reference) else math.exp(1.0 - float(len(reference)) / max(len(candidate), 1))
    return float(brevity * math.exp(sum(math.log(p) for p in precisions) / len(precisions)))


def _ngram_counts(tokens: list[str], n: int) -> dict[tuple[str, ...], int]:
    if len(tokens) < int(n):
        return {}
    out: dict[tuple[str, ...], int] = {}
    for idx in range(0, len(tokens) - int(n) + 1):
        key = tuple(tokens[idx:idx + int(n)])
        out[key] = out.get(key, 0) + 1
    return out


def _levenshtein(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, tok_a in enumerate(a, start=1):
        cur = [i] + [0 for _ in b]
        for j, tok_b in enumerate(b, start=1):
            cur[j] = min(
                prev[j] + 1,
                cur[j - 1] + 1,
                prev[j - 1] + (0 if tok_a == tok_b else 1),
            )
        prev = cur
    return int(prev[-1])


def expression_skeleton(expr_text: str) -> str:
    text = str(expr_text or "").strip()
    if not text:
        return ""
    try:
        expr = sp.sympify(text, locals={"Abs": sp.Abs})
    except Exception:
        return ""
    try:
        return _skeleton_node(expr)
    except Exception:
        return ""


def _skeleton_node(expr: sp.Expr) -> str:
    expr = sp.sympify(expr)
    if expr.is_Number:
        return "C"
    if expr.is_Symbol:
        return str(expr)
    if expr.func == sp.Abs:
        return _skeleton_node(expr.args[0])
    if expr.is_Add:
        parts = [_skeleton_node(arg) for arg in expr.args if not _is_numeric_only(arg) and not _is_tiny_term(arg)]
        parts = [part for part in parts if part and part != "C"]
        if not parts:
            return "C"
        if len(parts) == 1:
            return parts[0]
        return "add(" + ",".join(sorted(parts)) + ")"
    if expr.is_Mul:
        parts = [_skeleton_node(arg) for arg in expr.args if not _is_numeric_only(arg)]
        parts = [part for part in parts if part and part != "C"]
        if not parts:
            return "C"
        if len(parts) == 1:
            return parts[0]
        return "mul(" + ",".join(sorted(parts)) + ")"
    if expr.is_Pow:
        base, exponent = expr.args
        exp_key = _exponent_skeleton(exponent)
        return f"pow({_skeleton_node(base)},{exp_key})"
    name = _func_name(expr)
    parts = ",".join(_skeleton_node(arg) for arg in expr.args)
    return f"{name}({parts})"


def _is_numeric_only(expr: sp.Expr) -> bool:
    return not getattr(expr, "free_symbols", set())


def _is_tiny_term(expr: sp.Expr, tol: float = 1e-6) -> bool:
    if _is_numeric_only(expr):
        return False
    try:
        coeff, rest = sp.sympify(expr).as_coeff_Mul()
        if rest == 1:
            return False
        return bool(abs(float(coeff.evalf())) <= float(tol))
    except Exception:
        return False


def _func_name(expr: sp.Expr) -> str:
    name = getattr(expr.func, "__name__", str(expr.func))
    return {
        "sqrt": "sqrt",
        "log": "log",
        "sin": "sin",
        "cos": "cos",
        "exp": "exp",
    }.get(name, name)


def _exponent_skeleton(exponent: sp.Expr) -> str:
    if exponent.is_Integer and -8 <= int(exponent) <= 8:
        return str(int(exponent))
    if exponent.is_Rational and abs(int(exponent.p)) <= 8 and 1 < int(exponent.q) <= 8:
        return f"{int(exponent.p)}/{int(exponent.q)}"
    return "C"


def _collect_operator_dependency(expr: sp.Expr, ops: Counter[str], vars_seen: set[str]) -> None:
    expr = sp.sympify(expr)
    if expr.is_Number:
        return
    if expr.is_Symbol:
        vars_seen.add(str(expr))
        return
    if expr.func == sp.Abs:
        _collect_operator_dependency(expr.args[0], ops, vars_seen)
        return
    if expr.is_Add:
        parts = [arg for arg in expr.args if not _is_numeric_only(arg) and not _is_tiny_term(arg)]
        if len(parts) > 1:
            ops["add"] += 1
        for arg in parts:
            _collect_operator_dependency(arg, ops, vars_seen)
        return
    if expr.is_Mul:
        parts = [arg for arg in expr.args if not _is_numeric_only(arg) and not _is_tiny_term(arg)]
        if len(parts) > 1:
            ops["mul"] += 1
        for arg in parts:
            _collect_operator_dependency(arg, ops, vars_seen)
        return
    if expr.is_Pow:
        base, exponent = expr.args
        ops[f"pow:{_exponent_skeleton(exponent)}"] += 1
        _collect_operator_dependency(base, ops, vars_seen)
        return
    ops[_func_name(expr)] += 1
    for arg in expr.args:
        _collect_operator_dependency(arg, ops, vars_seen)
