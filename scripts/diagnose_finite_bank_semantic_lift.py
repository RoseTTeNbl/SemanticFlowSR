#!/usr/bin/env python3
"""Gate 0 for the exact finite-bank semantic likelihood lift.

The gate checks full enumeration, decoder-fiber marginalization, truncated
banks, low-probability rows, autograd, tangent finite differences, rank,
conditioning, reachability, commutation and first-order semantic movement.
It does not load or modify a reference checkpoint.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import torch

from semflow_sr.graph_flow import (
    build_graph_spec,
    execute_hard_choice_batch,
    pack_graphs,
    probability_to_sphere,
    project_sphere_tangent,
)
from semflow_sr.graph_flow.executor import decode_choices
from semflow_sr.graph_flow.mainline.distributional_semantics import (
    minimum_fisher_horizontal_lift,
    semantic_pushforward,
)
from semflow_sr.graph_flow.mainline.finite_bank_lift import (
    finite_bank_geometry,
    finite_bank_reward_velocity,
)
from semflow_sr.graph_flow.spec import segment_sum, uniform_edge_prob


def _all_choices(spec):
    widths = [
        int(spec.row_ptr[row + 1] - spec.row_ptr[row])
        for row in range(spec.num_rows)
    ]
    return torch.tensor(
        list(itertools.product(*[range(width) for width in widths])),
        dtype=torch.long,
    )


def _fiber_partition(spec, choices):
    keys = []
    decoded = []
    for raw in choices.tolist():
        item = decode_choices(spec, raw)
        # The expression plus its active row choices defines the decoded DAG
        # event while excluding arbitrary inactive completion choices.
        active_choice = tuple((row, raw[row]) for row in item.active_rows)
        keys.append((repr(item.expression), active_choice))
        decoded.append(item)
    unique = {}
    family_index = []
    representatives = []
    for atom, key in enumerate(keys):
        if key not in unique:
            unique[key] = len(unique)
            representatives.append(atom)
        family_index.append(unique[key])
    return (
        torch.tensor(family_index, dtype=torch.long),
        representatives,
        [decoded[index] for index in representatives],
    )


def _retract(batch, sphere):
    positive = sphere.clamp_min(1.0e-10)
    norm = segment_sum(positive.square(), batch.edge_row, batch.num_rows).sqrt()
    return positive / norm[batch.edge_row].clamp_min(1.0e-12)


def _autograd_mean(spec, sphere, choices, family_index, feature, base):
    value = sphere if sphere.requires_grad else sphere.detach().requires_grad_(True)
    atom_probability = torch.ones(len(choices), dtype=value.dtype, device=value.device)
    for row in range(spec.num_rows):
        begin = int(spec.row_ptr[row])
        atom_probability = atom_probability * value[
            begin + choices[:, row].to(value.device)
        ].square()
    family_count = int(feature.shape[0])
    likelihood = torch.zeros(family_count, dtype=value.dtype, device=value.device)
    likelihood.index_add_(0, family_index.to(value.device), atom_probability)
    weight = base.to(value) * likelihood
    weight = weight / weight.sum().clamp_min(1.0e-30)
    return value, (weight[:, None] * feature.to(value)).sum(dim=0)


def _autograd_jacobian(batch, spec, sphere, choices, family_index, feature, base):
    value, mean = _autograd_mean(
        spec, sphere, choices, family_index, feature, base,
    )
    columns = []
    for index in range(int(mean.numel())):
        gradient = torch.autograd.grad(
            mean[index], value, retain_graph=True,
        )[0]
        columns.append(project_sphere_tangent(batch, value, gradient))
    return torch.stack(columns, dim=1)


def _mean_only(spec, sphere, choices, family_index, feature, base):
    _value, mean = _autograd_mean(
        spec, sphere, choices, family_index, feature, base,
    )
    return mean.detach()


def _relative_error(value, target):
    return float(((value - target).norm() / target.norm().clamp_min(1.0e-12)).item())


def _cosine(value, target):
    return float((
        value.flatten() @ target.flatten()
        / (value.norm() * target.norm()).clamp_min(1.0e-12)
    ).item())


def _state(spec, batch, floor):
    probability = uniform_edge_prob(spec).double()
    if floor < 0.49:
        # Stress the second edge of every row without leaving the interior.
        for row in range(spec.num_rows):
            begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
            if end - begin > 1:
                probability[begin:end] = (1.0 - floor) / float(end - begin - 1)
                probability[begin + 1] = floor
    return probability_to_sphere(batch, probability)


def _case(spec, batch, choices, family_index, representatives, decoded, feature, *, floor, truncate):
    sphere = _state(spec, batch, floor)
    family_count = int(feature.shape[0])
    keep = torch.arange(family_count)
    if truncate:
        # Keep a non-complete bank to ensure the general score-covariance
        # formula, rather than the complete-law conditional shortcut, is used.
        keep = keep[:-1]
    atom_keep = torch.isin(family_index, keep)
    local_choices = choices[atom_keep]
    old_family = family_index[atom_keep]
    remap = {int(value): index for index, value in enumerate(keep.tolist())}
    local_family = torch.tensor([remap[int(value)] for value in old_family.tolist()])
    local_feature = feature[keep]
    local_representatives = [representatives[int(value)] for value in keep.tolist()]
    local_decoded = [decoded[int(value)] for value in keep.tolist()]
    base = torch.linspace(0.7, 1.3, len(keep))
    geometry = finite_bank_geometry(
        spec, sphere, local_choices, local_family, local_feature,
        base_weights=base,
    )
    autodiff = _autograd_jacobian(
        batch, spec, sphere, local_choices, local_family,
        local_feature, base,
    )
    jacobian_error = _relative_error(geometry.jacobian_transpose, autodiff)

    generator = torch.Generator().manual_seed(20260721 + int(truncate))
    finite_errors = []
    finite_cosines = []
    epsilon = 1.0e-4 if floor >= 1.0e-4 else 1.0e-7
    for _ in range(12):
        direction = project_sphere_tangent(
            batch, sphere, torch.randn(sphere.shape, generator=generator),
        )
        direction = direction.to(geometry.jacobian_transpose)
        direction = direction / direction.norm().clamp_min(1.0e-12)
        left = _mean_only(
            spec, _retract(batch, sphere - epsilon * direction),
            local_choices, local_family, local_feature, base,
        )
        right = _mean_only(
            spec, _retract(batch, sphere + epsilon * direction),
            local_choices, local_family, local_feature, base,
        )
        finite = (right - left) / (2.0 * epsilon)
        analytic = geometry.jacobian_transpose.transpose(0, 1) @ direction
        finite_errors.append(_relative_error(analytic, finite))
        finite_cosines.append(_cosine(analytic, finite))

    # Verify that summing the entire decoder fiber exactly marginalizes rows
    # that are inactive for that decoded DAG.
    inactive_max = 0.0
    active_product_error = 0.0
    probability = sphere.square()
    for local_index, atom_index in enumerate(local_representatives):
        item = local_decoded[local_index]
        inactive = [row for row in range(spec.num_rows) if row not in item.active_rows]
        for row in inactive:
            begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
            inactive_max = max(
                inactive_max,
                float(geometry.family_score[local_index, begin:end].abs().max().item()),
            )
        product = torch.ones((), dtype=probability.dtype)
        raw = choices[atom_index]
        for row in item.active_rows:
            begin = int(spec.row_ptr[row])
            product = product * probability[begin + raw[row]]
        active_product_error = max(
            active_product_error,
            float((geometry.family_likelihood[local_index] - product).abs().item()),
        )

    rewards = torch.linspace(-0.8, 1.0, len(keep))
    semantic_velocity = finite_bank_reward_velocity(
        geometry, local_feature, rewards,
    )
    damping_rows = []
    for damping in (0.0, 1.0e-8, 1.0e-5, 1.0e-3):
        lift = minimum_fisher_horizontal_lift(
            batch, sphere, geometry.jacobian_transpose,
            semantic_velocity.unsqueeze(0),
            damping=damping, rank_rtol=1.0e-5,
        )
        reachable = lift.reachable_target[0]
        achieved = semantic_pushforward(
            batch, geometry.jacobian_transpose, lift.velocity,
        )[0]
        nonzero = lift.velocity.abs() > 1.0e-12
        coordinate_step = (
            float((0.01 * sphere[nonzero] / lift.velocity[nonzero].abs()).min().item())
            if bool(nonzero.any()) else 0.0
        )
        step = min(
            1.0e-4 / float(lift.velocity.norm().clamp_min(1.0e-12)),
            coordinate_step,
            0.02,
        )
        moved = _mean_only(
            spec, _retract(batch, sphere + step * lift.velocity),
            local_choices, local_family, local_feature, base,
        ) - geometry.semantic_mean
        damping_rows.append({
            "damping": damping,
            "rank": int(lift.effective_rank[0].item()),
            "condition_number": float(lift.condition_number[0].item()),
            "reachability": float((
                reachable.square().sum()
                / semantic_velocity.square().sum().clamp_min(1.0e-12)
            ).item()),
            "commutation_relative_error": _relative_error(achieved, reachable),
            "velocity_norm": float(lift.velocity.norm().item()),
            "semantic_step_cosine": _cosine(moved, reachable),
            "semantic_step_relative_linearization_error": _relative_error(
                moved / max(step, 1.0e-12), reachable,
            ),
        })
    return {
        "floor": floor,
        "truncated_bank": truncate,
        "atom_count": int(local_choices.shape[0]),
        "family_count": int(local_feature.shape[0]),
        "jacobian_autograd_relative_error": jacobian_error,
        "finite_difference_relative_error_mean": sum(finite_errors) / len(finite_errors),
        "finite_difference_relative_error_max": max(finite_errors),
        "finite_difference_cosine_min": min(finite_cosines),
        "inactive_family_score_abs_max": inactive_max,
        "fiber_vs_active_product_abs_max": active_product_error,
        "semantic_velocity_norm": float(semantic_velocity.norm().item()),
        "damping": damping_rows,
    }


def diagnose() -> dict:
    torch.set_default_dtype(torch.float64)
    spec = build_graph_spec(
        2, num_layers=1, primitives=("identity", "square"),
    )
    batch = pack_graphs([spec])
    choices = _all_choices(spec)
    family_index, representatives, decoded = _fiber_partition(spec, choices)
    x = torch.stack([
        torch.linspace(-1.3, 1.1, 9),
        torch.linspace(0.8, -0.5, 9).square() + 0.2,
    ], dim=1)
    representative_choices = choices[torch.tensor(representatives)]
    feature = execute_hard_choice_batch(
        spec, representative_choices, x,
    )
    # Deterministic centering/scaling keeps feature magnitudes comparable while
    # retaining different endpoint behavior for the geometry test.
    feature = feature - feature.mean(dim=1, keepdim=True)
    feature = feature / feature.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1.0e-8)
    cases = []
    for floor in (0.5, 1.0e-3, 1.0e-6):
        for truncate in (False, True):
            cases.append(_case(
                spec, batch, choices, family_index, representatives, decoded,
                feature, floor=floor, truncate=truncate,
            ))
    operating = [row for row in cases if row["floor"] >= 1.0e-3]
    recommended = [
        item for row in operating for item in row["damping"]
        if item["damping"] == 1.0e-8
    ]
    boundary = [row for row in cases if row["floor"] < 1.0e-3]
    gate = {
        # Autograd is the decisive derivative check.  Directional finite
        # differences are retained as a nonlinear/retraction sanity check and
        # are not divided by numerically zero directional derivatives.
        "jacobian_autograd": max(
            row["jacobian_autograd_relative_error"] for row in cases
        ) < 1.0e-5,
        "finite_difference_operating_region": max(
            row["finite_difference_relative_error_mean"] for row in operating
        ) < 6.0e-2 and min(
            row["finite_difference_cosine_min"] for row in operating
        ) > 0.85,
        "inactive_fiber": max(
            row["inactive_family_score_abs_max"] for row in cases
        ) < 1.0e-6,
        "fiber_likelihood": max(
            row["fiber_vs_active_product_abs_max"] for row in cases
        ) < 1.0e-6,
        "commutation_operating_region": max(
            item["commutation_relative_error"] for item in recommended
        ) < 1.0e-3,
        "semantic_step_operating_region": min(
            item["semantic_step_cosine"] for item in recommended
            if item["reachability"] > 1.0e-6
        ) > 0.99,
    }
    warnings = {
        "near_boundary_conditioning": max(
            item["condition_number"]
            for row in boundary for item in row["damping"]
            if item["damping"] == 1.0e-8
        ) > 1.0e6,
        "near_boundary_linearization": max(
            item["semantic_step_relative_linearization_error"]
            for row in boundary for item in row["damping"]
            if item["damping"] == 1.0e-8
        ) > 5.0e-2,
        "near_boundary_signal_collapse": min(
            row["semantic_velocity_norm"] for row in boundary
        ) < 1.0e-4,
    }
    return {
        "status": "passed" if all(gate.values()) else "failed",
        "gate": gate,
        "warnings": warnings,
        "spec": {
            "rows": spec.num_rows,
            "edges": spec.num_edges,
            "complete_atoms": int(choices.shape[0]),
            "decoder_families": int(feature.shape[0]),
        },
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="results/graph_flow/mainline/semantic_image_flow/diagnostics/finite_bank_gate0.json",
    )
    args = parser.parse_args()
    result = diagnose()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
