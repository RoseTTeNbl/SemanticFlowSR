#!/usr/bin/env python
"""Low-budget native NGGP noise-recovery evaluation on the full suite."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_nggp_baseline import NativeNGGP
from semflow_sr.eval.baseline_runner import collect_tasks, run_baseline_records


def _stable_seed(y: np.ndarray, seed: int, level: float) -> int:
    digest = hashlib.sha256(np.ascontiguousarray(y, dtype=np.float64).tobytes()).digest()
    task_seed = int.from_bytes(digest[:8], "little") % (2**31 - 1)
    return (task_seed + int(seed) + 1_000_003 * int(round(level * 1_000_000))) % (2**31 - 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/benchmark_suites/benchmark_manifest.json")
    ap.add_argument("--root", default="data/benchmark_suites")
    ap.add_argument("--suite", nargs="+", default=["nguyen", "constant", "livermore", "jin"])
    ap.add_argument("--out", default="results/external_baselines_matched_small/noise_recovery_nggp_native")
    ap.add_argument("--noise-levels", nargs="+", type=float, default=[0.0, 0.01, 0.05, 0.1])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repo-root", default="external/deep-symbolic-optimization-pytorch")
    ap.add_argument("--n-samples", type=int, default=512)
    ap.add_argument("--population-size", type=int, default=32)
    ap.add_argument("--generations", type=int, default=2)
    ap.add_argument("--per-task-timeout-sec", type=float, default=90.0)
    args = ap.parse_args()

    tasks = collect_tasks(
        manifest=args.manifest, suites=args.suite, root=args.root,
        seed=int(args.seed), limit=None,
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for level in args.noise_levels:
        native = NativeNGGP(
            repo_root=args.repo_root, seed=int(args.seed), n_samples=int(args.n_samples),
            population_size=int(args.population_size), generations=int(args.generations),
        )

        def evaluate(X_train, y_train, X_test, y_test, *, _level=float(level)):
            y_train = np.asarray(y_train, dtype=float)
            rms = float(np.sqrt(np.mean(np.square(y_train))))
            sigma = _level * rms
            rng = np.random.default_rng(_stable_seed(y_train, int(args.seed), _level))
            noisy = y_train + rng.normal(0.0, sigma, size=y_train.shape)
            result = dict(native(X_train, noisy, X_test, y_test))
            score = float(result.get("r2_affine_refit", result.get("r2", 0.0)) or 0.0)
            result.update({
                "noise_protocol": "iid_gaussian_train_target_only_clean_test",
                "noise_level_rms": _level,
                "train_target_rms": rms,
                "noise_sigma": sigma,
                "recovery_proxy_r2_095": bool(score > 0.95),
            })
            return result

        level_text = f"{float(level):.6g}".replace(".", "p")
        output = out_dir / f"nggp_native_noise{level_text}_seed{args.seed}.json"
        records = run_baseline_records(
            tasks, evaluate, out_path=output, method="NGGP-native:noise_recovery",
            budget={
                "adapter": "native_dso_gp_meld", "n_samples": int(args.n_samples),
                "population_size": int(args.population_size), "generations": int(args.generations),
                "noise_level_rms": float(level), "clean_test_targets": True,
                "per_task_timeout_sec": float(args.per_task_timeout_sec),
            },
            resume=True, timeout_sec=float(args.per_task_timeout_sec),
        )
        rate = sum(bool(v.get("recovery_proxy_r2_095")) for v in records.values()) / max(len(records), 1)
        row = {
            "noise_level_rms": float(level), "task_count": len(records),
            "ok_count": sum(v.get("status") == "ok" for v in records.values()),
            "recovery_r2_gt_0_95": rate, "source": str(output),
        }
        summary.append(row)
        (out_dir / "nggp_native_summary.json").write_text(json.dumps(summary, indent=2))
        print(row, flush=True)


if __name__ == "__main__":
    main()
