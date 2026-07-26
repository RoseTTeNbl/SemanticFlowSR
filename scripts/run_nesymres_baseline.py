#!/usr/bin/env python
"""Run the native NeSymReS model with its official 10M checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semflow_sr.eval.baseline_runner import collect_tasks, run_baseline_records
from semflow_sr.eval.baselines import _result_with_affine_refit


class NativeNeSymReS:
    def __init__(self, *, repo_root: str, checkpoint: str, metadata_path: str, beam_size: int, bfgs_restarts: int, max_input_points: int) -> None:
        import torch
        from omegaconf import OmegaConf
        from nesymres.architectures.model import Model
        from nesymres.dclasses import BFGSParams, FitParams

        repo = Path(repo_root).resolve()
        cfg = OmegaConf.load(repo / "scripts/config.yaml").architecture
        metadata_full = json.loads(Path(metadata_path).read_text())
        metadata = metadata_full["config"]
        id2word = {int(k): v for k, v in metadata_full["id2word"].items()}
        self.params = FitParams(
            word2id=metadata_full["word2id"],
            id2word=id2word,
            una_ops=metadata_full["una_ops"],
            bin_ops=metadata_full["bin_ops"],
            total_variables=list(metadata_full["total_variables"]),
            total_coefficients=list(metadata_full["total_coefficients"]),
            rewrite_functions=list(metadata_full["rewrite_functions"]),
            bfgs=BFGSParams(
                activated=int(bfgs_restarts) > 0,
                n_restarts=max(1, int(bfgs_restarts)),
                add_coefficients_if_not_existing=False,
                normalization_o=False,
                idx_remove=True,
                normalization_type="MSE",
                stop_time=20,
            ),
            beam_size=int(beam_size),
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = Model.load_from_checkpoint(str(checkpoint), cfg=cfg, map_location=device)
        self.model.eval().to(device)
        self.max_variables = len(metadata.get("variables", metadata_full["total_variables"]))
        self.max_input_points = int(max_input_points)

    @staticmethod
    def _predict(expression: str, X: np.ndarray) -> np.ndarray:
        variables = [sp.Symbol(f"x_{i + 1}") for i in range(X.shape[1])]
        expr = sp.sympify(expression, locals={"ln": sp.log})
        fn = sp.lambdify(variables, expr, modules=["numpy"])
        pred = np.asarray(fn(*[X[:, i] for i in range(X.shape[1])]), dtype=float)
        if pred.ndim == 0:
            pred = np.full(X.shape[0], float(pred))
        return np.nan_to_num(pred.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)

    def __call__(self, X_train, y_train, X_test, y_test) -> dict:
        X_train = np.asarray(X_train, dtype=np.float32)
        X_test = np.asarray(X_test, dtype=np.float32)
        if X_train.shape[1] > self.max_variables:
            raise ValueError(f"NeSymReS 10M supports at most {self.max_variables} variables")
        if X_train.shape[0] > self.max_input_points:
            idx = np.linspace(0, X_train.shape[0] - 1, self.max_input_points, dtype=int)
            fit_x = X_train[idx]
            fit_y = np.asarray(y_train, dtype=np.float32)[idx]
        else:
            fit_x, fit_y = X_train, np.asarray(y_train, dtype=np.float32)
        output = self.model.fitfunc(fit_x, fit_y, cfg_params=self.params)
        predictions = list(output.get("all_bfgs_preds") or output.get("best_bfgs_preds") or [])
        if not predictions:
            raise RuntimeError("NeSymReS returned no valid expression")
        best = None
        best_mse = float("inf")
        best_train = None
        best_test = None
        for expression in predictions:
            try:
                train_pred = self._predict(str(expression), X_train)
                test_pred = self._predict(str(expression), X_test)
                mse = float(np.mean((train_pred - np.asarray(y_train)) ** 2))
            except Exception:
                continue
            if mse < best_mse:
                best, best_mse, best_train, best_test = str(expression), mse, train_pred, test_pred
        if best is None:
            raise RuntimeError("NeSymReS expressions could not be evaluated")
        canonical = re.sub(r"\bx_(\d+)\b", lambda match: f"x{int(match.group(1)) - 1}", best)
        return _result_with_affine_refit(y_train, best_train, y_test, best_test, canonical)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/benchmark_suites/benchmark_manifest.json")
    ap.add_argument("--suite", nargs="+", default=None)
    ap.add_argument("--root", default="data/benchmark_suites")
    ap.add_argument("--out", default="results/external_baselines_reduced/native")
    ap.add_argument("--tag", default="nesymres_10m_native")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_tasks", "--max-tasks", type=int, default=None)
    ap.add_argument("--repo_root", default="external/NeuralSymbolicRegressionThatScales")
    ap.add_argument("--checkpoint", default="external/NeuralSymbolicRegressionThatScales/weights/10M.ckpt")
    ap.add_argument("--metadata", default="external/NeuralSymbolicRegressionThatScales/jupyter/100M/eq_setting.json")
    ap.add_argument("--beam_size", type=int, default=2)
    ap.add_argument("--bfgs_restarts", type=int, default=3)
    ap.add_argument("--max_input_points", type=int, default=64)
    ap.add_argument("--per_task_timeout_sec", type=float, default=300.0)
    ap.add_argument("--no_resume", action="store_true")
    args = ap.parse_args()

    tasks = collect_tasks(manifest=args.manifest, suites=args.suite, root=args.root, seed=args.seed, limit=args.max_tasks)
    runner = NativeNeSymReS(
        repo_root=args.repo_root, checkpoint=args.checkpoint, metadata_path=args.metadata,
        beam_size=args.beam_size, bfgs_restarts=args.bfgs_restarts, max_input_points=args.max_input_points,
    )
    out_dir = Path(args.out)
    results = run_baseline_records(
        tasks, runner, out_path=out_dir / f"{args.tag}_seed{args.seed}.json",
        method="NeSymReS-10M-native",
        budget={
            "adapter": "native_nesymres_fitfunc",
            "repo_root": args.repo_root,
            "checkpoint": args.checkpoint,
            "metadata": args.metadata,
            "beam_size": args.beam_size,
            "bfgs_restarts": args.bfgs_restarts,
            "max_input_points": args.max_input_points,
            "per_task_timeout_sec": args.per_task_timeout_sec,
        },
        resume=not args.no_resume, timeout_sec=args.per_task_timeout_sec,
    )
    for name, item in results.items():
        print(f"{name:40s} status={item.get('status')} r2={item.get('r2')} expression={item.get('expression')}")


if __name__ == "__main__":
    main()
