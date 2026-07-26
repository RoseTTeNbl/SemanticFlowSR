#!/usr/bin/env python
"""Train and evaluate the native SymbolicGPT PointNet+GPT model."""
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


def _one_index_variables(expression: str) -> str:
    return re.sub(r"\bx(\d+)\b", lambda m: f"x{int(m.group(1)) + 1}", expression)


class NativeSymbolicGPT:
    def __init__(
        self, *, repo_root: str, train_root: str, checkpoint: str, seed: int,
        train_limit: int, val_limit: int, epochs: int, embedding_size: int,
        layers: int, heads: int, num_points: int, samples: int,
    ) -> None:
        import torch

        repo = Path(repo_root).resolve()
        sys.path.insert(0, str(repo))
        from models import GPT, GPTConfig, PointNetConfig
        from trainer import Trainer, TrainerConfig
        from utils import CharDataset, set_seed

        set_seed(int(seed))
        self.torch = torch
        self.num_vars = 3
        self.num_points = int(num_points)
        self.block_size = 64
        self.samples = int(samples)
        checkpoint_path = Path(checkpoint)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        def load_records(split: str, limit: int) -> list[str]:
            rows = []
            for path in sorted((Path(train_root) / split).glob("*.json"))[:int(limit)]:
                raw = json.loads(path.read_text())
                pts = raw.get("points", [])[:self.num_points]
                formula = _one_index_variables(str(raw["formula"]))
                rows.append(json.dumps({
                    "X": [p["x"][:self.num_vars] for p in pts],
                    "Y": [p["y"] for p in pts],
                    "EQ": formula,
                    "Skeleton": formula,
                }))
            if rows:
                rows.append(rows[-1])  # CharDataset intentionally reports len(data)-1.
            return rows

        state_path = checkpoint_path.with_suffix(".state.pt")
        if checkpoint_path.exists():
            artifact = torch.load(checkpoint_path, map_location="cpu")
            chars = list(artifact["chars"])
            train_rows = load_records("train", 2)
            train_dataset = CharDataset(
                train_rows, self.block_size, chars, numVars=self.num_vars, numYs=1,
                numPoints=[self.num_points, self.num_points + 1], target="EQ",
            )
        else:
            train_rows = load_records("train", train_limit)
            val_rows = load_records("val", val_limit)
            if not train_rows or not val_rows:
                raise RuntimeError("SymbolicGPT native training corpus is empty")
            chars = sorted(set("".join(train_rows + val_rows)) | {"_", "T", "<", ">", ":"})
            train_dataset = CharDataset(
                train_rows, self.block_size, chars, numVars=self.num_vars, numYs=1,
                numPoints=[self.num_points, self.num_points + 1], target="EQ",
            )
            val_dataset = CharDataset(
                val_rows, self.block_size, chars, numVars=self.num_vars, numYs=1,
                numPoints=[self.num_points, self.num_points + 1], target="EQ",
            )

        pconf = PointNetConfig(
            embeddingSize=int(embedding_size), numberofPoints=self.num_points,
            numberofVars=self.num_vars, numberofYs=1,
            method="EMB_SUM", varibleEmbedding="NOT_VAR",
        )
        mconf = GPTConfig(
            train_dataset.vocab_size, train_dataset.block_size,
            n_layer=int(layers), n_head=int(heads), n_embd=int(embedding_size),
            padding_idx=train_dataset.paddingID,
        )
        model = GPT(mconf, pconf)
        if checkpoint_path.exists():
            model.load_state_dict(artifact["state_dict"])
        else:
            if not state_path.exists():
                trainer = Trainer(
                    model, train_dataset, val_dataset,
                    TrainerConfig(
                        max_epochs=int(epochs), batch_size=64, learning_rate=3.0e-4,
                        lr_decay=False, num_workers=0, ckpt_path=str(state_path),
                    ),
                    device="gpu",
                )
                trainer.train()
            model.load_state_dict(torch.load(state_path, map_location="cpu"))
            torch.save({"state_dict": model.state_dict(), "chars": chars}, checkpoint_path)
        self.dataset = train_dataset
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.eval().to(self.device)

    @staticmethod
    def _predict(expression: str, X: np.ndarray) -> np.ndarray:
        variables = [sp.Symbol(f"x{i + 1}") for i in range(X.shape[1])]
        expr = sp.sympify(expression, locals={"ln": sp.log, "Abs": sp.Abs})
        fn = sp.lambdify(variables, expr, modules=["numpy"])
        pred = np.asarray(fn(*[X[:, i] for i in range(X.shape[1])]), dtype=float)
        if pred.ndim == 0:
            pred = np.full(X.shape[0], float(pred))
        return np.nan_to_num(pred.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)

    def __call__(self, X_train, y_train, X_test, y_test) -> dict:
        from utils import sample_from_model

        torch = self.torch
        X_train = np.asarray(X_train, dtype=float)
        n = min(self.num_points, X_train.shape[0])
        points = torch.zeros(1, self.num_vars + 1, self.num_points, dtype=torch.float32, device=self.device)
        points[0, :X_train.shape[1], :n] = torch.as_tensor(X_train[:n].T, dtype=torch.float32, device=self.device)
        points[0, self.num_vars, :n] = torch.as_tensor(np.asarray(y_train)[:n], dtype=torch.float32, device=self.device)
        points = points.repeat(self.samples, 1, 1)
        start = torch.full(
            (self.samples, 1), self.dataset.stoi["<"], dtype=torch.long, device=self.device,
        )
        variables = torch.full(
            (self.samples,), X_train.shape[1], dtype=torch.long, device=self.device,
        )
        outputs = sample_from_model(
            self.model, start, self.block_size, points=points, variables=variables,
            temperature=1.0, sample=True, top_k=0.0, top_p=0.9,
        )
        candidates = []
        generated_texts = []
        for output in outputs:
            text = "".join(self.dataset.itos[int(i)] for i in output)
            generated_texts.append(text)
            expression = text.strip(self.dataset.paddingToken).split(">", 1)[0].strip("<")
            try:
                train_pred = self._predict(expression, X_train)
                mse = float(np.mean((train_pred - np.asarray(y_train)) ** 2))
            except Exception:
                continue
            candidates.append((mse, expression, train_pred))
        if not candidates:
            preview = [text[:96] for text in generated_texts[:4]]
            raise RuntimeError(f"native SymbolicGPT produced no evaluable expression; samples={preview}")
        _, expression, train_pred = min(candidates, key=lambda item: item[0])
        test_pred = self._predict(expression, np.asarray(X_test))
        canonical = re.sub(r"\bx(\d+)\b", lambda match: f"x{int(match.group(1)) - 1}", expression)
        result = _result_with_affine_refit(y_train, train_pred, y_test, test_pred, canonical)
        result["native_candidate_count"] = len(candidates)
        return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/benchmark_suites/benchmark_manifest.json")
    ap.add_argument("--suite", nargs="+", default=None)
    ap.add_argument("--root", default="data/benchmark_suites")
    ap.add_argument("--out", default="results/external_baselines_reduced/native")
    ap.add_argument("--tag", default="symbolicgpt_native")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_tasks", "--max-tasks", type=int, default=None)
    ap.add_argument("--repo_root", default="external/symbolicgpt")
    ap.add_argument("--train_root", default="data/generated/symbolicgpt_large_2000_200_200")
    ap.add_argument("--checkpoint", default="results/external_baselines_reduced/checkpoints/symbolicgpt/native_reduced.pt")
    ap.add_argument("--train_limit", type=int, default=1600)
    ap.add_argument("--val_limit", type=int, default=160)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--embedding_size", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--num_points", type=int, default=128)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--per_task_timeout_sec", type=float, default=300.0)
    ap.add_argument("--no_resume", action="store_true")
    args = ap.parse_args()
    tasks = collect_tasks(manifest=args.manifest, suites=args.suite, root=args.root, seed=args.seed, limit=args.max_tasks)
    runner = NativeSymbolicGPT(
        repo_root=args.repo_root, train_root=args.train_root, checkpoint=args.checkpoint,
        seed=args.seed, train_limit=args.train_limit, val_limit=args.val_limit,
        epochs=args.epochs, embedding_size=args.embedding_size, layers=args.layers,
        heads=args.heads, num_points=args.num_points, samples=args.samples,
    )
    out_dir = Path(args.out)
    results = run_baseline_records(
        tasks, runner, out_path=out_dir / f"{args.tag}_seed{args.seed}.json",
        method="SymbolicGPT-native",
        budget={
            "adapter": "native_symbolicgpt_pointnet_gpt",
            "repo_root": args.repo_root,
            "checkpoint": args.checkpoint,
            "train_limit": args.train_limit,
            "epochs": args.epochs,
            "embedding_size": args.embedding_size,
            "layers": args.layers,
            "samples": args.samples,
            "per_task_timeout_sec": args.per_task_timeout_sec,
        },
        resume=not args.no_resume, timeout_sec=args.per_task_timeout_sec,
    )
    for name, item in results.items():
        print(f"{name:40s} status={item.get('status')} r2={item.get('r2')} expression={item.get('expression')}")


if __name__ == "__main__":
    main()
