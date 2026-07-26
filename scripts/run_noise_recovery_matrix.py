#!/usr/bin/env python
"""Print or execute the reduced dataset-noise recovery matrix."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess

import yaml


def _append(argv: list[str], key: str, value) -> None:
    flag = f"--{key}"
    if isinstance(value, bool):
        if value:
            argv.append(flag)
    elif isinstance(value, (list, tuple)):
        argv.append(flag)
        argv.extend(str(v) for v in value)
    else:
        argv.extend([flag, str(value)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval/noise_recovery.yaml")
    ap.add_argument("--method", nargs="+", default=None)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--conda_exe", default="conda")
    ap.add_argument("--plan_out", default="results/benchmark_plans/noise_recovery_commands.json")
    args = ap.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    selected = set(args.method or [])
    rows = []
    for method in config["methods"]:
        if selected and method["id"] not in selected:
            continue
        env = str(method.get("env", "current"))
        argv = ["python", method["script"]] if env == "current" else [args.conda_exe, "run", "-n", env, "python", method["script"]]
        implementation = str(method.get("args", {}).get("method", method["id"])).lower()
        _append(argv, "method", implementation)
        for key in ("manifest", "root", "out", "suite", "noise_levels"):
            _append(argv, key, config[key])
        for key, value in method.get("args", {}).items():
            if key != "method":
                _append(argv, key, value)
        command = " ".join(shlex.quote(v) for v in argv)
        rows.append({"method": method["id"], "env": env, "command": command})
        print(command)
        if args.execute:
            subprocess.run(argv, check=True)
    plan = Path(args.plan_out)
    plan.parent.mkdir(parents=True, exist_ok=True)
    plan.write_text(json.dumps(rows, indent=2))
    print(f"wrote command plan: {plan}")


if __name__ == "__main__":
    main()
