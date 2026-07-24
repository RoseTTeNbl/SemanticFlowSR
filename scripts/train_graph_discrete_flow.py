#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from semflow_sr.graph_flow.experimental.discrete_flow import run_discrete_flow


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/graph_discrete_flow.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    result = run_discrete_flow(cfg)
    print(result)


if __name__ == "__main__":
    main()
