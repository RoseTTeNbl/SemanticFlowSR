#!/usr/bin/env python3
"""Build the fixed observed-function-graph KME checkpoint."""
import argparse
from dataclasses import asdict
from pathlib import Path
import torch

from semflow_sr.graph_flow.mainline.semantic_metric import (
    ObservedSetSemanticConfig, ObservedSetSemanticEncoder,
)


def main():
    p=argparse.ArgumentParser(); p.add_argument("--output",required=True)
    p.add_argument("--embedding-dim",type=int,default=256)
    p.add_argument("--max-variables",type=int,default=9)
    p.add_argument("--seed",type=int,default=20260722)
    args=p.parse_args()
    cfg=ObservedSetSemanticConfig(
        max_variables=args.max_variables,embedding_dim=args.embedding_dim,seed=args.seed,
    )
    model=ObservedSetSemanticEncoder(cfg)
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"encoder_type":"observed_set_kme","config":asdict(cfg),"model":model.state_dict()},out)
    print(out)


if __name__=="__main__": main()
