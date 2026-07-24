#!/usr/bin/env python3
import argparse
from dataclasses import asdict
from pathlib import Path
import torch
from semflow_sr.graph_flow.mainline.semantic_metric import SortedProjectiveSemanticConfig,SortedProjectiveSemanticEncoder

def main():
    p=argparse.ArgumentParser(); p.add_argument("--output",required=True); p.add_argument("--embedding-dim",type=int,default=128); p.add_argument("--probe-count",type=int,default=100); a=p.parse_args()
    cfg=SortedProjectiveSemanticConfig(embedding_dim=a.embedding_dim,probe_count=a.probe_count)
    model=SortedProjectiveSemanticEncoder(cfg); out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"encoder_type":"sorted_projective_jl","config":asdict(cfg),"model":model.state_dict()},out); print(out)
if __name__=="__main__": main()
