#!/usr/bin/env python
"""Train and evaluate the frozen-VideoMAE baseline and VideoMAE + LoRA on one split.

    python scripts/train.py configs/train_urfall.yaml
    python scripts/train.py configs/train_all.yaml train.batch=2 data.privacy=skeleton
    python scripts/train.py configs/train_urfall.yaml --models lora

Results: <out_dir>/results.json, split.json, test probabilities, LoRA adapter.
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401

from falldet.train.run import run_experiment
from falldet.utils.config import load_experiment_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*", help="key.sub=value")
    ap.add_argument("--models", nargs="+", default=["baseline", "lora"], choices=["baseline", "lora"])
    args = ap.parse_args()
    cfg = load_experiment_config(args.config, args.overrides)
    results = run_experiment(cfg, cfg["paths"]["out_dir"], tuple(args.models))
    print(json.dumps(results, indent=1, default=float))


if __name__ == "__main__":
    main()
