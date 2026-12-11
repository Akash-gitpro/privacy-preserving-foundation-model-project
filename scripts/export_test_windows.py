#!/usr/bin/env python
"""Add test_windows.json to a run trained before step 9 (new runs write it themselves).

    python scripts/export_test_windows.py runs/hardneg configs/train_all.yaml "data.datasets=[urfall,gmdcsa24,kinetics_neg]"

Use the same config and overrides as for training. Needs the dataset indexes and
the frame cache that run used (it does not decode videos again if the cache is
there). Writes <run>/test_windows.json, which lets scripts/eval_tables.py add
confidence intervals, per-activity alarm rates and accuracy vs number of people.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from falldet.eval.report import save_test_windows
from falldet.train.data import prepare
from falldet.utils.config import load_experiment_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_experiment_config(args.config, args.overrides)
    data = prepare(cfg, None, split_file=args.run / "split.json")
    path = save_test_windows(args.run, data, cfg)
    n = len(data.windows["test"])
    for p in sorted(args.run.glob("test_probs_*.npy")):
        import numpy as np

        m = len(np.load(p))
        print(f"{p.name}: {m} probabilities {'OK' if m == n else f'!= {n} clips: was the run made with other settings?'}")
    print(f"saved {path} ({n} test clips)")


if __name__ == "__main__":
    main()
