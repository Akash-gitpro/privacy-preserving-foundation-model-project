#!/usr/bin/env python
"""Leave-one-dataset-out evaluation: for each fall dataset, train on the others and test on it.

    python scripts/eval_cross_dataset.py configs/cross_dataset.yaml
    python scripts/eval_cross_dataset.py configs/cross_dataset.yaml --test urfall gmdcsa24 --models lora

Writes <out_dir>/<test_dataset>/results.json and a summary table
<out_dir>/cross_dataset_summary.csv (window F1, AUC, video recall, false-alarm rate).
"""

from __future__ import annotations

import argparse
import copy
import csv
from pathlib import Path

import _bootstrap  # noqa: F401

from falldet.train.run import run_experiment
from falldet.utils.config import load_experiment_config

FALL_DATASETS = ("urfall", "le2i", "upfall", "caucafall", "gmdcsa24")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    ap.add_argument("--test", nargs="+", default=None, help="datasets to hold out (default: every fall dataset in the config)")
    ap.add_argument("--models", nargs="+", default=["lora"], choices=["baseline", "lora"])
    args = ap.parse_args()
    cfg = load_experiment_config(args.config, args.overrides)
    out_root = Path(cfg["paths"]["out_dir"])
    tests = args.test or [d for d in cfg["data"]["datasets"] if d in FALL_DATASETS]

    rows = []
    for ds in tests:
        c = copy.deepcopy(cfg)
        c["data"]["protocol"], c["data"]["test_dataset"] = "lodo", ds
        res = run_experiment(c, out_root / ds, tuple(args.models))
        for model in args.models:
            r = res[model]
            rows.append({
                "test_dataset": ds, "model": model, "f1": r["test"]["f1"], "auc": r["test"]["auc"],
                "precision": r["test"]["precision"], "recall": r["test"]["recall"],
                "video_recall": r["test_video"]["video_recall"], "false_alarm_rate": r["test_video"]["false_alarm_rate"],
            })
    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "cross_dataset_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
