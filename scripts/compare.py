#!/usr/bin/env python
"""Results table across teacher, student and pose baseline, with and without privacy filtering.

    python scripts/compare.py runs/urfall runs/urfall_student runs/urfall_pose \\
        runs/urfall_skeleton runs/urfall_skeleton_student \\
        --bench results/bench_laptop_gpu.json --out results/comparison

Writes <out>.md and <out>.csv. Columns: window F1 / precision / recall / AUC,
video-level recall and false-alarm rate, false alarms per hour of non-fall
video, alarm rate on hard negatives (yoga, floor sitting, prayer...), params,
latency and clips/s (from scripts/benchmark.py).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from falldet.eval.compare import build_table, to_markdown, write_csv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="run folders (or results.json files)")
    ap.add_argument("--bench", type=Path, help="JSON written by scripts/benchmark.py")
    ap.add_argument("--out", type=Path, default=Path("results/comparison"))
    args = ap.parse_args()
    rows, yolo, env = build_table(args.runs, args.bench)
    if not rows:
        raise SystemExit("no results found in the given runs")
    md = to_markdown(rows, yolo, env)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".md").write_text(md + "\n", encoding="utf-8")
    write_csv(rows, args.out.with_suffix(".csv"))
    print(md)
    print(f"\nsaved {args.out.with_suffix('.md')} and {args.out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
