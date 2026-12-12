#!/usr/bin/env python
"""Score the step 6 unsteady (pre-fall) warning on the real fall videos and on normal activity.

    python scripts/eval_prefall.py --index data/index/urfall.jsonl data/index/gmdcsa24.jsonl data/index/kinetics_neg.jsonl \
        --keypoints data/cache/keypoints/kpts_224px_30fps_yolo11n-pose --fps 30 --run runs/hardneg_student

Needs the keypoint cache scripts/train_pose.py builds. With --run (a run folder
with test_probs_*.npy + test_windows.json) it also says how many seconds
earlier the warning came than that model's fall alarm, on the run's test videos.
Writes --out (default results/prefall.json) for scripts/eval_tables.py.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

from falldet.data.records import load_index
from falldet.eval.prefall import alarm_times, evaluate_videos, summarize
from falldet.eval.runs import load_run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", nargs="+", required=True, help="data/index/<dataset>.jsonl files")
    ap.add_argument("--keypoints", type=Path, required=True, help="keypoint cache folder holding <dataset>/<video_id>.npy")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--size", type=float, default=224.0, help="cached frame size in px (data.size)")
    ap.add_argument("--config", default="configs/risk.yaml", help="instability: thresholds are read from here")
    ap.add_argument("--run", type=Path, help="run folder: compare with this model's fall alarm time")
    ap.add_argument("--model", help="model name in that run (default: student, else the first one with probabilities)")
    ap.add_argument("--out", type=Path, default=Path("results/prefall.json"))
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8")) if Path(args.config).exists() else {}
    icfg = cfg.get("instability") or {}
    alarms = None
    if args.run:
        run = load_run(args.run)
        ms = [m for m in run.models if m.probs is not None]
        m = next((x for x in ms if x.name == (args.model or "student")), ms[0] if ms else None)
        if m is None:
            raise SystemExit(f"{args.run}: no test_probs_*.npy + test_windows.json (scripts/export_test_windows.py adds the latter)")
        s = run.settings
        alarms = alarm_times(run.windows, m.probs, float(s.get("fps") or args.fps), int(s.get("window") or 32),
                             float(s.get("threshold") or 0.5), int(s.get("min_consecutive") or 2))
        print(f"fall alarm times from {args.run.name}/{m.name} on {len(alarms)} test videos")
    records = [r for p in args.index for r in load_index(p)]
    rows = evaluate_videos(records, args.keypoints, args.fps, icfg, args.size, alarms=alarms)
    if not rows:
        raise SystemExit(f"no keypoint files found under {args.keypoints} for these indexes")
    by = defaultdict(list)
    for r in rows:
        by[r["dataset"]].append(r)
    report = {"summary": summarize(rows), "by_dataset": {d: summarize(rs) for d, rs in by.items()},
              "settings": {"fps": args.fps, "instability": icfg, "run": str(args.run) if args.run else None}, "videos": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report["summary"], indent=1))
    print("saved", args.out)


if __name__ == "__main__":
    main()
