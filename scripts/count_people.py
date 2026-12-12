#!/usr/bin/env python
"""Count the people in every test video of a run (for the accuracy vs number of people table).

    python scripts/count_people.py runs/hardneg configs/train_all.yaml "data.datasets=[urfall,gmdcsa24,kinetics_neg]"

Runs YOLO-pose on every 10th cached frame and writes <run>/people_counts.json
(uid -> max / 90th percentile / median persons per frame). Use the same config
and overrides as for training. Student and pose runs share the teacher's split,
so one file in the teacher run is enough: point people_counts: in
configs/eval_tables.yaml at it.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401

from falldet.eval.people import count_all
from falldet.train.data import prepare
from falldet.utils.config import load_experiment_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    ap.add_argument("--weights", default="yolo11n-pose.pt")
    ap.add_argument("--imgsz", type=int, default=320, help="cached frames are small; YOLO runs on an upscale")
    ap.add_argument("--every", type=int, default=10, help="use every Nth frame")
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--out", type=Path, help="default: <run>/people_counts.json")
    args = ap.parse_args()

    from falldet.vision.pose import PoseTracker

    cfg = load_experiment_config(args.config, args.overrides)
    cfg["data"]["privacy"] = "rgb"  # people are counted on the plain frames
    data = prepare(cfg, None, split_file=args.run / "split.json")
    det = PoseTracker(args.weights, conf=0.25, imgsz=args.imgsz, track=False)
    uids = [r.uid for r in data.split["test"]]
    counts = count_all(data.frames, uids, det, args.every, args.min_conf)
    out = args.out or args.run / "people_counts.json"
    out.write_text(json.dumps(counts, indent=1), encoding="utf-8")
    hist = Counter(min(3, round(c["p90"])) for c in counts.values())
    print({("3+" if k == 3 else str(k)): v for k, v in sorted(hist.items())}, "videos by people in view")
    print("saved", out)


if __name__ == "__main__":
    main()
