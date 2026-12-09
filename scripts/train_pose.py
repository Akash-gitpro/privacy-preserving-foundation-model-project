#!/usr/bin/env python
"""Pose baseline: YOLO-pose keypoints -> ST-GCN (or GRU) fall classifier.

    python scripts/train_pose.py configs/pose.yaml
    python scripts/train_pose.py configs/pose.yaml pose.arch=gru paths.out_dir=runs/urfall_pose_gru
    # cross-modal distillation from the video teacher's cached logits
    python scripts/train_pose.py configs/pose.yaml pose.teacher_logits=runs/urfall_student/teacher_logits.npz \\
        paths.out_dir=runs/urfall_pose_kd

The first run extracts keypoints for every cached video (YOLO-pose, cached
under pose.keypoint_dir); later runs reuse them. Training is fast on CPU.
Results: <out_dir>/results.json and pose_best.pt (for scripts/demo_live.py --fall-model).
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401

from falldet.train.pose import run_pose_experiment
from falldet.utils.config import load_experiment_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default="configs/pose.yaml")
    ap.add_argument("overrides", nargs="*", help="key.sub=value")
    args = ap.parse_args()
    cfg = load_experiment_config(args.config, args.overrides)
    res = run_pose_experiment(cfg, cfg["paths"]["out_dir"])
    name = f"pose_{cfg['pose']['arch']}"
    print(json.dumps(res[name]["test"], indent=1))


if __name__ == "__main__":
    main()
