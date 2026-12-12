#!/usr/bin/env python
"""Step 4 for a run trained before calibration existed: fit temperature, MC dropout and triage thresholds.

    python scripts/calibrate.py runs/urfall_student                         # X3D student (configs/distill.yaml)
    python scripts/calibrate.py runs/urfall_pose --config configs/pose.yaml   # pose model

Use the same overrides as for training (e.g. ``data.datasets=[urfall,gmdcsa24]``).
New runs of train_student.py / train_pose.py do this automatically.
Writes the calibration into the checkpoint (the live demo uses it) and an
``uncertainty`` block into the run's results.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from falldet.utils.config import load_experiment_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="run folder with student_best.pt or pose_best.pt")
    ap.add_argument("overrides", nargs="*", help="key.sub=value (same as training)")
    ap.add_argument("--config", help="default: configs/distill.yaml for a student, configs/pose.yaml for a pose model")
    args = ap.parse_args()

    is_pose = (args.run / "pose_best.pt").exists()
    cfg = load_experiment_config(args.config or ("configs/pose.yaml" if is_pose else "configs/distill.yaml"), args.overrides)
    if is_pose:
        from falldet.train.pose import calibrate_pose_run

        block = calibrate_pose_run(cfg, args.run)
    else:
        from falldet.train.distill import calibrate_student_run

        block = calibrate_student_run(cfg, args.run)

    res_path = args.run / "results.json"
    if res_path.exists():
        res = json.loads(res_path.read_text(encoding="utf-8"))
        name = next((k for k, v in res.items() if isinstance(v, dict) and str(v.get("checkpoint", "")).endswith("_best.pt")), None)
        if name:
            res[name]["uncertainty"] = block
            res_path.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps(block, indent=1))


if __name__ == "__main__":
    main()
