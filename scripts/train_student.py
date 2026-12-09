#!/usr/bin/env python
"""Distil the VideoMAE + LoRA teacher into a small X3D student that runs live.

    python scripts/train.py configs/train_urfall.yaml --models lora     # 1) teacher -> runs/urfall
    python scripts/train_student.py configs/distill.yaml                  # 2) student -> runs/urfall_student
    python scripts/train_student.py configs/distill.yaml distill.student=x3d_xs paths.out_dir=runs/urfall_x3d_xs

Results: <out_dir>/results.json (teacher and student on the same test videos),
student_best.pt (use with scripts/demo_live.py --fall-model), teacher_logits.npz.
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401

from falldet.train.distill import run_distillation
from falldet.utils.config import load_experiment_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default="configs/distill.yaml")
    ap.add_argument("overrides", nargs="*", help="key.sub=value")
    args = ap.parse_args()
    cfg = load_experiment_config(args.config, args.overrides)
    res = run_distillation(cfg, cfg["paths"]["out_dir"])
    print(json.dumps({k: res[k]["test"] for k in ("teacher", "student")}, indent=1))


if __name__ == "__main__":
    main()
