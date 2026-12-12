#!/usr/bin/env python
"""Train (or fine-tune) the step 5 severity model and save it as a small JSON file.

    # 1. from the expert rules only (no data needed; this is how configs/severity_model.json was made)
    python scripts/train_severity.py

    # 2. with real fall kinematics from the cached YOLO-pose keypoints (after scripts/train_pose.py)
    python scripts/train_severity.py --index data/index/urfall.jsonl data/index/le2i.jsonl \
        --keypoints data/cache/keypoints/kpts_224px_30fps_yolo11n-pose --fps 30

    # 3. fine-tune on nurses' ratings of past alerts (events with a "nurse_severity" field)
    python scripts/train_severity.py --init configs/severity_model.json --feedback runs/alerts/feedback.jsonl

Writes the model (--out) and a report (--report): agreement with the expert targets on
held-out situations and, with --feedback, cross-validated agreement with the nurses.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import yaml

from falldet.data.records import load_index
from falldet.severity.model import DEFAULT_BANDS, SeverityModel, evaluate
from falldet.severity.teacher import dataset_kinematics, load_feedback, sample_situations


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/severity.yaml")
    ap.add_argument("--out", type=Path, help="model JSON (default: model: in the config)")
    ap.add_argument("--report", type=Path, default=Path("runs/severity/report.json"))
    ap.add_argument("--n", type=int, default=20000, help="sampled situations for the expert stage")
    ap.add_argument("--index", nargs="*", default=[], help="dataset indexes (data/index/*.jsonl) for real fall kinematics")
    ap.add_argument("--keypoints", type=Path, help="keypoint cache folder holding <dataset>/<video_id>.npy")
    ap.add_argument("--fps", type=float, default=30.0, help="fps of the keypoint cache")
    ap.add_argument("--feedback", type=Path, help="runs/alerts/feedback.jsonl (step 7 ratings) or any events file with nurse_severity")
    ap.add_argument("--feedback-weight", type=float, default=20.0, help="weight of one rated event vs one sampled situation")
    ap.add_argument("--red-weight", type=float, default=3.0,
                    help="extra weight on red situations: calling a red case amber is the costly mistake")
    ap.add_argument("--init", type=Path, help="start from this model (fine-tuning)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8")) if Path(args.config).exists() else {}
    out = args.out or Path(cfg.get("model", "configs/severity_model.json"))
    bands, zone_risk = cfg.get("bands", DEFAULT_BANDS), cfg.get("zone_risk", {})

    kin = None
    if args.index and args.keypoints:
        records = [r for p in args.index for r in load_index(p)]
        kin = dataset_kinematics(records, args.keypoints, args.fps) or None
    X, y, _ = sample_situations(args.n, kin, args.seed, zone_risk=zone_risk)
    Xte, yte, _ = sample_situations(max(1000, args.n // 5), kin, args.seed + 1, zone_risk=zone_risk)
    w = np.where(y >= 0.7, args.red_weight, 1.0)
    init = SeverityModel.load(args.init) if args.init else None

    report: dict = {"kinematics": "real fall clips" if kin else "parametric", "n_fall_clips": len(kin or [])}
    if args.feedback:
        Xf, yf = load_feedback(args.feedback, zone_risk)
        report["feedback_events"] = int(len(yf))
        if len(yf) >= 5:  # 5-fold cross-validation on the nurses' ratings
            folds = np.random.default_rng(args.seed).permutation(len(yf)) % 5
            pred_X, pred_y = [], []
            for k in range(5):
                tr = folds != k
                m = SeverityModel.fit(np.r_[X, Xf[tr]], np.r_[y, yf[tr]], np.r_[w, args.feedback_weight * np.where(yf[tr] >= 0.7, args.red_weight, 1.0)],
                                      init=init, bands=bands, zone_risk=zone_risk)
                pred_X.append(m.predict_array(Xf[~tr]))
                pred_y.append(yf[~tr])
            before = init or SeverityModel.fit(X, y, w, bands=bands, zone_risk=zone_risk)
            report["nurse_agreement_before"] = evaluate(before, Xf, yf)
            band = np.vectorize(SeverityModel({}, 0.0, bands).band)
            p, t = np.concatenate(pred_X), 100 * np.concatenate(pred_y)
            report["nurse_agreement_cv"] = {"mae_points": round(float(np.abs(p - t).mean()), 2),
                                            "band_agreement": round(float((band(p) == band(t)).mean()), 4)}
        if len(yf):
            X, y, w = np.r_[X, Xf], np.r_[y, yf], np.r_[w, args.feedback_weight * np.where(yf >= 0.7, args.red_weight, 1.0)]

    model = SeverityModel.fit(X, y, w, init=init, bands=bands, zone_risk=zone_risk,
                              meta={"trained_on": report["kinematics"], "n": int(len(y)), "feedback": report.get("feedback_events", 0)})
    report["expert_agreement_test"] = evaluate(model, Xte, yte)
    report["weights"], report["bias"] = model.weights, model.bias
    model.save(out)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
