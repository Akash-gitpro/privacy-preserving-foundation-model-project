"""Made-up inputs for ``scripts/eval_tables.py --sample``: shows every table's layout before real runs exist.

Everything written here is random. Tables built from it are stamped
"SAMPLE DATA" in every format. The files mimic exactly what the real scripts
write (results.json, test_probs_*.npy, test_windows.json, benchmark JSON,
severity report, pre-fall JSON, risk JSON, runs/alerts, events + trials), so
``--sample`` also checks the whole table pipeline end to end.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np

from .metrics import false_alarms_per_hour, hard_negative_metrics, video_level, window_metrics

FALL_SETS = ("urfall", "gmdcsa24", "le2i")
HN_ACTIVITIES = ("prayer", "yoga", "sleeping", "floorsit", "stretching")


def _videos(rng: np.random.Generator) -> dict[str, dict]:
    v = {}
    for ds in FALL_SETS:
        for i in range(12):
            fall = i % 2 == 0
            v[f"{ds}/v{i:02d}"] = {"dataset": ds, "subject": f"s{i % 4}", "has_fall": fall, "hard_negative": False,
                                    "activity": "fall" if fall else "walking", "view": "", "fall_segments": [[8.0, 14.0]] if fall else []}
    for j, a in enumerate(HN_ACTIVITIES * 3):
        ds = "custom" if a in ("prayer", "floorsit") else "kinetics_neg"
        v[f"{ds}/{a}_{j:02d}"] = {"dataset": ds, "subject": f"h{j}", "has_fall": False, "hard_negative": True, "activity": a,
                                   "view": "", "fall_segments": []}
    return v


def _windows(videos: dict[str, dict], rng: np.random.Generator) -> list[list]:
    ws = []
    for uid, v in videos.items():
        n = int(rng.integers(60, 200))  # 16-55 s per video
        for k in range(n):
            start = 8 * k
            t0, t1 = start / 30, (start + 32) / 30
            lab = int(v["has_fall"] and any(a <= (t0 + t1) / 2 <= b for a, b in v["fall_segments"]))
            ws.append([uid, start, lab])
    return ws


def _probs(ws: list[list], videos: dict, skill: float, hn_skill: float, rng: np.random.Generator) -> np.ndarray:
    p = []
    for uid, _, lab in ws:
        hn = videos[uid]["hard_negative"]
        mu = skill if lab else (1 - hn_skill if hn else 1 - skill)
        sd = 0.18 if lab else (0.16 if hn else 0.09)
        p.append(np.clip(rng.normal(mu, sd), 0.001, 0.999))
    return np.asarray(p)


def _block(ws, videos, p, arch, params, rng, unc=False, **extra) -> dict:
    from ..data.windows import Window

    W = [Window(u, s, lab) for u, s, lab in ws]
    y = np.array([w.label for w in W])
    hf = {u: v["has_fall"] for u, v in videos.items()}
    hn = {u: v["hard_negative"] for u, v in videos.items()}
    b = {"arch": arch, "params": params, "test": window_metrics(y, p), "test_video": video_level(W, p, hf),
         "test_alarms": false_alarms_per_hour(W, p, hf, 30, 32), "test_hard_negatives": hard_negative_metrics(W, p, hn)} | extra
    if unc:
        conf = round(float(rng.uniform(0.15, 0.25)), 4)
        b["uncertainty"] = {"calibration": {"temperature": round(float(rng.uniform(1.2, 2.2)), 3), "mc_samples": 10},
                            "test": {"ece_before": round(float(rng.uniform(0.08, 0.15)), 4), "ece_after": round(float(rng.uniform(0.02, 0.05)), 4),
                                     "nll_before": round(float(rng.uniform(0.3, 0.5)), 4), "nll_after": round(float(rng.uniform(0.2, 0.3)), 4),
                                     "confident_share": conf, "uncertain_share": round(float(rng.uniform(0.05, 0.12)), 4),
                                     "confident_precision": round(float(rng.uniform(0.93, 0.99)), 4),
                                     "fall_recall_any_alarm": round(float(rng.uniform(0.95, 0.99)), 4), "missed_falls": int(rng.integers(1, 6)),
                                     "no_fall_clips_alerted_directly": int(rng.integers(1, 8)),
                                     "no_fall_clips_sent_to_voice_check": int(rng.integers(10, 40)),
                                     "mean_std_errors": round(float(rng.uniform(0.12, 0.2)), 4),
                                     "mean_std_correct": round(float(rng.uniform(0.03, 0.06)), 4)}}
    return b


def _write_run(root: Path, name: str, meta: dict, models: dict[str, tuple], videos, ws, rng) -> Path:
    d = root / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    res = {"meta": meta}
    for key, (arch, params, skill, hn_skill, unc, extra) in models.items():
        p = _probs(ws, videos, skill, hn_skill, rng)
        np.save(d / f"test_probs_{key}.npy", p)
        res[key] = _block(ws, videos, p, arch, params, rng, unc, **extra)
    (d / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (d / "test_windows.json").write_text(json.dumps({"windows": ws, "videos": videos, "settings": {
        "fps": 30, "window": 32, "stride": 8, "threshold": 0.5, "min_consecutive": 2}}), encoding="utf-8")
    return d


def make_sample_inputs(root: str | Path, seed: int = 0) -> dict:
    """Write made-up inputs under ``root`` and return the eval_tables config that points at them."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    videos = _videos(rng)
    ws = _windows(videos, rng)
    datasets = [*FALL_SETS, "kinetics_neg", "custom"]
    meta = {"datasets": datasets, "protocol": "within", "test_dataset": None, "privacy": "rgb", "seed": 42}
    T = ("videomae_base_lora", 86_200_000, 0.86, 0.80, False, {})
    _write_run(root, "hardneg", meta, {"lora": T, "baseline": ("videomae_base_frozen_lr", 86_200_000, 0.74, 0.62, False, {})}, videos, ws, rng)
    _write_run(root, "hardneg_student", meta, {"student": ("x3d_s", 3_000_000, 0.82, 0.78, True, {"hard_neg_weight": 2.0})}, videos, ws, rng)
    _write_run(root, "hardneg_pose", meta | {"privacy": "keypoints"}, {"pose_stgcn": ("stgcn", 290_000, 0.76, 0.70, True, {})}, videos, ws, rng)
    _write_run(root, "hardneg_pose_kd", meta | {"privacy": "keypoints"},
               {"pose_stgcn": ("stgcn", 290_000, 0.79, 0.73, True, {"cross_modal_kd": True})}, videos, ws, rng)
    sk = meta | {"privacy": "skeleton"}
    _write_run(root, "hardneg_skeleton", sk, {"lora": ("videomae_base_lora", 86_200_000, 0.83, 0.79, False, {})}, videos, ws, rng)
    _write_run(root, "hardneg_skeleton_student", sk, {"student": ("x3d_s", 3_000_000, 0.80, 0.77, True, {"hard_neg_weight": 2.0})},
               videos, ws, rng)
    for ds in FALL_SETS:
        sub = {u: v for u, v in videos.items() if v["dataset"] == ds or v["hard_negative"]}
        sws = [w for w in ws if w[0] in sub]
        _write_run(root, f"hardneg_cross/{ds}", meta | {"protocol": "lodo", "test_dataset": ds},
                   {"lora": ("videomae_base_lora", 86_200_000, float(rng.uniform(0.68, 0.78)), 0.75, False, {})}, sub, sws, rng)

    res = root / "results"
    res.mkdir(parents=True, exist_ok=True)
    benches = []
    for label, scale, prec in (("RTX 3050 Ti laptop", 1.0, "fp16"), ("i7-11800H CPU", 9.0, "fp32"), ("Colab T4", 0.7, "fp16")):
        rows = []
        for model, kind, ms, params in (("videomae_base", "video", 95, 86.2e6), ("x3d_s", "video", 11, 3.0e6), ("x3d_xs", "video", 6, 3.0e6),
                                        ("stgcn", "pose", 1.6, 0.29e6), ("gru", "pose", 0.9, 0.51e6)):
            lat = round(ms * scale * float(rng.uniform(0.9, 1.1)), 2)
            rows.append({"model": model, "kind": kind, "latency_ms": lat, "p95_ms": round(lat * 1.15, 2),
                         "clips_per_s": round(1000 / lat, 1), "params": int(params), "precision": prec})
        lat = round(14 * scale * float(rng.uniform(0.9, 1.1)), 2)
        rows.append({"model": "yolo11n-pose @640", "kind": "detector", "latency_ms": lat, "p95_ms": round(lat * 1.2, 2),
                     "fps": round(1000 / lat, 1), "params": 2_900_000})
        p = res / f"bench_{label.split()[0].lower()}.json"
        p.write_text(json.dumps({"environment": {"label": label, "device": "cuda" if prec == "fp16" else "cpu"}, "results": rows}), encoding="utf-8")
        benches.append(str(p))

    sev = root / "runs" / "hardneg_severity" / "report.json"
    sev.parent.mkdir(parents=True, exist_ok=True)
    sev.write_text(json.dumps({"kinematics": "real fall clips", "n_fall_clips": 41, "feedback_events": 24,
                               "expert_agreement_test": {"n": 4000, "mae_points": 4.1, "spearman": 0.96, "band_agreement": 0.91,
                                                         "band_too_low": 0.03, "red_recall": 0.95},
                               "nurse_agreement_before": {"n": 24, "mae_points": 13.2, "spearman": 0.71, "band_agreement": 0.67,
                                                          "band_too_low": 0.17, "red_recall": 0.75},
                               "nurse_agreement_cv": {"mae_points": 8.4, "band_agreement": 0.79}}), encoding="utf-8")

    def pre(n, w, b, lead, adl, hn):
        return {"fall_videos": n, "warned_share": w, "warned_before_start_share": b, "median_lead_s": lead, "falls_with_alarm": n,
                "warned_before_alarm_share": w, "median_lead_over_alarm_s": round(lead + 1.1, 2), "adl_warnings_per_hour": adl,
                "hard_neg_warnings_per_hour": hn}
    (res / "prefall.json").write_text(json.dumps({"summary": pre(48, 0.44, 0.21, 0.35, 1.8, 3.9),
                                                  "by_dataset": {"urfall": pre(15, 0.4, 0.2, 0.3, 1.2, None),
                                                                 "gmdcsa24": pre(17, 0.47, 0.24, 0.42, 2.1, None),
                                                                 "le2i": pre(16, 0.44, 0.19, 0.33, 2.0, None)}}), encoding="utf-8")

    from ..risk.score import fall_risk

    risk = {}
    for cam, speed, rise, unsteady in (("room1", 1.05, 1.6, 0), ("room2", 0.62, 3.4, 4)):
        recs = [{"kind": "walk", "speed_mps": speed + float(rng.normal(0, 0.05)), "step_cv": 0.04 + (1.0 - speed) * 0.08,
                 "cadence": 100, "sway_deg": 4.0} for _ in range(20)]
        recs += [{"kind": "sit_to_stand", "rise_s": rise} for _ in range(6)] + [{"kind": "warning", "type": "unsteady"}] * unsteady
        r = fall_risk(recs, 7.0)
        r["daily"] = [{"day": f"2026-12-{d:02d}", "score": max(0, (r["score"] or 0) - 6 + d - 8)} for d in range(8, 15)]
        risk[cam] = r
    (res / "risk.json").write_text(json.dumps(risk), encoding="utf-8")

    alerts = root / "runs" / "alerts"
    alerts.mkdir(parents=True, exist_ok=True)
    base = dt.datetime(2026, 12, 8, 9, 0).timestamp()
    incs, log = {}, []
    states = ["resolved"] * 9 + ["false_alarm"] * 3 + ["cancelled"] * 2
    for i, st in enumerate(states, 1):
        t0 = base + i * 36000 + float(rng.uniform(0, 3000))
        acc = None if st == "cancelled" else t0 + float(rng.uniform(25, 140))
        incs[str(i)] = {"incident": i, "type": "fall" if i % 4 else "bed_exit", "state": st, "level": int(acc is not None and acc - t0 > 120),
                        "opened": t0, "accepted_at": acc, "closed_at": (acc or t0) + 200, "responder": "nurse_asha" if acc else None,
                        "reminders": int(((acc or t0 + 30) - t0) // 60), "band": "red" if i % 5 == 0 else "amber", "room": "room1"}
        log += [{"t": t0, "incident": i, "event": "opened"}, {"t": t0 + float(rng.uniform(0.3, 1.5)), "incident": i, "event": "sent"}]
    (alerts / "incidents.json").write_text(json.dumps(incs), encoding="utf-8")
    (alerts / "log.jsonl").write_text("\n".join(json.dumps(x) for x in log) + "\n", encoding="utf-8")

    trials, events = [], []
    t = dt.datetime(2026, 12, 14, 10, 0)
    plan = ["fall"] * 10 + ["lying"] * 4 + ["prayer"] * 4 + ["bed_exit"] * 3 + ["near_fall"] * 3
    for k, truth in enumerate(plan, 1):
        start, end = t + dt.timedelta(minutes=3 * k), t + dt.timedelta(minutes=3 * k + 1)
        fall_t = start + dt.timedelta(seconds=20) if truth == "fall" else None
        people = 2 if k % 4 == 0 else 1
        privacy = "skeleton" if k % 2 else "blur_face"
        trials.append({"trial": k, "camera": "room1", "start": start.strftime("%Y-%m-%d %H:%M:%S"), "end": end.strftime("%Y-%m-%d %H:%M:%S"),
                       "fall_time": fall_t.strftime("%Y-%m-%d %H:%M:%S") if fall_t else "", "truth": truth, "people": people,
                       "privacy": privacy, "model": "student", "notes": "sample"})
        if truth == "fall" and k != 7:
            at = fall_t + dt.timedelta(seconds=float(rng.uniform(1.5, 6)))
            events.append({"kind": "alert", "camera": "room1", "time": at.strftime("%Y-%m-%d %H:%M:%S"), "delay_s": 0.0, "band": "amber"})
        elif truth == "lying" and k == 12:
            at = start + dt.timedelta(seconds=30)
            events.append({"kind": "cancelled", "camera": "room1", "time": at.strftime("%Y-%m-%d %H:%M:%S")})
        elif truth == "prayer" and k == 16:
            events.append({"kind": "alert", "camera": "room1", "time": (start + dt.timedelta(seconds=40)).strftime("%Y-%m-%d %H:%M:%S")})
        elif truth in ("bed_exit", "near_fall") and k != 23:
            typ = "bed_exit" if truth == "bed_exit" else "unsteady"
            events.append({"kind": "warning", "type": typ, "camera": "room1",
                           "time": (start + dt.timedelta(seconds=22)).strftime("%Y-%m-%d %H:%M:%S")})
    with open(res / "trials.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(trials[0]))
        w.writeheader()
        w.writerows(trials)
    (root / "runs" / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    counts = {u: {"p90": (2 if v["dataset"] == "kinetics_neg" and i % 2 else 3 if i % 7 == 0 else 1)} for i, (u, v) in enumerate(videos.items())}
    (root / "runs" / "hardneg" / "people_counts.json").write_text(json.dumps(counts), encoding="utf-8")

    r = root.as_posix()
    return {"runs": [f"{r}/runs/hardneg*", f"{r}/runs/hardneg_cross/*"], "bench": benches, "severity_report": str(sev),
            "prefall": f"{r}/results/prefall.json", "people_counts": f"{r}/runs/hardneg/people_counts.json",
            "risk_report": f"{r}/results/risk.json", "alerts_dir": f"{r}/runs/alerts", "events": f"{r}/runs/events.jsonl",
            "trials": f"{r}/results/trials.csv", "bootstrap": 200}
