"""The step 9 report tables, one function each. Every function takes already-loaded inputs and returns a :class:`Table`.

Inputs that are missing give a table with no rows and a note saying what to
run, so one command always produces the whole set.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .runs import ModelRun, RunOutput, bootstrap, subset_scores
from .tables import Table

PRIVACY_TEXT = {
    "rgb": "full video",
    "blur_face": "video, faces blurred",
    "skeleton": "skeleton drawing only",
    "keypoints": "17 body points (numbers only)",
}
PRIVACY_ORDER = ("rgb", "blur_face", "skeleton", "keypoints")
HN_DATASETS = ("kinetics_neg", "custom")


def _r(x: Any, d: int = 3) -> Any:
    return round(float(x), d) if isinstance(x, (int, float)) and x is not None and not (isinstance(x, float) and np.isnan(x)) else x


def _bench_lookup(bench: dict | None, arch: str) -> dict | None:
    if not bench:
        return None
    from .compare import BENCH_NAME

    name = BENCH_NAME.get(arch, arch)
    return next((r for r in bench["results"] if r["model"] == name), None)


def _device_name(bench: dict) -> str:
    env = bench.get("environment", {})
    if env.get("label"):
        return env["label"]
    if env.get("gpu"):
        return env["gpu"]
    return f"CPU {env.get('cpu') or ''}".strip() if env.get("device", "cpu") == "cpu" else env.get("device", "?")


def label(m: ModelRun) -> str:
    """Model name, with the privacy level when it is not the model's natural input."""
    return m.label + ("" if m.privacy in ("rgb", "keypoints") else f" ({PRIVACY_TEXT.get(m.privacy, m.privacy)})")


def all_models(runs: list[RunOutput]) -> list[ModelRun]:
    """Every model of every run, without the duplicates (a teacher block repeated inside a student run is dropped)."""
    seen, out = set(), []
    for run in runs:
        for m in run.models:
            key = (m.block.get("arch", m.name), bool(m.block.get("cross_modal_kd")), m.privacy, m.test_set)
            if key in seen:
                continue
            seen.add(key)
            out.append(m)
    return out


def _run_of(runs: list[RunOutput], m: ModelRun) -> RunOutput:
    return next(r for r in runs if any(x is m for x in r.models))


def _settings(run: RunOutput, defaults: dict) -> tuple[float, int, float, int]:
    s = {k: v for k, v in (run.settings or {}).items() if v is not None}
    return (float(s.get("threshold", defaults["threshold"])), int(s.get("min_consecutive", defaults["min_consecutive"])),
            float(s.get("fps", defaults["fps"])), int(s.get("window", defaults["window"])))


# ---------------------------------------------------------------------------- T1 models


def models_table(runs: list[RunOutput], bench: dict | None, opts: dict) -> Table:
    """Teacher vs student vs pose baseline on the same test videos (within-dataset, every privacy level)."""
    hours = float(opts["active_hours_per_day"])
    rows = []
    for m in all_models(runs):
        if m.meta.get("protocol") == "lodo":
            continue
        run = _run_of(runs, m)
        th, mc, fps, win = _settings(run, opts)
        b = m.block
        f1 = (b["test"]["f1"], None, None)
        vr = b.get("test_video", {}).get("video_recall")
        fa_h = b.get("test_alarms", {}).get("false_alarms_per_hour")
        if m.probs is not None and opts["bootstrap"] > 0:
            ci = bootstrap(run.windows, m.probs, run.has_fall(), th, mc, fps, win, n=int(opts["bootstrap"]), seed=0)
            f1, vr = ci["f1"], ci["video_recall"]
            fa_h = ci["false_alarms_per_hour"]
        arch = b.get("arch", m.name)
        bb = _bench_lookup(bench, arch)
        params = b.get("params") or (bb or {}).get("params")
        fa_day = tuple(None if v is None else _r(v * hours, 2) for v in fa_h) if isinstance(fa_h, tuple) else \
            (None if fa_h is None else _r(fa_h * hours, 2))
        rows.append({
            "Model": m.label, "Input": PRIVACY_TEXT.get(m.privacy, m.privacy), "Test set": m.test_set,
            "Params (M)": _r(params / 1e6, 2) if params else None,
            "Clip F1": f1, "Precision": b["test"]["precision"], "Recall": b["test"]["recall"], "AUC": b["test"]["auc"],
            "Falls caught (videos)": vr, "False alarms / day": fa_day,
            "Hard-neg. alarm rate": b.get("test_hard_negatives", {}).get("hard_neg_alarm_rate"),
            "Non-fall hours": b.get("test_alarms", {}).get("nonfall_hours"),
            "Latency (ms)": (bb or {}).get("latency_ms"), "Clips / s": (bb or {}).get("clips_per_s"),
            "_role": m.role, "_privacy": m.privacy,
        })
    order = {"teacher": 0, "baseline": 1, "student": 2, "pose": 3}
    rows.sort(key=lambda r: (PRIVACY_ORDER.index(r["_privacy"]) if r["_privacy"] in PRIVACY_ORDER else 9, order.get(r["_role"], 5)))
    notes = [
        "Clip F1 / precision / recall / AUC: every ~1 s clip of the test videos. Falls caught: share of fall videos that raised an alarm "
        f"(two positive clips in a row). False alarms / day = alarms per hour of non-fall video x {hours:g} active hours; "
        "Non-fall hours = how much non-fall test video that rests on. Short public clips and many look-alikes make it a rough, "
        "pessimistic estimate; the alerts table gives the real number from use.",
        "Hard-neg. alarm rate: share of look-alike videos (lying down on purpose, yoga, prayer, floor sitting) that raised an alarm.",
        "Test videos come from subjects never seen in training; teacher, student and pose model use the same split.",
    ]
    if any(isinstance(r["Clip F1"], tuple) and r["Clip F1"][1] is not None for r in rows):
        notes.append(f"[a, b] = 95% bootstrap interval over test videos ({int(opts['bootstrap'])} resamples).")
    if bench:
        notes.append(f"Speed: batch 1 on {_device_name(bench)}, see the latency table for other devices.")
    cols = ["Model", "Input", "Params (M)", "Clip F1", "Precision", "Recall", "AUC", "Falls caught (videos)",
            "False alarms / day", "Non-fall hours", "Hard-neg. alarm rate", "Latency (ms)", "Clips / s"]
    if len({r["Test set"] for r in rows}) > 1:
        cols.insert(2, "Test set")
    if not rows:
        notes.append("Train with the Colab notebook (or scripts/train.py, train_student.py, train_pose.py) and list the run folders under runs:.")
    return Table("t1_models", "Teacher vs distilled student vs pose baseline", cols, rows, notes)


# ---------------------------------------------------------------------------- T2 cross-dataset


def cross_dataset_table(runs: list[RunOutput]) -> Table:
    """Leave-one-dataset-out: F1 on a dataset never seen in training, next to the within-dataset F1."""
    lodo = [m for m in all_models(runs) if m.meta.get("protocol") == "lodo"]
    within = {(m.block.get("arch", m.name), m.privacy): m.block["test"]["f1"] for m in all_models(runs) if m.meta.get("protocol") != "lodo"}
    sets = sorted({m.meta.get("test_dataset") for m in lodo})
    by: dict[tuple[str, str], dict] = defaultdict(dict)
    for m in lodo:
        by[(m.label, m.privacy)][m.meta.get("test_dataset")] = (m.block["test"]["f1"], m.block.get("test_video", {}).get("video_recall"))
    rows = []
    for (label, privacy), d in by.items():
        arch = next(m.block.get("arch", m.name) for m in lodo if m.label == label)
        f1s = [d[s][0] for s in sets if s in d]
        row: dict[str, Any] = {"Model": label + ("" if privacy == "rgb" else f" ({privacy})")}
        for s in sets:
            row[f"F1 unseen {s}"] = d.get(s, (None,))[0]
        mean = float(np.mean(f1s)) if f1s else None
        row["Mean F1 (unseen)"] = _r(mean)
        vr = [d[s][1] for s in sets if s in d and d[s][1] is not None]
        row["Mean falls caught"] = _r(float(np.mean(vr))) if vr else None
        w = within.get((arch, privacy))
        row["F1 within (seen datasets)"] = w
        row["Drop"] = _r(w - mean) if w is not None and mean is not None else None
        rows.append(row)
    cols = ["Model"] + [f"F1 unseen {s}" for s in sets] + ["Mean F1 (unseen)", "Mean falls caught", "F1 within (seen datasets)", "Drop"]
    notes = ["Each column: trained on every other fall dataset (+ hard negatives), tested on this one, which differs in camera, room and actors.",
             "Drop = within-dataset F1 minus mean unseen-dataset F1: how much worse it gets in a new room."]
    if not rows:
        notes.append("Run the notebook with RUN_CROSS = True (or scripts/eval_cross_dataset.py) and add runs/<RUN>_cross/* under runs:.")
    return Table("t2_cross_dataset", "Cross-dataset generalisation (leave one dataset out)", cols, rows, notes)


# ---------------------------------------------------------------------------- T3 privacy


def privacy_table(runs: list[RunOutput], opts: dict) -> Table:
    """Same model family on full video, blurred faces, skeleton video and keypoints: what privacy costs in accuracy."""
    hours = float(opts["active_hours_per_day"])
    ms = [m for m in all_models(runs) if m.meta.get("protocol") != "lodo"]
    rgb_f1 = {m.role: m.block["test"]["f1"] for m in ms if m.privacy == "rgb" and m.role in ("teacher", "student")}
    best_rgb = max(rgb_f1.values()) if rgb_f1 else None
    rows = []
    for m in ms:
        if m.role not in ("teacher", "student", "pose"):
            continue
        ref = rgb_f1.get(m.role) if m.role != "pose" else best_rgb
        f1 = m.block["test"]["f1"]
        fa = m.block.get("test_alarms", {}).get("false_alarms_per_hour")
        rows.append({
            "Model": m.label, "What the model sees": PRIVACY_TEXT.get(m.privacy, m.privacy),
            "Raw video stored or sent": "no" if m.privacy != "rgb" else "no (filtered before display)",
            "Clip F1": f1, "Falls caught (videos)": m.block.get("test_video", {}).get("video_recall"),
            "False alarms / day": _r(fa * hours, 2) if fa is not None else None,
            "F1 change vs full video": _r(f1 - ref) if ref is not None and m.privacy != "rgb" else None,
            "_k": (PRIVACY_ORDER.index(m.privacy) if m.privacy in PRIVACY_ORDER else 9, {"teacher": 0, "student": 1}.get(m.role, 2)),
        })
    rows.sort(key=lambda r: r["_k"])
    notes = ["The live system never stores or sends raw frames in any mode: alerts carry the privacy-filtered snapshot only.",
             "F1 change: against the same model trained on full video (pose model: against the best full-video model)."]
    if not any(r["What the model sees"] != PRIVACY_TEXT["rgb"] for r in rows):
        notes.append("Only full-video runs found: run the notebook with RUN_PRIVACY = True to add the skeleton rows.")
    return Table("t3_privacy", "Privacy level vs accuracy", ["Model", "What the model sees", "Clip F1", "Falls caught (videos)",
                 "False alarms / day", "F1 change vs full video"], rows, notes)


# ---------------------------------------------------------------------------- T4 hard negatives


def _activity_group(a: str) -> str:
    a = (a or "").lower()
    for key, group in (("pray", "prayer / namaz"), ("namaz", "prayer / namaz"), ("yoga", "yoga / stretching"),
                       ("stretch", "yoga / stretching"), ("floor", "floor sitting / kneeling"), ("kneel", "floor sitting / kneeling"),
                       ("sit", "floor sitting / kneeling"), ("sleep", "lying down on purpose"), ("lying", "lying down on purpose"),
                       ("lie", "lying down on purpose"), ("bed", "lying down on purpose"), ("situp", "exercise on the floor"),
                       ("push", "exercise on the floor"), ("crawl", "exercise on the floor")):
        if key in a:
            return group
    return "other look-alike" if a else "unlabelled"


def hard_negative_table(runs: list[RunOutput]) -> Table:
    """Lying != fall: alarm rate on each kind of look-alike activity, per model."""
    rows, groups_all = [], Counter()
    for m in all_models(runs):
        if m.meta.get("protocol") == "lodo":
            continue
        run = _run_of(runs, m)
        trained_hn = any(d in m.meta.get("datasets", []) for d in HN_DATASETS)
        row: dict[str, Any] = {"Model": label(m),
                               "Trained with hard negatives": trained_hn,
                               "Hard-neg. weight": m.block.get("hard_neg_weight"),
                               "All look-alikes": m.block.get("test_hard_negatives", {}).get("hard_neg_alarm_rate")}
        if m.probs is not None and run.videos:
            th = float(run.settings.get("threshold") or 0.5)
            mc = int(run.settings.get("min_consecutive") or 2)
            hf = run.has_fall()
            groups: dict[str, set[str]] = defaultdict(set)
            for u, v in run.videos.items():
                if v.get("hard_negative") and not v.get("has_fall"):
                    groups[_activity_group(v.get("activity", ""))].add(u)
            for g, uids in groups.items():
                s = subset_scores(run.windows, m.probs, hf, uids, th, mc)
                if s:
                    row[g] = s["false_alarm_rate"]
                    groups_all[g] = max(groups_all[g], s["videos"])
            normal = {u for u, v in run.videos.items() if not v.get("hard_negative") and not v.get("has_fall")}
            s = subset_scores(run.windows, m.probs, hf, normal, th, mc)
            row["Ordinary daily activity"] = s.get("false_alarm_rate") if s else None
        rows.append(row)
    gcols = [f"{g}" for g, _ in groups_all.most_common()]
    cols = ["Model", "Trained with hard negatives", "Hard-neg. weight", "All look-alikes"] + gcols + ["Ordinary daily activity"]
    notes = ["Each cell: share of test videos of that activity in which the model raised a fall alarm (lower is better).",
             "Look-alikes come from Kinetics (yoga, sleeping, stretching, sit-ups...) and your own clips in data/raw/custom "
             "(prayer_*, namaz_*, floorsit_*, kneel_*, lying_*)."]
    if groups_all:
        notes.append("Test videos per activity: " + ", ".join(f"{g} {n}" for g, n in groups_all.most_common()) + ".")
    else:
        notes.append("Per-activity columns need test_probs_*.npy + test_windows.json in the run folders (new runs write both; "
                     "older runs: scripts/export_test_windows.py).")
    return Table("t4_hard_negatives", "Lying is not falling: alarms on look-alike activities", cols, rows, notes)


# ---------------------------------------------------------------------------- T5 uncertainty


def uncertainty_table(runs: list[RunOutput], opts: dict) -> Table:
    rows = []
    for m in all_models(runs):
        unc = m.block.get("uncertainty")
        if not unc or "test" not in unc:
            continue
        t, c = unc["test"], unc.get("calibration", {})
        rows.append({
            "Model": label(m),
            "Temperature": c.get("temperature"), "MC passes": c.get("mc_samples"),
            "ECE before": t.get("ece_before"), "ECE after": t.get("ece_after"),
            "NLL before": t.get("nll_before"), "NLL after": t.get("nll_after"),
            "Alert at once": t.get("confident_share"), "Ask 'are you okay?'": t.get("uncertain_share"),
            "Precision of instant alerts": t.get("confident_precision"),
            "Falls caught (any band)": t.get("fall_recall_any_alarm"), "Falls missed (clips)": t.get("missed_falls"),
            "Non-fall clips alerted": t.get("no_fall_clips_alerted_directly"),
            "Non-fall clips to voice check": t.get("no_fall_clips_sent_to_voice_check"),
            "Spread on errors / correct": (f"{t['mean_std_errors']:.3f} / {t['mean_std_correct']:.3f}"
                                            if t.get("mean_std_errors") is not None and t.get("mean_std_correct") is not None else None),
        })
    cols = ["Model", "Temperature", "ECE before", "ECE after", "NLL before", "NLL after", "Alert at once", "Ask 'are you okay?'",
            "Precision of instant alerts", "Falls caught (any band)", "Falls missed (clips)", "Non-fall clips alerted",
            "Non-fall clips to voice check", "Spread on errors / correct"]
    notes = ["Temperature and the two thresholds are fitted on validation clips only; numbers here are on the test clips.",
             "ECE = expected calibration error (lower = probabilities can be trusted). Alert at once / Ask: share of test clips "
             "in each band. Non-fall clips sent to the voice check are false alarms staff never see if the person answers 'okay' "
             "and the camera sees them upright.",
             "Spread: mean MC-dropout standard deviation on wrong vs right clips; higher on errors = the uncertainty is informative."]
    if not rows:
        notes.append("Uncertainty is fitted automatically by train_student.py / train_pose.py (older runs: scripts/calibrate.py).")
    return Table("t5_uncertainty", "Uncertainty-aware alarms and the voice check", cols, rows, notes)


# ---------------------------------------------------------------------------- T6 severity


def severity_table(report: dict | None) -> Table:
    rows = []
    if report:
        for key, label in (("expert_agreement_test", "vs expert rules (held-out situations)"),
                           ("nurse_agreement_before", "vs nurse ratings, before fine-tuning"),
                           ("nurse_agreement_cv", "vs nurse ratings, after fine-tuning (5-fold CV)")):
            r = report.get(key)
            if r:
                rows.append({"Check": label, "Cases": r.get("n", report.get("feedback_events")), "MAE (points of 100)": r.get("mae_points"),
                             "Rank corr.": r.get("spearman"), "Band agreement": r.get("band_agreement"),
                             "Band too low": r.get("band_too_low"), "Red recall": r.get("red_recall")})
    notes = ["Band too low = a case shown one band milder than it is (the dangerous error). Red recall = share of red cases shown red.",
             f"Fall kinematics: {report.get('kinematics', '?')} ({report.get('n_fall_clips', 0)} real fall clips)." if report else
             "Run scripts/train_severity.py (the notebook does it after the pose model) and point severity_report: at its report.json.",
             "Expert rules are documented in docs/severity.md; agreement with them checks the learned model, not clinical truth. "
             "Nurse-rating rows appear once alerts have been rated in Telegram / the dashboard."]
    return Table("t6_severity", "Learned severity score (0-100) agreement", ["Check", "Cases", "MAE (points of 100)", "Rank corr.",
                 "Band agreement", "Band too low", "Red recall"], rows, notes)


# ---------------------------------------------------------------------------- T7 latency


def latency_table(benches: list[dict]) -> Table:
    devices = [_device_name(b) + f" ({b['results'][0].get('precision', '')})" if b.get("results") else _device_name(b) for b in benches]
    by: dict[str, dict] = {}
    for dev, b in zip(devices, benches, strict=True):
        for r in b.get("results", []):
            row = by.setdefault(r["model"], {"Model": r["model"], "Params (M)": _r(r["params"] / 1e6, 2), "_kind": r["kind"]})
            row[f"{dev} ms"] = r["latency_ms"]
            row[f"{dev} per s"] = r.get("clips_per_s", r.get("fps"))
    rows = sorted(by.values(), key=lambda r: ({"video": 0, "pose": 1, "detector": 2}.get(r["_kind"], 3), -(r["Params (M)"] or 0)))
    cols = ["Model", "Params (M)"] + [c for d in devices for c in (f"{d} ms", f"{d} per s")]
    notes = ["Batch 1, mean of 30 runs after warm-up; video models per clip, YOLO-pose per frame (needed by every model for tracking "
             "and the privacy filter). Live rate is limited by YOLO-pose + the fall model on each new clip (every ~0.27 s)."]
    if not rows:
        notes.append("Run scripts/benchmark.py on each device (--out results/bench_<device>.json) and list the files under bench:.")
    return Table("t7_latency", "Speed on each device", cols, rows, notes)


# ---------------------------------------------------------------------------- T8 pre-fall


def prefall_table(prefall: dict | None) -> Table:
    rows = []
    if prefall:
        for name, s in [("All datasets", prefall.get("summary", {}))] + sorted(prefall.get("by_dataset", {}).items()):
            if not s:
                continue
            rows.append({"Data": name, "Fall videos": s.get("fall_videos"), "Warned around the fall": s.get("warned_share"),
                         "Warned before fall start": s.get("warned_before_start_share"), "Median lead (s)": s.get("median_lead_s"),
                         "Warned before the fall alarm": s.get("warned_before_alarm_share"),
                         "Median gain over alarm (s)": s.get("median_lead_over_alarm_s"),
                         "False warnings / h (daily activity)": s.get("adl_warnings_per_hour"),
                         "False warnings / h (look-alikes)": s.get("hard_neg_warnings_per_hour")})
    notes = ["Warned around the fall: an unsteady warning between 3 s before and 1 s after the annotated fall start. Lead > 0 = before it.",
             "Gain over alarm: how much earlier staff hear about it than from the fall alarm of the trained model (needs --run).",
             "The warning is a fixed rule (configs/risk.yaml), not trained on these videos. Public datasets mostly show acted, "
             "sudden falls, so a low early-warning share here is expected; near-falls in real wards are slower."]
    if not rows:
        notes.append("Run scripts/eval_prefall.py on the keypoint cache and point prefall: at its JSON.")
    return Table("t8_prefall", "Pre-fall (unsteady) warning on real falls", ["Data", "Fall videos", "Warned around the fall",
                 "Warned before fall start", "Median lead (s)", "Warned before the fall alarm", "Median gain over alarm (s)",
                 "False warnings / h (daily activity)", "False warnings / h (look-alikes)"], rows, notes)


# ---------------------------------------------------------------------------- T9 fall risk


REFERENCE_PROFILES = {  # inputs at published cut-offs, to show how the score behaves (not people)
    "Healthy older adult": {"speed_mps": 1.2, "step_cv": 0.025, "cadence": 112, "sway_deg": 2.5, "rise_s": 1.2, "unsteady": 0, "falls": 0},
    "Slowing down": {"speed_mps": 0.8, "step_cv": 0.05, "cadence": 98, "sway_deg": 5.0, "rise_s": 2.4, "unsteady": 0, "falls": 0},
    "Frail, near-falls": {"speed_mps": 0.55, "step_cv": 0.08, "cadence": 85, "sway_deg": 8.0, "rise_s": 3.5, "unsteady": 7, "falls": 0},
    "Frail, fell this week": {"speed_mps": 0.45, "step_cv": 0.10, "cadence": 78, "sway_deg": 9.0, "rise_s": 4.2, "unsteady": 10, "falls": 1},
}


def risk_reference_table(weights: dict | None = None) -> Table:
    """How the 0-100 score responds to typical gait profiles (made-up inputs at clinical cut-offs, computed with the real scorer)."""
    from ..risk.score import fall_risk

    rows = []
    for name, p in REFERENCE_PROFILES.items():
        recs = [{"kind": "walk", "speed_mps": p["speed_mps"], "step_cv": p["step_cv"], "cadence": p["cadence"], "sway_deg": p["sway_deg"]}] * 10
        recs += [{"kind": "sit_to_stand", "rise_s": p["rise_s"]}] * 4
        recs += [{"kind": "warning", "type": "unsteady"}] * p["unsteady"] + [{"kind": "fall"}] * p["falls"]
        r = fall_risk(recs, 7.0, weights)
        rows.append({"Profile": name, "Gait speed (m/s)": p["speed_mps"], "Step variability": p["step_cv"], "Chair rise (s)": p["rise_s"],
                     "Unsteady / week": p["unsteady"], "Falls": p["falls"], "Score": r["score"], "Band": r["band"], "Main reasons": r["reason"]})
    return Table("t9a_risk_reference", "Fall-risk score on reference gait profiles", list(rows[0]), rows,
                 ["Inputs are typical values at published cut-offs (gait speed < 0.8 m/s, chair rise > 2-3 s...), not measured people; "
                  "the scores are computed by the same code the live system uses. They check that the score ranks profiles as a clinician would."])


def risk_rooms_table(report: dict | None) -> Table:
    rows = []
    for cam, r in (report or {}).items():
        v = r.get("values", {})
        daily = [d["score"] for d in r.get("daily", []) if d.get("score") is not None]
        rows.append({"Room / camera": cam, "Score": r.get("score"), "Band": r.get("band"), "Walks": r.get("n_walks"), "Chair rises": r.get("n_rises"),
                     "Gait speed (m/s)": v.get("slow_gait"), "Step variability": v.get("irregular_steps"),
                     "Chair rise (s)": v.get("slow_chair_rise"), "Unsteady / day": v.get("near_falls"),
                     "Trend (first -> last day)": f"{daily[0]} -> {daily[-1]}" if len(daily) >= 2 else None, "Reason": r.get("reason")})
    notes = ["From the passive measurements the live demo stores in runs/risk/<camera>.jsonl (python scripts/risk_report.py --json results/risk.json)."]
    if not rows:
        notes.append("No measurements yet: run the live demo for a while (fall-risk measuring is on unless --no-risk), then scripts/risk_report.py --json.")
    return Table("t9b_risk_rooms", "Fall-risk score per room (measured)", ["Room / camera", "Score", "Band", "Walks", "Chair rises",
                 "Gait speed (m/s)", "Step variability", "Chair rise (s)", "Unsteady / day", "Trend (first -> last day)", "Reason"], rows, notes)


# ---------------------------------------------------------------------------- T10 alerts (in use)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def alerts_table(alerts_dir: Path | None) -> Table:
    from ..dashboard.data import load_incidents, summarize

    rows = []
    if alerts_dir and (alerts_dir / "incidents.json").exists():
        incs = load_incidents(alerts_dir)
        log = _read_jsonl(alerts_dir / "log.jsonl")
        opened = {r["incident"]: r["t"] for r in log if r.get("event") == "opened"}
        first_sent: dict[int, float] = {}
        for r in log:
            if r.get("event") == "sent" and r["incident"] not in first_sent:
                first_sent[r["incident"]] = r["t"]
        dispatch = [first_sent[i] - opened[i] for i in first_sent if i in opened]
        failed = sum(r.get("event") == "send_failed" for r in log)
        sent = sum(r.get("event") == "sent" for r in log)
        days = sorted({i["day"] for i in incs if i.get("day")})
        span = max(1, (dt.date.fromisoformat(days[-1]) - dt.date.fromisoformat(days[0])).days + 1) if days else 1
        for name, sub in [("All", incs)] + [(f"type: {t}", [i for i in incs if i.get("type") == t]) for t in ("fall", "bed_exit")]:
            s = summarize(sub)
            if not s["alerts"]:
                continue
            rows.append({"Incidents": name, "Alerts": s["alerts"], "Red": s["red"], "Days": span,
                         "False alarms (nurse-marked)": s["false_alarms"], "False-alarm share": s["false_alarm_rate"],
                         "False alarms / day": _r(s["false_alarms"] / span, 2), "Cancelled by voice check": s["states"]["cancelled"],
                         "Escalated": s["escalated"], "Median response (s)": s["response"]["median"], "90th pct response (s)": s["response"]["p90"],
                         "Median dispatch (s)": _r(statistics.median(dispatch), 2) if dispatch and name == "All" else None,
                         "Send failures": f"{failed}/{sent + failed}" if name == "All" else None})
    notes = ["From runs/alerts (incidents.json, log.jsonl) written by the alert service. Response = alert to 'I'm going'; "
             "dispatch = alert opened to first message handed to Telegram / WhatsApp / e-mail."]
    if not rows:
        notes.append("No incidents yet: run the demo with --alerts (or scripts/alert_service.py) during the live trials.")
    return Table("t10_alerts", "Alerts in use: false alarms and response", ["Incidents", "Alerts", "Red", "Days", "False alarms (nurse-marked)",
                 "False-alarm share", "False alarms / day", "Cancelled by voice check", "Escalated", "Median response (s)",
                 "90th pct response (s)", "Median dispatch (s)", "Send failures"], rows, notes)


# ---------------------------------------------------------------------------- T11 ladder


def ladder_table(escalation: dict, routes: dict | None = None) -> Table:
    """What the escalation ladder does in standard situations, run with a simulated clock on the real config."""
    from ..alerts.ladder import EscalationLadder

    cfg = dict(escalation) | {"routes": routes or {}}
    names = [lv.get("name", f"level {i}") for i, lv in enumerate(cfg.get("levels", []))]

    def run(band: str | None, actions: list[tuple[float, str, str]], horizon: float = 900.0) -> dict:
        lad = EscalationLadder(cfg)
        ev = {"kind": "alert", "key": 1, "case_id": 1, "camera": "room1", "reason": "fall", "priority": "high", "time": "", "t": 0.0}
        if band:
            ev["band"] = band
        msgs = lad.on_event(ev, 0.0)
        inc_id = next(iter(lad.incidents))
        acts = sorted(actions)
        t = 0.0
        while t <= horizon:
            while acts and acts[0][0] <= t:
                at, who, what = acts.pop(0)
                out, _ = lad.act(inc_id, who, what, at)
                msgs += out
            msgs += lad.tick(t)
            t += 1.0
        levels = {r["level"]: r["t"] for r in lad.log if r.get("event") == "level"}
        inc = lad.incidents[inc_id]
        return {"levels": levels, "messages": len(msgs), "reminders": inc.reminders, "state": inc.state}

    lv0 = cfg["levels"][0]["contacts"] if cfg.get("levels") else []
    a, b = (lv0 + lv0)[:2] if lv0 else ("", "")
    scenarios = [
        ("Nobody answers (amber)", None, []),
        ("Nobody answers (RED severity)", "red", []),
("Both ward nurses tap 'Can't, pass on' at 30 s" if b != a else f"{a} taps 'Can't, pass on' at 30 s", None, [(30.0, a, "pass")] + ([(30.0, b, "pass")] if b != a else [])),
        ("Nurse says 'I'm going' at 45 s, resolves at 4 min", None, [(45.0, a, "go"), (240.0, a, "done")]),
        ("Nurse says 'I'm going' at 45 s, never resolves", None, [(45.0, a, "go")]),
    ]
    rows = []
    for label, band, acts in scenarios:
        r = run(band, acts)
        row: dict[str, Any] = {"Scenario (first 15 min)": label}
        for i, n in enumerate(names):
            tl = r["levels"].get(i)
            row[f"{n} notified at"] = f"{tl:.0f} s" if tl is not None else "-"
        row["Reminders"], row["Messages"], row["State at 15 min"] = r["reminders"], r["messages"], r["state"]
        rows.append(row)
    cols = ["Scenario (first 15 min)"] + [f"{n} notified at" for n in names] + ["Reminders", "Messages", "State at 15 min"]
    notes = ["Simulated clock on the real escalation logic and configs/alerts.yaml (contacts and waits as configured): "
             "this is how the system behaves, not a measurement of people."]
    return Table("t11_ladder", "Escalation ladder behaviour", cols, rows, notes)


# ---------------------------------------------------------------------------- T12 people


def people_table(runs: list[RunOutput], counts: dict[str, dict] | None, trials: list[dict] | None = None) -> Table:
    """Accuracy vs number of people in view (test videos bucketed by how many people YOLO-pose sees)."""

    def bucket(n: float | int | None) -> str | None:
        if n is None:
            return None
        n = int(round(float(n)))
        return "0 (nobody found)" if n <= 0 else "1" if n == 1 else "2" if n == 2 else "3+"

    rows = []
    if counts:
        for m in all_models(runs):
            run = _run_of(runs, m)
            if m.probs is None or m.meta.get("protocol") == "lodo":
                continue
            groups: dict[str, set[str]] = defaultdict(set)
            for u in run.videos:
                c = counts.get(u)
                b = bucket(c.get("p90") if isinstance(c, dict) else c)
                if b:
                    groups[b].add(u)
            for b in sorted(groups):
                s = subset_scores(run.windows, m.probs, run.has_fall(), groups[b], float(run.settings.get("threshold") or 0.5),
                                  int(run.settings.get("min_consecutive") or 2))
                if s:
                    rows.append({"Source": "test videos", "Model": label(m), "People in view": b, "Videos": s["videos"],
                                 "Fall videos": s["fall_videos"], "Clip F1": s["f1"], "Falls caught": s["video_recall"],
                                 "False-alarm video rate": s["false_alarm_rate"]})
    for r in summarize_trials_by(trials or [], "people"):
        rows.append({"Source": "live trials", "Model": r.get("model") or "live system", "People in view": r["group"], "Videos": r["trials"],
                     "Fall videos": r["fall_trials"], "Clip F1": None, "Falls caught": r["detected_share"],
                     "False-alarm video rate": r["false_alert_share"]})
    notes = ["People in view = 90th percentile of YOLO-pose person count over the video (scripts/count_people.py).",
             "Public fall datasets are mostly one person; multi-person rows come from Kinetics look-alikes and the live trials, "
             "so their numbers rest on few videos. The live system tracks every person separately (one alarm per track)."]
    if not rows:
        notes.append("Run scripts/count_people.py for a run, and/or record live trials with a 'people' column.")
    return Table("t12_people", "Accuracy vs number of people in view", ["Source", "Model", "People in view", "Videos", "Fall videos",
                 "Clip F1", "Falls caught", "False-alarm video rate"], rows, notes)


# ---------------------------------------------------------------------------- T13 live trials

TRIAL_TYPES = {"fall": "alert", "near_fall": "unsteady", "unsteady": "unsteady", "bed_exit": "bed_exit",
               "no_fall": None, "adl": None, "hard_negative": None, "lying": None, "prayer": None, "floor_sit": None}


def _parse_time(s: str) -> float | None:
    s = (s or "").strip()
    if not s:
        return None
    for f in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M", "%d-%m-%Y %H:%M:%S"):
        try:
            return dt.datetime.strptime(s, f).timestamp()
        except ValueError:
            pass
    raise ValueError(f"time {s!r}: use YYYY-MM-DD HH:MM:SS (the clock of the laptop running the demo)")


def load_trials(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if any((v or "").strip() for v in r.values())]
    out = []
    for r in rows:
        r = {k.strip().lower(): (v or "").strip() for k, v in r.items() if k}
        truth = r.get("truth", "").lower()
        if truth not in TRIAL_TYPES:
            raise ValueError(f"trial {r.get('trial')}: truth {truth!r} must be one of {', '.join(TRIAL_TYPES)}")
        out.append(r | {"truth": truth, "_start": _parse_time(r["start"]), "_end": _parse_time(r["end"]),
                        "_fall": _parse_time(r.get("fall_time", ""))})
    return out


def _event_time(e: dict) -> float | None:
    if e.get("time"):
        try:
            return _parse_time(e["time"])
        except ValueError:
            return None
    return e.get("t")


def score_trials(trials: list[dict], events: list[dict], incidents: list[dict] | None = None, grace_s: float = 30.0) -> list[dict]:
    """Match events (runs/events.jsonl) to acted trials; one result per trial."""
    evs = [(t, e) for e in events if (t := _event_time(e)) is not None]
    out = []
    for tr in trials:
        lo, hi = tr["_start"], tr["_end"] + grace_s
        mine = [(t, e) for t, e in evs if lo <= t <= hi and (not tr.get("camera") or e.get("camera") in (None, tr["camera"]))]
        alerts = [(t, e) for t, e in mine if e.get("kind") == "alert"]
        cancels = [(t, e) for t, e in mine if e.get("kind") == "cancelled"]
        warns = defaultdict(list)
        for t, e in mine:
            if e.get("kind") == "warning":
                warns[e.get("type")].append(t)
        want = TRIAL_TYPES[tr["truth"]]
        ref = tr["_fall"] or tr["_start"]
        res: dict[str, Any] = {"trial": tr.get("trial"), "truth": tr["truth"], "people": tr.get("people") or "1",
                               "privacy": tr.get("privacy") or "", "model": tr.get("model") or "", "alerts": len(alerts),
                               "cancelled": len(cancels)}
        if want == "alert":
            res["detected"] = bool(alerts)
            res["delay_s"] = round(alerts[0][0] - ref, 1) if alerts else None
            res["voice_check_s"] = alerts[0][1].get("delay_s") if alerts else None
            res["severity_band"] = alerts[0][1].get("band") if alerts else None
        elif want:
            res["detected"] = bool(warns.get(want))
            res["delay_s"] = round(warns[want][0] - ref, 1) if warns.get(want) else None
        else:
            res["false_alert"] = bool(alerts)
            res["voice_check_saved"] = bool(cancels) and not alerts
        if incidents:
            inc = next((i for i in incidents if i.get("opened") and lo <= i["opened"] <= hi), None)
            if inc:
                res["response_s"] = inc.get("response_s")
                res["staff_marked_false"] = inc.get("state") == "false_alarm"
        out.append(res)
    return out


def summarize_trials_by(results: list[dict], key: str) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        groups[str(r.get(key) or "-")].append(r)
    out = []
    for g, rs in sorted(groups.items()):
        pos = [r for r in rs if "detected" in r and r["truth"] == "fall"]
        neg = [r for r in rs if "false_alert" in r]
        out.append({"group": g, "trials": len(rs), "fall_trials": len(pos), "model": "",
                    "detected_share": _r(sum(r["detected"] for r in pos) / len(pos)) if pos else None,
                    "false_alert_share": _r(sum(r["false_alert"] for r in neg) / len(neg)) if neg else None})
    return out


def trials_table(results: list[dict]) -> Table:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by[r["truth"]].append(r)
    rows = []
    for truth, rs in sorted(by.items()):
        det = [r for r in rs if "detected" in r]
        neg = [r for r in rs if "false_alert" in r]
        delays = [r["delay_s"] for r in det if r.get("delay_s") is not None]
        resp = [r["response_s"] for r in rs if r.get("response_s") is not None]
        rows.append({"Acted situation": truth, "Trials": len(rs),
                     "Detected": f"{sum(r['detected'] for r in det)}/{len(det)}" if det else None,
                     "False alerts": f"{sum(r['false_alert'] for r in neg)}/{len(neg)}" if neg else None,
                     "Stopped by voice check": sum(r.get("voice_check_saved", False) for r in rs) if neg else None,
                     "Median delay (s)": _r(statistics.median(delays), 1) if delays else None,
                     "Max delay (s)": _r(max(delays), 1) if delays else None,
                     "Median staff response (s)": _r(statistics.median(resp), 1) if resp else None})
    notes = ["Acted trials in front of the phone camera, written down in a trials CSV (docs/evaluation.md) and matched to runs/events.jsonl. "
             "Delay = alert time minus fall_time (or trial start). Fall alerts include the voice check when the model was unsure.",
             "These are a handful of acted trials by the team: they show the whole system working end to end, not clinical accuracy."]
    if not rows:
        notes.append("No trials file: see docs/evaluation.md, 'Live trials'.")
    return Table("t13_live_trials", "Live end-to-end trials (phone camera, laptop)", ["Acted situation", "Trials", "Detected",
                 "False alerts", "Stopped by voice check", "Median delay (s)", "Max delay (s)", "Median staff response (s)"], rows, notes)


def trials_privacy_table(results: list[dict]) -> Table | None:
    rows = [{"Privacy mode": r["group"], "Trials": r["trials"], "Fall trials": r["fall_trials"], "Falls detected": r["detected_share"],
             "False-alert share": r["false_alert_share"]} for r in summarize_trials_by(results, "privacy") if r["group"] != "-"]
    if not rows:
        return None
    return Table("t13b_live_privacy", "Live trials by privacy mode", list(rows[0]), rows,
                 ["Same acted situations repeated with the demo's --privacy setting changed."])


# ---------------------------------------------------------------------------- T0 summary


def summary_table(tables: dict[str, Table]) -> Table:
    """One line per novelty with its headline number, pulled from the other tables."""

    def first(name: str, col: str, pick=None) -> Any:
        t = tables.get(name)
        if not t or not t.rows:
            return None
        rows = [r for r in t.rows if pick is None or pick(r)]
        return rows[0].get(col) if rows else None

    def val(v):
        return v[0] if isinstance(v, tuple) else v

    is_student = lambda r: str(r.get("Model", "")).startswith("Student")  # noqa: E731
    is_teacher = lambda r: str(r.get("Model", "")).startswith("Teacher")  # noqa: E731
    lines = [
        ("Edge distillation", "student clip F1 vs teacher",
         _pair(val(first("t1_models", "Clip F1", is_student)), val(first("t1_models", "Clip F1", is_teacher))),
         _pair(first("t1_models", "Latency (ms)", is_student), first("t1_models", "Latency (ms)", is_teacher), " ms"), "T1, T7"),
        ("Privacy first", "F1 change, skeleton vs full video",
         first("t3_privacy", "F1 change vs full video", lambda r: r.get("What the model sees") == PRIVACY_TEXT["skeleton"] and is_student(r))
         if first("t3_privacy", "F1 change vs full video", lambda r: r.get("What the model sees") == PRIVACY_TEXT["skeleton"] and is_student(r)) is not None
         else first("t3_privacy", "F1 change vs full video", lambda r: r.get("F1 change vs full video") is not None), None, "T3"),
        ("Lying is not falling", "alarm rate on look-alikes (student)", first("t4_hard_negatives", "All look-alikes", is_student), None, "T4"),
        ("Uncertainty + voice check", "ECE after calibration / clips sent to voice check",
         first("t5_uncertainty", "ECE after"), first("t5_uncertainty", "Ask 'are you okay?'"), "T5"),
        ("Learned severity", "band agreement / band too low",
         first("t6_severity", "Band agreement"), first("t6_severity", "Band too low"), "T6"),
        ("Fall prevention", "falls warned around onset / risk profiles ranked",
         first("t8_prefall", "Warned around the fall"), "yes" if tables.get("t9a_risk_reference", Table("", "", [], [])).rows else None, "T8, T9"),
        ("Acknowledged alerts", "median response (s) / false alarms per day",
         first("t10_alerts", "Median response (s)"), first("t10_alerts", "False alarms / day"), "T10, T11"),
        ("Generalisation", "mean F1 on unseen datasets", first("t2_cross_dataset", "Mean F1 (unseen)"), None, "T2"),
    ]
    rows = [{"Novelty": n, "Headline measure": m, "Value": v, "Second value": v2, "Tables": t} for n, m, v, v2, t in lines]
    return Table("t0_summary", "Headline numbers per novelty", ["Novelty", "Headline measure", "Value", "Second value", "Tables"], rows,
                 ["'-' = the input for that table has not been produced yet."])


def _pair(a, b, unit: str = "") -> str | None:
    if a is None and b is None:
        return None
    f = lambda x: "-" if x is None else (f"{x:.3f}" if isinstance(x, float) and abs(x) < 10 else f"{x:g}" if isinstance(x, float) else str(x))  # noqa: E731
    return f"{f(a)}{unit} vs {f(b)}{unit}"
