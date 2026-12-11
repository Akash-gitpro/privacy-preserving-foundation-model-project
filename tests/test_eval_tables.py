"""Step 9: evaluation tables (formats, bootstrap, pre-fall scoring, ladder simulation, live trials, sample pipeline)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from falldet.data.records import VideoRecord
from falldet.data.windows import Window
from falldet.eval import sections as S
from falldet.eval.prefall import alarm_times, evaluate_videos, summarize
from falldet.eval.runs import bootstrap, load_run
from falldet.eval.sample import make_sample_inputs
from falldet.eval.tables import SAMPLE_BANNER, Table, fmt, to_latex, to_markdown, write_all, write_csv
from tests.conftest import make_person

ROOT = Path(__file__).resolve().parents[1]


def test_fmt_and_formats_carry_the_sample_banner(tmp_path):
    assert fmt(None) == "-" and fmt(float("nan")) == "-" and fmt(0.12345) == "0.123" and fmt(123.4) == "123"
    assert fmt((0.9, 0.8, 0.95)) == "0.900 [0.800, 0.950]" and fmt(True) == "yes"
    t = Table("t_x", "Demo", ["Model", "F1"], [{"Model": "a_b", "F1": (0.9, 0.8, 0.95)}], ["note"], sample=True)
    assert SAMPLE_BANNER in to_markdown(t) and SAMPLE_BANNER in to_latex(t) and r"a\_b" in to_latex(t)
    write_csv(t, tmp_path / "t.csv")
    lines = (tmp_path / "t.csv").read_text().splitlines()
    assert SAMPLE_BANNER in lines[0] and lines[1] == "Model,F1,F1 lo,F1 hi" and lines[2] == "a_b,0.9,0.8,0.95"
    real = Table("t_y", "Real", ["A"], [], ["run something"])
    assert "No rows" in to_markdown(real) and SAMPLE_BANNER not in to_markdown(real)
    all_md = write_all([t, real], tmp_path / "out", latex=True).read_text()
    assert "### Demo" in all_md and (tmp_path / "out" / "t_y.tex").exists()


def _windows(n_videos: int = 10, clips: int = 12):
    ws, hf = [], {}
    for v in range(n_videos):
        fall = v % 2 == 0
        hf[f"d/{v}"] = fall
        ws += [Window(f"d/{v}", 8 * k, int(fall and 4 <= k < 8)) for k in range(clips)]
    return ws, hf


def test_bootstrap_resamples_videos_and_brackets_the_value():
    ws, hf = _windows()
    rng = np.random.default_rng(0)
    y = np.array([w.label for w in ws])
    perfect = y.astype(float)
    ci = bootstrap(ws, perfect, hf, n=50)
    assert ci["f1"] == (1.0, 1.0, 1.0) and ci["false_alarms_per_hour"][0] == 0
    noisy = np.clip(y * 0.7 + rng.normal(0.15, 0.2, len(y)), 0, 1)
    v, lo, hi = bootstrap(ws, noisy, hf, n=200)["f1"]
    assert lo <= v <= hi and hi - lo > 0
    assert bootstrap(ws[:12], perfect[:12], hf, n=50)["f1"][1] is None  # one video: no interval


def _keypoints_falling(fps: float = 30.0, stand_s: float = 2.0, fall_s: float = 0.4, lie_s: float = 2.0, size: float = 224.0) -> np.ndarray:
    """Upright body that drops fast while still upright (knee buckle) then lies on the floor."""
    frames = []
    n_stand, n_fall, n_lie = int(stand_s * fps), int(fall_s * fps), int(lie_s * fps)
    for i in range(n_stand + n_fall):
        d = 0.0 if i < n_stand else 60.0 * (i - n_stand) / n_fall
        k = make_person(box=(90, 40 + d, 130, 140 + d)).keypoints.copy()
        frames.append(k)
    for _ in range(n_lie):  # lying: body horizontal
        k = make_person(box=(60, 170, 160, 200)).keypoints.copy()
        k[:, 0], k[:, 1] = 60 + (k[:, 1] - 170) * 1.0, 185 + (k[:, 0] - 110) * 0.2
        frames.append(k)
    a = np.stack(frames).astype(np.float32)
    a[..., 0] /= size
    a[..., 1] /= size
    return a


def _keypoints_standing(seconds: float = 5.0, fps: float = 30.0, size: float = 224.0) -> np.ndarray:
    k = make_person(box=(90, 40, 130, 140)).keypoints.copy()
    a = np.repeat(k[None], int(seconds * fps), 0).astype(np.float32)
    a[..., 0] /= size
    a[..., 1] /= size
    return a


def test_prefall_warning_scored_against_fall_start_and_alarm(tmp_path):
    kd = tmp_path / "kp"
    (kd / "ds").mkdir(parents=True)
    np.save(kd / "ds" / "fall1.npy", _keypoints_falling())
    np.save(kd / "ds" / "walk1.npy", _keypoints_standing())
    np.save(kd / "ds" / "yoga1.npy", _keypoints_standing())
    recs = [VideoRecord("ds", "fall1", "s1", "x", 30, True, [[2.0, 4.4]], "fall"),
            VideoRecord("ds", "walk1", "s2", "x", 30, False, [], "walking"),
            VideoRecord("ds", "yoga1", "s3", "x", 30, False, [], "yoga", hard_negative=True),
            VideoRecord("ds", "missing", "s4", "x", 30, True, [[1.0, 2.0]], "fall")]
    rows = evaluate_videos(recs, kd, 30.0, alarms={"ds/fall1": 3.5})
    assert [r["uid"] for r in rows] == ["ds/fall1", "ds/walk1", "ds/yoga1"]  # no keypoint file -> skipped
    f = rows[0]
    assert f["warned"] and f["lead_s"] is not None and -1.0 <= f["lead_s"] <= 3.0
    assert f["lead_over_alarm_s"] is not None and f["lead_over_alarm_s"] > 0
    assert rows[1]["warnings"] == 0 and rows[2]["warnings"] == 0
    s = summarize(rows)
    assert s["fall_videos"] == 1 and s["warned_share"] == 1.0 and s["adl_warnings_per_hour"] == 0 and s["hard_neg_warnings_per_hour"] == 0


def test_alarm_times_use_the_clip_that_raised_the_alarm():
    ws = [Window("v", 8 * k, 0) for k in range(6)]
    t = alarm_times(ws, [0.1, 0.9, 0.9, 0.9, 0.1, 0.1], fps=30, window=32, min_consecutive=2)
    assert t["v"] == (16 + 32) / 30  # second positive clip (start 16) ends at frame 48
    assert alarm_times(ws, [0.9, 0.1] * 3, 30, 32) == {}


def test_ladder_table_follows_the_real_config():
    cfg = yaml.safe_load((ROOT / "configs" / "alerts.yaml").read_text())
    t = S.ladder_table(cfg["escalation"], cfg.get("routes"))
    levels = cfg["escalation"]["levels"]
    nobody = t.rows[0]
    w0, w1 = levels[0]["wait_s"], levels[1]["wait_s"]
    assert nobody[f"{levels[1]['name']} notified at"] == f"{w0} s"
    assert nobody[f"{levels[2]['name']} notified at"] == f"{w0 + w1} s"
    assert t.rows[3]["State at 15 min"] == "resolved" and t.rows[3]["Reminders"] == 0
    red = t.rows[1]
    assert red[f"{levels[1]['name']} notified at"] == "0 s"


def test_trials_are_matched_to_events(tmp_path):
    p = tmp_path / "trials.csv"
    p.write_text("trial,camera,start,end,fall_time,truth,people,privacy\n"
                 "1,room1,2026-12-14 10:00:00,2026-12-14 10:01:00,2026-12-14 10:00:20,fall,1,skeleton\n"
                 "2,room1,2026-12-14 10:05:00,2026-12-14 10:06:00,,prayer,2,skeleton\n"
                 "3,room1,2026-12-14 10:10:00,2026-12-14 10:11:00,,lying,1,blur_face\n"
                 "4,room1,2026-12-14 10:15:00,2026-12-14 10:16:00,2026-12-14 10:15:10,fall,2,blur_face\n")
    events = [{"kind": "alert", "camera": "room1", "time": "2026-12-14 10:00:24", "band": "amber", "delay_s": 0.0},
              {"kind": "alert", "camera": "room2", "time": "2026-12-14 10:05:30"},  # other camera: ignored
              {"kind": "cancelled", "camera": "room1", "time": "2026-12-14 10:10:30"}]
    res = S.score_trials(S.load_trials(p), events)
    assert res[0]["detected"] and res[0]["delay_s"] == 4.0
    assert res[1]["false_alert"] is False and res[2]["voice_check_saved"] is True
    assert res[3]["detected"] is False
    t = S.trials_table(res)
    fall = next(r for r in t.rows if r["Acted situation"] == "fall")
    assert fall["Detected"] == "1/2" and fall["Median delay (s)"] == 4.0
    by_people = {r["group"]: r for r in S.summarize_trials_by(res, "people")}
    assert by_people["1"]["detected_share"] == 1.0 and by_people["2"]["detected_share"] == 0.0
    bad = tmp_path / "bad.csv"
    bad.write_text("trial,start,end,truth\n1,2026-12-14 10:00:00,2026-12-14 10:01:00,tripped\n")
    try:
        S.load_trials(bad)
        raise AssertionError("unknown truth accepted")
    except ValueError as e:
        assert "tripped" in str(e)


def test_risk_reference_profiles_rank_in_order():
    t = S.risk_reference_table()
    scores = [r["Score"] for r in t.rows]
    assert scores == sorted(scores) and t.rows[0]["Band"] == "low" and t.rows[-1]["Band"] == "high"


def test_tables_from_sample_runs(tmp_path):
    cfg = make_sample_inputs(tmp_path)
    runs = [load_run(d) for d in sorted((tmp_path / "runs").glob("hardneg*")) if (d / "results.json").exists()]
    runs += [load_run(d) for d in sorted((tmp_path / "runs" / "hardneg_cross").iterdir())]
    opts = {"active_hours_per_day": 16, "bootstrap": 30, "threshold": 0.5, "min_consecutive": 2, "fps": 30, "window": 32}
    t1 = S.models_table(runs, json.loads(Path(cfg["bench"][0]).read_text()), opts)
    labels = [r["Model"] for r in t1.rows]
    assert labels[0].startswith("Teacher") and any(x.startswith("Student") for x in labels) and any("KD" in x for x in labels)
    assert isinstance(t1.rows[0]["Clip F1"], tuple) and t1.rows[0]["Latency (ms)"] is not None
    t2 = S.cross_dataset_table(runs)
    assert len(t2.rows) == 1 and t2.rows[0]["Mean F1 (unseen)"] is not None and "F1 unseen urfall" in t2.columns
    t3 = S.privacy_table(runs, opts)
    assert [r["What the model sees"] for r in t3.rows][0] == "full video"
    assert any(r["F1 change vs full video"] is not None for r in t3.rows)
    t4 = S.hard_negative_table(runs)
    assert "prayer / namaz" in t4.columns and "Ordinary daily activity" in t4.columns
    assert len(S.uncertainty_table(runs, opts).rows) == 4  # student, skeleton student, pose, pose+kd
    counts = json.loads(Path(cfg["people_counts"]).read_text())
    t12 = S.people_table(runs, counts)
    assert {"1", "2", "3+"} <= {r["People in view"] for r in t12.rows}


def test_eval_tables_script_sample_mode(tmp_path):
    out = tmp_path / "tables"
    r = subprocess.run([sys.executable, "scripts/eval_tables.py", "--sample", "--bootstrap", "20", "--out", str(out), "--latex"],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    md = (out / "ALL_TABLES.md").read_text()
    assert md.count(SAMPLE_BANNER) > 20
    for name in ("t0_summary", "t1_models", "t5_uncertainty", "t11_ladder", "t13_live_trials"):
        assert (out / f"{name}.md").exists() and (out / f"{name}.csv").exists() and (out / f"{name}.tex").exists()
    assert SAMPLE_BANNER not in (out / "t11_ladder.md").read_text()  # real logic on the real config
    assert SAMPLE_BANNER in (out / "t1_models.csv").read_text()


def test_eval_tables_script_without_inputs_explains_what_to_run(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"runs": [str(tmp_path / "nothing")], "alerts_config": "configs/alerts.yaml"}))
    out = tmp_path / "t"
    r = subprocess.run([sys.executable, "scripts/eval_tables.py", "--config", str(cfg), "--out", str(out)],
                       cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    t1 = (out / "t1_models.md").read_text()
    assert "No rows" in t1 and "Colab notebook" in t1 and SAMPLE_BANNER not in t1
