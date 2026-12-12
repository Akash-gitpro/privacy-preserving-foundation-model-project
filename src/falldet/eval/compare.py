"""Collect ``results.json`` files (+ a benchmark JSON) into one comparison table.

One row per (model, privacy level, test protocol). Accuracy columns come from
the runs; speed columns from ``scripts/benchmark.py`` output, matched by
architecture. YOLO-pose time is reported once, separately: every model needs it
in the live system (it drives the privacy filter and the tracking), so it does
not change the ranking.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

# results.json "arch" -> benchmark model name
BENCH_NAME = {
    "videomae_base_lora": "videomae_base", "videomae_base_frozen_lr": "videomae_base",
    "videomae_tiny_lora": "videomae_tiny",
}

COLUMNS = (
    "model", "arch", "privacy", "test_set", "f1", "precision", "recall", "auc", "video_recall",
    "false_alarm_rate", "false_alarms_per_hour", "hard_neg_alarm_rate", "ece", "voice_check_share", "params_m", "latency_ms", "clips_per_s", "run",
)


def _test_set(meta: dict) -> str:
    if meta.get("protocol") == "lodo":
        return f"unseen {meta.get('test_dataset')}"
    return "+".join(meta.get("datasets", [])) or "?"


def rows_from_results(path: Path) -> list[dict[str, Any]]:
    res = json.loads(Path(path).read_text(encoding="utf-8"))
    meta = res.get("meta", {})
    rows = []
    for name, r in res.items():
        if not isinstance(r, dict) or "test" not in r:
            continue
        kd = "+kd" if r.get("cross_modal_kd") else ""  # pose model distilled from the video teacher
        rows.append({
            "model": name + kd, "arch": r.get("arch", name) + kd, "privacy": meta.get("privacy", "rgb"), "test_set": _test_set(meta),
            "f1": r["test"]["f1"], "precision": r["test"]["precision"], "recall": r["test"]["recall"], "auc": r["test"]["auc"],
            "video_recall": r.get("test_video", {}).get("video_recall"),
            "false_alarm_rate": r.get("test_video", {}).get("false_alarm_rate"),
            "false_alarms_per_hour": r.get("test_alarms", {}).get("false_alarms_per_hour"),
            "hard_neg_alarm_rate": r.get("test_hard_negatives", {}).get("hard_neg_alarm_rate"),
            # step 4 (calibrated live models only): calibration error, share of clips sent to the voice check
            "ece": r.get("uncertainty", {}).get("test", {}).get("ece_after"),
            "voice_check_share": r.get("uncertainty", {}).get("test", {}).get("uncertain_share"),
            "params_m": round(r["params"] / 1e6, 2) if r.get("params") else None,
            "run": str(Path(path).parent),
        })
    return rows


def load_bench(path: Path | None) -> tuple[dict[str, dict], dict | None, dict]:
    """``(by model name, yolo row or None, environment)``."""
    if not path:
        return {}, None, {}
    b = json.loads(Path(path).read_text(encoding="utf-8"))
    by = {r["model"]: r for r in b["results"] if r["kind"] != "detector"}
    yolo = next((r for r in b["results"] if r["kind"] == "detector"), None)
    return by, yolo, b.get("environment", {})


def build_table(run_dirs: list[Path], bench: Path | None = None) -> tuple[list[dict], dict | None, dict]:
    """Rows for every model in every run (duplicates of the same model/privacy/test set dropped)."""
    by, yolo, env = load_bench(bench)
    rows, seen = [], set()
    for d in run_dirs:
        p = Path(d) / "results.json" if Path(d).is_dir() else Path(d)
        for r in rows_from_results(p):
            key = (r["arch"], r["privacy"], r["test_set"])
            if key in seen:  # e.g. the teacher block repeated inside a student run
                continue
            seen.add(key)
            arch = r["arch"].removesuffix("+kd")
            b = by.get(BENCH_NAME.get(arch, arch))
            if b:
                r["latency_ms"], r["clips_per_s"] = b["latency_ms"], b["clips_per_s"]
                r["params_m"] = r["params_m"] or round(b["params"] / 1e6, 2)
            rows.append(r)
    return rows, yolo, env


def _fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return "-"
    return f"{v:.3f}" if isinstance(v, float) and abs(v) < 10 else str(v)


def to_markdown(rows: list[dict], yolo: dict | None = None, env: dict | None = None) -> str:
    cols = [c for c in COLUMNS if c != "run"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |" for r in rows]
    if yolo:
        lines.append(f"\nShared by every model: {yolo['model']} {yolo['latency_ms']:.1f} ms per frame ({yolo['fps']:.1f} FPS).")
    if env:
        lines.append("Speed measured on: " + ", ".join(f"{k}={v}" for k, v in env.items()))
    return "\n".join(lines)


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(COLUMNS))
        w.writeheader()
        w.writerows({c: r.get(c) for c in COLUMNS} for r in rows)
