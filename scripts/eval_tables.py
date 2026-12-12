#!/usr/bin/env python
"""Step 9: every evaluation table for the report, from real run outputs, in one command.

    python scripts/eval_tables.py                                   # inputs from configs/eval_tables.yaml
    python scripts/eval_tables.py --config configs/eval_tables.yaml --out results/tables --latex
    python scripts/eval_tables.py --sample --out results/sample_tables   # made-up inputs, to see the layout

Writes <out>/<table>.md and .csv (and .tex with --latex) per table, plus
<out>/ALL_TABLES.md with all of them in order:

  t0  headline number per novelty          t7  speed on each device
  t1  teacher vs student vs pose baseline   t8  pre-fall warning on real falls
  t2  cross-dataset (unseen dataset)        t9  fall-risk score (reference profiles, rooms)
  t3  privacy level vs accuracy             t10 alerts in use (false alarms/day, response)
  t4  lying != fall (look-alike activities) t11 escalation ladder behaviour
  t5  uncertainty + voice check             t12 accuracy vs number of people
  t6  severity score agreement              t13 live end-to-end trials

Missing inputs give an empty table that says what to run. Tables made with
--sample are stamped SAMPLE DATA in every file and must not be reported.
"""

from __future__ import annotations

import argparse
import glob
import json
import tempfile
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

from falldet.eval import sections as S
from falldet.eval.runs import load_run
from falldet.eval.tables import SAMPLE_BANNER, write_all

DEFAULTS = {"active_hours_per_day": 16, "bootstrap": 1000, "threshold": 0.5, "min_consecutive": 2, "fps": 30, "window": 32,
            "alerts_config": "configs/alerts.yaml"}


def _json(path) -> dict | None:
    if path and Path(path).exists():
        return json.loads(Path(path).read_text(encoding="utf-8"))
    return None


def _run_dirs(patterns: list[str]) -> list[Path]:
    out: list[Path] = []
    for pat in patterns or []:
        for p in sorted(glob.glob(pat)) or [pat]:
            d = Path(p)
            if (d / "results.json").exists() and d not in out:
                out.append(d)
    return out


def build(cfg: dict, sample: bool = False) -> list:
    opts = DEFAULTS | cfg
    run_dirs = _run_dirs(cfg.get("runs", []))
    runs = [load_run(d) for d in run_dirs]
    benches = [b for b in (_json(p) for p in cfg.get("bench", []) or []) if b]
    print(f"{len(runs)} run folders: " + ", ".join(d.name for d in run_dirs))
    if benches:
        print(f"{len(benches)} benchmark files")

    t: dict = {}
    t["t1_models"] = S.models_table(runs, benches[0] if benches else None, opts)
    t["t2_cross_dataset"] = S.cross_dataset_table(runs)
    t["t3_privacy"] = S.privacy_table(runs, opts)
    t["t4_hard_negatives"] = S.hard_negative_table(runs)
    t["t5_uncertainty"] = S.uncertainty_table(runs, opts)
    t["t6_severity"] = S.severity_table(_json(cfg.get("severity_report")))
    t["t7_latency"] = S.latency_table(benches)
    t["t8_prefall"] = S.prefall_table(_json(cfg.get("prefall")))
    risk_cfg = yaml.safe_load(open("configs/risk.yaml", encoding="utf-8")) if Path("configs/risk.yaml").exists() else {}
    t["t9a_risk_reference"] = S.risk_reference_table((risk_cfg or {}).get("weights"))
    t["t9b_risk_rooms"] = S.risk_rooms_table(_json(cfg.get("risk_report")))
    alerts_dir = Path(cfg["alerts_dir"]) if cfg.get("alerts_dir") else None
    t["t10_alerts"] = S.alerts_table(alerts_dir)
    acfg_path = Path(opts["alerts_config"])
    if acfg_path.exists():
        acfg = yaml.safe_load(acfg_path.read_text(encoding="utf-8")) or {}
        if (acfg.get("escalation") or {}).get("levels"):
            t["t11_ladder"] = S.ladder_table(acfg["escalation"], acfg.get("routes"))

    trial_results = []
    if cfg.get("trials") and Path(cfg["trials"]).exists():
        from falldet.dashboard.data import load_incidents

        events = S._read_jsonl(Path(cfg["events"])) if cfg.get("events") else []
        incidents = load_incidents(alerts_dir) if alerts_dir else []
        trial_results = S.score_trials(S.load_trials(Path(cfg["trials"])), events, incidents)
        print(f"{len(trial_results)} live trials matched against {len(events)} events")
    t["t12_people"] = S.people_table(runs, _json(cfg.get("people_counts")), trial_results)
    t["t13_live_trials"] = S.trials_table(trial_results)
    tp = S.trials_privacy_table(trial_results)
    if tp:
        t["t13b_live_privacy"] = tp
    tables = [S.summary_table(t)] + list(t.values())
    if sample:
        for tab in tables:  # the ladder and reference-profile tables run real code on the real config: not sample numbers
            tab.sample = tab.name not in ("t11_ladder", "t9a_risk_reference")
    return tables


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/eval_tables.yaml")
    ap.add_argument("--out", type=Path, default=None, help="default results/tables (results/sample_tables with --sample)")
    ap.add_argument("--latex", action="store_true", help="also write .tex (booktabs) tables")
    ap.add_argument("--sample", action="store_true", help="build every table from made-up inputs (layout preview, NOT results)")
    ap.add_argument("--bootstrap", type=int, help="override the number of bootstrap resamples (0 = no intervals)")
    args = ap.parse_args()

    if args.sample:
        from falldet.eval.sample import make_sample_inputs

        tmp = tempfile.mkdtemp(prefix="falldet_sample_")
        cfg = make_sample_inputs(tmp)
        out = args.out or Path("results/sample_tables")
        header = f"# Evaluation tables: {SAMPLE_BANNER}\n\nMade by `python scripts/eval_tables.py --sample`. Replace with the real run.\n"
    else:
        cfg = yaml.safe_load(open(args.config, encoding="utf-8")) or {}
        out = args.out or Path("results/tables")
        header = "# Evaluation tables\n\nMade by `python scripts/eval_tables.py` from the run outputs listed in " + f"`{args.config}`.\n"
    if args.bootstrap is not None:
        cfg["bootstrap"] = args.bootstrap
    tables = build(cfg, sample=args.sample)
    path = write_all(tables, out, args.latex, header)
    filled = sum(bool(t.rows) for t in tables)
    print(f"\n{filled}/{len(tables)} tables have rows. Saved {out}/<table>.md|.csv{'|.tex' if args.latex else ''} and {path}")
    for tab in tables:
        print(f"  {tab.name:22s} {len(tab.rows):3d} rows  {tab.full_title if tab.sample else tab.title}")


if __name__ == "__main__":
    main()
