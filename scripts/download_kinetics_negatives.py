#!/usr/bin/env python
"""Fetch Kinetics-700-2020 *hard negative* clips (yoga, situps, sleeping, stretching...).

    python scripts/download_kinetics_negatives.py --per-class 40 --root data/raw/kinetics_neg

Needs ``yt-dlp`` and ``ffmpeg`` (``pip install yt-dlp``; ffmpeg from your OS / Colab has it).
Downloads only the annotated 10-second segment of each YouTube video. Many
videos are private/removed by now: failures are expected and skipped.

Licence: annotations CC BY 4.0 (DeepMind); videos belong to their uploaders.
Use for research only, do not redistribute the clips.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tarfile
from pathlib import Path

import _bootstrap  # noqa: F401

from falldet.data.datasets.kinetics_negatives import (
    ANNOTATIONS_URL,
    HARD_NEGATIVE_CLASSES,
    clip_filename,
    read_annotations,
)
from falldet.utils.download import download


def fetch_annotations(root: Path) -> Path:
    ann_dir = root / "annotations"
    csv_path = ann_dir / "train.csv"
    if csv_path.exists():
        return csv_path
    tgz = root / "kinetics700_2020.tar.gz"
    print("annotations:", download(ANNOTATIONS_URL, tgz))
    with tarfile.open(tgz) as t:
        for m in t.getmembers():
            if m.name.endswith(".csv"):
                m.name = Path(m.name).name
                t.extract(m, ann_dir)
    tgz.unlink()
    return csv_path


def download_clip(youtube_id: str, start: int, end: int, out: Path, timeout: float = 60) -> tuple[bool, str]:
    """``(ok, last error line)``; one clip, only its annotated segment."""
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "yt-dlp", "-q", "--no-warnings", "--socket-timeout", "15", "--retries", "1",
        "-f", "mp4[height<=480]/best[height<=480]/best",
        "--download-sections", f"*{start}-{end}", "--force-keyframes-at-cuts",
        "-o", str(out), f"https://www.youtube.com/watch?v={youtube_id}",
    ]
    try:
        p = subprocess.run(cmd, timeout=timeout, capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        return False, "timed out"
    ok = p.returncode == 0 and out.exists()
    err = next((ln for ln in reversed((p.stderr or "").splitlines()) if ln.strip()), "")
    return ok, err


BLOCKED_HINTS = ("Sign in to confirm", "not a bot", "HTTP Error 429", "Too Many Requests")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/raw/kinetics_neg"))
    ap.add_argument("--per-class", type=int, default=40)
    ap.add_argument("--classes", nargs="*", default=list(HARD_NEGATIVE_CLASSES))
    ap.add_argument("--annotations-only", action="store_true", help="only fetch and filter the CSVs")
    ap.add_argument("--max-tries", type=int, default=0, help="videos tried per class (default 3 x --per-class)")
    ap.add_argument("--timeout", type=float, default=60, help="seconds per clip")
    ap.add_argument("--give-up-after", type=int, default=25, help="stop everything after this many failures in a row")
    args = ap.parse_args()

    rows = read_annotations(fetch_annotations(args.root), tuple(args.classes))
    known = {r["label"] for r in rows}
    missing = sorted(set(args.classes) - known)
    if missing:
        print("WARNING: not Kinetics-700 classes (ignored):", missing)
    print({c: sum(r["label"] == c for r in rows) for c in sorted(known)}, flush=True)
    if args.annotations_only:
        return
    if not shutil.which("yt-dlp") or not shutil.which("ffmpeg"):
        raise SystemExit("yt-dlp and ffmpeg are required: pip install yt-dlp; apt install ffmpeg")

    # Many Kinetics videos are gone, and YouTube often blocks cloud machines (Colab): cap the attempts so a
    # blocked run ends in minutes instead of trying every one of thousands of videos.
    max_tries = args.max_tries or 3 * args.per_class
    total_got, total_fail_streak = 0, 0
    for cls in sorted(known):
        got, tried = 0, 0
        for r in (r for r in rows if r["label"] == cls):
            if got >= args.per_class or tried >= max_tries:
                break
            out = args.root / "clips" / cls.replace(" ", "_") / clip_filename(r["youtube_id"], int(r["time_start"]), int(r["time_end"]))
            tried += 1
            if out.exists():
                got += 1
                continue
            ok, err = download_clip(r["youtube_id"], int(r["time_start"]), int(r["time_end"]), out, args.timeout)
            got += ok
            total_fail_streak = 0 if ok else total_fail_streak + 1
            if total_fail_streak >= args.give_up_after:
                blocked = any(h in err for h in BLOCKED_HINTS)
                print(f"{cls:40s} {got}/{tried} clips", flush=True)
                print(f"!! {total_fail_streak} downloads in a row failed ({'YouTube is blocking this machine' if blocked else err or 'unknown error'}). "
                      f"Stopping: {total_got + got} clips so far. Training continues without (more) Kinetics clips; "
                      "you can add look-alike clips to data/raw/custom instead (see docs/datasets.md).", flush=True)
                return
        total_got += got
        print(f"{cls:40s} {got}/{tried} clips", flush=True)
    print(f"total: {total_got} clips", flush=True)


if __name__ == "__main__":
    main()
