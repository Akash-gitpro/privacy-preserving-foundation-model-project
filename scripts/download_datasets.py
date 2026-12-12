#!/usr/bin/env python
"""Download the public fall datasets that allow direct download; print instructions for the rest.

    python scripts/download_datasets.py urfall gmdcsa24 --root data/raw

Automatic:  urfall (UR Fall, ~3 GB of zips), gmdcsa24 (Zenodo, 1.1 GB)
Manual:     le2i, upfall, caucafall (licence pages / Google Drive / Mendeley; see docs/datasets.md)
Nothing downloaded here is ever committed (data/ is git-ignored).
"""

from __future__ import annotations

import argparse
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import _bootstrap  # noqa: F401

from falldet.data.datasets import urfall
from falldet.utils.download import download

GMDCSA24_URL = (
    "https://zenodo.org/records/12921216/files/ekramalam/"
    "GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-v2.0.zip?download=1"
)

MANUAL = {
    "le2i": "Le2i: request/download from https://imvia.ube.fr/?p=346 (or a Kaggle mirror), unzip into {dst}. "
            "Keep the Videos/ and Annotation_files/ folders of each scene.",
    "upfall": "UP-Fall: open https://sites.google.com/up.edu.mx/har-up/ , download the Camera1/Camera2 zips "
              "(SubjectXActivityYTrialZCameraW.zip) and, optionally, the per-trial CSVs into {dst}.",
    "caucafall": "CAUCAFall: download the zip from https://data.mendeley.com/datasets/7w7fccy7ky and unzip into {dst}.",
}


def get_urfall(dst: Path, workers: int = 6) -> None:
    for name in ("urfall-cam0-falls.csv", "urfall-cam0-adls.csv"):
        print(name, download(urfall.BASE_URL + name, dst / name))
    names = [urfall.zip_name(s) for s in urfall.SEQUENCES]
    with ThreadPoolExecutor(workers) as ex:
        status = list(ex.map(lambda n: download(urfall.BASE_URL + n, dst / n), names))
    print({k: status.count(k) for k in ("ok", "cached", "missing", "failed")})
    failed = [n for n, s in zip(names, status, strict=True) if s == "failed"]
    if failed:
        print("Some downloads failed; just re-run:", failed)


def get_gmdcsa24(dst: Path) -> None:
    """Download, extract, then delete the 1 GB zip (Colab keeps data/ on a 15 GB Google Drive)."""
    zp = dst / "gmdcsa24.zip"
    extracted = dst.exists() and any(p.is_dir() and any(p.rglob("*.mp4")) for p in dst.iterdir())
    if extracted:
        print("gmdcsa24 already extracted")
    else:
        print("gmdcsa24.zip", download(GMDCSA24_URL, zp, timeout=300))
        if zp.exists():
            with zipfile.ZipFile(zp) as z:
                z.extractall(dst)
            print("extracted to", dst)
    if zp.exists() and any(p.is_dir() for p in dst.iterdir()):
        zp.unlink()
        print("removed gmdcsa24.zip (the extracted videos are kept)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", choices=["urfall", "gmdcsa24", *MANUAL])
    ap.add_argument("--root", default="data/raw", type=Path)
    args = ap.parse_args()
    for name in args.datasets:
        dst = args.root / name
        dst.mkdir(parents=True, exist_ok=True)
        if name == "urfall":
            get_urfall(dst)
        elif name == "gmdcsa24":
            get_gmdcsa24(dst)
        else:
            print(MANUAL[name].format(dst=dst))


if __name__ == "__main__":
    main()
