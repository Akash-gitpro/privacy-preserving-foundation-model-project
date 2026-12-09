# Datasets

Nothing under `data/` is committed. Every dataset is parsed into the same
`VideoRecord` format (`data/index/<name>.jsonl`), so all datasets can be mixed,
split by subject, and held out for cross-dataset testing.

| Name (`--dataset`) | What | Size | Download | Licence / terms | Labels used |
|---|---|---|---|---|---|
| `urfall` | UR Fall Detection (Rzeszów) | 30 falls + 40 ADL, 30 fps | **automatic** `scripts/download_datasets.py urfall` | free for research, cite Kwolek & Kepski 2014 | per-frame (falling + lying after fall) |
| `le2i` | Le2i / ImViA fall dataset | ~190 videos, 4 scenes, 25 fps | manual: <https://imvia.ube.fr/?p=346> | research use, cite Charfi et al. 2013 | fall start/end frame per video (+1 s lying) |
| `upfall` | UP-Fall Detection | 17 subjects × 11 activities × 3 trials, 2 cameras, ~18 fps | manual: <https://sites.google.com/up.edu.mx/har-up/> | research use, cite Martínez-Villaseñor et al. 2019 | per-sample `Tag` if the trial CSV is present, else whole fall trial (coarse) |
| `caucafall` | CAUCAFall (Univ. del Cauca), real home | 10 subjects × 10 activities, 23 fps | manual: <https://data.mendeley.com/datasets/7w7fccy7ky> | **CC BY 4.0** | per-frame `fall`/`nofall` |
| `gmdcsa24` | GMDCSA-24, real homes | 79 falls + 81 ADL, 30 fps | **automatic** `scripts/download_datasets.py gmdcsa24` (Zenodo 12921216) | **CC BY 4.0** | per-class time intervals (BW/FW/SW + following lying) |
| `kinetics_neg` | Kinetics-700-2020 hard negatives | 12 classes (see below) | `scripts/download_kinetics_negatives.py` (needs `yt-dlp`, `ffmpeg`) | annotations CC BY 4.0; videos belong to YouTube uploaders, research only, never redistribute | all NO FALL, `hard_negative=True` |
| `custom` | your own / stock clips | any | put files in `data/raw/custom/` | only clips you have rights + consent for | file prefix (`fall_`, `prayer_`, ...) or `labels.csv` |

## Expected raw layout

```
data/raw/
  urfall/      urfall-cam0-falls.csv, urfall-cam0-adls.csv, fall-01-cam0-rgb.zip ...
  le2i/        Coffee_room_01/Videos/video (1).avi, Coffee_room_01/Annotation_files/video (1).txt ...
  upfall/      Subject1Activity1Trial1Camera1.zip (+ optional Subject1Activity1Trial1.csv) ...
  caucafall/   Subject.1/Fall backwards/*.avi|*.png|*.txt, classes.txt ...
  gmdcsa24/    Subject 1/ADL/01.mp4, Subject 1/Fall/01.mp4, Subject 1/ADL.csv, Fall.csv ...
  kinetics_neg/clips/<class>/<youtube_id>_<start>_<end>.mp4
  custom/      fall_01.mp4, prayer_01.mp4, floorsit_02.mp4, walk_1.mp4 (+ labels.csv)
```

Parsers search folders recursively, so an extra top-level folder from unzipping is fine.

## Hard negatives ("lying ≠ fall")

Kinetics-700-2020 classes used (all verified against the official class list):
`yoga`, `situp`, `push up`, `stretching leg`, `squat`, `sleeping`, `tai chi`,
`bending back`, `mountain climber (exercise)`, `exercising with an exercise ball`,
`mopping floor`, `sweeping floor`.

Kinetics has **no prayer / namaz class**. For prayer and floor sitting, add
clips to `data/raw/custom/` (`prayer_*.mp4`, `floorsit_*.mp4`) from sources whose
licence allows research use (e.g. your own recordings with consent, or stock
sites with a free licence; check each clip's licence).

Inside the fall datasets, these non-fall videos are also flagged as hard
negatives: UR-Fall ADLs with lying frames, UP-Fall `sitting`/`laying`,
CAUCAFall `kneel`/`sit`, GMDCSA-24 ADLs with lying/sleeping.

## Assumptions to double-check once the real files are downloaded

The parsers were written from the dataset papers and tested on small fake
copies of each layout, because the datasets cannot be downloaded from the
build machine. When you first run `prepare_dataset.py` on the real data,
check the printed summary (falls / non-falls / subjects) against the table above:

* **Le2i**: annotation line 1/2 = fall start/end frame (1-indexed). Lecture_room
  and Office have no annotation files in several mirrors; those videos are skipped.
* **UP-Fall**: the `Tag` column format; without a per-trial CSV the whole fall
  trial counts as fall (`extra.coarse_label = true` in the index).
* **CAUCAFall**: the k-th label file (natural sort) is aligned with the k-th video frame.
* **GMDCSA-24**: column names `File Name` and `Classes`.
