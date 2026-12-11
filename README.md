# Privacy-Preserving Foundation Model for Fall Detection

Transformer-based fall detection for **hospitals and old-age homes**, built on the
**VideoMAE** video foundation model fine-tuned with **LoRA**, with a
privacy-first vision front end (face blur / skeleton-only video), per-person
tracking and room zones.

```
camera / phone (IP Webcam) ─► YOLO-pose + ByteTrack ─► privacy filter ─► per-person clips ─► VideoMAE+LoRA ─► fall events
                                     │                    (blur / skeleton)                                     │
                                     └──► room zones (bed / floor / chair) ─────────────────────────────────────┘
```

## Repository layout

```
configs/            YAML configs (training, cross-dataset, vision) + zones/
docs/               datasets.md (downloads, licences), privacy.md, edge_models.md, roadmap.md
notebooks/          colab_train.ipynb: GPU training on Colab / Kaggle
scripts/            command-line entry points (download, prepare, train, distil, pose, benchmark, compare, live demo, zones)
src/falldet/
  data/             VideoRecord index, dataset parsers, frame cache, clip windows, leak-free splits
  models/           VideoMAE backbone + LoRA, X3D students, self-describing checkpoints
  skeleton/         YOLO-pose keypoint sequences, ST-GCN / GRU pose models
  train/            frozen-feature baseline, LoRA, distillation, pose baseline, shared training loop
  eval/             clip metrics, false alarms per hour, hard negatives, benchmark, comparison and report tables (step 9)
  detect/           probabilities -> fall events; live fall detector for the demo
  vision/           sources (webcam/IP Webcam/RTSP/file), YOLO-pose tracking, privacy, zones, crops, pipeline
  uncertainty/      temperature scaling, MC dropout, triage thresholds (step 4)
  voice/            "Are you okay?": text-to-speech, mic, Whisper-tiny, answer meaning (step 4)
  severity/         fall severity 0-100: features, monotone model, expert + nurse labels, live monitor (step 5)
  risk/             unsteady warning, bed-exit alert, passive gait / chair-rise, fall-risk score (step 6)
  alerts/           Telegram / WhatsApp / e-mail / alarm with the "I'm going" escalation ladder (step 7)
  dashboard/        nurse dashboard: live cameras, open alerts, history, daily report, false alarms (step 8)
tests/              pytest suite (runs on CPU, no dataset needed)
```

## Setup (laptop, VS Code)

```bash
python -m venv .venv && source .venv/bin/activate      # Linux/Mac; on Windows PowerShell with system Python skip this line
# install the CUDA build of PyTorch for the RTX 3050 Ti first: https://pytorch.org/get-started/locally/
pip install -r requirements-dev.txt
pip install -e .
pytest                                                   # ~1 min on CPU
```

## 1. Live vision demo (webcam or phone)

```bash
python scripts/demo_live.py --source 0                                    # laptop webcam, faces blurred
python scripts/demo_live.py --source ipwebcam:192.168.1.5 --privacy skeleton
python scripts/demo_live.py --source clip.mp4 --no-show --save runs/demo.mp4
```

Phone camera: install **IP Webcam** (Android), tap *Start server*, put phone and
laptop on the same Wi-Fi, and use the IP the app shows. In the window: `q` quit,
`p` cycle privacy mode, `z` toggle zones.

Mark the room zones once per camera (bed, floor, chair, door, bathroom):

```bash
python scripts/mark_zones.py --source ipwebcam:192.168.1.5 --camera room1   # writes configs/zones/room1.json
python scripts/demo_live.py --source ipwebcam:192.168.1.5 --zones configs/zones/room1.json
```

## 2. Data

```bash
python scripts/download_datasets.py urfall gmdcsa24        # automatic downloads
python scripts/download_datasets.py le2i upfall caucafall  # prints manual-download steps
python scripts/download_kinetics_negatives.py --per-class 40   # hard negatives (yoga, sleeping, ...)
python scripts/prepare_dataset.py urfall --cache           # index + 224px/30fps frame cache
python scripts/prepare_dataset.py urfall --cache --privacy skeleton   # privacy-filtered cache
```

See **[docs/datasets.md](docs/datasets.md)** for every dataset's source, licence and layout.

## 3. Training and evaluation (GPU: Colab / Kaggle, or the laptop)

```bash
python scripts/train.py configs/train_urfall.yaml                       # = original notebook
python scripts/train.py configs/train_all.yaml train.batch=2            # all datasets + hard negatives
python scripts/train.py configs/train_urfall.yaml data.privacy=skeleton # train/test on skeleton video
python scripts/eval_cross_dataset.py configs/cross_dataset.yaml         # leave-one-dataset-out table
```

Each run writes `runs/<name>/results.json` (window F1/AUC, falls detected,
false-alarm videos), `split.json` and the best LoRA adapter.

**Colab / Kaggle (recommended for the teacher):** open `notebooks/colab_train.ipynb`
(Colab: *File → Open notebook → GitHub*; Kaggle: *File → Import notebook*), pick a T4 GPU,
add a `GH_TOKEN` secret and *Run all*. It downloads the data, trains the teacher with the hard
negatives, distils the X3D-S student, trains the pose baseline (plain and distilled),
benchmarks them and writes `results/<run>_comparison.md`. Data and runs stay on Google Drive,
so after a disconnect *Run all* again: finished steps are skipped. The last cell downloads a zip
with the models; unzip it in the repo folder on the laptop.

**Anti-overfitting / honesty rules kept from the notebook:** split by subject
(or video), never by clip; test set used once at the end; model choice on
validation F1; early stopping on validation loss. The original notebook's
F1 = 1.0 came from a 14-video UR-Fall test set; cross-dataset testing is the
number that matters for a real ward.

## 4. Edge student, pose baseline, speed and comparison table

```bash
python scripts/train.py configs/train_urfall.yaml --models lora   # teacher (VideoMAE + LoRA) -> runs/urfall
python scripts/train_student.py configs/distill.yaml              # X3D-S student -> runs/urfall_student
python scripts/train_pose.py configs/pose.yaml                    # ST-GCN on keypoints -> runs/urfall_pose
python scripts/benchmark.py --device cuda --out results/bench_laptop_gpu.json
python scripts/compare.py runs/urfall runs/urfall_student runs/urfall_pose --bench results/bench_laptop_gpu.json
python scripts/demo_live.py --source 0 --fall-model runs/urfall_student/student_best.pt
```

Details, privacy variants and what each number means: [docs/edge_models.md](docs/edge_models.md).

## 5. Uncertainty and the "Are you okay?" voice check

Training now also fits a temperature, MC-dropout uncertainty and two thresholds. A **sure**
fall alerts at once; an **unsure** one asks "Are you okay?" first: help or silence alerts,
"okay" cancels only if the camera sees the person back up.

```bash
python scripts/demo_live.py --source 0 --fall-model runs/hardneg_student/student_best.pt --voice keys   # o / h keys
pip install -r requirements-voice.txt
python scripts/demo_live.py --source 0 --fall-model runs/hardneg_student/student_best.pt --voice mic    # real mic
python scripts/calibrate.py runs/urfall_student          # runs trained before this step
```

Decisions go to `runs/events.jsonl`. Details: [docs/uncertainty_voice.md](docs/uncertainty_voice.md).

## 6. Severity score 0-100

Every alarm gets a score, a band (green / amber / red) and a one-line reason, from drop speed,
head speed, posture, stillness, time on the floor, failed get-ups, zone and the voice answer.
The score keeps rising while the person stays down; a red score alerts at once.

```bash
python scripts/train_severity.py                 # refit configs/severity_model.json (about 1 s on the CPU)
python scripts/demo_live.py --source 0 --fall-model runs/hardneg_student/student_best.pt --voice keys
```

Details, label source and limits: [docs/severity.md](docs/severity.md).

## 7. Fall prevention: unsteady warning, bed exit, fall-risk score

Works from keypoints and zones only, with or without a fall model: an amber warning when someone
loses balance, an alert when a resident sits up or leaves the bed at night, and a slow 0-100
fall-risk score per room built from walking speed, step regularity and chair-rise time over days.

```bash
python scripts/demo_live.py --source ipwebcam:192.168.1.5 --zones configs/zones/room1.json
python scripts/risk_report.py                    # score, reason and daily trend per room
```

Details and limits: [docs/fall_prevention.md](docs/fall_prevention.md).

## 8. Alerts with an "I'm going" escalation ladder

Every alert (fall, bed exit) goes to the ward nurses on Telegram, WhatsApp and e-mail with the
room, time, severity and a privacy-filtered snapshot, and the nurse-station laptop beeps. It
repeats every minute and climbs the ladder (charge nurse, then doctor / family) until one person
taps "I'm going"; "Can't, pass on" hands it on at once, "False alarm" and the severity rating
are saved for learning. With no accounts set up everything runs as a printed dry run.

```bash
python scripts/alert_service.py --dry-run --test fall      # try it with no accounts
python scripts/demo_live.py --source 0 --fall-model runs/hardneg_student/student_best.pt --alerts
```

Telegram bot token, Gmail app password, WhatsApp and Windows steps: [docs/alerts.md](docs/alerts.md).

## 9. Nurse dashboard

The alert service also serves a dashboard at `http://<laptop-ip>:8000/`: open alerts with
"I'm going" buttons, a live privacy-filtered view and fall-risk score per camera, response
times, false alarms, alerts by hour, and a printable daily handover report.

```bash
python scripts/alert_service.py          # prints the dashboard address
python scripts/daily_report.py           # the same numbers without the server
```

Details: [docs/dashboard.md](docs/dashboard.md).

## 10. Evaluation tables for the report

Every table for the report (teacher vs student vs pose with 95% intervals, cross-dataset,
privacy vs accuracy, lying != fall, uncertainty, severity, speed, pre-fall warning, fall
risk, alerts, escalation ladder, accuracy vs number of people, live trials) from one command:

```
python scripts\eval_tables.py --latex
python scripts\eval_tables.py --sample        # layout preview from made-up inputs (stamped SAMPLE DATA)
```

The Colab notebook builds them after training (cell 7b). Live-trial steps and what each
table means: [docs/evaluation.md](docs/evaluation.md).

## Status

Steps 1-9 of [docs/roadmap.md](docs/roadmap.md) are implemented. Privacy design: [docs/privacy.md](docs/privacy.md).
