# Step 3: edge student, pose baseline, speed and comparison

The VideoMAE + LoRA teacher (86 M parameters) is accurate but too slow for a
live camera on the RTX 3050 Ti laptop. This step adds two small models that
can run live, plus the scripts that measure them against the teacher.

## Models

| Model | Input | Parameters | Role |
|---|---|---:|---|
| VideoMAE-Base + LoRA (teacher) | 16 frames, 224 px | 86.2 M | accuracy reference, makes soft labels |
| X3D-S student | 13 frames, 160 px | 3.0 M | live video model (X3D-XS: 4 frames, X3D-M: 16 frames at 224 px) |
| ST-GCN pose model | 32 frames of 17 keypoints | 0.29 M | privacy-by-design baseline, per person |
| GRU pose model | same | 0.51 M | simpler pose baseline |

Parameter counts are with a 2-class head, from `scripts/benchmark.py`.

## Distillation (`scripts/train_student.py`, `configs/distill.yaml`)

1. The student reuses the teacher run's `split.json`, so both are tested on
   the same unseen videos.
2. Teacher logits are computed once and cached (`teacher_logits.npz`). The
   student run then only holds the student in GPU memory, and the logits can
   be made on Colab and copied to the laptop.
3. Loss = `alpha * CE + (1 - alpha) * T^2 * KL(teacher || student)` with
   * **confidence gating**: no KD on clips the teacher gets wrong, so the student
     does not copy the teacher's false alarms;
   * **hard-negative weighting**: yoga, floor sitting, prayer, lying down on
     purpose count `hard_neg_weight` times in the CE term (lying != fall).
     Kinetics has no prayer class: add prayer / floor-sitting clips through the
     `custom` dataset folder (files named `prayer_*`, `namaz_*`, `floorsit_*`,
     `kneel_*`, `yoga_*`, `lying_*` ... are marked as hard negatives, see
     `src/falldet/data/datasets/custom.py`).

## Pose baseline (`scripts/train_pose.py`, `configs/pose.yaml`)

YOLO-pose keypoints are extracted once from the same frame cache as the video
models (same fps, same clip windows) and cached in `data/cache/keypoints/`.
Each clip is normalised by its own mean hip position and median torso length,
which removes position and camera distance but keeps the drop of the body
inside the clip. With `pose.teacher_logits=<student run>/teacher_logits.npz`
the pose model also learns from the video teacher (cross-modal distillation).

## Privacy variants

| Row in the table | How to get it |
|---|---|
| teacher / student on RGB | default configs |
| teacher / student on skeleton video | `scripts/prepare_dataset.py <ds> --cache --privacy skeleton`, then train teacher and student with `data.privacy=skeleton` (and `distill.teacher_run=` the skeleton teacher) |
| teacher / student on face-blurred video | same with `blur_face` |
| pose model | always "keypoints only" (no pixels reach the model) |

## Live demo

```bash
python scripts/demo_live.py --source 0 --fall-model runs/urfall_student/student_best.pt
python scripts/demo_live.py --source ipwebcam:192.168.1.5 --privacy skeleton --fall-model runs/urfall_pose/pose_best.pt
```

Checkpoints carry their clip settings and threshold, so no other flag is
needed. Buffers keep time stamps and sample frames over the same time span
the model was trained on (about 1.07 s), whatever the camera's FPS. The X3D
student sees the whole privacy-filtered frame, as in training (`--fall-input
crop` exists, but needs a student trained on person crops); the pose model
runs per tracked person. Two positive runs in a row raise one alarm per
person.

## Speed (`scripts/benchmark.py`)

Times every architecture with random weights (speed does not depend on the
weights), batch 1, fp16 on CUDA, plus YOLO-pose per frame. YOLO-pose is
needed by every model in the live system (privacy filter, tracking), so the
comparison table reports it once.

## Comparison table (`scripts/compare.py`)

Columns: window F1 / precision / recall / AUC, video recall, false-alarm
video rate, **false alarms per hour** of non-fall video, **hard-negative
alarm rate**, parameters, latency and clips/s. Rows: every model in every run
folder given, with its privacy level and test set.

## What has and has not been run

Everything above runs end to end in the test suite on synthetic videos (CPU).
No real dataset or pretrained weight could be downloaded in the build
environment, so **there are no real accuracy numbers yet**; they come from
running the commands above on Colab or the laptop.
