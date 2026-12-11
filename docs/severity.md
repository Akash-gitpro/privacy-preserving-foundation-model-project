# Step 5: fall severity score (0-100)

**Problem.** A ward gets several fall alerts a day. "Fall detected" alone does not tell the
nurse whether to run or to finish the medication round first. A person who sat down hard
and said "I'm fine" and a person lying silent on the bathroom floor for two minutes are
both "a fall". This step gives every alert a **severity score 0-100**, a **band** and a
**one-line reason**, and keeps the score up to date while the person is down.

```
fall alarm ─► measure the fall          drop speed, drop height, head speed      (3 s before the alarm + 1.5 s after)
           ─► watch what happens next    lying?, moving?, time down, failed get-ups
           ─► context                    zone (bathroom > floor > chair > bed), voice answer
           ─► monotone model ─► score 0-100 ─► GREEN < 40 ≤ AMBER < 70 ≤ RED
                                          └─► reason: "silent and not moving (may be unconscious); down for 2:10"
```

## 1. Features

All lengths are in **body heights** (the tallest upright box of that person in the last
seconds), so the numbers do not depend on resolution or distance to the camera. Speeds are
measured over at least 0.2 s, so 12 FPS and 30 FPS give the same value.

| Feature | Meaning | 0 → 1 scaling |
|---|---|---|
| drop speed | fastest downward speed of the hips | 0.5 → 3 bh/s (sitting down is ~0.5) |
| drop height | how far the hips went down | 0 → 0.5 bh (standing to floor) |
| head speed | fastest downward speed of the head (possible head strike) | 0.5 → 3.5 bh/s |
| lying | share of the last 5 s not upright | as is |
| stillness | 1 − median keypoint speed / 0.3 bh/s over the last 5 s | as is |
| time down | time not upright since the fall, log scale | 10 s = 0.17, 1 min = 0.47, 5 min = 0.84, 10 min = 1 |
| failed get-ups | stood up for less than 5 s, then went down again | 0, 1, 2+ |
| zone | bathroom 1.0, floor / door 0.6, chair 0.3, bed 0.1 | `configs/severity.yaml` |
| voice | okay 0, no answer yet 0.3, unclear / silence 0.6, help 1; plus a "silence" flag | from step 4 |
| still and lying, silent and still | interaction terms | products of the above |

Every feature is oriented so that **higher = worse**. Code: `src/falldet/severity/features.py`.

## 2. The model and where its labels come from

`score = 100 · sigmoid(b + Σ wᵢ fᵢ)` with every `wᵢ ≥ 0` (`severity/model.py`).

* **Monotone**: more time on the floor, less movement or a worse answer can never lower the
  score, even in situations the training never saw.
* **Explainable**: `wᵢ fᵢ` is each feature's share. Shares are summed per theme (impact,
  posture, time down, get-ups, zone, response) and the two largest become the reason.
* **Tiny**: 13 numbers in `configs/severity_model.json`; trains in about a second on the CPU.

No public dataset has severity labels, and we are not recording patients, so the model is
trained by **weak supervision** (`severity/teacher.py`):

1. **Expert teacher.** Rules written from fall-care guidance give a target 0..1, with hard
   overrides: *silent, still and lying* ≥ 0.80 (possible loss of consciousness), *head-first
   fall then still* ≥ 0.75, *5+ minutes on the floor* ≥ 0.75 (long lie), *said okay and got
   up within seconds* ≤ 0.30.
2. **Situations.** The fall part (drop speed, height, head speed) comes from the **real fall
   clips** of UR-Fall / Le2i / UP-Fall / CAUCAFall / GMDCSA-24 via their YOLO-pose keypoint
   cache (step 3). What happens after the fall is sampled from four outcomes: got up
   quickly (30 %), down but talking (30 %), cannot get up (25 %), unresponsive (15 %).
3. **Distillation.** The monotone model is fitted to the rules on 20 000 situations, with red
   situations weighted 3×, because showing a red case as amber is the costly mistake.
4. **Nurse feedback.** Every alert in `runs/events.jsonl` stores its raw features. When a
   nurse rates an event (`"nurse_severity": "green" | "amber" | "red"` or 0-100; the step 7
   "Resolved" message asks for it and saves it to `runs/alerts/feedback.jsonl`), `--feedback` fine-tunes the model on those ratings at 20×
   weight and reports 5-fold cross-validated agreement with the nurses.

Held-out agreement with the expert rules (shipped model, parametric fall kinematics):

| MAE | Spearman | band agreement | band too low | red recall |
|---|---|---|---|---|
| 4.3 points | 0.96 | 85 % | 6 % | 90 % |

Re-run with real kinematics on your laptop or Colab once the keypoint cache exists, and put
that row in the report instead.

## 3. Live behaviour

`severity/monitor.py`, used by `scripts/demo_live.py` (on by default, `--no-severity` turns it off):

* The score is recomputed every frame, so it **rises while the person stays down**.
  Each rise to a higher band is written to `runs/events.jsonl` as an `update`
  ("severity rose to RED (78): lying still; down for 3:05").
* A **red** score during the voice check alerts staff **at once**, without waiting for the
  second question.
* Every alert, update and cancel event carries `severity`, `band`, `severity_reason` and
  `severity_features`; step 7 (alerts) will put them in the message.
* An alarm can fire while the person is still falling, so the fall is measured until 1.5 s
  after the alarm, and band rises are only reported after that.
* Trackers often give a fallen person a new id (the box changes shape). The monitor adopts a
  new track that appears within 0.8 body heights of where the person was.
* The case ends when the person has been upright for 5 s, or when the voice check cancels it.
* The window shows `SEV 72 RED` above the person.

## 4. Commands (Windows, from `D:\privacy-preserving-foundation-model-project`)

```bat
.venv\Scripts\activate
python scripts\train_severity.py
python scripts\train_severity.py --index data\index\urfall.jsonl data\index\le2i.jsonl --keypoints data\cache\keypoints\kpts_224px_30fps_yolo11n-pose --fps 30
python scripts\train_severity.py --init configs\severity_model.json --feedback runs\alerts\feedback.jsonl
python scripts\demo_live.py --source 0 --fall-model runs\hardneg_student\student_best.pt --voice keys
pytest tests\test_severity.py
```

Report: `runs/severity/report.json`. Settings: `configs/severity.yaml` (bands, zone risks, timings).

## 5. Limits (say these in the viva)

* The targets encode expert rules, not measured injuries. The score is a **triage aid** that
  orders alerts; it is not a diagnosis. Real validation needs nurse ratings of real events.
* Drop and head speed come from 2D keypoints; a fall towards the camera looks slower than it was.
* "Not moving" cannot tell sleep from unconsciousness; the voice answer and the zone (bed vs floor) help.
* The 0.8-body-height re-link can follow the wrong person if two people are on the floor side by side.
