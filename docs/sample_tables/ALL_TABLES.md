# Evaluation tables: SAMPLE DATA - made-up numbers to show the layout, NOT results

Made by `python scripts/eval_tables.py --sample`. Replace with the real run.

### Headline numbers per novelty [SAMPLE DATA - made-up numbers to show the layout, NOT results]

> **SAMPLE DATA - made-up numbers to show the layout, NOT results.** Re-run `scripts/eval_tables.py` on real run outputs before using any number.

| Novelty | Headline measure | Value | Second value | Tables |
|---|---|---|---|---|
| Edge distillation | student clip F1 vs teacher | 0.897 vs 0.925 | 11.1 ms vs 93.54 ms | T1, T7 |
| Privacy first | F1 change, skeleton vs full video | -0.011 | - | T3 |
| Lying is not falling | alarm rate on look-alikes (student) | 0.133 | - | T4 |
| Uncertainty + voice check | ECE after calibration / clips sent to voice check | 0.021 | 0.088 | T5 |
| Learned severity | band agreement / band too low | 0.910 | 0.030 | T6 |
| Fall prevention | falls warned around onset / risk profiles ranked | 0.440 | yes | T8, T9 |
| Acknowledged alerts | median response (s) / false alarms per day | 85.5 | 0.430 | T10, T11 |
| Generalisation | mean F1 on unseen datasets | 0.692 | - | T2 |

* '-' = the input for that table has not been produced yet.

### Teacher vs distilled student vs pose baseline [SAMPLE DATA - made-up numbers to show the layout, NOT results]

> **SAMPLE DATA - made-up numbers to show the layout, NOT results.** Re-run `scripts/eval_tables.py` on real run outputs before using any number.

| Model | Input | Params (M) | Clip F1 | Precision | Recall | AUC | Falls caught (videos) | False alarms / day | Non-fall hours | Hard-neg. alarm rate | Latency (ms) | Clips / s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher: VideoMAE-B + LoRA | full video | 86.2 | 0.925 [0.873, 0.961] | 0.875 | 0.981 | 0.999 | 1.000 [1.000, 1.000] | 52.1 [0.000, 179] | 0.307 | 0.067 | 93.5 | 10.7 |
| Frozen VideoMAE-B + logistic reg. | full video | 86.2 | 0.648 [0.503, 0.792] | 0.498 | 0.927 | 0.977 | 1.000 [1.000, 1.000] | 3338 [1728, 4845] | 0.307 | 1.000 | 93.5 | 10.7 |
| Student: X3D-S (distilled) | full video | 3.000 | 0.897 [0.834, 0.943] | 0.837 | 0.966 | 0.997 | 1.000 [1.000, 1.000] | 365 [124, 613] | 0.307 | 0.467 | 11.1 | 90.1 |
| Teacher: VideoMAE-B + LoRA | skeleton drawing only | 86.2 | 0.910 [0.857, 0.952] | 0.862 | 0.964 | 0.998 | 1.000 [1.000, 1.000] | 52.1 [0.000, 148] | 0.307 | 0.067 | 93.5 | 10.7 |
| Student: X3D-S (distilled) | skeleton drawing only | 3.000 | 0.886 [0.825, 0.933] | 0.837 | 0.942 | 0.996 | 1.000 [1.000, 1.000] | 104 [0.000, 262] | 0.307 | 0.133 | 11.1 | 90.1 |
| Pose: ST-GCN | 17 body points (numbers only) | 0.290 | 0.776 [0.667, 0.879] | 0.660 | 0.940 | 0.989 | 1.000 [1.000, 1.000] | 991 [470, 1504] | 0.307 | 0.800 | 1.490 | 671 |
| Pose: ST-GCN + KD | 17 body points (numbers only) | 0.290 | 0.840 [0.760, 0.913] | 0.755 | 0.947 | 0.994 | 1.000 [1.000, 1.000] | 261 [50.9, 515] | 0.307 | 0.333 | 1.490 | 671 |

* Clip F1 / precision / recall / AUC: every ~1 s clip of the test videos. Falls caught: share of fall videos that raised an alarm (two positive clips in a row). False alarms / day = alarms per hour of non-fall video x 16 active hours; Non-fall hours = how much non-fall test video that rests on. Short public clips and many look-alikes make it a rough, pessimistic estimate; the alerts table gives the real number from use.
* Hard-neg. alarm rate: share of look-alike videos (lying down on purpose, yoga, prayer, floor sitting) that raised an alarm.
* Test videos come from subjects never seen in training; teacher, student and pose model use the same split.
* [a, b] = 95% bootstrap interval over test videos (200 resamples).
* Speed: batch 1 on RTX 3050 Ti laptop, see the latency table for other devices.

### Cross-dataset generalisation (leave one dataset out) [SAMPLE DATA - made-up numbers to show the layout, NOT results]

> **SAMPLE DATA - made-up numbers to show the layout, NOT results.** Re-run `scripts/eval_tables.py` on real run outputs before using any number.

| Model | F1 unseen gmdcsa24 | F1 unseen le2i | F1 unseen urfall | Mean F1 (unseen) | Mean falls caught | F1 within (seen datasets) | Drop |
|---|---:|---:|---:|---:|---:|---:|---:|
| Teacher: VideoMAE-B + LoRA | 0.688 | 0.686 | 0.703 | 0.692 | 1.000 | 0.925 | 0.232 |

* Each column: trained on every other fall dataset (+ hard negatives), tested on this one, which differs in camera, room and actors.
* Drop = within-dataset F1 minus mean unseen-dataset F1: how much worse it gets in a new room.

### Privacy level vs accuracy [SAMPLE DATA - made-up numbers to show the layout, NOT results]

> **SAMPLE DATA - made-up numbers to show the layout, NOT results.** Re-run `scripts/eval_tables.py` on real run outputs before using any number.

| Model | What the model sees | Clip F1 | Falls caught (videos) | False alarms / day | F1 change vs full video |
|---|---|---:|---:|---:|---:|
| Teacher: VideoMAE-B + LoRA | full video | 0.925 | 1.000 | 52.1 | - |
| Student: X3D-S (distilled) | full video | 0.897 | 1.000 | 365 | - |
| Teacher: VideoMAE-B + LoRA | skeleton drawing only | 0.910 | 1.000 | 52.1 | -0.015 |
| Student: X3D-S (distilled) | skeleton drawing only | 0.886 | 1.000 | 104 | -0.011 |
| Pose: ST-GCN | 17 body points (numbers only) | 0.776 | 1.000 | 991 | -0.149 |
| Pose: ST-GCN + KD | 17 body points (numbers only) | 0.840 | 1.000 | 261 | -0.084 |

* The live system never stores or sends raw frames in any mode: alerts carry the privacy-filtered snapshot only.
* F1 change: against the same model trained on full video (pose model: against the best full-video model).

### Lying is not falling: alarms on look-alike activities [SAMPLE DATA - made-up numbers to show the layout, NOT results]

> **SAMPLE DATA - made-up numbers to show the layout, NOT results.** Re-run `scripts/eval_tables.py` on real run outputs before using any number.

| Model | Trained with hard negatives | Hard-neg. weight | All look-alikes | yoga / stretching | prayer / namaz | lying down on purpose | floor sitting / kneeling | Ordinary daily activity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher: VideoMAE-B + LoRA | yes | - | 0.067 | 0.167 | 0.000 | 0.000 | 0.000 | 0.000 |
| Frozen VideoMAE-B + logistic reg. | yes | - | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| Pose: ST-GCN | yes | - | 0.800 | 0.667 | 0.667 | 1.000 | 1.000 | 0.000 |
| Pose: ST-GCN + KD | yes | - | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 | 0.000 |
| Teacher: VideoMAE-B + LoRA (skeleton drawing only) | yes | - | 0.067 | 0.000 | 0.333 | 0.000 | 0.000 | 0.000 |
| Student: X3D-S (distilled) (skeleton drawing only) | yes | 2.000 | 0.133 | 0.333 | 0.000 | 0.000 | 0.000 | 0.000 |
| Student: X3D-S (distilled) | yes | 2.000 | 0.467 | 0.667 | 0.000 | 0.667 | 0.333 | 0.000 |

* Each cell: share of test videos of that activity in which the model raised a fall alarm (lower is better).
* Look-alikes come from Kinetics (yoga, sleeping, stretching, sit-ups...) and your own clips in data/raw/custom (prayer_*, namaz_*, floorsit_*, kneel_*, lying_*).
* Test videos per activity: yoga / stretching 6, prayer / namaz 3, lying down on purpose 3, floor sitting / kneeling 3.

### Uncertainty-aware alarms and the voice check [SAMPLE DATA - made-up numbers to show the layout, NOT results]

> **SAMPLE DATA - made-up numbers to show the layout, NOT results.** Re-run `scripts/eval_tables.py` on real run outputs before using any number.

| Model | Temperature | ECE before | ECE after | NLL before | NLL after | Alert at once | Ask 'are you okay?' | Precision of instant alerts | Falls caught (any band) | Falls missed (clips) | Non-fall clips alerted | Non-fall clips to voice check | Spread on errors / correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pose: ST-GCN | 1.582 | 0.097 | 0.021 | 0.430 | 0.210 | 0.210 | 0.088 | 0.988 | 0.973 | 5 | 3 | 34 | 0.152 / 0.049 |
| Pose: ST-GCN + KD | 1.805 | 0.145 | 0.041 | 0.341 | 0.213 | 0.153 | 0.081 | 0.990 | 0.989 | 5 | 3 | 10 | 0.176 / 0.042 |
| Student: X3D-S (distilled) (skeleton drawing only) | 2.150 | 0.137 | 0.027 | 0.389 | 0.296 | 0.195 | 0.066 | 0.961 | 0.979 | 4 | 1 | 27 | 0.156 / 0.055 |
| Student: X3D-S (distilled) | 1.716 | 0.114 | 0.038 | 0.418 | 0.281 | 0.195 | 0.094 | 0.956 | 0.971 | 2 | 6 | 20 | 0.129 / 0.058 |

* Temperature and the two thresholds are fitted on validation clips only; numbers here are on the test clips.
* ECE = expected calibration error (lower = probabilities can be trusted). Alert at once / Ask: share of test clips in each band. Non-fall clips sent to the voice check are false alarms staff never see if the person answers 'okay' and the camera sees them upright.
* Spread: mean MC-dropout standard deviation on wrong vs right clips; higher on errors = the uncertainty is informative.

### Learned severity score (0-100) agreement [SAMPLE DATA - made-up numbers to show the layout, NOT results]

> **SAMPLE DATA - made-up numbers to show the layout, NOT results.** Re-run `scripts/eval_tables.py` on real run outputs before using any number.

| Check | Cases | MAE (points of 100) | Rank corr. | Band agreement | Band too low | Red recall |
|---|---:|---:|---:|---:|---:|---:|
| vs expert rules (held-out situations) | 4000 | 4.100 | 0.960 | 0.910 | 0.030 | 0.950 |
| vs nurse ratings, before fine-tuning | 24 | 13.2 | 0.710 | 0.670 | 0.170 | 0.750 |
| vs nurse ratings, after fine-tuning (5-fold CV) | 24 | 8.400 | - | 0.790 | - | - |

* Band too low = a case shown one band milder than it is (the dangerous error). Red recall = share of red cases shown red.
* Fall kinematics: real fall clips (41 real fall clips).
* Expert rules are documented in docs/severity.md; agreement with them checks the learned model, not clinical truth. Nurse-rating rows appear once alerts have been rated in Telegram / the dashboard.

### Speed on each device [SAMPLE DATA - made-up numbers to show the layout, NOT results]

> **SAMPLE DATA - made-up numbers to show the layout, NOT results.** Re-run `scripts/eval_tables.py` on real run outputs before using any number.

| Model | Params (M) | RTX 3050 Ti laptop (fp16) ms | RTX 3050 Ti laptop (fp16) per s | i7-11800H CPU (fp32) ms | i7-11800H CPU (fp32) per s | Colab T4 (fp16) ms | Colab T4 (fp16) per s |
|---|---:|---:|---:|---:|---:|---:|---:|
| videomae_base | 86.2 | 93.5 | 10.7 | 814 | 1.200 | 64.7 | 15.4 |
| x3d_s | 3.000 | 11.1 | 90.1 | 100 | 10.0 | 7.450 | 134 |
| x3d_xs | 3.000 | 6.460 | 155 | 48.6 | 20.6 | 4.320 | 232 |
| gru | 0.510 | 0.910 | 1099 | 8.820 | 113 | 0.670 | 1492 |
| stgcn | 0.290 | 1.490 | 671 | 13.2 | 76.0 | 1.030 | 971 |
| yolo11n-pose @640 | 2.900 | 14.5 | 69.1 | 128 | 7.800 | 9.300 | 108 |

* Batch 1, mean of 30 runs after warm-up; video models per clip, YOLO-pose per frame (needed by every model for tracking and the privacy filter). Live rate is limited by YOLO-pose + the fall model on each new clip (every ~0.27 s).

### Pre-fall (unsteady) warning on real falls [SAMPLE DATA - made-up numbers to show the layout, NOT results]

> **SAMPLE DATA - made-up numbers to show the layout, NOT results.** Re-run `scripts/eval_tables.py` on real run outputs before using any number.

| Data | Fall videos | Warned around the fall | Warned before fall start | Median lead (s) | Warned before the fall alarm | Median gain over alarm (s) | False warnings / h (daily activity) | False warnings / h (look-alikes) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All datasets | 48 | 0.440 | 0.210 | 0.350 | 0.440 | 1.450 | 1.800 | 3.900 |
| gmdcsa24 | 17 | 0.470 | 0.240 | 0.420 | 0.470 | 1.520 | 2.100 | - |
| le2i | 16 | 0.440 | 0.190 | 0.330 | 0.440 | 1.430 | 2.000 | - |
| urfall | 15 | 0.400 | 0.200 | 0.300 | 0.400 | 1.400 | 1.200 | - |

* Warned around the fall: an unsteady warning between 3 s before and 1 s after the annotated fall start. Lead > 0 = before it.
* Gain over alarm: how much earlier staff hear about it than from the fall alarm of the trained model (needs --run).
* The warning is a fixed rule (configs/risk.yaml), not trained on these videos. Public datasets mostly show acted, sudden falls, so a low early-warning share here is expected; near-falls in real wards are slower.

### Fall-risk score on reference gait profiles

| Profile | Gait speed (m/s) | Step variability | Chair rise (s) | Unsteady / week | Falls | Score | Band | Main reasons |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Healthy older adult | 1.200 | 0.025 | 1.200 | 0 | 0 | 0 | low | no warning signs |
| Slowing down | 0.800 | 0.050 | 2.400 | 0 | 0 | 22 | low | walks slowly (0.80 m/s); slow to stand up (2.4 s) |
| Frail, near-falls | 0.550 | 0.080 | 3.500 | 7 | 0 | 56 | moderate | walks slowly (0.55 m/s); slow to stand up (3.5 s) |
| Frail, fell this week | 0.450 | 0.100 | 4.200 | 10 | 1 | 91 | high | walks slowly (0.45 m/s); slow to stand up (4.2 s) |

* Inputs are typical values at published cut-offs (gait speed < 0.8 m/s, chair rise > 2-3 s...), not measured people; the scores are computed by the same code the live system uses. They check that the score ranks profiles as a clinician would.

### Fall-risk score per room (measured) [SAMPLE DATA - made-up numbers to show the layout, NOT results]

> **SAMPLE DATA - made-up numbers to show the layout, NOT results.** Re-run `scripts/eval_tables.py` on real run outputs before using any number.

| Room / camera | Score | Band | Walks | Chair rises | Gait speed (m/s) | Step variability | Chair rise (s) | Unsteady / day | Trend (first -> last day) | Reason |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| room1 | 4 | low | 20 | 6 | 1.054 | 0.036 | 1.600 | 0.000 | 0 -> 4 | no warning signs |
| room2 | 43 | moderate | 20 | 6 | 0.635 | 0.070 | 3.400 | 0.571 | 37 -> 43 | walks slowly (0.63 m/s); slow to stand up (3.4 s) |

* From the passive measurements the live demo stores in runs/risk/<camera>.jsonl (python scripts/risk_report.py --json results/risk.json).

### Alerts in use: false alarms and response [SAMPLE DATA - made-up numbers to show the layout, NOT results]

> **SAMPLE DATA - made-up numbers to show the layout, NOT results.** Re-run `scripts/eval_tables.py` on real run outputs before using any number.

| Incidents | Alerts | Red | Days | False alarms (nurse-marked) | False-alarm share | False alarms / day | Cancelled by voice check | Escalated | Median response (s) | 90th pct response (s) | Median dispatch (s) | Send failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 14 | 2 | 7 | 3 | 0.250 | 0.430 | 2 | 2 | 85.5 | 122 | 1.010 | 0/14 |
| type: fall | 11 | 2 | 7 | 2 | 0.222 | 0.290 | 2 | 1 | 87.1 | 116 | - | - |
| type: bed_exit | 3 | 0 | 7 | 1 | 0.333 | 0.140 | 0 | 1 | 84.0 | 122 | - | - |

* From runs/alerts (incidents.json, log.jsonl) written by the alert service. Response = alert to 'I'm going'; dispatch = alert opened to first message handed to Telegram / WhatsApp / e-mail.

### Escalation ladder behaviour

| Scenario (first 15 min) | Ward nurses notified at | Charge nurse notified at | Doctor on call and family notified at | Reminders | Messages | State at 15 min |
|---|---|---|---|---:|---:|---|
| Nobody answers (amber) | 0 s | 120 s | 300 s | 13 | 63 | open |
| Nobody answers (RED severity) | 0 s | 0 s | 180 s | 14 | 71 | open |
| Both ward nurses tap 'Can't, pass on' at 30 s | 0 s | 30 s | 210 s | 13 | 40 | open |
| Nurse says 'I'm going' at 45 s, resolves at 4 min | 0 s | - | - | 0 | 6 | resolved |
| Nurse says 'I'm going' at 45 s, never resolves | 0 s | 645 s | 825 s | 3 | 20 | open |

* Simulated clock on the real escalation logic and configs/alerts.yaml (contacts and waits as configured): this is how the system behaves, not a measurement of people.

### Accuracy vs number of people in view [SAMPLE DATA - made-up numbers to show the layout, NOT results]

> **SAMPLE DATA - made-up numbers to show the layout, NOT results.** Re-run `scripts/eval_tables.py` on real run outputs before using any number.

| Source | Model | People in view | Videos | Fall videos | Clip F1 | Falls caught | False-alarm video rate |
|---|---|---|---:|---:|---:|---:|---:|
| test videos | Teacher: VideoMAE-B + LoRA | 1 | 39 | 15 | 0.943 | 1.000 | 0.042 |
| test videos | Teacher: VideoMAE-B + LoRA | 2 | 4 | 0 | - | - | 0.000 |
| test videos | Teacher: VideoMAE-B + LoRA | 3+ | 8 | 3 | 0.944 | 1.000 | 0.000 |
| test videos | Frozen VideoMAE-B + logistic reg. | 1 | 39 | 15 | 0.726 | 1.000 | 0.375 |
| test videos | Frozen VideoMAE-B + logistic reg. | 2 | 4 | 0 | - | - | 1.000 |
| test videos | Frozen VideoMAE-B + logistic reg. | 3+ | 8 | 3 | 0.684 | 1.000 | 0.400 |
| test videos | Pose: ST-GCN | 1 | 39 | 15 | 0.822 | 1.000 | 0.333 |
| test videos | Pose: ST-GCN | 2 | 4 | 0 | - | - | 0.750 |
| test videos | Pose: ST-GCN | 3+ | 8 | 3 | 0.813 | 1.000 | 0.200 |
| test videos | Pose: ST-GCN + KD | 1 | 39 | 15 | 0.873 | 1.000 | 0.083 |
| test videos | Pose: ST-GCN + KD | 2 | 4 | 0 | - | - | 0.500 |
| test videos | Pose: ST-GCN + KD | 3+ | 8 | 3 | 0.899 | 1.000 | 0.200 |
| test videos | Teacher: VideoMAE-B + LoRA (skeleton drawing only) | 1 | 39 | 15 | 0.934 | 1.000 | 0.042 |
| test videos | Teacher: VideoMAE-B + LoRA (skeleton drawing only) | 2 | 4 | 0 | - | - | 0.000 |
| test videos | Teacher: VideoMAE-B + LoRA (skeleton drawing only) | 3+ | 8 | 3 | 0.907 | 1.000 | 0.000 |
| test videos | Student: X3D-S (distilled) (skeleton drawing only) | 1 | 39 | 15 | 0.909 | 1.000 | 0.083 |
| test videos | Student: X3D-S (distilled) (skeleton drawing only) | 2 | 4 | 0 | - | - | 0.000 |
| test videos | Student: X3D-S (distilled) (skeleton drawing only) | 3+ | 8 | 3 | 0.889 | 1.000 | 0.000 |
| test videos | Student: X3D-S (distilled) | 1 | 39 | 15 | 0.922 | 1.000 | 0.125 |
| test videos | Student: X3D-S (distilled) | 2 | 4 | 0 | - | - | 0.500 |
| test videos | Student: X3D-S (distilled) | 3+ | 8 | 3 | 0.913 | 1.000 | 0.400 |
| live trials | live system | 1 | 18 | 8 | - | 0.875 | 0.000 |
| live trials | live system | 2 | 6 | 2 | - | 1.000 | 0.500 |

* People in view = 90th percentile of YOLO-pose person count over the video (scripts/count_people.py).
* Public fall datasets are mostly one person; multi-person rows come from Kinetics look-alikes and the live trials, so their numbers rest on few videos. The live system tracks every person separately (one alarm per track).

### Live end-to-end trials (phone camera, laptop) [SAMPLE DATA - made-up numbers to show the layout, NOT results]

> **SAMPLE DATA - made-up numbers to show the layout, NOT results.** Re-run `scripts/eval_tables.py` on real run outputs before using any number.

| Acted situation | Trials | Detected | False alerts | Stopped by voice check | Median delay (s) | Max delay (s) | Median staff response (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| bed_exit | 3 | 3/3 | - | - | 22.0 | 22.0 | - |
| fall | 10 | 9/10 | - | - | 3.000 | 5.000 | - |
| lying | 4 | - | 0/4 | 1 | - | - | - |
| near_fall | 3 | 2/3 | - | - | 22.0 | 22.0 | - |
| prayer | 4 | - | 1/4 | 0 | - | - | - |

* Acted trials in front of the phone camera, written down in a trials CSV (docs/evaluation.md) and matched to runs/events.jsonl. Delay = alert time minus fall_time (or trial start). Fall alerts include the voice check when the model was unsure.
* These are a handful of acted trials by the team: they show the whole system working end to end, not clinical accuracy.

### Live trials by privacy mode [SAMPLE DATA - made-up numbers to show the layout, NOT results]

> **SAMPLE DATA - made-up numbers to show the layout, NOT results.** Re-run `scripts/eval_tables.py` on real run outputs before using any number.

| Privacy mode | Trials | Fall trials | Falls detected | False-alert share |
|---|---:|---:|---:|---:|
| blur_face | 12 | 5 | 1.000 | 0.250 |
| skeleton | 12 | 5 | 0.800 | 0.000 |

* Same acted situations repeated with the demo's --privacy setting changed.
