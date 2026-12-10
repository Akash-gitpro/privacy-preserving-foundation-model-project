# Step 4: uncertainty and the voice check

**Problem.** In a ward, a fall detector that cries wolf gets switched off, and one that
misses a fall is dangerous. A single threshold has to trade one for the other.
This step adds a third answer, *"not sure, let me ask"*, and only wakes a nurse
directly when the model is sure.

```
camera ─► fall model (X3D student / ST-GCN) ─► calibrated p  +  MC-dropout spread u
                                                   │
                        p < t_low ─────────────────┼──► nothing
                        p ≥ t_high and u ≤ u_max ──┼──► ALERT at once  (voice check adds info)
                        otherwise ─────────────────┴──► "Are you okay?"  ─► help / silence ─► ALERT
                                                                         └► okay + camera sees them up ─► cancelled
```

## 1. How sure is the model?

| Part | What it does | Where |
|---|---|---|
| Temperature scaling | one number `T` fitted on validation clips; `softmax(logits / T)` makes "0.9" mean "a fall 90 % of the time". Ranking (F1, AUC) is unchanged. | `uncertainty/calibration.py` |
| MC dropout | 10 passes with dropout on, in **one batch**; the spread `u` of the fall probability is high for clips unlike the training data (new room, odd posture, occlusion). BatchNorm stays frozen. | `uncertainty/mc.py` |
| Triage thresholds | `t_low` = highest threshold still catching 97 % of validation fall clips; `t_high` = lowest threshold where clips above it (with `u ≤ u_max`) are falls ≥ 95 % of the time. If no threshold reaches 95 %, nothing is auto-alerted: every alarm is checked first. | `uncertainty/policy.py` |

All three are fitted automatically at the end of `scripts/train_student.py` and
`scripts/train_pose.py`, written into the checkpoint (`meta.calibration`) and
reported in `results.json` under `<model>.uncertainty`:

* `ece_before` / `ece_after`: calibration error before / after temperature scaling
* `mean_std_errors` vs `mean_std_correct`: is the model more uncertain when it is wrong? (it should be)
* `confident_share`, `uncertain_share`, `no_fall_share`: where test clips go
* `confident_precision`, `missed_falls`, `no_fall_clips_sent_to_voice_check`, `no_fall_clips_alerted_directly`

`scripts/compare.py` adds `ece` and `voice_check_share` columns. Settings: `uncertainty:` in
`configs/train_urfall.yaml`. Runs trained before this step: `python scripts/calibrate.py runs/<run>`.

## 2. The voice check

| Part | Choice | Why |
|---|---|---|
| Question | pyttsx3, offline Windows voices, 150 wpm | no internet, no account, slow for elderly listeners |
| Listening | 6 s from the laptop mic (`sounddevice`) | later: wrist wearable with mic + help button |
| Silence | audio-level test **before** Whisper | Whisper invents text ("Thank you.") on silence |
| Speech-to-text | Whisper `tiny` via faster-whisper, int8 on the CPU | < 1 s per answer on the i7, GPU stays free for the camera |
| Meaning | keywords, English + Hindi (romanised and Devanagari); help and negations ("not okay", "theek nahi") win over okay | a wrong "okay" is worse than a wrong "help" |

Rules (`detect/verify.py`):

| Situation | Result |
|---|---|
| confident alarm | alert **at once** (high); answer sent later as an update; never cancelled, even if they get up (an elderly fall needs an injury check) |
| "help", "not okay", "no", "dard", "madad" | alert, high |
| "okay" **and** the camera sees the person upright with a low fall score for 3 s | cancelled, logged as a false alarm |
| "okay" but still down after 20 s | alert, medium: "says okay but is still down" |
| no answer twice | alert, high: "may be unconscious" (low if the camera sees them back up) |
| model becomes confident during the check | alert at once |
| no voice agent (`--voice off`) | alert at once, as before this step |

One question covers everyone who is being checked (one mic per room); each person is then
decided by their own track. Every decision is appended to `runs/events.jsonl`
(time, person, zone, p, u, answers, delay); step 7 (alerts) will read it.

## 3. Running it

```bash
# no microphone needed: press o (okay) or h (help) in the video window while it listens
python scripts/demo_live.py --source 0 --fall-model runs/hardneg_student/student_best.pt --voice keys

# real voice check: speaker + laptop mic + Whisper tiny (downloads ~75 MB once)
pip install -r requirements-voice.txt
python scripts/demo_live.py --source 0 --fall-model runs/hardneg_student/student_best.pt --voice mic
```

Settings: `configs/voice.yaml` (prompt text, Hindi, listening time, mic level, timings).
`--mc-samples 1` switches MC dropout off if the laptop is too slow.

## 4. Limits (say these in the viva)

* Thresholds come from validation clips of public datasets; a real ward needs them re-fitted on its own footage.
* MC-dropout spread is a cheap approximation of model uncertainty, not a guarantee.
* The voice check assumes the person can hear and speak; for patients who cannot, set `--voice off` for that room.
* With several people talking, the answer cannot be tied to one person; the camera check per track is what keeps this safe.
