# Step 6: fall prevention (pre-fall warning, bed-exit alert, fall-risk score)

Steps 3-5 react to a fall that has already happened. This step tries to **prevent** falls,
on three time scales:

| Time scale | Feature | Who acts |
|---|---|---|
| ~1 second before | **unsteady warning**: leaning out over the feet, trunk tipping, knees buckling | nurse nearby; near-falls are logged |
| minutes before | **bed-exit alert**: a resident sits up or leaves the bed at night | night staff go to help before they walk alone |
| days and weeks | **fall-risk score 0-100**: gait speed, step regularity, chair-rise time, near-falls, falls | care team: walking aid, physio, bed alarm, medication review |

Everything works from YOLO-pose keypoints and zones only (no pixels), and runs without a fall
model too. It is on by default in `scripts/demo_live.py`; `--no-risk` turns it off.

## 1. Unsteady (pre-fall) warning: `risk/instability.py`

| Signal | Meaning | Warns at |
|---|---|---|
| lean | hips sideways from the ankles while upright | 0.25 body heights, for 0.25 s |
| tip | trunk angle changing fast while still within 60° of vertical | 120°/s, for 0.1 s |
| buckle | hips dropping fast while upright | 0.8 body heights/s, for 0.1 s |

One warning per person per 10 s (`kind: warning, type: unsteady` in `runs/events.jsonl`), an
amber `UNSTEADY` box in the window, and it counts as a near-fall in the risk score. Normal
walking does not trigger it (tested).

## 2. Bed-exit alert: `risk/bed_exit.py`

Needs a `bed` zone (`scripts/mark_zones.py`). State is kept **per bed**, not per track id,
because trackers often rename a person when they sit up or stand:

```
empty ──lying in the bed zone 2 s──► occupied ──upright in the bed zone 2 s──► sitting up  → warning (low)
occupied / sitting up ──bed empty 2 s and someone up outside it──────────────► exited      → alert (high at night)
                      └─bed empty 60 s, nobody seen leaving (blanket hides them)─┘
```

* Someone upright at an **empty** bed (a nurse making it) does not count as sitting up.
* Alerts only during `active_hours` (default 21:00-07:00); set `"always"` for high-risk residents.

## 3. Passive gait and chair-rise measurements: `risk/gait.py`

Measured only when **one** person is in view, so staff walking through do not count.

| Measurement | How | Healthy older adult (rough) |
|---|---|---|
| walking speed | hip speed in body heights/s × 1.65 m (set `person_height_m`) | ≥ 1.0 m/s |
| cadence | ankle crossings per minute (side view) | 100-120 steps/min |
| step-time variability | std / mean of the time between steps | ≤ 3-4 % |
| trunk sway | std of the trunk angle while walking | a few degrees |
| sit-to-stand time | hip-ankle height from 0.55 to 0.95 of standing | ~1-2 s |

Every measurement is appended to `runs/risk/<camera>.jsonl`, together with near-falls and fall
alerts, so the score builds up over days.

## 4. Fall-risk score: `risk/score.py`

Each factor is scaled 0..1 between a "no concern" and a "high concern" value, then weighted:

| Factor | 0 at | 1 at | Weight |
|---|---|---|---|
| slow gait | 1.0 m/s | 0.4 m/s | 0.25 |
| irregular steps | CV 0.03 | CV 0.10 | 0.15 |
| slow cadence | 105/min | 75/min | 0.05 |
| trunk sway | 3° | 10° | 0.05 |
| slow chair rise | 1.5 s | 4.0 s | 0.20 |
| near-falls | 0/day | 3/day | 0.10 |
| falls | 0 | 1 | 0.20 |

Factors without data are left out and the others are re-weighted; no score is given before
at least one walk or chair rise is seen. Bands: **low < 30 ≤ moderate < 60 ≤ high**. The
reason names the two biggest factors, for example "walks slowly (0.52 m/s); slow to stand up (3.4 s)".
`scripts/risk_report.py` prints the score per room plus **one score per day**, so a
resident who is getting worse shows up as a rising trend.

The cut-offs follow the ones clinicians commonly use for gait speed, step variability and
chair-rise tests. The weights are a documented starting point, **not fitted**: no public
video dataset follows residents until they fall. With a ward's own history (who fell later),
they can be fitted the same way as the severity model (`weights:` in `configs/risk.yaml`).

## 5. Commands (Windows, from `D:\privacy-preserving-foundation-model-project`)

```bat
.venv\Scripts\activate
python scripts\mark_zones.py --source ipwebcam:192.168.1.5 --camera room1
python scripts\demo_live.py --source ipwebcam:192.168.1.5 --zones configs\zones\room1.json
python scripts\demo_live.py --source 0 --zones configs\zones\room1.json --fall-model runs\hardneg_student\student_best.pt --voice keys
python scripts\risk_report.py
pytest tests\test_risk.py
```

Demo ideas for the viva: walk across the room side-on (a walk is measured), sit on a chair and
stand up (rise time), lean far to one side (UNSTEADY), lie on the bed then get up and walk away
with `active_hours: always` (sit-up warning, then bed-exit alert).

## 6. Limits (say these in the viva)

* Gait needs a **side view**; walking straight at the camera is not measured (on purpose).
* m/s depends on the resident's height setting; body-height units are exact, metres are not.
* The risk score is per **room**, assuming one resident per room. In shared rooms it only
  measures when one person is in view, but it cannot tell residents apart.
* The pre-fall warning catches visible loss of balance; falls from syncope (fainting) give no warning.
* The thresholds and weights are not validated on patients; this is a screening aid, not a clinical test.
