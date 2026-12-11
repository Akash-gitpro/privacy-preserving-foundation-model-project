# Step 9: evaluation tables for the report

One command builds every table from the files the training runs, the live demo
and the alert service already write:

```
python scripts\eval_tables.py --latex
```

Output: `results\tables\ALL_TABLES.md` (all tables in order, paste into the
report) and one `.md`, `.csv` and `.tex` file per table. Inputs are listed in
`configs\eval_tables.yaml`; anything missing gives an empty table that says
what to run, so the command always works.

**Sample tables.** `python scripts\eval_tables.py --sample` builds every table
from made-up inputs, so you can see the layout before the real runs exist.
Every sample table and file says `SAMPLE DATA - made-up numbers ... NOT results`
in its title. A copy is in [sample_tables/ALL_TABLES.md](sample_tables/ALL_TABLES.md).
Do not put those numbers in the report.

## The tables

| Table | Question it answers | Comes from |
|---|---|---|
| t0 summary | headline number for each novelty | the tables below |
| t1 models | is the small student nearly as good as the teacher, and how does the pose baseline compare? F1 with 95% intervals, falls caught, false alarms per day, look-alike alarms, speed | run folders + benchmark |
| t2 cross-dataset | does it still work in a room it has never seen? | `RUN_CROSS = True` in the notebook |
| t3 privacy | what does each privacy level cost in accuracy? | `RUN_PRIVACY = True` in the notebook, pose runs |
| t4 hard negatives | lying is not falling: alarm rate on prayer, yoga, floor sitting, lying down on purpose | run folders (per activity) |
| t5 uncertainty | are the probabilities calibrated, how many cases go to the voice check, how many false alarms does that hide? | student and pose runs |
| t6 severity | does the learned score agree with the expert rules and with nurses? | `train_severity.py` report |
| t7 latency | speed of every model on each device | `benchmark.py` on each device |
| t8 pre-fall | does the unsteady warning fire before real falls, and how often on normal activity? | `eval_prefall.py` |
| t9a risk reference | does the fall-risk score rank typical gait profiles sensibly? | computed (no input needed) |
| t9b risk rooms | fall-risk score per room from the live demo | `risk_report.py --json` |
| t10 alerts | false alarms per day, response time, escalations in use | `runs\alerts` |
| t11 ladder | when does each level get notified in standard situations? | `configs\alerts.yaml`, simulated clock |
| t12 people | accuracy vs number of people in view | `count_people.py`, live trials |
| t13 live trials | the whole system end to end on acted trials | your trials CSV + `runs\events.jsonl` |

### How the numbers are made

* **Same test videos for every model.** The student and pose model reuse the
  teacher's `split.json`; test subjects never appear in training.
* **95% intervals** resample whole test *videos* (1000 times), because clips of
  one video are not independent. A wide interval means too few test videos,
  which is worth saying in the report.
* **False alarms per day** = alarms per hour of non-fall test video x
  `active_hours_per_day` (16 by default). Public clips are short and the test
  set over-represents look-alikes, so this is a pessimistic, rough estimate;
  t10 gives the real number once the system has run in a room.
* **Pre-fall warning** is a fixed rule, so it is scored on every video of every
  dataset. "Lead" is measured from the annotated fall start; "gain over alarm"
  from the moment the trained model raised its fall alarm on the same video.
* **Ladder (t11)** runs the real escalation code with a simulated clock: it
  shows the designed behaviour, not people's response times (t10 has those).
* **Risk reference profiles (t9a)** are typical values at published cut-offs,
  not measured people. They show the score ranks profiles in a sensible order.

## Step by step

### On Colab / Kaggle (t1-t9)

The notebook does it in cell **7b** after training and puts the tables in
`results/<RUN>_tables/` inside the zip it downloads. Nothing else to do.

### On the laptop (speed, live trials, alerts)

Unzip the Colab zip in the repo folder first (it holds the runs, their
`test_probs_*.npy` and `test_windows.json`, and the Colab tables). Then, in the
VS Code PowerShell terminal, one line at a time:

```
python scripts\benchmark.py --device cuda --out results\bench_laptop_gpu.json
python scripts\benchmark.py --device cpu --out results\bench_laptop_cpu.json
python scripts\risk_report.py --json results\risk.json
python scripts\eval_tables.py --latex
```

Open `configs\eval_tables.yaml` and change `hardneg` to your `RUN` name if you
used another one.

### Live trials (t12, t13)

A small set of acted trials in front of the phone camera shows the whole system
working (camera -> model -> voice check -> alert -> "I'm going"). It is not a
dataset: nothing is recorded, only the events the demo already writes.

1. Copy `docs\trials_template.csv` to `results\trials.csv`.
2. Start the demo with alerts, for example:

   ```
   python scripts\demo_live.py --source ipwebcam:192.168.1.5 --privacy skeleton --fall-model runs\hardneg_student\student_best.pt --voice mic --alerts --alerts-dry-run
   ```

3. For each trial write one row: `start` and `end` (laptop clock,
   `YYYY-MM-DD HH:MM:SS`), `fall_time` for falls (when the body started to go
   down; leave empty otherwise), `truth`, `people` in view and the `privacy`
   mode. Truth values: `fall`, `near_fall`, `bed_exit`, `no_fall`, `lying`,
   `prayer`, `floor_sit`, `hard_negative`.
   A suggested set: 10 falls onto a mattress (forward, backward, sideways,
   from a chair), 5 lying down on purpose, 5 prayer / floor sitting, 3 bed
   exits, 3 near-falls, and repeat a few with 2 people and with `--privacy
   blur_face`.
4. Run `python scripts\eval_tables.py --latex` again.

Events are matched to a trial if they happen between its start and 30 s after
its end, on the same camera.

### Runs trained before step 9

Runs made with step 1-8 code have no `test_windows.json`. Their numbers from
`results.json` still appear, but without intervals and per-activity columns.
To add the file (needs the same dataset indexes and frame cache):

```
python scripts\export_test_windows.py runs\hardneg configs\train_all.yaml "data.datasets=[urfall,gmdcsa24,kinetics_neg]"
python scripts\count_people.py runs\hardneg configs\train_all.yaml "data.datasets=[urfall,gmdcsa24,kinetics_neg]"
python scripts\eval_prefall.py --index data\index\urfall.jsonl data\index\gmdcsa24.jsonl --keypoints data\cache\keypoints\kpts_224px_30fps_yolo11n-pose --fps 30 --run runs\hardneg_student
```

Use the same overrides as in training. These need the data, so run them where
the data is (Colab).

## Limits to state in the report

* Public datasets are acted falls by young actors, mostly one person per video.
* Few test videos per dataset: read the intervals, not only the point values.
* The severity score's labels come from expert rules until nurses rate real
  alerts; the fall-risk weights are a documented starting point, not fitted.
* Live trials are a handful of acted scenarios by the team, not a clinical study.
