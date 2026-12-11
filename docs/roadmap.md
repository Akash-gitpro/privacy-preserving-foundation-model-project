# Build roadmap

| Step | Status | Content |
|---|---|---|
| 1. Scaffold + data + training port | **done (PR 1)** | modular VideoMAE + LoRA training, 5 fall datasets + hard negatives, subject-wise and cross-dataset splits |
| 2. Vision front end | **done (PR 1)** | YOLO-pose + ByteTrack per-person IDs and crops, privacy modes, zone tool, webcam / IP Webcam / RTSP / file input |
| 3. Edge student | **done (PR 2)** | X3D-S student distilled from VideoMAE+LoRA (confidence-gated KD, hard-negative weighting); ST-GCN / GRU pose baseline with optional cross-modal KD; live demo hookup; benchmark; comparison table. Colab / Kaggle notebook that runs all of it end to end (PR 3) |
| 4. Uncertainty + voice check | **done (PR 4)** | temperature scaling + MC dropout + triage thresholds fitted on validation; confident falls alert at once, uncertain ones get "Are you okay?" (pyttsx3 + Whisper-tiny, laptop mic now, wrist wearable later); okay cancels only if the camera agrees; events.jsonl. See docs/uncertainty_voice.md |
| 5. Severity 0-100 | **done (PR 5)** | monotone logistic model on drop speed, drop height, head speed, lying, stillness, time down, failed get-ups, zone and voice answer; labels from expert rules on real fall kinematics, fine-tuned on nurse ratings; green / amber / red + one-line reason, rises while the person stays down, red alerts at once. See docs/severity.md |
| 6. Pre-fall / bed-exit / fall-risk | **done (PR 6)** | unsteady warning (lean / trunk tip / knee buckle); bed-exit alert per bed zone with night hours and sit-up early warning; passive gait speed, cadence, step variability, sway and sit-to-stand time; 0-100 fall-risk score per room with daily trend (scripts/risk_report.py). See docs/fall_prevention.md |
| 7. Alerts | **done (PR 7)** | Telegram (buttons) / WhatsApp / e-mail with room, time, severity and privacy-filtered snapshot; nurse-station alarm; "I'm going" / "Can't, pass on" ladder that repeats and escalates until someone accepts; RED starts higher; false alarm + severity rating saved for learning; dry run without accounts. See docs/alerts.md |
| 8. Dashboard | **done (PR 8)** | live camera status + privacy-filtered view + fall-risk per room; open alerts with I'm going / pass / resolved / false alarm buttons; history (alerts per day, response time, alerts by hour), daily handover report (printable, CSV, scripts/daily_report.py), false-alarm review; optional password. See docs/dashboard.md |
| 9. Evaluation tables | next | cross-dataset F1, false alarms/day, privacy vs RGB, latency, accuracy vs number of people |
