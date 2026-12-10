# Build roadmap

| Step | Status | Content |
|---|---|---|
| 1. Scaffold + data + training port | **done (PR 1)** | modular VideoMAE + LoRA training, 5 fall datasets + hard negatives, subject-wise and cross-dataset splits |
| 2. Vision front end | **done (PR 1)** | YOLO-pose + ByteTrack per-person IDs and crops, privacy modes, zone tool, webcam / IP Webcam / RTSP / file input |
| 3. Edge student | **done (PR 2)** | X3D-S student distilled from VideoMAE+LoRA (confidence-gated KD, hard-negative weighting); ST-GCN / GRU pose baseline with optional cross-modal KD; live demo hookup; benchmark; comparison table. Colab / Kaggle notebook that runs all of it end to end (PR 3) |
| 4. Uncertainty + voice check | **done (PR 4)** | temperature scaling + MC dropout + triage thresholds fitted on validation; confident falls alert at once, uncertain ones get "Are you okay?" (pyttsx3 + Whisper-tiny, laptop mic now, wrist wearable later); okay cancels only if the camera agrees; events.jsonl. See docs/uncertainty_voice.md |
| 5. Severity 0-100 | next | learned from post-fall stillness, posture, time on floor, zone, voice answer |
| 6. Pre-fall / bed-exit / fall-risk | later | zone + pose rules and a fall-risk model |
| 7. Alerts | later | Telegram / WhatsApp / email / alarm with "I'm going" acknowledgement and escalation |
| 8. Dashboard | later | live status, events, nurse false-alarm feedback |
| 9. Evaluation tables | later | cross-dataset F1, false alarms/day, privacy vs RGB, latency, accuracy vs number of people |
