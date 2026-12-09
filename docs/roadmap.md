# Build roadmap

| Step | Status | Content |
|---|---|---|
| 1. Scaffold + data + training port | **done (this PR)** | modular VideoMAE + LoRA training, 5 fall datasets + hard negatives, subject-wise and cross-dataset splits |
| 2. Vision front end | **done (this PR)** | YOLO-pose + ByteTrack per-person IDs and crops, privacy modes, zone tool, webcam / IP Webcam / RTSP / file input |
| 3. Edge student | next | distil VideoMAE+LoRA teacher into MoViNet / X3D-S; pose-sequence baseline |
| 4. Uncertainty + voice check | later | MC-dropout / temperature scaling; "Are you okay?" with pyttsx3 + Whisper-tiny (laptop mic now, wrist wearable later) |
| 5. Severity 0-100 | later | learned from post-fall stillness, posture, time on floor, zone |
| 6. Pre-fall / bed-exit / fall-risk | later | zone + pose rules and a fall-risk model |
| 7. Alerts | later | Telegram / WhatsApp / email / alarm with "I'm going" acknowledgement and escalation |
| 8. Dashboard | later | live status, events, nurse false-alarm feedback |
| 9. Evaluation tables | later | cross-dataset F1, false alarms/day, privacy vs RGB, latency, accuracy vs number of people |
