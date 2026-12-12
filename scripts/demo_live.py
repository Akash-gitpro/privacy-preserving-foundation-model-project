#!/usr/bin/env python
"""Live vision front end: people tracking + privacy filter + zones, from a webcam, phone or video file.

    # laptop webcam, faces blurred
    python scripts/demo_live.py --source 0

    # Android phone running the "IP Webcam" app (same Wi-Fi), skeleton-only privacy
    python scripts/demo_live.py --source ipwebcam:192.168.1.5 --privacy skeleton

    # a video file, no window (server/Colab), save the privacy-filtered result
    python scripts/demo_live.py --source clip.mp4 --no-show --save runs/demo.mp4

    # with fall detection: distilled X3D student (whole frame) or pose model (per person)
    python scripts/demo_live.py --source 0 --fall-model runs/urfall_student/student_best.pt
    python scripts/demo_live.py --source 0 --privacy skeleton --fall-model runs/urfall_pose/pose_best.pt

    # step 4: uncertain alarms are checked by voice first ("Are you okay?")
    python scripts/demo_live.py --source 0 --fall-model runs/urfall_student/student_best.pt --voice keys
    python scripts/demo_live.py --source 0 --fall-model runs/urfall_student/student_best.pt --voice mic

    # step 5: every alarm gets a severity score 0-100 (on by default; --no-severity to turn off)
    # step 6: unsteady (pre-fall) warning, bed-exit alert, gait / chair-rise measurements for the
    #         fall-risk score (on by default, also without --fall-model; --no-risk to turn off)
    python scripts/demo_live.py --source ipwebcam:192.168.1.5 --zones configs/zones/room1.json
    python scripts/risk_report.py

    # step 7: alerts (Telegram / WhatsApp / e-mail / alarm) with the "I'm going" ladder in the same window
    #         (or run scripts/alert_service.py in a second terminal); dry run until .env + contacts are set
    python scripts/demo_live.py --source 0 --fall-model runs/urfall_student/student_best.pt --alerts

Keys in the window: q quit | p cycle privacy mode | z toggle zones | o / h answer "okay" / "help" (--voice keys)
Everything shown or saved is privacy-filtered; raw frames are never written,
and the fall model only receives privacy-filtered frames or keypoints.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import yaml

from falldet.dashboard import StatusWriter
from falldet.detect.live import SCENE, LiveFallDetector
from falldet.detect.verify import CANCELLED, FallVerifier, camera_ok_map
from falldet.risk import RiskSuite
from falldet.severity import RED, SeverityModel, SeverityMonitor, change_event
from falldet.vision import PRIVACY_MODES, PoseTracker, VisionPipeline, ZoneMap, open_source
from falldet.vision.draw import draw_alarm_banner, draw_fall_scores, draw_severity, draw_unsteady


def load_severity(path: str) -> SeverityMonitor | None:
    cfg = yaml.safe_load(open(path, encoding="utf-8")) if Path(path).exists() else {}
    model_path = Path(cfg.get("model", "configs/severity_model.json"))
    if not model_path.exists():
        print(f"severity: {model_path} not found (python scripts/train_severity.py), severity off")
        return None
    model = SeverityModel.load(model_path)
    model.bands |= cfg.get("bands", {})
    model.zone_risk |= cfg.get("zone_risk", {})
    return SeverityMonitor(model, cfg.get("monitor"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/vision.yaml")
    ap.add_argument("--source", help="0 | file.mp4 | ipwebcam:IP[:PORT] | http://IP:8080/video | rtsp://...")
    ap.add_argument("--privacy", choices=PRIVACY_MODES)
    ap.add_argument("--zones", help="zones json (configs/zones/...)")
    ap.add_argument("--weights")
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--save", type=Path, help="write the annotated privacy-filtered video here")
    ap.add_argument("--no-show", action="store_true", help="no window (headless)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = run until the end / q)")
    ap.add_argument("--log", type=Path, help="write per-frame JSON lines (ids, zones, boxes, fall scores) here")
    ap.add_argument("--fall-model", type=Path, help="student_best.pt or pose_best.pt (scripts/train_student.py / train_pose.py)")
    ap.add_argument("--fall-input", choices=["scene", "crop"], help="video student input (default: what it was trained on)")
    ap.add_argument("--threshold", type=float, help="fall probability threshold (default: from the checkpoint)")
    ap.add_argument("--mc-samples", type=int, help="MC-dropout passes (default: from the checkpoint; 1 = off)")
    ap.add_argument("--voice", choices=["off", "keys", "mic"], help="voice check after uncertain alarms (default: configs/voice.yaml)")
    ap.add_argument("--voice-config", default="configs/voice.yaml")
    ap.add_argument("--severity-config", default="configs/severity.yaml")
    ap.add_argument("--no-severity", action="store_true", help="do not score fall severity (step 5)")
    ap.add_argument("--risk-config", default="configs/risk.yaml")
    ap.add_argument("--no-risk", action="store_true", help="no pre-fall / bed-exit / fall-risk measurements (step 6)")
    ap.add_argument("--camera", help="name for this camera's fall-risk file runs/risk/<camera>.jsonl (default: from the zones file)")
    ap.add_argument("--events", type=Path, default=Path("runs/events.jsonl"), help="alert / cancel decisions are appended here")
    ap.add_argument("--snapshots", type=Path, default=Path("runs/snapshots"),
                    help="privacy-filtered picture of each alert / warning (sent with the alert)")
    ap.add_argument("--no-status", action="store_true", help="do not write runs/status/<camera>.json/.jpg for the dashboard")
    ap.add_argument("--alerts", action="store_true", help="also run the step 7 alert service in this window")
    ap.add_argument("--alerts-config", default="configs/alerts.yaml")
    ap.add_argument("--alerts-dry-run", action="store_true", help="print alert messages instead of sending")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8")) if Path(args.config).exists() else {}
    pose_cfg = cfg.get("pose", {})
    source = args.source or cfg.get("source", "0")
    privacy = args.privacy or cfg.get("privacy", "blur_face")
    zones_path = args.zones or cfg.get("zones")
    zone_map = ZoneMap.load(zones_path) if zones_path and Path(zones_path).exists() else None

    tracker = PoseTracker(
        args.weights or pose_cfg.get("weights", "yolo11n-pose.pt"), pose_cfg.get("tracker", "bytetrack.yaml"),
        pose_cfg.get("conf", 0.35), args.imgsz or pose_cfg.get("imgsz", 640), pose_cfg.get("device"),
    )
    pipe = VisionPipeline(tracker, privacy, zone_map, cfg.get("clip_len", 32), cfg.get("crop_size", 224), cfg.get("fail_safe", True))
    fall = None
    if args.fall_model:
        fall = LiveFallDetector.from_checkpoint(args.fall_model, pose_cfg.get("device"), input_mode=args.fall_input,
                                                threshold=args.threshold, mc_samples=args.mc_samples)
        print(f"fall model: {fall.kind} ({args.fall_model.name}) input={fall.input} calibrated={fall.calibrated} "
              f"MC passes={fall.mc_samples} triage={fall.policy.to_dict()}")
    verifier, voice, events_f, banner, severity = None, None, None, None, None
    if fall:
        from falldet.voice import KeyboardVoice, build_voice

        vcfg = yaml.safe_load(open(args.voice_config, encoding="utf-8")) if Path(args.voice_config).exists() else {}
        voice = build_voice(args.voice or vcfg.get("mode", "keys"), vcfg)
        verifier = FallVerifier(voice, vcfg.get("verify"))
        print(f"voice check: {args.voice or vcfg.get('mode', 'keys')} | decisions -> {args.events}")
        severity = None if args.no_severity else load_severity(args.severity_config)

    risk = None
    if not args.no_risk:
        rcfg = yaml.safe_load(open(args.risk_config, encoding="utf-8")) if Path(args.risk_config).exists() else {}
        risk = RiskSuite(rcfg, zone_map, camera=args.camera)
        print(f"fall prevention: unsteady warning on | bed exit {'on' if risk.bed else 'off (no bed zone)'} "
              f"| risk measurements -> {risk.store.path}")
    if fall or risk:
        args.events.parent.mkdir(parents=True, exist_ok=True)
        events_f = open(args.events, "a", encoding="utf-8")
    camera = args.camera or (zone_map.camera if zone_map else "camera")
    run_id = time.strftime("%Y%m%d-%H%M%S")  # case ids restart every run: (camera, run, case_id) is unique
    current = {"vis": None, "n": 0}
    status = None if args.no_status else StatusWriter(camera, out_dir=args.events.parent / "status")

    alert_service, alert_web = None, None
    if args.alerts:
        from falldet.alerts.app import create_service

        alert_service, alert_web = create_service(args.alerts_config, events=args.events, dry_run=args.alerts_dry_run)
        if alert_web:
            alert_web.start()
        threading.Thread(target=alert_service.run, name="alert-service", daemon=True).start()

    def snapshot(d: dict) -> str | None:
        """Save what is on screen (already privacy-filtered) for the staff message; raw frames are never saved."""
        if current["vis"] is None or d["kind"] not in ("alert", "warning"):
            return None
        args.snapshots.mkdir(parents=True, exist_ok=True)
        current["n"] += 1
        path = args.snapshots / f"{camera}_{run_id}_{current['n']:03d}.jpg"
        cv2.imwrite(str(path), current["vis"], [cv2.IMWRITE_JPEG_QUALITY, 80])
        return path.as_posix()

    def write_event(d: dict) -> None:
        if risk and d["kind"] == "alert":
            risk.record_fall(d)
        who = d["bed"] if "bed" in d else "scene" if d["key"] == SCENE else f"ID {d['key']}"
        sev = f" | severity {d['severity']} {d['band'].upper()}: {d['severity_reason']}" \
            if "severity" in d and not d["reason"].startswith("severity") else ""
        print(f"[{time.strftime('%H:%M:%S')}] {d['kind'].upper()} {who} [{d.get('priority') or '-'}]: {d['reason']}{sev}")
        d = d | {"camera": camera, "run": run_id, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        image = snapshot(d)
        if image:
            d["image"] = image
        events_f.write(json.dumps(d) + "\n")
        events_f.flush()

    risk_banner = None
    writer, log_f, show_zones = None, (open(args.log, "w", encoding="utf-8") if args.log else None), True
    n, t_last, fps = 0, time.time(), 0.0
    with open_source(source) as cam:
        print(f"source={source} live={cam.live} privacy={privacy} zones={'yes' if zone_map else 'no'}")
        for frame in cam:
            res = pipe.process(frame)
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(1e-6, now - t_last)) if n else 0.0
            t_last = now
            vis = res.annotated(pipe.privacy, fps, zone_map if show_zones else None)
            current["vis"] = vis
            # video files: use the file's own clock so the model sees the right time span
            t = now if cam.live else n / (cam.fps or 30)
            fo = fall.update(res, t) if fall else None
            if fo:
                draw_fall_scores(vis, res.persons, fo.scores, fo.alarms, fo.uncertainty)
                if severity:
                    severity.observe(t, res.persons)
                for key in fo.new_alarms:
                    zone = res.zones.get(key, "none")
                    print(f"[{time.strftime('%H:%M:%S')}] FALL ALARM ({fo.triage[key]}) "
                          + ("(scene)" if key == SCENE else f"track {key} zone={zone}"))
                    if verifier.open(key, t, fo.scores[key], fo.uncertainty.get(key, 0.0), fo.triage[key], zone) and severity:
                        severity.start(key, t, zone)
                confident = {k for k, p in fo.scores.items() if fall.policy.decide(p, fo.uncertainty.get(k, 0.0)) == "confident"}
                events = verifier.step(t, camera_ok_map(verifier.open_keys, fo.scores, res.persons, fall.threshold), confident)
                changes = []
                if severity:
                    for k, intent in verifier.latest_answers().items():
                        severity.set_voice(k, intent)
                    changes = severity.step(t)
                for ev in events:
                    sev = severity.result(ev.key) if severity else None
                    write_event(ev.to_dict() | (sev.to_dict() if sev else {}))
                    if ev.kind == CANCELLED and severity:
                        severity.close(ev.key)
                    who = "scene" if ev.key == SCENE else f"ID {ev.key}"
                    banner = (f"{ev.kind.upper()} {who}: {ev.reason}", "green" if ev.kind == CANCELLED else "red", t + 8.0)
                checking = verifier.open_keys - verifier.alerted_open_keys  # staff not alerted yet
                for ch in changes:
                    if ch.previous_band is None:  # first score of a case: attached to its alarm
                        continue
                    if ch.key in checking:  # a red score alerts at once; amber waits for the voice check
                        if ch.result.band == RED:
                            ev = verifier.escalate(ch.key, t, f"severity turned RED: {ch.result.reason}")
                            write_event(ev.to_dict() | ch.result.to_dict())
                            banner = (f"ALERT: severity RED - {ch.result.reason}", "red", t + 8.0)
                        continue
                    write_event(change_event(ch, t, verifier.case_id(ch.key)))
                if severity:
                    draw_severity(vis, res.persons, severity.by_track())
                if verifier.open_keys:
                    ids = ", ".join("scene" if k == SCENE else f"ID {k}" for k in sorted(verifier.open_keys))
                    if verifier.alerted_open_keys:
                        draw_alarm_banner(vis, f"FALL ALERT SENT ({ids}) - asking: are you okay?")
                    else:
                        draw_alarm_banner(vis, f"POSSIBLE FALL ({ids}) - asking: are you okay?", "amber")
                elif banner and t < banner[2]:
                    draw_alarm_banner(vis, banner[0], banner[1])
                elif fo.alarms:
                    who = "" if SCENE in fo.alarms else " - ID " + ", ".join(map(str, sorted(fo.alarms)))
                    draw_alarm_banner(vis, "FALL DETECTED" + who)
            if risk:
                revents, _ = risk.update(t, res.persons, *res.privacy_frame.shape[1::-1])
                for e in revents:
                    write_event(e.to_dict())
                    risk_banner = (e.reason.upper(), t + 6.0)
                draw_unsteady(vis, res.persons, risk.unsteady_tracks(t))
                if risk_banner and t < risk_banner[1]:
                    draw_alarm_banner(vis, risk_banner[0], "amber", row=1)
            if status:
                alarm_txt = ""
                if verifier and verifier.open_keys:
                    ids = ", ".join("scene" if k == SCENE else f"ID {k}" for k in sorted(verifier.open_keys))
                    alarm_txt = ("fall alert sent" if verifier.alerted_open_keys else "possible fall, checking") + f" ({ids})"
                warn_txt = risk_banner[0] if risk_banner and t < risk_banner[1] else ""
                status.update(vis, fps, len(res.persons), pipe.privacy, alarm_txt, warn_txt)
            if args.save:
                if writer is None:
                    args.save.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*"mp4v"), cam.fps or 25, vis.shape[1::-1])
                writer.write(vis)
            if log_f:
                log_f.write(json.dumps({
                    "frame": n, "latency_ms": round(res.latency_ms, 1),
                    "people": [{"id": p.track_id, "zone": res.zones.get(p.track_id, "none"),
                                "box": [round(float(v), 1) for v in p.box], "conf": round(p.conf, 3)} for p in res.persons],
                    **({"fall_scores": {str(k): round(v, 3) for k, v in fo.scores.items()}, "alarms": sorted(fo.alarms)} if fo else {}),
                }) + "\n")
            key = None
            if not args.no_show:
                cv2.imshow("falldet - vision front end", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("p"):
                    pipe.privacy = PRIVACY_MODES[(PRIVACY_MODES.index(pipe.privacy) + 1) % len(PRIVACY_MODES)]
                if key == ord("z"):
                    show_zones = not show_zones
            if fall and isinstance(voice, KeyboardVoice):
                voice.tick(t, key)
            n += 1
            if args.max_frames and n >= args.max_frames:
                break
    if writer is not None:
        writer.release()
        print("saved", args.save)
    if log_f:
        log_f.close()
    if events_f:
        events_f.close()
    if alert_service:
        time.sleep(1.0)  # let the service pick up the last events
        alert_service.stop()
        if alert_web:
            alert_web.stop()
    if risk:
        r = risk.score()
        print(f"fall risk ({risk.store.path.stem}): {r['score'] if r['score'] is not None else '-'} {r['band'] or ''} "
              f"| {r['reason']} | {r['n_walks']} walks, {r['n_rises']} chair rises (python scripts/risk_report.py)")
    cv2.destroyAllWindows() if not args.no_show else None
    print(f"processed {n} frames")


if __name__ == "__main__":
    main()
