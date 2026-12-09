#!/usr/bin/env python
"""Live vision front end: people tracking + privacy filter + zones, from a webcam, phone or video file.

    # laptop webcam, faces blurred
    python scripts/demo_live.py --source 0

    # Android phone running the "IP Webcam" app (same Wi-Fi), skeleton-only privacy
    python scripts/demo_live.py --source ipwebcam:192.168.1.5 --privacy skeleton

    # a video file, no window (server/Colab), save the privacy-filtered result
    python scripts/demo_live.py --source clip.mp4 --no-show --save runs/demo.mp4

Keys in the window: q quit | p cycle privacy mode | z toggle zones
Everything shown or saved is privacy-filtered; raw frames are never written.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import yaml

from falldet.vision import PRIVACY_MODES, PoseTracker, VisionPipeline, ZoneMap, open_source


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
    ap.add_argument("--log", type=Path, help="write per-frame JSON lines (ids, zones, boxes) here")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config)) if Path(args.config).exists() else {}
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
    writer, log_f, show_zones = None, (open(args.log, "w") if args.log else None), True
    n, t_last, fps = 0, time.time(), 0.0
    with open_source(source) as cam:
        print(f"source={source} live={cam.live} privacy={privacy} zones={'yes' if zone_map else 'no'}")
        for frame in cam:
            res = pipe.process(frame)
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(1e-6, now - t_last)) if n else 0.0
            t_last = now
            vis = res.annotated(pipe.privacy, fps, zone_map if show_zones else None)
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
                }) + "\n")
            if not args.no_show:
                cv2.imshow("falldet - vision front end", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("p"):
                    pipe.privacy = PRIVACY_MODES[(PRIVACY_MODES.index(pipe.privacy) + 1) % len(PRIVACY_MODES)]
                if key == ord("z"):
                    show_zones = not show_zones
            n += 1
            if args.max_frames and n >= args.max_frames:
                break
    if writer is not None:
        writer.release()
        print("saved", args.save)
    if log_f:
        log_f.close()
    cv2.destroyAllWindows() if not args.no_show else None
    print(f"processed {n} frames")


if __name__ == "__main__":
    main()
