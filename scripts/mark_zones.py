#!/usr/bin/env python
"""Click-to-draw room zones (bed, floor, chair, door, bathroom) for one camera.

    python scripts/mark_zones.py --source ipwebcam:192.168.1.5 --camera room1
    python scripts/mark_zones.py --image snapshot.jpg --camera room1

Left-click adds a point. Keys: b bed, f floor, c chair, d door, t bathroom,
o other (sets the kind of the next zone) | ENTER close polygon | u undo |
s save | q quit. Saved to configs/zones/<camera>.json (git-ignored: it is site-specific).
Grab the snapshot with the room empty so nobody is in it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2

from falldet.vision.sources import open_source
from falldet.vision.zones import ZoneEditor, ZoneMap

KIND_KEYS = {ord("b"): "bed", ord("f"): "floor", ord("c"): "chair", ord("d"): "door", ord("t"): "bathroom", ord("o"): "other"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--source", help="camera / stream to grab one frame from")
    src.add_argument("--image", type=Path)
    ap.add_argument("--camera", default="room1")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out = args.out or Path("configs/zones") / f"{args.camera}.json"

    if args.image:
        frame = cv2.imread(str(args.image))
    else:
        with open_source(args.source) as cam:
            frame = next(iter(cam), None)
    if frame is None:
        raise SystemExit("Could not get a frame")
    h, w = frame.shape[:2]
    editor = ZoneEditor(w, h, args.camera, ZoneMap.load(out) if out.exists() else None)

    win = "mark zones"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, lambda ev, x, y, *_: editor.add_point(x, y) if ev == cv2.EVENT_LBUTTONDOWN else None)
    while True:
        cv2.imshow(win, editor.render(frame))
        key = cv2.waitKey(30) & 0xFF
        if key in KIND_KEYS:
            editor.kind = KIND_KEYS[key]
        elif key in (13, 10):
            editor.close_zone()
        elif key == ord("u"):
            editor.undo()
        elif key == ord("s"):
            print("saved", editor.map.save(out))
        elif key == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
