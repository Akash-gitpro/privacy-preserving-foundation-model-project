#!/usr/bin/env python
"""Latency / FPS / memory of teacher, students, pose models and YOLO-pose on this machine.

    # the numbers for the report (run on the laptop, plugged in, nothing else running)
    python scripts/benchmark.py --device cuda --out results/bench_laptop_gpu.json
    python scripts/benchmark.py --device cpu --out results/bench_laptop_cpu.json

    # only some models, or a trained checkpoint
    python scripts/benchmark.py --models x3d_s stgcn --checkpoint runs/urfall_student/student_best.pt

Writes JSON (with the machine description) and prints a Markdown table.
Models use random weights unless a checkpoint is given: speed does not depend
on the weights. One "clip" = one model call: VideoMAE 16 frames, X3D its native
length (XS 4, S 13, M 16), pose models 32 frames of keypoints. The live demo
calls the model about every 0.27 s (per person for per-person inputs).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import torch

from falldet.eval.benchmark import (
    POSE_MODELS,
    VIDEO_MODELS,
    benchmark_model,
    benchmark_yolo,
    build_for_benchmark,
    environment,
    example_input,
    native_frames,
)
from falldet.models.checkpoint import load_checkpoint

DEFAULT = ["videomae_base", "x3d_xs", "x3d_s", "stgcn", "gru"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=DEFAULT, choices=VIDEO_MODELS + POSE_MODELS)
    ap.add_argument("--checkpoint", nargs="*", default=[], type=Path, help="student_best.pt / pose_best.pt files")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--fp32", action="store_true", help="disable fp16 autocast on CUDA")
    ap.add_argument("--yolo", default="yolo11n-pose.pt", help="YOLO-pose weights to time ('' to skip)")
    ap.add_argument("--yolo-imgsz", type=int, default=640)
    ap.add_argument("--out", type=Path, default=Path("results/benchmark.json"))
    args = ap.parse_args()

    rows = []
    jobs = [(name, *build_for_benchmark(name), native_frames(name)) for name in args.models]
    for ck in args.checkpoint:
        model, info = load_checkpoint(ck, "cpu")
        jobs.append((f"{info['arch']} ({ck.parent.name})", model, info["kind"], info["meta"]["num_frames"]))
    for name, model, kind, frames in jobs:
        x = example_input(kind, args.batch, num_frames=frames, pose_frames=frames)
        r = benchmark_model(model, x, args.device, not args.fp32, args.warmup, args.iters)
        rows.append({"model": name, "kind": kind, **r})
        print(f"{name:28s} {r['latency_ms']:8.2f} ms  {r['clips_per_s']:8.1f} clips/s  {r['params'] / 1e6:7.2f} M params", flush=True)
        del model
    if args.yolo:
        r = benchmark_yolo(args.yolo, args.device, args.yolo_imgsz, iters=max(10, args.iters // 2))
        rows.append({"model": f"{Path(args.yolo).stem} @{args.yolo_imgsz}", "kind": "detector", **r})
        print(f"{rows[-1]['model']:28s} {r['latency_ms']:8.2f} ms  {r['fps']:8.1f} frames/s")

    report = {"environment": environment(args.device), "results": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\n{json.dumps(report['environment'])}\n")
    print("| model | params (M) | latency (ms) | p95 (ms) | clips or frames / s | precision |")
    print("|---|---:|---:|---:|---:|---|")
    for r in rows:
        print(f"| {r['model']} | {r['params'] / 1e6:.2f} | {r['latency_ms']:.1f} | {r['p95_ms']:.1f} | "
              f"{r.get('clips_per_s', r.get('fps')):.1f} | {r.get('precision', '-')} |")
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
