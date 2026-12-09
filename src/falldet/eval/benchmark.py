"""Latency / throughput / memory of every model, measured the same way.

Latency does not depend on the weights, so architectures are built with random
weights by default (no download needed); pass a checkpoint to time a trained
model instead. The VideoMAE number is for the backbone with LoRA merged into
it (``merge_and_unload``), which is how it would be deployed.
"""

from __future__ import annotations

import platform
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import nn

VIDEO_MODELS = ("videomae_base", "videomae_tiny", "x3d_xs", "x3d_s", "x3d_m", "tiny3d")
POSE_MODELS = ("stgcn", "gru")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def native_frames(name: str) -> int:
    """Clip length a video model is run with (VideoMAE: 16, X3D: its checkpoint's own)."""
    from ..models.student import SPECS

    return SPECS[name].num_frames if name in SPECS else 16


def build_for_benchmark(name: str) -> tuple[nn.Module, str]:
    """``(model, kind)`` for a model name; kind is ``video`` or ``pose``."""
    if name in ("videomae_base", "videomae_tiny"):
        from transformers import VideoMAEConfig, VideoMAEForVideoClassification

        from ..models.videomae import tiny_videomae

        if name == "videomae_tiny":
            return tiny_videomae(224, 16), "video"
        return VideoMAEForVideoClassification(VideoMAEConfig(num_labels=2)), "video"  # = ViT-B, 16x224
    if name in VIDEO_MODELS:
        from ..models.student import build_student

        return build_student(name, pretrained=False), "video"
    if name in POSE_MODELS:
        from ..skeleton.models import build_pose_model

        return build_pose_model(name), "pose"
    raise ValueError(f"unknown model {name!r}")


def example_input(kind: str, batch: int = 1, num_frames: int = 16, size: int = 224, pose_frames: int = 32) -> torch.Tensor:
    if kind == "video":
        return torch.randn(batch, num_frames, 3, size, size)
    return torch.randn(batch, 5, pose_frames, 17)


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


@torch.no_grad()
def time_fn(fn: Callable[[], Any], device: str, warmup: int = 5, iters: int = 30) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    _sync(device)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        _sync(device)
        times.append((time.perf_counter() - t0) * 1000)
    t = np.array(times)
    return {"latency_ms": round(float(t.mean()), 2), "p50_ms": round(float(np.median(t)), 2),
            "p95_ms": round(float(np.percentile(t, 95)), 2)}


def benchmark_model(
    model: nn.Module, x: torch.Tensor, device: str = "cpu", fp16: bool = True, warmup: int = 5, iters: int = 30
) -> dict[str, Any]:
    """Time ``model(x)``; fp16 autocast on CUDA when ``fp16``."""
    model = model.to(device).eval()
    x = x.to(device)
    amp = fp16 and device.startswith("cuda")
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    def run():
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            return model(x)

    out = time_fn(run, device, warmup, iters)
    out["clips_per_s"] = round(1000 * x.shape[0] / out["latency_ms"], 2)
    out["params"] = count_params(model)
    out["batch"] = int(x.shape[0])
    out["precision"] = "fp16" if amp else "fp32"
    if device.startswith("cuda"):
        out["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    return out


def benchmark_yolo(weights: str, device: str = "cpu", imgsz: int = 640, frame_hw=(480, 640), warmup: int = 3, iters: int = 20) -> dict[str, Any]:
    """Per-frame YOLO-pose latency (detection + keypoints) on a random frame."""
    from ..vision.pose import PoseTracker

    det = PoseTracker(weights, imgsz=imgsz, device=None if device == "cpu" else device, track=False)
    if device == "cpu":
        det.device = "cpu"
    frame = np.random.default_rng(0).integers(0, 255, (*frame_hw, 3), dtype=np.uint8)
    out = time_fn(lambda: det(frame), device, warmup, iters)
    out["fps"] = round(1000 / out["latency_ms"], 2)
    out["params"] = count_params(det.model.model)
    out["imgsz"] = imgsz
    return out


def environment(device: str) -> dict[str, str]:
    env = {"device": device, "torch": torch.__version__, "cpu": platform.processor() or platform.machine(),
           "threads": str(torch.get_num_threads())}
    if device.startswith("cuda") and torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
    return env
