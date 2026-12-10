"""Self-describing checkpoints for the live models (video student, pose model).

A checkpoint stores the architecture, the clip settings it was trained with and
the alarm threshold, so ``scripts/demo_live.py --fall-model path.pt`` needs no
other flag.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

KINDS = ("video", "pose")


def save_checkpoint(path: str | Path, model: nn.Module, kind: str, arch: str, meta: dict[str, Any]) -> Path:
    """``meta`` must hold ``window``, ``num_frames``, ``fps``, ``threshold``, ``min_consecutive``
    (plus ``arch_kwargs`` for pose models)."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": kind, "arch": arch, "meta": meta, "state_dict": model.state_dict()}, path)
    return path


def build_model(kind: str, arch: str, meta: dict[str, Any]) -> nn.Module:
    if kind == "video":
        from .student import build_student

        return build_student(arch, pretrained=False)
    from ..skeleton.models import build_pose_model

    return build_pose_model(arch, **meta.get("arch_kwargs", {}))


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    """Return ``(model in eval mode, info)`` where info has ``kind``, ``arch`` and ``meta``."""
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["kind"], ck["arch"], ck["meta"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), {k: ck[k] for k in ("kind", "arch", "meta")}


def update_checkpoint_meta(path: str | Path, **meta: Any) -> None:
    """Add or replace keys in a saved checkpoint's ``meta`` (e.g. the calibration fitted after training)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ck["meta"].update(meta)
    torch.save(ck, path)
