"""Keypoint clip -> model input, plus skeleton-safe augmentation.

Normalisation is done **per clip**, not per frame: coordinates are centred on
the clip's average hip position and scaled by the clip's median torso length.
That removes where the person stands and how far from the camera they are, but
keeps the motion inside the clip (a fall is a fast drop of the hips relative to
where they were a second ago). Per-frame centring would erase exactly that.

Channels: ``x, y, confidence, vx, vy`` -> tensor ``(5, T, 17)``.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from ..data.clip_dataset import sample_indices
from ..data.windows import Window

NUM_JOINTS = 17
IN_CHANNELS = 5
FLIP_PAIRS = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16))
_FLIP_PERM = np.arange(NUM_JOINTS)
for _a, _b in FLIP_PAIRS:
    _FLIP_PERM[_a], _FLIP_PERM[_b] = _b, _a
HIPS, SHOULDERS = (11, 12), (5, 6)


def _mid(k: np.ndarray, valid: np.ndarray, joints: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame midpoint of ``joints`` (using whichever is visible) and whether it exists."""
    v = valid[:, joints].astype(np.float32)  # (T, 2)
    n = v.sum(1)
    mid = (k[:, joints, :2] * v[..., None]).sum(1) / np.maximum(n, 1)[:, None]
    return mid, n > 0


def normalize_clip(k: np.ndarray, min_conf: float = 0.2) -> np.ndarray:
    """``(T, 17, 3)`` keypoints (image-normalised) -> ``(5, T, 17)`` float32 features."""
    k = np.asarray(k, np.float32)
    valid = k[..., 2] >= min_conf
    hip, has_hip = _mid(k, valid, HIPS)
    sho, has_sho = _mid(k, valid, SHOULDERS)
    if has_hip.any():
        center = hip[has_hip].mean(0)
    elif valid.any():
        center = k[..., :2][valid].mean(0)
    else:
        return np.zeros((IN_CHANNELS, len(k), NUM_JOINTS), np.float32)
    both = has_hip & has_sho
    if both.any():
        scale = float(np.median(np.linalg.norm(sho[both] - hip[both], axis=1)))
    else:
        pts = k[..., :2][valid]
        scale = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))) / 3
    scale = max(scale, 1e-2)
    xy = (k[..., :2] - center) / scale
    xy[~valid] = 0.0
    vel = np.zeros_like(xy)
    both_t = valid[1:] & valid[:-1]
    vel[1:] = np.where(both_t[..., None], xy[1:] - xy[:-1], 0.0)
    conf = np.where(valid, k[..., 2], 0.0)[..., None]
    feats = np.concatenate([xy, conf, vel], -1)  # (T, 17, 5)
    return np.ascontiguousarray(feats.transpose(2, 0, 1)).astype(np.float32)


def augment_keypoints(k: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mirror, rotate (+/-10 deg), scale, jitter and drop joints. Works on image-normalised ``(T, 17, 3)``."""
    k = np.array(k, np.float32, copy=True)
    present = k[..., 2] > 0
    if rng.random() < 0.5:
        k = k[:, _FLIP_PERM]
        present = present[:, _FLIP_PERM]
        k[..., 0] = np.where(present, 1.0 - k[..., 0], 0.0)
    if present.any():
        c = k[..., :2][present].mean(0)
        a = np.deg2rad(rng.uniform(-10, 10))
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32) * rng.uniform(0.9, 1.1)
        xy = (k[..., :2] - c) @ rot.T + c + rng.normal(0, 0.004, k[..., :2].shape)
        k[..., :2] = np.where(present[..., None], xy, 0.0)
    drop = rng.random(k.shape[:2]) < 0.05
    k[drop] = 0.0
    return k


class KeypointClipDataset(Dataset):
    """Yields ``(features (5, num_frames, 17), label)`` for each :class:`Window`."""

    def __init__(
        self,
        windows: list[Window],
        keypoints: dict[str, np.ndarray],
        window: int = 32,
        num_frames: int = 32,
        augment: bool = False,
        min_conf: float = 0.2,
        seed: int = 0,
    ) -> None:
        self.windows, self.kpts = windows, keypoints
        self.window, self.num_frames, self.augment, self.min_conf = window, num_frames, augment, min_conf
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        w = self.windows[i]
        k = self.kpts[w.uid]
        start = w.start
        if self.augment:
            start = int(np.clip(start + self.rng.integers(-4, 5), 0, max(0, len(k) - self.window)))
        clip = k[np.clip(start + sample_indices(self.window, self.num_frames), 0, len(k) - 1)]
        if self.augment:
            clip = augment_keypoints(clip, self.rng)
        return torch.from_numpy(normalize_clip(clip, self.min_conf)), w.label
