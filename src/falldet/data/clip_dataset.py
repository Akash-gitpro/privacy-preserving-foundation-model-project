"""PyTorch ``Dataset`` that turns cached frames + windows into VideoMAE inputs."""

from __future__ import annotations

import random
from collections.abc import Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .windows import Window

# ImageNet statistics, as used by the VideoMAE image processor.
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def sample_indices(window: int, num_frames: int) -> np.ndarray:
    """Evenly spaced frame indices inside a window (32 -> 16 = every 2nd frame)."""
    return np.linspace(0, window - 1, num_frames).round().astype(int)


def clip_tensor(
    frames: np.ndarray, start: int, window: int = 32, num_frames: int = 16, augment: bool = False
) -> torch.Tensor:
    """Frames ``(T, H, W, 3) uint8`` -> normalised clip ``(num_frames, 3, H, W) float``.

    Augmentation (training only): +/-4 frame temporal jitter, horizontal flip,
    brightness/contrast jitter.
    """
    T = len(frames)
    if augment:
        start = int(np.clip(start + np.random.randint(-4, 5), 0, max(0, T - window)))
    idx = np.clip(start + sample_indices(window, num_frames), 0, T - 1)
    x = torch.from_numpy(np.ascontiguousarray(frames[idx])).permute(0, 3, 1, 2).float() / 255.0
    if augment:
        if random.random() < 0.5:
            x = x.flip(-1)
        x = (x * random.uniform(0.8, 1.2) + random.uniform(-0.1, 0.1)).clamp(0, 1)
    return (x - MEAN) / STD


class ClipDataset(Dataset):
    """Yields ``(clip, label)`` for each :class:`Window`."""

    def __init__(
        self,
        windows: list[Window],
        frames: Mapping[str, np.ndarray],
        window: int = 32,
        num_frames: int = 16,
        augment: bool = False,
    ) -> None:
        self.windows, self.frames = windows, frames
        self.window, self.num_frames, self.augment = window, num_frames, augment

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        w = self.windows[i]
        return clip_tensor(self.frames[w.uid], w.start, self.window, self.num_frames, self.augment), w.label


def make_loader(
    windows: list[Window],
    frames: Mapping[str, np.ndarray],
    batch_size: int = 4,
    augment: bool = False,
    shuffle: bool = False,
    num_workers: int = 2,
    window: int = 32,
    num_frames: int = 16,
) -> DataLoader:
    ds = ClipDataset(windows, frames, window, num_frames, augment)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=torch.cuda.is_available()
    )
