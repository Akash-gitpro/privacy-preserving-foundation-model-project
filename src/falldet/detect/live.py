"""Run a trained fall model (video student or pose model) on the live vision pipeline.

The model only ever receives privacy-filtered data: the video student gets
frames or crops from ``FrameResult.privacy_frame``, the pose model gets
keypoints only.

Timing: models were trained on ``window`` frames at ``fps`` (32 frames at 30
fps = 1.07 s). A laptop or phone stream rarely runs at exactly 30 FPS, so the
buffers keep **time stamps** and sample ``num_frames`` items evenly over the
last ``window / fps`` seconds. The model then sees the same time span it was
trained on whatever the live FPS is.

Inputs:

``scene`` (video student, default)  whole privacy-filtered frame, as in training.
``crop``  (video student)           per tracked person (needs a crop-trained student).
``keypoints`` (pose model)          per tracked person, from YOLO-pose.

Alarms: per track, ``min_consecutive`` positive model runs in a row raise one
alarm; it re-arms after the probability drops below the threshold.

Uncertainty (step 4): when the checkpoint carries a ``calibration`` block
(written after training, see :mod:`falldet.uncertainty`), logits are divided
by the fitted temperature, the model runs ``mc_samples`` MC-dropout passes in
one batch, the alarm threshold is the triage ``t_low`` and every new alarm is
tagged ``confident`` (alert at once) or ``uncertain`` (ask the person first).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from ..data.clip_dataset import clip_tensor
from ..models.checkpoint import load_checkpoint
from ..skeleton.features import normalize_clip
from ..uncertainty.mc import mc_logits, mc_probs
from ..uncertainty.policy import TriagePolicy
from ..vision.crops import crop_person
from ..vision.pipeline import FrameResult

SCENE = -1  # buffer key used for whole-frame input


class TimedBuffer:
    """Items with time stamps; samples a fixed number of items evenly over a time span."""

    def __init__(self, max_seconds: float) -> None:
        self.max_seconds = max_seconds
        self.items: deque[tuple[float, object]] = deque()

    def push(self, t: float, item) -> None:
        self.items.append((t, item))
        while self.items and t - self.items[0][0] > self.max_seconds:
            self.items.popleft()

    @property
    def last_time(self) -> float:
        return self.items[-1][0] if self.items else float("-inf")

    def sample(self, duration: float, n: int, min_coverage: float = 0.8) -> list | None:
        """``n`` items nearest to evenly spaced times over the last ``duration`` s, or ``None`` if too short."""
        if len(self.items) < 2 or self.items[-1][0] - self.items[0][0] < min_coverage * duration:
            return None
        ts = np.array([t for t, _ in self.items])
        targets = ts[-1] - duration + duration * (np.arange(n) + 1) / n
        idx = np.clip(np.searchsorted(ts, targets), 0, len(ts) - 1)
        prev = np.clip(idx - 1, 0, len(ts) - 1)
        idx = np.where(np.abs(ts[prev] - targets) < np.abs(ts[idx] - targets), prev, idx)
        return [self.items[i][1] for i in idx]


class StreamingAlarm:
    """``min_consecutive`` positives in a row -> one alarm; re-armed by a negative."""

    def __init__(self, threshold: float = 0.5, min_consecutive: int = 2) -> None:
        self.threshold, self.min_consecutive = threshold, min_consecutive
        self.run, self.active = 0, False

    def update(self, prob: float) -> bool:
        """Feed one model output; return True only on the run that raises a new alarm."""
        if prob >= self.threshold:
            self.run += 1
            if self.run >= self.min_consecutive and not self.active:
                self.active = True
                return True
        else:
            self.run, self.active = 0, False
        return False


@dataclass
class LiveOutput:
    scores: dict[int, float] = field(default_factory=dict)  # key (track id or SCENE) -> last fall probability
    uncertainty: dict[int, float] = field(default_factory=dict)  # key -> MC-dropout spread of that probability
    triage: dict[int, str] = field(default_factory=dict)  # new alarm key -> "confident" | "uncertain"
    alarms: set[int] = field(default_factory=set)  # keys currently in alarm
    new_alarms: list[int] = field(default_factory=list)  # keys whose alarm started on this frame
    ran: bool = False  # whether the model ran on this frame


class LiveFallDetector:
    def __init__(
        self,
        model: torch.nn.Module,
        info: dict,
        device: str = "cpu",
        input_mode: str | None = None,
        threshold: float | None = None,
        every_s: float | None = None,
        forget_s: float = 2.0,
        mc_samples: int | None = None,
    ) -> None:
        m = info["meta"]
        self.model, self.kind, self.device = model.to(device).eval(), info["kind"], device
        self.input = input_mode or m.get("input", "scene" if self.kind == "video" else "keypoints")
        if self.kind == "pose" and self.input != "keypoints":
            raise ValueError("pose models take keypoints")
        if self.kind == "video" and self.input not in ("scene", "crop"):
            raise ValueError("video models take input 'scene' or 'crop'")
        self.duration = m["window"] / m["fps"]
        self.n, self.size, self.min_conf = m["num_frames"], m.get("size", 224), m.get("min_conf", 0.2)
        cal = m.get("calibration") or {}
        self.calibrated = bool(cal)
        self.temperature = float(cal.get("temperature", 1.0))
        self.mc_samples = int(mc_samples if mc_samples is not None else cal.get("mc_samples", 1))
        self.policy = TriagePolicy.from_dict(cal) if cal else TriagePolicy(m.get("threshold", 0.5), 1.01)
        if threshold is not None:  # manual threshold wins over the calibrated one
            self.policy.t_low = threshold
        self.threshold = self.policy.t_low
        self.min_consecutive = m.get("min_consecutive", 2)
        self.every_s = every_s if every_s is not None else 8 / m["fps"]  # training stride: 8 frames
        self.forget_s = forget_s
        self.buffers: dict[int, TimedBuffer] = {}
        self.alarm: dict[int, StreamingAlarm] = {}
        self.scores: dict[int, float] = {}
        self.uncertainty: dict[int, float] = {}
        self.last_run = float("-inf")

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | None = None, **kw) -> LiveFallDetector:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, info = load_checkpoint(path, device)
        return cls(model, info, device, **kw)

    # ------------------------------------------------------------------ buffering
    def _items(self, res: FrameResult) -> dict[int, np.ndarray]:
        frame = res.privacy_frame
        h, w = frame.shape[:2]
        if self.input == "scene":
            return {SCENE: cv2.cvtColor(cv2.resize(frame, (self.size, self.size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)}
        if self.input == "crop":
            return {p.track_id: cv2.cvtColor(crop_person(frame, p.box, self.size), cv2.COLOR_BGR2RGB)
                    for p in res.persons if p.track_id >= 0}
        out = {}
        for p in res.persons:
            if p.track_id < 0:
                continue
            k = np.zeros((17, 3), np.float32)
            if p.keypoints is not None:
                k[:, 0], k[:, 1], k[:, 2] = p.keypoints[:, 0] / w, p.keypoints[:, 1] / h, p.keypoints[:, 2]
            out[p.track_id] = k
        return out

    def _tensor(self, items: list) -> torch.Tensor:
        arr = np.stack(items)
        if self.kind == "pose":
            return torch.from_numpy(normalize_clip(arr, self.min_conf))
        return clip_tensor(arr, 0, window=len(arr), num_frames=len(arr))

    # ------------------------------------------------------------------ main entry
    @torch.no_grad()
    def update(self, res: FrameResult, t: float) -> LiveOutput:
        """Buffer this frame; every ``every_s`` seconds run the model on all ready tracks."""
        for key, item in self._items(res).items():
            self.buffers.setdefault(key, TimedBuffer(self.duration * 1.5)).push(t, item)
        for key in [k for k, b in self.buffers.items() if t - b.last_time > self.forget_s]:
            for d in (self.buffers, self.alarm, self.scores, self.uncertainty):
                d.pop(key, None)
        out = LiveOutput()
        if t - self.last_run >= self.every_s:
            ready = {k: s for k, b in self.buffers.items() if t - b.last_time < 1e-6 and (s := b.sample(self.duration, self.n))}
            if ready:
                self.last_run, out.ran = t, True
                x = torch.stack([self._tensor(v) for v in ready.values()]).to(self.device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
                    logits = mc_logits(self.model, x, self.mc_samples)
                probs, spread = mc_probs(logits.cpu(), self.temperature)
                for key, p, u in zip(ready, probs, spread, strict=True):
                    self.scores[key], self.uncertainty[key] = float(p), float(u)
                    al = self.alarm.setdefault(key, StreamingAlarm(self.threshold, self.min_consecutive))
                    if al.update(float(p)):
                        out.new_alarms.append(key)
                        out.triage[key] = self.policy.decide(float(p), float(u))
        out.scores = dict(self.scores)
        out.uncertainty = dict(self.uncertainty)
        out.alarms = {k for k, a in self.alarm.items() if a.active}
        return out
