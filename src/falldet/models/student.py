"""Small video students that run live on a laptop GPU (RTX 3050 Ti 4 GB) or even a CPU.

Every student takes the **same input as the teacher**: a clip
``(B, T, 3, H, W)`` normalised with ImageNet statistics (what
:func:`falldet.data.clip_dataset.clip_tensor` returns). The wrapper resizes it
to the student's own resolution and normalisation, so data loaders, live demo
and benchmark treat teacher and student alike.

Students:

``x3d_xs`` / ``x3d_s`` / ``x3d_m``
    X3D (Feichtenhofer, CVPR 2020) from PyTorchVideo, Kinetics-400 pretrained.
    X3D-S has 3.0 M parameters with a 2-class head (VideoMAE-Base: 86 M). Needs
    ``pip install pytorchvideo fvcore`` (see requirements.txt); the pretrained
    weights are downloaded from ``dl.fbaipublicfiles.com`` on first use.
``tiny3d``
    A 4-block 3D CNN with random init (~0.1 M parameters). Offline tests and
    a last-resort fallback when the X3D weights cannot be downloaded.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class StudentSpec:
    size: int  # input resolution (square)
    num_frames: int  # native clip length of the pretrained checkpoint
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


# Resolution, clip length and normalisation of PyTorchVideo's Kinetics checkpoints.
# (X3D-XS and X3D-S share one architecture; XS sees 4 frames, S 13.)
_X3D_NORM = dict(mean=(0.45, 0.45, 0.45), std=(0.225, 0.225, 0.225))
SPECS: dict[str, StudentSpec] = {
    "x3d_xs": StudentSpec(160, 4, **_X3D_NORM),
    "x3d_s": StudentSpec(160, 13, **_X3D_NORM),
    "x3d_m": StudentSpec(224, 16, **_X3D_NORM),
    "tiny3d": StudentSpec(64, 16, IMAGENET_MEAN, IMAGENET_STD),
}
STUDENTS = tuple(SPECS)


class Tiny3D(nn.Module):
    """Minimal 3D CNN: (B, 3, T, H, W) -> logits."""

    def __init__(self, num_labels: int = 2, width: int = 16) -> None:
        super().__init__()
        chans = [3, width, width * 2, width * 4, width * 8]
        layers: list[nn.Module] = []
        for i in range(4):
            layers += [
                nn.Conv3d(chans[i], chans[i + 1], 3, stride=(1 if i == 0 else 2, 2, 2), padding=1, bias=False),
                nn.BatchNorm3d(chans[i + 1]),
                nn.ReLU(inplace=True),
            ]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(chans[-1], num_labels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def _x3d(name: str, num_labels: int, pretrained: bool) -> nn.Module:
    try:
        from pytorchvideo.models import hub
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("X3D students need `pip install pytorchvideo fvcore` (or use student=tiny3d)") from e
    model = getattr(hub, name)(pretrained=pretrained)
    head = model.blocks[-1]
    # Any clip length / resolution: replace the fixed-size pooling by a global one.
    head.pool.pool = nn.AdaptiveAvgPool3d(1)
    head.proj = nn.Linear(head.proj.in_features, num_labels)
    head.activation = None  # return logits, not softmax probabilities
    return model


class StudentNet(nn.Module):
    """Backbone + input adapter. ``forward(pixel_values)`` returns logits ``(B, num_labels)``."""

    def __init__(self, arch: str, num_labels: int = 2, pretrained: bool = True) -> None:
        super().__init__()
        if arch not in SPECS:
            raise ValueError(f"unknown student {arch!r}; choose from {STUDENTS}")
        self.arch, self.spec = arch, SPECS[arch]
        self.backbone = Tiny3D(num_labels) if arch == "tiny3d" else _x3d(arch, num_labels, pretrained)
        # (x * scale + shift) turns ImageNet normalisation into the student's own.
        in_mean, in_std = torch.tensor(IMAGENET_MEAN), torch.tensor(IMAGENET_STD)
        mean, std = torch.tensor(self.spec.mean), torch.tensor(self.spec.std)
        self.register_buffer("scale", (in_std / std).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer("shift", ((in_mean - mean) / std).view(1, 3, 1, 1, 1), persistent=False)

    def adapt(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """``(B, T, 3, H, W)`` ImageNet-normalised -> ``(B, 3, T, S, S)`` student-normalised."""
        b, t, c, h, w = pixel_values.shape
        x = pixel_values
        s = self.spec.size
        if (h, w) != (s, s):
            x = F.interpolate(x.reshape(b * t, c, h, w), size=(s, s), mode="bilinear", align_corners=False)
            x = x.reshape(b, t, c, s, s)
        return x.permute(0, 2, 1, 3, 4) * self.scale + self.shift

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.adapt(pixel_values))


def build_student(arch: str = "x3d_s", num_labels: int = 2, pretrained: bool = True) -> StudentNet:
    return StudentNet(arch, num_labels, pretrained)


def forward_logits(model: nn.Module, pixel_values: torch.Tensor) -> torch.Tensor:
    """Logits from a Hugging Face VideoMAE (``.logits``) or a plain ``nn.Module`` returning a tensor."""
    out = model(pixel_values)
    return out if isinstance(out, torch.Tensor) else out.logits
