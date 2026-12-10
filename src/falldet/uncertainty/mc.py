"""Monte-Carlo dropout: run the model several times with dropout on, look at the spread.

Only ``nn.Dropout*`` layers are switched to training mode; BatchNorm stays in
eval mode, so the passes differ only through dropout. All passes go through
the GPU as **one batch** (the clip batch repeated ``n`` times), which on X3D-S
costs about the same wall time as a single pass for small batches.

Outputs per clip:

* ``mean``  average calibrated fall probability (used for decisions)
* ``std``   spread of the fall probability across passes: **model uncertainty**.
  High when the clip is unlike anything in training (new room, odd posture,
  partial occlusion), which is exactly when a second opinion is needed.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn

DROPOUT_TYPES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)


def has_dropout(model: nn.Module) -> bool:
    return any(isinstance(m, DROPOUT_TYPES) and m.p > 0 for m in model.modules())


@contextmanager
def dropout_active(model: nn.Module):
    """Model in eval mode except its dropout layers."""
    was = model.training
    model.eval()
    drops = [m for m in model.modules() if isinstance(m, DROPOUT_TYPES)]
    for m in drops:
        m.train()
    try:
        yield model
    finally:
        model.train(was)
        if not was:
            for m in drops:
                m.eval()


@torch.no_grad()
def mc_logits(model: nn.Module, x: torch.Tensor, n: int = 10,
              forward: Callable[[nn.Module, torch.Tensor], torch.Tensor] | None = None) -> torch.Tensor:
    """``(n, B, classes)`` logits from ``n`` dropout passes (``n = 1`` or no dropout: one plain pass)."""
    fwd = forward or (lambda m, t: m(t))
    if n <= 1 or not has_dropout(model):
        model.eval()
        return fwd(model, x).float().unsqueeze(0)
    b = x.shape[0]
    with dropout_active(model):
        out = fwd(model, x.repeat(n, *([1] * (x.dim() - 1)))).float()
    return out.view(n, b, -1)


def mc_probs(logits_n: torch.Tensor | np.ndarray, temperature: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """``(mean fall probability, std across passes)`` per clip from ``(n, B, 2)`` logits."""
    t = torch.as_tensor(logits_n, dtype=torch.float32)
    p = (t / temperature).softmax(-1)[..., 1]
    return p.mean(0).numpy(), (p.std(0, unbiased=False) if len(p) > 1 else torch.zeros_like(p[0])).numpy()
