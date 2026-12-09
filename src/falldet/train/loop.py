"""Generic supervised training loop used by the student (distillation) and the pose baseline.

Batches are ``(x, y, idx)``; ``idx`` lets a loss look up per-sample extras
(teacher logits, hard-negative weights). The epoch with the lowest validation
loss is kept (``save_fn`` is called on improvement), with early stopping.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ..eval.metrics import window_metrics

log = logging.getLogger(__name__)

LossFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
Forward = Callable[[nn.Module, torch.Tensor], torch.Tensor]


class Indexed(Dataset):
    """Wrap a ``(x, y)`` dataset so it yields ``(x, y, index)``."""

    def __init__(self, base: Dataset) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)  # type: ignore[arg-type]

    def __getitem__(self, i: int):
        x, y = self.base[i]
        return x, y, i


class WeightedCE(nn.Module):
    """Cross-entropy with class weights and per-sample weights (looked up by dataset index)."""

    def __init__(self, class_weight: torch.Tensor, sample_weights: np.ndarray | None = None) -> None:
        super().__init__()
        self.register_buffer("class_weight", class_weight.float())
        sw = torch.ones(0) if sample_weights is None else torch.as_tensor(sample_weights, dtype=torch.float32)
        self.register_buffer("sample_weights", sw)

    def forward(self, logits: torch.Tensor, y: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        w = self.class_weight.to(logits.device)[y]
        if len(self.sample_weights):
            w = w * self.sample_weights[idx.to(self.sample_weights.device)].to(logits.device)
        return (F.cross_entropy(logits, y, reduction="none") * w).sum() / w.sum()


def _plain_forward(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return model(x)


@torch.no_grad()
def predict_probs(
    model: nn.Module, loader: DataLoader, device: str, forward: Forward = _plain_forward, loss_fn: nn.Module | None = None
) -> tuple[np.ndarray, float]:
    """Fall probabilities for every sample of ``loader`` (in order) and the mean hard-label loss."""
    model.eval()
    probs, loss_sum, n = [], 0.0, 0
    for batch in loader:
        x, y = batch[0].to(device), batch[1].to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = forward(model, x).float()
        if loss_fn is not None:
            loss_sum += loss_fn(logits, y).item() * len(y)
        n += len(y)
        probs.append(logits.softmax(-1)[:, 1].cpu().numpy())
    return (np.concatenate(probs) if probs else np.zeros(0)), loss_sum / max(1, n)


def fit(
    model: nn.Module,
    train_dl: DataLoader,
    val_dl: DataLoader,
    y_val: np.ndarray,
    train_loss: LossFn,
    val_loss: nn.Module,
    tcfg: dict,
    device: str,
    save_fn: Callable[[nn.Module], None],
    forward: Forward = _plain_forward,
) -> list[dict]:
    """Train with AdamW + one-cycle LR, optional AMP and gradient accumulation; return the history.

    ``tcfg`` keys: lr, weight_decay, max_epochs, patience, accum (default 1), amp (default True).
    """
    model.to(device)
    accum = tcfg.get("accum", 1)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    steps = max(4, tcfg["max_epochs"] * math.ceil(len(train_dl) / accum))
    # >= 2 warm-up steps, otherwise OneCycleLR divides by zero on tiny runs.
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tcfg["lr"], total_steps=steps, pct_start=max(0.1, 2.5 / steps))
    use_amp = device == "cuda" and tcfg.get("amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best, bad = [], float("inf"), 0
    for ep in range(1, tcfg["max_epochs"] + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        opt.zero_grad()
        for i, (x, y, idx) in enumerate(train_dl):
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = forward(model, x)
            loss = train_loss(logits.float(), y, idx)
            scaler.scale(loss / accum).backward()
            tot += loss.item() * len(y)
            n += len(y)
            if (i + 1) % accum == 0 or i + 1 == len(train_dl):
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                if sched.last_epoch < steps - 1:
                    sched.step()
        if len(y_val):
            pv, vloss = predict_probs(model, val_dl, device, forward, val_loss)
            vf1 = window_metrics(y_val, pv)["f1"]
        else:  # no validation videos (tiny datasets): keep the last epoch
            vloss, vf1 = tot / max(1, n), float("nan")
        row = {"epoch": ep, "train_loss": tot / max(1, n), "val_loss": vloss, "val_f1": vf1, "seconds": round(time.time() - t0, 1)}
        history.append(row)
        improved = vloss < best - 1e-4
        if improved:
            best, bad = vloss, 0
            save_fn(model)
        else:
            bad += 1
        log.info("epoch %2d | train loss %.4f | val loss %.4f | val F1 %.3f | %.0fs%s",
                 ep, row["train_loss"], vloss, vf1, row["seconds"], "  * saved" if improved else "")
        if bad >= tcfg["patience"]:
            log.info("early stopping (no val improvement for %d epochs)", tcfg["patience"])
            break
    return history
