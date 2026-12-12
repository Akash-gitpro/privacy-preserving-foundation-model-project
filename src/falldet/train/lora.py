"""VideoMAE + LoRA fine-tuning with class weighting, AMP, gradient accumulation and early stopping."""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..data.clip_dataset import make_loader
from ..data.windows import Window
from ..eval.metrics import window_metrics
from ..models.student import forward_logits

log = logging.getLogger(__name__)


def class_weights(labels: np.ndarray, device: str) -> torch.Tensor:
    """Inverse-frequency weights so the (rarer) fall class is not ignored."""
    n = len(labels)
    n_pos = max(1, int(labels.sum()))
    n_neg = max(1, n - n_pos)
    return torch.tensor([n / (2 * n_neg), n / (2 * n_pos)], dtype=torch.float, device=device)


@torch.no_grad()
def predict(model: nn.Module, windows: list[Window], frames, cfg: dict, device: str, loss_fn: nn.Module | None = None):
    """Return ``(fall_probabilities, mean_loss)`` for ``windows``."""
    d = cfg["data"]
    model.eval()
    probs, loss_sum = [], 0.0
    loader = make_loader(windows, frames, batch_size=8, num_workers=cfg["train"]["num_workers"], window=d["window"], num_frames=d["num_frames"])
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = forward_logits(model, x.to(device)).float()
        if loss_fn is not None:
            loss_sum += loss_fn(logits, y.to(device)).item() * len(y)
        probs.append(logits.softmax(-1)[:, 1].cpu().numpy())
    p = np.concatenate(probs) if probs else np.zeros(0)
    return p, loss_sum / max(1, len(windows))


def train_lora(
    model: nn.Module,
    train_windows: list[Window],
    val_windows: list[Window],
    frames,
    cfg: dict,
    device: str,
    save_dir: Path,
) -> list[dict]:
    """Train ``model`` (already LoRA-wrapped) and keep the epoch with the lowest validation loss.

    The best adapter is saved to ``save_dir`` with ``save_pretrained``.
    Returns the per-epoch history.
    """
    t, d = cfg["train"], cfg["data"]
    model.to(device)
    y_train = np.array([w.label for w in train_windows])
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_train, device))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=t["lr"], weight_decay=t["weight_decay"])
    steps = max(1, t["max_epochs"] * math.ceil(len(train_windows) / (t["batch"] * t["accum"])))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=t["lr"], total_steps=steps, pct_start=0.1)
    use_amp = device == "cuda" and t.get("amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    train_dl = make_loader(
        train_windows, frames, t["batch"], augment=True, shuffle=True, num_workers=t["num_workers"],
        window=d["window"], num_frames=d["num_frames"],
    )

    history, best, bad = [], float("inf"), 0
    for ep in range(1, t["max_epochs"] + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        opt.zero_grad()
        for i, (x, y) in enumerate(train_dl):
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(pixel_values=x.to(device)).logits.float(), y.to(device))
            scaler.scale(loss / t["accum"]).backward()
            tot += loss.item() * len(y)
            n += len(y)
            if (i + 1) % t["accum"] == 0 or i + 1 == len(train_dl):
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                if sched.last_epoch < steps - 1:
                    sched.step()
        pv, vloss = predict(model, val_windows, frames, cfg, device, loss_fn)
        vf1 = window_metrics([w.label for w in val_windows], pv)["f1"] if len(pv) else float("nan")
        row = {"epoch": ep, "train_loss": tot / max(1, n), "val_loss": vloss, "val_f1": vf1, "seconds": round(time.time() - t0, 1)}
        history.append(row)
        improved = vloss < best - 1e-4
        if improved:
            best, bad = vloss, 0
            model.save_pretrained(save_dir)
        else:
            bad += 1
        log.info("epoch %2d | train loss %.4f | val loss %.4f | val F1 %.3f | %.0fs%s",
                 ep, row["train_loss"], vloss, vf1, row["seconds"], "  * saved" if improved else "")
        if bad >= t["patience"]:
            log.info("early stopping (no val improvement for %d epochs)", t["patience"])
            break
    (save_dir / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    return history
