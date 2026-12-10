"""Fit calibration + triage on validation clips, report them on test clips, store them in the checkpoint.

Called at the end of ``scripts/train_student.py`` and ``scripts/train_pose.py``
(and by ``scripts/calibrate.py`` for runs trained before step 4). The live
detector reads ``meta["calibration"]`` from the checkpoint, so the demo uses
the same temperature, MC passes and thresholds that were tested here.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..models.checkpoint import update_checkpoint_meta
from .calibration import expected_calibration_error, fit_temperature, nll
from .mc import has_dropout, mc_logits, mc_probs
from .policy import fit_policy, triage_report

log = logging.getLogger(__name__)

DEFAULTS = {"mc_samples": 10, "target_recall": 0.97, "target_precision": 0.95, "u_max": 0.15}


def collect_mc_logits(model: nn.Module, loader: DataLoader, device: str, n: int) -> np.ndarray:
    """``(n, N, 2)`` logits for every clip of ``loader`` (in order)."""
    model.to(device)
    out = []
    for batch in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            out.append(mc_logits(model, batch[0].to(device), n).cpu().numpy())
    return np.concatenate(out, axis=1) if out else np.zeros((max(1, n), 0, 2), np.float32)


def calibrate_model(model: nn.Module, loaders: dict[str, DataLoader], labels: dict[str, np.ndarray], device: str,
                    ucfg: dict | None = None, checkpoint: str | Path | None = None) -> dict:
    """Returns the results block ``{"calibration": ..., "val": ..., "test": ...}``; writes it into ``checkpoint``."""
    u = DEFAULTS | (ucfg or {})
    n = int(u["mc_samples"]) if has_dropout(model) else 1
    logits = {k: collect_mc_logits(model, loaders[k], device, n) for k in ("val", "test")}
    plain_val = logits["val"].mean(0)  # mean logits over passes ~ deterministic logits, for fitting T
    T = fit_temperature(plain_val, labels["val"])
    stats = {k: mc_probs(v, T) for k, v in logits.items()}
    policy = fit_policy(*stats["val"], labels["val"], u["target_recall"], u["target_precision"], u["u_max"])
    calibration = {"temperature": round(T, 4), "mc_samples": n} | policy.to_dict()

    block: dict = {"calibration": calibration}
    for k in ("val", "test"):
        p, s = stats[k]
        raw = mc_probs(logits[k], 1.0)[0]
        y = labels[k]
        block[k] = {
            "ece_before": round(expected_calibration_error(raw, y), 4), "ece_after": round(expected_calibration_error(p, y), 4),
            "nll_before": round(nll(raw, y), 4), "nll_after": round(nll(p, y), 4),
            "mean_std_fall": round(float(s[y == 1].mean()), 4) if (y == 1).any() else None,
            "mean_std_no_fall": round(float(s[y == 0].mean()), 4) if (y == 0).any() else None,
            "mean_std_errors": round(float(s[(p >= 0.5) != (y == 1)].mean()), 4) if ((p >= 0.5) != (y == 1)).any() else None,
            "mean_std_correct": round(float(s[(p >= 0.5) == (y == 1)].mean()), 4) if ((p >= 0.5) == (y == 1)).any() else None,
        } | triage_report(policy, p, s, y)
    if checkpoint is not None:
        update_checkpoint_meta(checkpoint, calibration=calibration)
    log.info("calibration: %s | test triage: %s", calibration,
             {k: block["test"][k] for k in ("confident_share", "uncertain_share", "missed_falls", "ece_after")})
    return block
