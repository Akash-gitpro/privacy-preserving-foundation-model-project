"""End-to-end experiment: baseline + LoRA on one split, results written to ``out_dir``.

Called by ``scripts/train.py``. Test data are used exactly once, at the end.
Model choice for deployment is made on **validation** F1.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch

from ..eval.metrics import video_level, window_metrics
from ..models.videomae import add_lora, build_videomae, count_trainable, tiny_videomae
from ..utils.seed import seed_everything
from .baseline import extract_features, make_lr, select_C
from .data import prepare
from .lora import predict, train_lora

log = logging.getLogger(__name__)


def _backbone(cfg: dict, num_labels: int | None):
    m = cfg["model"]
    if m.get("tiny"):
        return tiny_videomae(cfg["data"]["size"], cfg["data"]["num_frames"], num_labels or 2)
    return build_videomae(m["id"], num_labels)


def run_experiment(cfg: dict, out_dir: str | Path, models: tuple[str, ...] = ("baseline", "lora")) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device: %s", device)
    data = prepare(cfg, out_dir)
    if not data.windows["train"] or not data.windows["test"]:
        raise RuntimeError("No train or test clips; check the dataset indexes and cache.")
    det = cfg["detect"]
    results: dict[str, dict] = {}

    def summarize(name: str, p_train, y_train, p_val, p_test) -> None:
        y_val, y_test = data.labels("val"), data.labels("test")
        results[name] = {
            "train_f1": window_metrics(y_train, p_train, det["threshold"])["f1"],
            "val_f1": window_metrics(y_val, p_val, det["threshold"])["f1"] if len(y_val) else float("nan"),
            "test": window_metrics(y_test, p_test, det["threshold"]),
            "test_video": video_level(data.windows["test"], p_test, data.has_fall, det["threshold"], det["min_consecutive"]),
        }
        np.save(out_dir / f"test_probs_{name}.npy", p_test)
        log.info("%s: %s", name, json.dumps(results[name]))

    if "baseline" in models:
        bb = _backbone(cfg, None)
        feats = {k: extract_features(bb, data.windows[k], data.frames, device, cfg) for k in ("train", "val", "test")}
        Xtv = np.concatenate([feats["train"], feats["val"]])
        ytv = np.concatenate([data.labels("train"), data.labels("val")])
        groups = np.array([w.uid for w in data.windows["train"] + data.windows["val"]])
        best_C, cv = select_C(Xtv, ytv, groups, cfg["baseline"]["Cs"], cfg["baseline"]["folds"])
        p_val = make_lr(best_C).fit(feats["train"], data.labels("train")).predict_proba(feats["val"])[:, 1] if len(feats["val"]) else np.zeros(0)
        final = make_lr(best_C).fit(Xtv, ytv)
        summarize("baseline", final.predict_proba(Xtv)[:, 1], ytv, p_val, final.predict_proba(feats["test"])[:, 1])
        results["baseline"]["C"] = best_C
        results["baseline"]["cv_f1"] = cv[best_C]
        del bb

    if "lora" in models:
        seed_everything(cfg["seed"])
        lo = cfg["lora"]
        model = add_lora(_backbone(cfg, 2), lo["r"], lo["alpha"], lo["dropout"])
        tr, tot = count_trainable(model)
        log.info("LoRA trainable params: %d / %d (%.2f%%)", tr, tot, 100 * tr / tot)
        save_dir = out_dir / "videomae_lora_best"
        hist = train_lora(model, data.windows["train"], data.windows["val"], data.frames, cfg, device, save_dir)
        from peft import PeftModel

        best = PeftModel.from_pretrained(_backbone(cfg, 2), save_dir).to(device)
        p_tr, _ = predict(best, data.windows["train"], data.frames, cfg, device)
        p_val, _ = predict(best, data.windows["val"], data.frames, cfg, device)
        p_te, _ = predict(best, data.windows["test"], data.frames, cfg, device)
        summarize("lora", p_tr, data.labels("train"), p_val, p_te)
        results["lora"]["epochs_run"] = len(hist)

    if {"baseline", "lora"} <= results.keys():
        results["chosen_on_val"] = "lora" if results["lora"]["val_f1"] >= results["baseline"]["val_f1"] else "baseline"
    (out_dir / "results.json").write_text(json.dumps(results, indent=1, default=float))
    return results
