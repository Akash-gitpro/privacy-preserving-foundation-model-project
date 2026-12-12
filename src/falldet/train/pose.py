"""Pose baseline experiment: keypoints -> ST-GCN / GRU, evaluated like the video models.

* Same split as the teacher when ``pose.split_from`` points at a teacher run.
* Keypoints come from the RGB frame cache (YOLO-pose); the model never sees
  pixels, so this is the "keypoints only" privacy level.
* Optional **cross-modal distillation**: with ``pose.teacher_logits`` (the
  ``teacher_logits.npz`` written by ``scripts/train_student.py``), the skeleton
  model also learns from the video teacher's soft labels, with the same
  confidence gating and hard-negative weighting as the video student.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..eval.report import run_meta, save_results, save_test_windows, summarize_model
from ..models.checkpoint import load_checkpoint, save_checkpoint
from ..skeleton.features import KeypointClipDataset
from ..skeleton.keypoints import build_keypoint_cache
from ..skeleton.models import build_pose_model
from ..uncertainty.evaluate import calibrate_model
from ..utils.seed import seed_everything
from ..vision.pose import PersonDetector
from .data import prepare
from .distill import DistillLoss, hard_negative_weights, load_teacher_logits
from .loop import Indexed, WeightedCE, fit, predict_probs
from .lora import class_weights

log = logging.getLogger(__name__)


def _detector(pcfg: dict) -> PersonDetector:
    from ..vision.pose import PoseTracker

    # Detection only: tracker state must not leak from one video to the next.
    return PoseTracker(pcfg["weights"], conf=pcfg.get("conf", 0.25), imgsz=pcfg.get("imgsz", 320), track=False)


def _rgb_cfg(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    if cfg["data"].get("privacy", "rgb") != "rgb":
        log.info("pose model: keypoints are extracted from the RGB cache (data.privacy=%s ignored)", cfg["data"]["privacy"])
        cfg["data"]["privacy"] = "rgb"
    return cfg


def _data_and_keypoints(cfg: dict, out_dir: Path | None, split_file: Path | None, detector: PersonDetector | None):
    pc, d = cfg["pose"], cfg["data"]
    data = prepare(cfg, out_dir, split_file=split_file)
    if not data.windows["train"] or not data.windows["test"]:
        raise RuntimeError("No train or test clips; check the dataset indexes and cache.")
    tag = f"kpts_{d['size']}px_{float(d['fps']):g}fps_{Path(pc['weights']).stem}"
    kpts = build_keypoint_cache(data.frames, pc["keypoint_dir"], detector or _detector(pc), tag)
    seen = np.mean([(k[..., 2] > pc.get("min_conf", 0.2)).any(-1).mean() for k in kpts.values()])
    log.info("person found in %.1f%% of frames", 100 * seen)
    return data, kpts


def _pose_loader(cfg: dict, data, kpts, part: str, augment: bool = False) -> DataLoader:
    pc, d = cfg["pose"], cfg["data"]
    ds = KeypointClipDataset(data.windows[part], kpts, d["window"], pc["num_frames"], augment, pc.get("min_conf", 0.2), cfg["seed"])
    return DataLoader(Indexed(ds) if augment else ds, batch_size=pc["train"]["batch"], shuffle=augment, num_workers=0)


def calibrate_pose_run(cfg: dict, run_dir: str | Path, detector: PersonDetector | None = None) -> dict:
    """Step 4 for a pose run trained earlier: calibration + triage from its own split, saved into the run."""
    run_dir = Path(run_dir)
    cfg = _rgb_cfg(cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data, kpts = _data_and_keypoints(cfg, None, run_dir / "split.json", detector)
    model, _ = load_checkpoint(run_dir / "pose_best.pt", device)
    return calibrate_model(model, {p: _pose_loader(cfg, data, kpts, p) for p in ("val", "test")},
                           {p: data.labels(p) for p in ("val", "test")}, device, cfg.get("uncertainty"), run_dir / "pose_best.pt")


def run_pose_experiment(cfg: dict, out_dir: str | Path, detector: PersonDetector | None = None) -> dict:
    """Extract keypoints (cached), train the pose model, evaluate; writes ``results.json`` and ``pose_best.pt``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pc = cfg["pose"]
    cfg = _rgb_cfg(cfg)
    d = cfg["data"]
    seed_everything(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    split_file = Path(pc["split_from"]) / "split.json" if pc.get("split_from") else None
    data, kpts = _data_and_keypoints(cfg, out_dir, split_file, detector)

    y_train = data.labels("train")
    sw = hard_negative_weights(data.windows["train"], data.hard_negative, pc.get("hard_neg_weight", 1.0))
    if pc.get("teacher_logits"):
        t_logits = load_teacher_logits(Path(pc["teacher_logits"]), data.windows["train"])
        loss: nn.Module = DistillLoss(t_logits, y_train, sw, class_weights(y_train, "cpu"),
                                      pc.get("temperature", 4.0), pc.get("alpha", 0.5), True)
        log.info("cross-modal KD from %s", pc["teacher_logits"])
    else:
        loss = WeightedCE(class_weights(y_train, "cpu"), sw)

    def loader(part: str, augment: bool = False) -> DataLoader:
        return _pose_loader(cfg, data, kpts, part, augment)

    seed_everything(cfg["seed"])
    arch_kwargs = dict(pc.get("arch_kwargs") or {})
    model = build_pose_model(pc["arch"], **arch_kwargs)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("pose model %s: %.2f M parameters", pc["arch"], n_params / 1e6)
    ckpt = out_dir / "pose_best.pt"
    meta = {
        "window": d["window"], "num_frames": pc["num_frames"], "fps": d["fps"], "min_conf": pc.get("min_conf", 0.2),
        "threshold": cfg["detect"]["threshold"], "min_consecutive": cfg["detect"]["min_consecutive"],
        "arch_kwargs": arch_kwargs, "privacy": "keypoints", "input": "keypoints",
    }
    hist = fit(model, loader("train", augment=True), loader("val"), data.labels("val"), loss,
               nn.CrossEntropyLoss(weight=class_weights(y_train, device)), pc["train"], device,
               lambda m: save_checkpoint(ckpt, m, "pose", pc["arch"], meta))
    (out_dir / "pose_history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")

    best, _ = load_checkpoint(ckpt, device)
    probs = {p: predict_probs(best, loader(p), device)[0] for p in ("train", "val", "test")}
    results_unc = calibrate_model(best, {p: loader(p) for p in ("val", "test")}, {p: data.labels(p) for p in ("val", "test")},
                                  device, cfg.get("uncertainty"), ckpt)
    name = f"pose_{pc['arch']}"
    results = {"meta": run_meta(cfg) | {"privacy": "keypoints", "split_from": str(split_file) if split_file else None}}
    results[name] = summarize_model(data, cfg, probs["train"], y_train, probs["val"], probs["test"])
    results[name].update({"arch": pc["arch"], "params": n_params, "epochs_run": len(hist),
                          "cross_modal_kd": bool(pc.get("teacher_logits")), "checkpoint": str(ckpt),
                          "uncertainty": results_unc})
    save_results(out_dir, results, {name: probs["test"]})
    save_test_windows(out_dir, data, cfg)
    log.info("%s: %s", name, json.dumps(results[name]["test"]))
    return results
