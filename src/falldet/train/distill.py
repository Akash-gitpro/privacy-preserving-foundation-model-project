"""Knowledge distillation: VideoMAE + LoRA teacher -> small X3D student that runs live.

Pipeline (``run_distillation``):

1. Reuse the teacher run's ``split.json``, so the student is tested on exactly
   the videos the teacher was tested on and the teacher never saw them.
2. Teacher soft targets are computed **once** for every train/val/test clip
   and cached in ``teacher_logits.npz`` (offline KD). The 4 GB laptop GPU then
   only has to hold the student; teacher logits can also be computed on Colab
   and copied over.
3. The student is trained with

       loss = alpha * CE_w(student, label) + (1 - alpha) * T^2 * KL(teacher_T || student_T)

   * ``CE_w`` is class-weighted (falls are rare) and up-weights **hard
     negatives** (yoga, floor sitting, prayer, lying on purpose) by
     ``hard_neg_weight``, the lying != fall novelty.
   * **Confidence-gated KD**: when the teacher's prediction disagrees with
     the ground truth, its KD term is dropped for that clip, so the student
     does not copy the teacher's mistakes (typically: a hard negative the
     teacher calls a fall).
4. The best student (lowest validation loss) is saved as a self-describing
   checkpoint and evaluated with the same metrics as the teacher.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..data.clip_dataset import ClipDataset
from ..data.windows import Window
from ..eval.report import run_meta, save_results, save_test_windows, summarize_model
from ..models.checkpoint import load_checkpoint, save_checkpoint
from ..models.student import SPECS, build_student, forward_logits
from ..uncertainty.evaluate import calibrate_model
from ..utils.seed import seed_everything
from .data import PreparedData, prepare
from .loop import Indexed, WeightedCE, fit, predict_probs
from .lora import class_weights

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- teacher logits
def window_keys(windows: list[Window]) -> list[str]:
    return [f"{w.uid}@{w.start}" for w in windows]


@torch.no_grad()
def compute_teacher_logits(teacher: nn.Module, windows: list[Window], frames, cfg: dict, device: str, batch_size: int = 8) -> np.ndarray:
    """``(N, 2)`` teacher logits for ``windows`` (no augmentation)."""
    from torch.utils.data import DataLoader

    d = cfg["data"]
    teacher.eval().to(device)
    dl = DataLoader(ClipDataset(windows, frames, d["window"], d["num_frames"]), batch_size=batch_size,
                    num_workers=cfg["train"]["num_workers"])
    out = []
    for x, _ in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            out.append(forward_logits(teacher, x.to(device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 2), np.float32)


def save_teacher_logits(path: Path, windows: list[Window], logits: np.ndarray) -> None:
    np.savez_compressed(path, keys=np.array(window_keys(windows)), logits=logits.astype(np.float32))


def load_teacher_logits(path: Path, windows: list[Window]) -> np.ndarray:
    """Teacher logits aligned with ``windows``; raises if any clip is missing."""
    z = np.load(path)
    table = dict(zip(z["keys"].tolist(), z["logits"], strict=True))
    keys = window_keys(windows)
    missing = [k for k in keys if k not in table]
    if missing:
        raise KeyError(f"{len(missing)} clips have no teacher logits in {path} (e.g. {missing[:2]}); delete it to recompute")
    return np.stack([table[k] for k in keys]) if keys else np.zeros((0, 2), np.float32)


def load_teacher(run_dir: Path, cfg: dict, device: str) -> nn.Module:
    """VideoMAE + LoRA adapter saved by ``scripts/train.py`` in ``<run_dir>/videomae_lora_best``."""
    from peft import PeftModel

    from ..models.videomae import build_videomae, tiny_videomae

    m = cfg["model"]
    base = tiny_videomae(cfg["data"]["size"], cfg["data"]["num_frames"]) if m.get("tiny") else build_videomae(m["id"], 2)
    return PeftModel.from_pretrained(base, run_dir / "videomae_lora_best").to(device).eval()


def teacher_logits_for(data: PreparedData, cfg: dict, device: str, out_dir: Path) -> dict[str, np.ndarray]:
    """Load cached teacher logits for every part, computing (and caching) them when needed."""
    kd = cfg["distill"]
    path = Path(kd.get("teacher_logits") or out_dir / "teacher_logits.npz")
    all_w = [w for part in ("train", "val", "test") for w in data.windows[part]]
    if path.exists():
        log.info("teacher logits <- %s", path)
        logits = load_teacher_logits(path, all_w)
    else:
        teacher = load_teacher(Path(kd["teacher_run"]), cfg, device)
        log.info("computing teacher logits for %d clips (once)", len(all_w))
        logits = compute_teacher_logits(teacher, all_w, data.frames, cfg, device)
        save_teacher_logits(path, all_w, logits)
        del teacher
        if device == "cuda":
            torch.cuda.empty_cache()
    out, i = {}, 0
    for part in ("train", "val", "test"):
        n = len(data.windows[part])
        out[part] = logits[i : i + n]
        i += n
    return out


# ---------------------------------------------------------------- loss
class DistillLoss(nn.Module):
    """Hard-label CE (class + hard-negative weighted) + temperature-scaled KL to the teacher."""

    def __init__(
        self,
        teacher_logits: np.ndarray,
        labels: np.ndarray,
        sample_weights: np.ndarray,
        class_weight: torch.Tensor,
        temperature: float = 4.0,
        alpha: float = 0.5,
        gate_wrong_teacher: bool = True,
    ) -> None:
        super().__init__()
        t = torch.as_tensor(teacher_logits, dtype=torch.float32)
        keep = torch.ones(len(t))
        if gate_wrong_teacher and len(t):
            keep = (t.argmax(-1) == torch.as_tensor(labels)).float()
        self.register_buffer("teacher", t)
        self.register_buffer("kd_mask", keep)
        self.ce = WeightedCE(class_weight, sample_weights)
        self.T, self.alpha = temperature, alpha

    @property
    def gated_fraction(self) -> float:
        return float(1 - self.kd_mask.mean()) if len(self.kd_mask) else 0.0

    def forward(self, logits: torch.Tensor, y: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        ce = self.ce(logits, y, idx)
        if self.alpha >= 1.0:
            return ce
        idx = idx.to(self.teacher.device)
        t = self.teacher[idx].to(logits.device)
        mask = self.kd_mask[idx].to(logits.device)
        kl = F.kl_div(F.log_softmax(logits / self.T, -1), F.softmax(t / self.T, -1), reduction="none").sum(-1)
        kd = (kl * mask).sum() / mask.sum().clamp(min=1.0) * self.T**2
        return self.alpha * ce + (1 - self.alpha) * kd


def hard_negative_weights(windows: list[Window], hard_negative: dict[str, bool], weight: float) -> np.ndarray:
    return np.array([weight if hard_negative.get(w.uid, False) else 1.0 for w in windows], np.float32)


# ---------------------------------------------------------------- experiment
def student_frames(kd: dict) -> int:
    """Frames per clip for the student: ``distill.num_frames`` or the checkpoint's native length."""
    return int(kd.get("num_frames") or SPECS[kd["student"]].num_frames)


def _loader(windows, frames, cfg, batch, augment=False, shuffle=False, indexed=False):
    from torch.utils.data import DataLoader

    d = cfg["data"]
    ds = ClipDataset(windows, frames, d["window"], student_frames(cfg["distill"]), augment)
    return DataLoader(Indexed(ds) if indexed else ds, batch_size=batch, shuffle=shuffle,
                      num_workers=cfg["train"]["num_workers"], pin_memory=torch.cuda.is_available())


def run_distillation(cfg: dict, out_dir: str | Path) -> dict:
    """Train and evaluate a distilled student; writes ``results.json`` and ``student_best.pt``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kd, d = cfg["distill"], cfg["data"]
    seed_everything(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    teacher_run = Path(kd["teacher_run"])
    split_file = teacher_run / "split.json"
    if not split_file.exists():
        raise FileNotFoundError(f"{split_file} missing: train the teacher first (scripts/train.py)")
    _check_teacher_privacy(teacher_run, d.get("privacy", "rgb"))
    data = prepare(cfg, out_dir, split_file=split_file)
    save_test_windows(out_dir, data, cfg)
    if not data.windows["train"] or not data.windows["test"]:
        raise RuntimeError("No train or test clips; check the dataset indexes and cache.")

    t_logits = teacher_logits_for(data, cfg, device, out_dir)
    y_train = data.labels("train")
    sw = hard_negative_weights(data.windows["train"], data.hard_negative, kd.get("hard_neg_weight", 1.0))
    loss = DistillLoss(t_logits["train"], y_train, sw, class_weights(y_train, "cpu"),
                       kd["temperature"], kd["alpha"], kd.get("gate_wrong_teacher", True))
    log.info("KD gated off on %.1f%% of training clips (teacher wrong); %d hard-negative clips weighted x%.1f",
             100 * loss.gated_fraction, int((sw > 1).sum()), kd.get("hard_neg_weight", 1.0))

    seed_everything(cfg["seed"])
    student = build_student(kd["student"], pretrained=kd.get("pretrained", True))
    n_params = sum(p.numel() for p in student.parameters())
    log.info("student %s: %.2f M parameters", kd["student"], n_params / 1e6)
    ckpt = out_dir / "student_best.pt"
    meta = {
        "window": d["window"], "num_frames": student_frames(kd), "fps": d["fps"], "privacy": d.get("privacy", "rgb"),
        "threshold": cfg["detect"]["threshold"], "min_consecutive": cfg["detect"]["min_consecutive"],
        "input": "scene", "size": d["size"],
    }
    t = kd["train"]
    hist = fit(
        student,
        _loader(data.windows["train"], data.frames, cfg, t["batch"], augment=True, shuffle=True, indexed=True),
        _loader(data.windows["val"], data.frames, cfg, t["batch"]), data.labels("val"),
        loss, nn.CrossEntropyLoss(weight=class_weights(y_train, device)), t, device,
        lambda m: save_checkpoint(ckpt, m, "video", kd["student"], meta),
    )
    (out_dir / "student_history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")

    best, _ = load_checkpoint(ckpt, device)
    probs = {p: predict_probs(best, _loader(data.windows[p], data.frames, cfg, t["batch"]), device)[0] for p in ("train", "val", "test")}
    results_unc = calibrate_model(
        best, {p: _loader(data.windows[p], data.frames, cfg, t["batch"]) for p in ("val", "test")},
        {p: data.labels(p) for p in ("val", "test")}, device, cfg.get("uncertainty"), ckpt)
    teacher_p = {p: torch.as_tensor(t_logits[p]).softmax(-1)[:, 1].numpy() if len(t_logits[p]) else np.zeros(0) for p in t_logits}

    results = {"meta": run_meta(cfg) | {"teacher_run": str(teacher_run)}}
    results["teacher"] = summarize_model(data, cfg, teacher_p["train"], y_train, teacher_p["val"], teacher_p["test"])
    results["teacher"]["arch"] = "videomae_tiny_lora" if cfg["model"].get("tiny") else "videomae_base_lora"
    results["student"] = summarize_model(data, cfg, probs["train"], y_train, probs["val"], probs["test"])
    results["student"].update({
        "arch": kd["student"], "params": n_params, "epochs_run": len(hist), "kd_gated_fraction": round(loss.gated_fraction, 4),
        "temperature": kd["temperature"], "alpha": kd["alpha"], "hard_neg_weight": kd.get("hard_neg_weight", 1.0),
        "checkpoint": str(ckpt), "uncertainty": results_unc,
    })
    save_results(out_dir, results, {"student": probs["test"], "teacher": teacher_p["test"]})
    log.info("student: %s", json.dumps(results["student"]["test"]))
    return results


def calibrate_student_run(cfg: dict, run_dir: str | Path) -> dict:
    """Step 4 for a student trained earlier: calibration + triage from its own split, saved into the run."""
    run_dir = Path(run_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = prepare(cfg, None, split_file=run_dir / "split.json")
    model, _ = load_checkpoint(run_dir / "student_best.pt", device)
    b = cfg["distill"]["train"]["batch"]
    return calibrate_model(model, {p: _loader(data.windows[p], data.frames, cfg, b) for p in ("val", "test")},
                           {p: data.labels(p) for p in ("val", "test")}, device, cfg.get("uncertainty"), run_dir / "student_best.pt")


def _check_teacher_privacy(teacher_run: Path, privacy: str) -> None:
    res = teacher_run / "results.json"
    if res.exists():
        t_priv = json.loads(res.read_text(encoding="utf-8")).get("meta", {}).get("privacy")
        if t_priv and t_priv != privacy:
            log.warning("teacher was trained on %r frames but the student uses %r", t_priv, privacy)
