"""Student models, distillation loss and a tiny end-to-end teacher -> student run (CPU, synthetic data).

The numbers these runs produce are meaningless; the tests prove the code paths work.
"""

import json

import numpy as np
import pytest
import torch

from falldet.data.datasets import custom
from falldet.data.records import save_index
from falldet.data.windows import Window
from falldet.models.checkpoint import load_checkpoint, save_checkpoint
from falldet.models.student import IMAGENET_MEAN, IMAGENET_STD, build_student
from falldet.train.distill import DistillLoss, load_teacher_logits, run_distillation, save_teacher_logits
from falldet.train.run import run_experiment
from falldet.utils.config import load_experiment_config

from .conftest import write_video


def test_tiny_student_shapes_and_input_adapter():
    m = build_student("tiny3d")
    x = torch.randn(2, 8, 3, 32, 32)
    assert m(x).shape == (2, 2)
    a = m.adapt(x)
    assert a.shape == (2, 3, 8, 64, 64)  # resized to the student's own resolution, channels first


def test_adapter_renormalises_from_imagenet_to_student_stats():
    pytest.importorskip("pytorchvideo")
    m = build_student("x3d_s", pretrained=False)
    gray = torch.full((1, 1, 3, 160, 160), 0.45)  # pixel value 0.45 in [0, 1]
    mean, std = torch.tensor(IMAGENET_MEAN).view(1, 1, 3, 1, 1), torch.tensor(IMAGENET_STD).view(1, 1, 3, 1, 1)
    out = m.adapt((gray - mean) / std)
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-5)  # X3D mean is 0.45 -> 0


def test_x3d_student_forward_any_clip_length():
    pytest.importorskip("pytorchvideo")
    m = build_student("x3d_s", pretrained=False).eval()
    for t in (4, 13, 16):
        assert m(torch.randn(1, t, 3, 224, 224)).shape == (1, 2)
    assert 2.5e6 < sum(p.numel() for p in m.parameters()) < 3.5e6


def _loss(alpha=0.5, gate=True, teacher=None, labels=None, sw=None):
    teacher = np.array([[2.0, -2.0], [-2.0, 2.0]]) if teacher is None else teacher
    labels = np.array([0, 0]) if labels is None else labels
    sw = np.ones(len(labels)) if sw is None else sw
    return DistillLoss(teacher, labels, sw, torch.ones(2), temperature=2.0, alpha=alpha, gate_wrong_teacher=gate)


def test_distill_loss_alpha_one_is_cross_entropy():
    logits, y, idx = torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.tensor([0, 0]), torch.tensor([0, 1])
    assert torch.isclose(_loss(alpha=1.0)(logits, y, idx), torch.nn.functional.cross_entropy(logits, y))


def test_distill_loss_gates_wrong_teacher():
    loss = _loss(alpha=0.0)  # teacher is wrong on sample 1 (says fall, label no-fall)
    assert loss.gated_fraction == 0.5
    logits = torch.tensor([[2.0, -2.0], [5.0, -5.0]])
    # KD only on sample 0, where the student already matches the teacher -> ~0
    assert loss(logits, torch.tensor([0, 0]), torch.tensor([0, 1])).item() < 1e-6
    assert _loss(alpha=0.0, gate=False)(logits, torch.tensor([0, 0]), torch.tensor([0, 1])).item() > 1.0


def test_hard_negative_weight_raises_their_loss_share():
    logits, y, idx = torch.tensor([[0.0, 1.0], [1.0, 0.0]]), torch.tensor([0, 0]), torch.tensor([0, 1])
    plain = _loss(alpha=1.0)(logits, y, idx)
    weighted = _loss(alpha=1.0, sw=np.array([3.0, 1.0]))(logits, y, idx)  # sample 0 (misclassified) weighted
    assert weighted > plain


def test_teacher_logits_roundtrip(tmp_path):
    ws = [Window("a/1", 0, 0), Window("a/1", 8, 1), Window("b/2", 0, 0)]
    logits = np.arange(6, dtype=np.float32).reshape(3, 2)
    save_teacher_logits(tmp_path / "t.npz", ws, logits)
    assert np.array_equal(load_teacher_logits(tmp_path / "t.npz", ws[::-1]), logits[::-1])
    with pytest.raises(KeyError):
        load_teacher_logits(tmp_path / "t.npz", [Window("c/3", 0, 0)])


def test_checkpoint_roundtrip(tmp_path):
    m = build_student("tiny3d").eval()
    meta = {"window": 16, "num_frames": 8, "fps": 30, "threshold": 0.5, "min_consecutive": 2}
    save_checkpoint(tmp_path / "s.pt", m, "video", "tiny3d", meta)
    m2, info = load_checkpoint(tmp_path / "s.pt")
    x = torch.randn(1, 8, 3, 32, 32)
    assert torch.allclose(m(x), m2(x)) and info["kind"] == "video" and info["meta"] == meta


def make_synthetic(tmp_path):
    raw = tmp_path / "raw" / "custom"
    for i in range(6):
        write_video(raw / f"fall_{i}.mp4", 45, moving=True)
        write_video(raw / f"walk_{i}.mp4", 45, moving=False)
    for i in range(3):
        write_video(raw / f"yoga_{i}.mp4", 45, moving=False)
    save_index(custom.parse(raw), tmp_path / "index" / "custom.jsonl")
    return [
        f"paths.raw_root={tmp_path / 'raw'}", f"paths.cache_dir={tmp_path / 'cache'}",
        f"data.index_dir={tmp_path / 'index'}", "data.datasets=[custom]",
        "data.size=32", "data.window=16", "data.num_frames=16", "data.stride=8",
        "model.tiny=true", "train.max_epochs=1", "train.patience=1", "train.num_workers=0", "train.batch=4", "train.accum=1",
    ]


@pytest.mark.slow
def test_tiny_teacher_to_student(tmp_path):
    ov = make_synthetic(tmp_path)
    teacher_dir = tmp_path / "teacher"
    run_experiment(load_experiment_config("configs/train_urfall.yaml", ov), teacher_dir, ("lora",))
    cfg = load_experiment_config("configs/distill.yaml", ov + [
        f"distill.teacher_run={teacher_dir}", "distill.student=tiny3d", "distill.num_frames=8", "distill.train.max_epochs=2",
    ])
    out = tmp_path / "student"
    res = run_distillation(cfg, out)
    assert {"teacher", "student", "meta"} <= res.keys()
    assert res["student"]["arch"] == "tiny3d" and 0.0 <= res["student"]["test"]["f1"] <= 1.0
    assert res["student"]["test_hard_negatives"]["hard_neg_clips"] >= 0
    # same test videos as the teacher
    assert json.loads((out / "split.json").read_text()) == json.loads((teacher_dir / "split.json").read_text())
    # teacher logits cached -> a second run does not need the teacher any more
    assert (out / "teacher_logits.npz").exists()
    model, info = load_checkpoint(out / "student_best.pt")
    assert info["meta"]["num_frames"] == 8 and info["meta"]["input"] == "scene"
    # step 4: calibration fitted on validation clips, stored in the checkpoint and the results
    cal = info["meta"]["calibration"]
    assert cal["temperature"] > 0 and cal["mc_samples"] == 10 and 0 < cal["t_low"] <= cal["t_high"]
    unc = res["student"]["uncertainty"]
    assert unc["calibration"] == cal and {"ece_before", "ece_after", "confident_share", "missed_falls"} <= unc["test"].keys()
    # a run made before step 4 can be calibrated afterwards
    from falldet.train.distill import calibrate_student_run

    again = calibrate_student_run(cfg, out)
    assert again["calibration"]["mc_samples"] == 10
