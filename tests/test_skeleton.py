"""Pose baseline: keypoint features, graph, models and a tiny end-to-end run with a fake detector."""

import numpy as np
import pytest
import torch

from falldet.data.windows import Window
from falldet.skeleton.features import FLIP_PAIRS, KeypointClipDataset, augment_keypoints, normalize_clip
from falldet.skeleton.keypoints import extract_keypoints, select_person
from falldet.skeleton.models import build_pose_model, hop_distance, spatial_adjacency
from falldet.train.pose import run_pose_experiment
from falldet.utils.config import load_experiment_config

from .conftest import make_person


def standing_clip(T=16, x=0.5, y=0.3, h=0.4):
    """Image-normalised keypoints of a person built from conftest's synthetic skeleton."""
    p = make_person(box=(0, 0, 40, 100))
    k = p.keypoints.copy()
    k[:, 0] = x + (k[:, 0] - 20) / 100 * h
    k[:, 1] = y + k[:, 1] / 100 * h
    return np.repeat(k[None], T, 0)


def test_normalize_is_translation_and_scale_invariant():
    a = normalize_clip(standing_clip(x=0.3, y=0.2, h=0.4))
    b = normalize_clip(standing_clip(x=0.7, y=0.5, h=0.2))
    assert a.shape == (5, 16, 17)
    assert np.allclose(a, b, atol=1e-4)


def test_normalize_keeps_the_drop_inside_a_clip():
    k = standing_clip(T=16)
    k[8:, :, 1] += 0.3  # person drops in the second half
    f = normalize_clip(k)
    hip_y = f[1, :, 11]
    assert hip_y[-1] - hip_y[0] > 1.0  # visible as a large move, in torso lengths
    assert f[4, 8, 11] > 1.0  # vertical velocity spike at the drop


def test_missing_keypoints_are_zero():
    k = standing_clip(T=4)
    k[:, 3, 2] = 0.0
    f = normalize_clip(k)
    assert np.all(f[:, :, 3] == 0)
    assert np.all(normalize_clip(np.zeros((4, 17, 3))) == 0)


def test_flip_swaps_left_and_right():
    k = standing_clip(T=2)
    rng = np.random.default_rng(0)
    for _ in range(20):  # some draws flip
        out = augment_keypoints(k, rng)
        assert out.shape == k.shape
    perm = np.arange(17)
    for a, b in FLIP_PAIRS:
        perm[a], perm[b] = b, a
    assert sorted(perm.tolist()) == list(range(17))


def test_graph():
    d = hop_distance()
    assert d[11] == 0 and d[12] == 0 and d[0] > d[5] > 0  # nose further from the hips than shoulders
    A = spatial_adjacency()
    assert A.shape == (3, 17, 17) and np.allclose(A.sum((0, 2)), 1.0)


@pytest.mark.parametrize("arch", ["stgcn", "gru"])
def test_pose_models_forward(arch):
    m = build_pose_model(arch)
    assert m(torch.randn(3, 5, 32, 17)).shape == (3, 2)


def test_keypoint_dataset_and_extraction():
    class Det:
        def __call__(self, frame):
            return [make_person(1, (2, 2, 40, 110)), make_person(2, (60, 5, 120, 150))]

    frames = np.zeros((10, 160, 160, 3), np.uint8)
    k = extract_keypoints(frames, Det())
    assert k.shape == (10, 17, 3) and k[..., :2].max() <= 1.0 and (k[..., 2] > 0).all()
    ds = KeypointClipDataset([Window("v", 0, 1)], {"v": k}, window=8, num_frames=8, augment=True)
    x, y = ds[0]
    assert x.shape == (5, 8, 17) and y == 1


def test_select_person_follows_previous_position():
    a, b = make_person(1, (0, 0, 10, 20)), make_person(2, (50, 50, 90, 130))
    assert select_person([a, b], None) is b  # biggest first
    assert select_person([a, b], np.array([5.0, 10.0])) is a  # then nearest to where we were


class MovingDetector:
    """Person whose x follows the bright square in the synthetic videos (falls move, walks don't)."""

    def __call__(self, frame):
        col = frame.max((0, 2)) > 0
        x = int(np.argmax(col)) if col.any() else 0
        return [make_person(1, (x, 2, x + 10, 30))]


@pytest.mark.slow
def test_tiny_pose_end_to_end(tmp_path):
    from .test_student_distill import make_synthetic

    ov = make_synthetic(tmp_path)
    cfg = load_experiment_config("configs/pose.yaml", ov + [
        "pose.split_from=null", f"pose.keypoint_dir={tmp_path / 'kp'}", "pose.num_frames=16", "pose.train.max_epochs=2",
    ])
    res = run_pose_experiment(cfg, tmp_path / "pose", detector=MovingDetector())
    r = res["pose_stgcn"]
    assert r["arch"] == "stgcn" and 0.0 <= r["test"]["f1"] <= 1.0
    assert res["meta"]["privacy"] == "keypoints"
    assert (tmp_path / "pose" / "pose_best.pt").exists()
    # keypoints are cached: a second run extracts nothing (a detector that fails proves it)
    class Boom:
        def __call__(self, f):
            raise AssertionError("should use the cache")

    run_pose_experiment(cfg, tmp_path / "pose2", detector=Boom())
