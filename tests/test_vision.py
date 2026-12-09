import json

import numpy as np
import pytest

from falldet.vision.crops import TrackBuffers, crop_person
from falldet.vision.pipeline import VisionPipeline
from falldet.vision.privacy import PRIVACY_MODES, apply_privacy, face_box
from falldet.vision.sources import VideoSource, is_live, resolve_source
from falldet.vision.zones import Zone, ZoneEditor, ZoneMap

from .conftest import FakeDetector, make_person, write_video


def textured(h=120, w=100):
    rng = np.random.RandomState(0)
    return rng.randint(0, 255, (h, w, 3), dtype=np.uint8)


# ----------------------------------------------------------------- privacy
def test_blur_face_changes_only_face(fake_person):
    f = textured()
    out = apply_privacy(f, [fake_person], "blur_face")
    x1, y1, x2, y2 = face_box(fake_person, f.shape)
    assert not np.array_equal(out[y1:y2, x1:x2], f[y1:y2, x1:x2])  # face pixelated
    assert np.array_equal(out[100:, :], f[100:, :])  # legs untouched
    assert y2 < 40  # box is around the head, not the body


def test_face_box_falls_back_without_keypoints():
    p = make_person(with_kpts=False)
    x1, y1, x2, y2 = face_box(p, (120, 100, 3))
    assert (y1, y2) == (10, 32) and (x1, x2) == (20, 60)


def test_skeleton_has_no_original_pixels(fake_person):
    f = textured()
    out = apply_privacy(f, [fake_person], "skeleton")
    assert out.shape == f.shape
    drawn = out.sum(-1) > 0
    assert 0 < drawn.mean() < 0.5  # mostly black, some skeleton lines
    assert apply_privacy(f, [], "skeleton").max() == 0


def test_fail_safe_pixelates_when_nobody_found():
    f = textured()
    out = apply_privacy(f, [], "blur_face", fail_safe=True)
    assert not np.array_equal(out, f)
    assert np.array_equal(apply_privacy(f, [], "blur_face", fail_safe=False), f)


def test_privacy_modes_return_copies(fake_person):
    f = textured()
    before = f.copy()
    for m in PRIVACY_MODES:
        apply_privacy(f, [fake_person], m)
    assert np.array_equal(f, before)
    with pytest.raises(ValueError):
        apply_privacy(f, [], "nope")


# ----------------------------------------------------------------- zones
def test_zone_membership_and_io(tmp_path):
    zm = ZoneMap("room", [Zone("bed_1", "bed", [[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]]),
                          Zone("floor_1", "floor", [[0, 0], [1, 0], [1, 1], [0, 1]])])
    p_bed = make_person(box=(10, 0, 40, 50))  # hips at y=50*? -> inside bed (upper-left)
    p_floor = make_person(box=(60, 60, 95, 118))
    assert zm.zone_of(p_bed, 100, 120) == "bed"  # bed wins over overlapping floor
    assert zm.zone_of(p_floor, 100, 120) == "floor"
    path = zm.save(tmp_path / "z.json")
    assert ZoneMap.load(path) == zm
    assert json.loads(path.read_text())["zones"][0]["kind"] == "bed"
    with pytest.raises(ValueError):
        Zone("x", "sofa", [[0, 0], [1, 0], [1, 1]])


def test_example_zone_file_loads():
    zm = ZoneMap.load("configs/zones/example_zones.json")
    assert {z.kind for z in zm.zones} == {"bed", "chair", "floor"}


def test_zone_editor():
    ed = ZoneEditor(200, 100)
    ed.add_point(0, 0)
    ed.add_point(100, 0)
    assert ed.close_zone() is None  # needs 3 points
    ed.add_point(100, 50)
    z = ed.close_zone()
    assert z.name == "bed_1" and z.polygon[2] == [0.5, 0.5]
    ed.kind = "floor"
    ed.add_point(1, 1)
    ed.undo()
    assert ed.points == []
    ed.undo()
    assert ed.map.zones == []
    assert ed.render(np.zeros((100, 200, 3), np.uint8)).shape == (100, 200, 3)


# ----------------------------------------------------------------- crops / buffers
def test_crop_person_square_and_padded():
    f = textured(200, 200)
    c = crop_person(f, np.array([0, 0, 50, 150], np.float32), size=64)
    assert c.shape == (64, 64, 3)


def test_track_buffers_ready_and_expiry():
    tb = TrackBuffers(length=3, max_missing=2)
    crop = np.zeros((4, 4, 3), np.uint8)
    for _ in range(3):
        tb.update({1: crop, 2: crop})
    assert sorted(tb.ready()) == [1, 2] and tb.clip(1).shape == (3, 4, 4, 3)
    for _ in range(3):
        tb.update({1: crop})
    assert 2 not in tb.buffers and 1 in tb.buffers


# ----------------------------------------------------------------- pipeline
def test_pipeline_end_to_end():
    zm = ZoneMap.load("configs/zones/example_zones.json")
    p1, p2 = make_person(1, (10, 10, 50, 110)), make_person(2, (55, 5, 95, 100))
    pipe = VisionPipeline(FakeDetector([p1, p2]), privacy="skeleton", zones=zm, clip_len=4, crop_size=32)
    f = textured()
    for _ in range(4):
        res = pipe.process(f)
    assert sorted(res.ready_tracks) == [1, 2]
    assert set(res.zones) == {1, 2}
    assert pipe.buffers.clip(1).shape == (4, 32, 32, 3)
    # crops come from the privacy frame, so a skeleton-mode crop contains no original texture
    assert not np.isin(pipe.buffers.clip(1), f).all()
    vis = res.annotated("skeleton", 12.0, zm)
    assert vis.shape == f.shape


# ----------------------------------------------------------------- sources
def test_resolve_source():
    assert resolve_source("0") == 0
    assert resolve_source("ipwebcam:192.168.1.5") == "http://192.168.1.5:8080/video"
    assert resolve_source("ipwebcam:10.0.0.2:4747") == "http://10.0.0.2:4747/video"
    assert is_live("rtsp://cam/1") and is_live(0) and not is_live("clip.mp4")


def test_file_source_reads_all_frames(tmp_path):
    v = write_video(tmp_path / "v.avi", 12)
    with VideoSource(str(v)) as cam:
        frames = list(cam)
    assert len(frames) == 12 and frames[0].shape == (48, 64, 3)


def test_bad_source_raises(tmp_path):
    with pytest.raises(ConnectionError):
        VideoSource(str(tmp_path / "missing.mp4")).__enter__()
