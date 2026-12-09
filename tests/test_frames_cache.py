import numpy as np

from falldet.data.cache import build_cache, open_cache
from falldet.data.clip_dataset import ClipDataset, clip_tensor
from falldet.data.frames import load_frames, resample_indices
from falldet.data.records import VideoRecord
from falldet.data.windows import make_windows

from .conftest import write_video


def test_resample_indices():
    assert list(resample_indices(6, 30, 15)) == [0, 2, 4]
    assert len(resample_indices(25, 25, 30)) == 30  # 1 s at 25 fps -> 1 s at 30 fps


def test_load_frames_video_and_filter(tmp_path):
    v = write_video(tmp_path / "a.avi", 20, fps=10)
    arr = load_frames(v, size=32, target_fps=20)
    assert arr.shape == (40, 32, 32, 3) and arr.dtype == np.uint8
    black = load_frames(v, size=16, target_fps=10, frame_filter=lambda f: f * 0)
    assert black.max() == 0


def test_cache_and_clip_dataset(tmp_path):
    write_video(tmp_path / "raw" / "f.avi", 60)
    r = VideoRecord("toy", "f", "s", "f.avi", 30.0, True, [[0.5, 2.0]])
    paths = build_cache([r], tmp_path / "raw", tmp_path / "cache", size=32, fps=30, workers=1)
    assert paths["toy/f"].exists()
    again = build_cache([r], tmp_path / "raw", tmp_path / "cache", size=32, fps=30, workers=1)  # cached
    assert again == paths
    frames = open_cache(paths)
    ws = make_windows(r, len(frames["toy/f"]), 30, window=16, stride=4)
    ds = ClipDataset(ws, frames, window=16, num_frames=8, augment=True)
    x, y = ds[0]
    assert tuple(x.shape) == (8, 3, 32, 32) and y in (0, 1)
    assert tuple(clip_tensor(frames["toy/f"], 50, 16, 8).shape) == (8, 3, 32, 32)  # clamps past the end


def test_missing_source_skipped(tmp_path):
    r = VideoRecord("toy", "gone", "s", "nope.avi", 30.0)
    assert build_cache([r], tmp_path, tmp_path / "c", workers=1) == {}
