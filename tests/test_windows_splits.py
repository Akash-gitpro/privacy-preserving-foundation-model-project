import pytest

from falldet.data.records import VideoRecord, load_index, save_index
from falldet.data.splits import assert_no_leak, leave_one_dataset_out, split_by_group
from falldet.data.windows import frame_labels, make_windows


def rec(ds, vid, subj, fall, segs=None):
    return VideoRecord(ds, vid, subj, f"{vid}.mp4", 30.0, fall, segs or ([[1.0, 2.0]] if fall else []))


def test_frame_labels_and_windows():
    r = rec("d", "v", "s", True, [[1.0, 2.0]])  # frames 30..59 at 30 fps
    lab = frame_labels(r, 90, 30.0)
    assert lab[:30].sum() == 0 and lab[30:60].all() and lab[60:].sum() == 0
    ws = make_windows(r, 90, 30.0, window=32, stride=8, pos_frac=0.5)
    labels = {w.start: w.label for w in ws}
    assert 0 not in labels  # window 0..31 has 2 fall frames -> ambiguous, dropped
    assert labels[32] == 1  # frames 32..63: 28/32 fall
    assert all(w.label in (0, 1) for w in ws)


def test_non_fall_video_all_negative():
    ws = make_windows(rec("d", "a", "s", False), 100, 30.0)
    assert ws and all(w.label == 0 for w in ws)


def test_index_roundtrip(tmp_path):
    recs = [rec("d", "v1", "s1", True), rec("d", "v2", "s2", False)]
    p = save_index(recs, tmp_path / "i.jsonl")
    assert load_index(p) == recs


def test_split_by_subject_no_leak():
    recs = [rec("ds", f"v{s}_{k}", f"s{s}", s % 2 == 0) for s in range(10) for k in range(3)]
    sp = split_by_group(recs, seed=0)
    assert_no_leak(sp)
    subj = {k: {r.subject for r in v} for k, v in sp.items()}
    assert not (subj["train"] & subj["test"]) and not (subj["train"] & subj["val"])
    assert sum(len(v) for v in sp.values()) == len(recs)
    for part in ("train", "val", "test"):
        assert any(r.has_fall for r in sp[part]) and any(not r.has_fall for r in sp[part])


def test_split_falls_back_to_videos_with_few_subjects():
    recs = [rec("ur", f"fall-{i}", "one", True) for i in range(5)] + [rec("ur", f"adl-{i}", "one", False) for i in range(5)]
    sp = split_by_group(recs, seed=0)
    assert all(len(v) > 0 for v in sp.values())


def test_leave_one_dataset_out():
    recs = [rec(ds, f"v{i}", f"s{i}", i % 2 == 0) for ds in ("a", "b", "c") for i in range(10)]
    sp = leave_one_dataset_out(recs, "b")
    assert {r.dataset for r in sp["test"]} == {"b"}
    assert "b" not in {r.dataset for r in sp["train"] + sp["val"]}
    assert len(sp["test"]) == 10 and len(sp["train"]) + len(sp["val"]) == 20
    with pytest.raises(ValueError):
        leave_one_dataset_out(recs, "zzz")


def test_leak_detected():
    r = rec("d", "v", "s", True)
    with pytest.raises(AssertionError):
        assert_no_leak({"train": [r], "test": [r]})
