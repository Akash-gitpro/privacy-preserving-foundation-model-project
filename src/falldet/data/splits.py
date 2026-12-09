"""Leak-free train / val / test splits.

Two protocols are supported:

1. **Within-dataset**: split by *subject* (falls back to video id when a
   dataset has no subject ids), stratified so fall and non-fall videos are
   spread over all three sets. No clip of a test subject is ever trained on.
2. **Cross-dataset** (leave-one-dataset-out): train/val on some datasets and
   test on a completely different dataset (different rooms, cameras, people).
   This is the honest measure of how the model will behave in a new hospital.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .records import VideoRecord

Split = dict[str, list[VideoRecord]]


def split_by_group(
    records: list[VideoRecord],
    val_frac: float = 0.2,
    test_frac: float = 0.2,
    seed: int = 42,
) -> Split:
    """Split records into train/val/test so that no group (subject) is shared.

    Groups are ``dataset/subject`` when subjects are known. If a dataset has
    fewer than 5 subjects (e.g. UR-Fall, where all sequences are effectively
    one pool), groups fall back to individual videos, exactly like the
    original notebook did. Fall and non-fall groups are shuffled and cut
    separately (stratification).
    """
    rng = np.random.RandomState(seed)
    by_ds: dict[str, list[VideoRecord]] = defaultdict(list)
    for r in records:
        by_ds[r.dataset].append(r)

    out: Split = {"train": [], "val": [], "test": []}
    for _ds, recs in sorted(by_ds.items()):
        n_subjects = len({r.subject for r in recs})
        key = (lambda r: r.subject) if n_subjects >= 5 else (lambda r: r.video_id)
        groups: dict[str, list[VideoRecord]] = defaultdict(list)
        for r in recs:
            groups[key(r)].append(r)
        # A group is a "fall group" if most of its videos contain a fall.
        fall_g = sorted(g for g, rs in groups.items() if np.mean([x.has_fall for x in rs]) >= 0.5)
        adl_g = sorted(g for g in groups if g not in set(fall_g))
        for pool in (fall_g, adl_g):
            rng.shuffle(pool)
            n = len(pool)
            if n == 0:
                continue
            n_test = _portion(n, test_frac)
            n_val = _portion(n, val_frac)
            parts = {
                "test": pool[:n_test],
                "val": pool[n_test : n_test + n_val],
                "train": pool[n_test + n_val :],
            }
            for name, gs in parts.items():
                for g in gs:
                    out[name].extend(groups[g])
    for k in out:
        out[k].sort(key=lambda r: r.uid)
    assert_no_leak(out)
    return out


def _portion(n: int, frac: float) -> int:
    """At least one group per non-empty portion, but only when there are >= 3 groups."""
    if frac <= 0 or n < 3:
        return 0
    return max(1, round(frac * n))


def leave_one_dataset_out(
    records: list[VideoRecord], test_dataset: str, val_frac: float = 0.15, seed: int = 42
) -> Split:
    """Test on ``test_dataset``; train/val on every other dataset (split by group)."""
    test = [r for r in records if r.dataset == test_dataset]
    if not test:
        raise ValueError(f"No records for test dataset {test_dataset!r}")
    rest = [r for r in records if r.dataset != test_dataset]
    inner = split_by_group(rest, val_frac=val_frac, test_frac=0.0, seed=seed)
    out = {"train": inner["train"] + inner["test"], "val": inner["val"], "test": sorted(test, key=lambda r: r.uid)}
    assert_no_leak(out)
    return out


def assert_no_leak(split: Split) -> None:
    """Raise if any video appears in more than one subset."""
    seen: dict[str, str] = {}
    for name, recs in split.items():
        for r in recs:
            if r.uid in seen and seen[r.uid] != name:
                raise AssertionError(f"Leak: {r.uid} in both {seen[r.uid]} and {name}")
            seen[r.uid] = name


def split_to_ids(split: Split) -> dict[str, list[str]]:
    """JSON-friendly version of a split (only uids)."""
    return {k: [r.uid for r in v] for k, v in split.items()}


def split_from_ids(records: list[VideoRecord], ids: dict[str, list[str]]) -> Split:
    """Inverse of :func:`split_to_ids`: rebuild a split from a saved ``split.json``.

    Used so a student or pose model is trained and tested on exactly the same
    videos as the teacher it is compared with (the teacher never saw the test set).
    Videos listed in ``ids`` but missing from ``records`` are reported.
    """
    by_uid = {r.uid: r for r in records}
    missing = [u for part in ids.values() for u in part if u not in by_uid]
    if missing:
        raise KeyError(f"{len(missing)} videos of the saved split are not in the indexes, e.g. {missing[:3]}")
    out = {k: sorted((by_uid[u] for u in v), key=lambda r: r.uid) for k, v in ids.items()}
    assert_no_leak(out)
    return out
