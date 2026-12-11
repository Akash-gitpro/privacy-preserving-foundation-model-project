"""CPU smoke test of the full training path with a tiny random VideoMAE (no download).

It proves the code runs end to end; the numbers it produces are meaningless.
"""

import json

import pytest

from falldet.data.datasets import custom
from falldet.data.records import save_index
from falldet.train.run import run_experiment
from falldet.utils.config import load_experiment_config

from .conftest import write_video


@pytest.mark.slow
def test_tiny_end_to_end(tmp_path):
    raw = tmp_path / "raw" / "custom"
    for i in range(6):
        write_video(raw / f"fall_{i}.mp4", 45, moving=True)
        write_video(raw / f"walk_{i}.mp4", 45, moving=False)
    save_index(custom.parse(raw), tmp_path / "index" / "custom.jsonl")
    cfg = load_experiment_config(
        "configs/train_urfall.yaml",
        [
            f"paths.raw_root={tmp_path / 'raw'}", f"paths.cache_dir={tmp_path / 'cache'}",
            f"data.index_dir={tmp_path / 'index'}", "data.datasets=[custom]",
            "data.size=32", "data.window=16", "data.num_frames=16", "data.stride=8",
            "model.tiny=true", "train.max_epochs=2", "train.patience=1", "train.num_workers=0",
            "train.batch=4", "train.accum=1", "baseline.folds=2",
        ],
    )
    out = tmp_path / "run"
    res = run_experiment(cfg, out)
    assert {"baseline", "lora", "chosen_on_val"} <= res.keys()
    assert 0.0 <= res["lora"]["test"]["f1"] <= 1.0
    assert (out / "videomae_lora_best" / "history.json").exists()
    assert json.loads((out / "results.json").read_text())["lora"]["epochs_run"] >= 1
    # step 9: the run says which clip each test probability belongs to
    from falldet.eval.runs import load_run

    run = load_run(out)
    assert run.windows and run.settings["threshold"] == 0.5
    assert all(m.probs is not None and len(m.probs) == len(run.windows) for m in run.models)
    split = json.loads((out / "split.json").read_text())
    assert not set(split["train"]) & set(split["test"])
