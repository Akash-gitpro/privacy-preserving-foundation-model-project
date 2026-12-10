"""The Colab/Kaggle notebook only calls scripts, configs and config keys that exist."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from falldet.utils.config import load_experiment_config

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "colab_train.ipynb"


def _code() -> str:
    nb = json.loads(NOTEBOOK.read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for src in cells:
        ast.parse(src)  # every cell is plain Python (no ! magics)
    return "\n".join(cells)


def _has_key(cfg: dict, dotted: str) -> bool:
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    return True


def test_notebook_references_exist():
    code = _code()
    for rel in set(re.findall(r"(?:scripts|configs)/[\w/]+\.(?:py|yaml)", code)):
        assert (ROOT / rel).exists(), rel


def test_notebook_overrides_are_real_config_keys():
    code = _code()
    cfgs = [load_experiment_config(ROOT / "configs" / n) for n in ("train_all.yaml", "distill.yaml", "pose.yaml")]
    keys = set(re.findall(r"[\s'\[{]((?:data|paths|train|distill|pose)(?:\.\w+)+)=", code))
    keys |= {f"{k}.max_epochs" for k in re.findall(r"'([\w.]+)'(?=[,}])", code.split("EPOCH_KEY = ", 1)[1].split("\n")[0])}
    assert {"data.datasets", "distill.teacher_run", "pose.split_from", "distill.train.max_epochs"} <= keys
    for k in keys:
        assert any(_has_key(c, k) for c in cfgs), f"unknown config key in notebook: {k}"
