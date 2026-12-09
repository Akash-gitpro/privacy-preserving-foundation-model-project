"""VideoMAE backbone (video foundation model) and its LoRA-adapted classifier.

* ``build_videomae`` loads the Kinetics-400 pretrained VideoMAE-Base from the
  Hugging Face Hub, optionally with a fresh 2-class head.
* ``tiny_videomae`` builds a random, very small VideoMAE with the same API so
  tests and CPU smoke runs work offline in seconds.
* ``add_lora`` wraps a model with LoRA adapters on the attention ``query`` and
  ``value`` projections (~0.3% of the weights train), as in the notebook.
"""

from __future__ import annotations

import torch
from torch import nn

DEFAULT_MODEL_ID = "MCG-NJU/videomae-base-finetuned-kinetics"
ID2LABEL = {0: "no_fall", 1: "fall"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


def build_videomae(model_id: str = DEFAULT_MODEL_ID, num_labels: int | None = 2) -> nn.Module:
    """Pretrained VideoMAE. ``num_labels=None`` keeps the 400-class Kinetics head."""
    from transformers import VideoMAEForVideoClassification

    if num_labels is None:
        return VideoMAEForVideoClassification.from_pretrained(model_id)
    return VideoMAEForVideoClassification.from_pretrained(
        model_id, num_labels=num_labels, ignore_mismatched_sizes=True, id2label=ID2LABEL, label2id=LABEL2ID
    )


def tiny_videomae(image_size: int = 32, num_frames: int = 16, num_labels: int = 2) -> nn.Module:
    """Random 2-layer VideoMAE for tests (no download)."""
    from transformers import VideoMAEConfig, VideoMAEForVideoClassification

    cfg = VideoMAEConfig(
        image_size=image_size, patch_size=16, num_frames=num_frames, tubelet_size=2, hidden_size=64,
        num_hidden_layers=2, num_attention_heads=2, intermediate_size=128, num_labels=num_labels,
        id2label=ID2LABEL if num_labels == 2 else None, label2id=LABEL2ID if num_labels == 2 else None,
    )
    return VideoMAEForVideoClassification(cfg)


def add_lora(model: nn.Module, r: int = 8, alpha: int = 16, dropout: float = 0.1) -> nn.Module:
    """Wrap ``model`` with LoRA on attention query/value; the head and final norm stay trainable."""
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=["query", "value"],
        modules_to_save=["classifier", "fc_norm"],
    )
    return get_peft_model(model, cfg)


def _core(model: nn.Module) -> nn.Module:
    """Unwrap a PEFT model to the underlying ``VideoMAEForVideoClassification``."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


@torch.no_grad()
def pooled_features(model: nn.Module, pixel_values: torch.Tensor) -> torch.Tensor:
    """768-d clip embedding: mean over tokens + ``fc_norm`` (VideoMAE's own pooling)."""
    core = _core(model)
    h = core.videomae(pixel_values=pixel_values).last_hidden_state
    norm = getattr(core, "fc_norm", None)
    return norm(h.mean(1)) if norm is not None else h.mean(1)


def count_trainable(model: nn.Module) -> tuple[int, int]:
    """``(trainable, total)`` parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return train, total
