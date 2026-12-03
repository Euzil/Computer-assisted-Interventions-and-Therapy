"""Load pretrained or newly trained checkpoints without changing parameter names."""

from __future__ import annotations

from pathlib import Path

import torch

from sonograph.utils import read_json, resolve_path, sha256
from .world_model import UnifiedFutureSGPoseTransformer


def load_model(config: dict, device, checkpoint: str | Path | None = None):
    path = resolve_path(checkpoint or config["checkpoint"])
    if checkpoint is None and sha256(path) != config["checkpoint_sha256"]:
        raise RuntimeError(f"Pretrained checkpoint checksum mismatch: {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    normalization = read_json(resolve_path(config["normalization"]))
    model = UnifiedFutureSGPoseTransformer(
        state["model_config"], normalization, state["relative_translation_stats"]
    )
    model.load_state_dict(state["model_state_dict"], strict=True)
    return model.to(device).eval(), state
