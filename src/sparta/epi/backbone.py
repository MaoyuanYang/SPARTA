"""Load the expression-trained SPARTA backbone used for pair scoring."""

from pathlib import Path

import torch
import yaml

from sparta.models.sparta import SpartaModel


def load_backbone(config_path, checkpoint_path, device="cpu"):
    """Load the base repository's full model, rejecting incompatible weights."""
    with Path(config_path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    kwargs = config["model"]
    if kwargs["hidden_dim"] != 256 or kwargs["physics_layers"] != 4:
        raise ValueError("SPARTA-EPI expects the 256-dimensional, four-block backbone.")
    model = SpartaModel.from_config(kwargs, epigenomic_channels=8)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.input_schema = checkpoint.get("input_metadata")
    model.source_checkpoint_sha256 = checkpoint.get("original_sha256")
    return model.to(device).eval().requires_grad_(False), config
