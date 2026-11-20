"""Load locally trained checkpoints or the exact weights shipped with the project."""

import gzip
from io import BytesIO
from pathlib import Path

import torch

from .data import ARTIFACTS


def load_checkpoint(path: Path) -> dict:
    if not path.is_file() and path.resolve() == ARTIFACTS / path.name:
        bundled = ARTIFACTS / "bundled" / path.name
        compressed = bundled.with_suffix(".pt.gz")
        if bundled.is_file():
            path = bundled
        elif compressed.is_file():
            with gzip.open(compressed, "rb") as stream:
                return torch.load(BytesIO(stream.read()), map_location="cpu", weights_only=True)
        else:
            raise FileNotFoundError(f"Could not find {path.name}. Update the project from GitHub to get the bundled models.")
    return torch.load(path, map_location="cpu", weights_only=True)
