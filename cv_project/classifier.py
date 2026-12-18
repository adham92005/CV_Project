"""Stage 1: parent-class (Bird / Cat / Dog) classifier, a fine-tuned ConvNeXt-Tiny."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from .data import ARTIFACTS, CLASSES, load_rgb
from .preprocessing import classifier_eval_transform

CHECKPOINT = ARTIFACTS / "convnext_tiny.pt"
METRICS = ARTIFACTS / "validation.json"
PRETRAINED = "torchvision ConvNeXt_Tiny_Weights.IMAGENET1K_V1 (ImageNet-1K)"


def build_convnext(num_classes: int, pretrained: bool = False) -> nn.Module:
    """ConvNeXt-Tiny with its 1000-way ImageNet head replaced by a fresh `num_classes` linear layer."""
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


class AnimalClassifier:
    """Loads the checkpoint written by train.py and predicts Bird / Cat / Dog probabilities."""

    def __init__(self, checkpoint: Path = CHECKPOINT) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if tuple(saved["classes"]) != CLASSES:
            raise ValueError("Checkpoint classes do not match Bird, Cat, Dog.")
        self.image_size = saved["image_size"]
        self.transform = classifier_eval_transform(self.image_size)   # the same transform train.py validates with
        self.model = build_convnext(len(CLASSES))
        self.model.load_state_dict(saved["model"])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def warm_up(self) -> None:
        self.model(torch.zeros(1, 3, self.image_size, self.image_size, device=self.device))

    @torch.inference_mode()
    def predict_image(self, image) -> dict[str, float]:
        pixels = self.transform(image).unsqueeze(0).to(self.device)
        probabilities = self.model(pixels).softmax(1)[0]
        return dict(zip(CLASSES, probabilities.tolist()))

    def predict(self, path: Path) -> dict[str, float]:
        return self.predict_image(load_rgb(path))
