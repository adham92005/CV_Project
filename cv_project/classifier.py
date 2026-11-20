from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
from torchvision.transforms import CenterCrop, PILToTensor, Resize
from torchvision.transforms.functional import normalize

from .checkpoints import load_checkpoint
from .data import ARTIFACTS, CLASSES, IMAGE_SIZE, load_rgb

CHECKPOINT = ARTIFACTS / "convnext_tiny.pt"
METRICS = ARTIFACTS / "validation.json"
IMAGENET = ConvNeXt_Tiny_Weights.IMAGENET1K_V1


class ImagePreprocessor:
    def __init__(self, image_size: int = IMAGE_SIZE) -> None:
        settings = IMAGENET.transforms()
        self.resize = Resize(round(settings.resize_size[0] * image_size / IMAGE_SIZE), settings.interpolation)
        self.crop = CenterCrop(image_size)
        self.to_tensor = PILToTensor()
        self.mean = settings.mean
        self.std = settings.std

    def load(self, path: Path) -> torch.Tensor:
        return self.transform(load_rgb(path))

    def transform(self, image) -> torch.Tensor:
        return self.to_tensor(self.crop(self.resize(image)))

    def normalize(self, batch: torch.Tensor, device: torch.device) -> torch.Tensor:
        pixels = batch.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
        return normalize(pixels.div_(255), self.mean, self.std, inplace=True)


def build_model(pretrained: bool = False, weights_file: Path | None = None) -> nn.Module:
    model = convnext_tiny(weights=IMAGENET if pretrained and weights_file is None else None)
    if weights_file is not None:
        model.load_state_dict(torch.load(weights_file, map_location="cpu", weights_only=True))
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    return model


class AnimalClassifier:
    def __init__(self, checkpoint: Path = CHECKPOINT) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        saved = load_checkpoint(checkpoint)
        if tuple(saved["classes"]) != CLASSES:
            raise ValueError("Checkpoint labels do not match the project's Bird, Cat and Dog labels.")
        self.preprocess = ImagePreprocessor(saved["image_size"])
        self.model = build_model().to(self.device, memory_format=torch.channels_last).eval()
        self.model.load_state_dict(saved["model"])

    @torch.inference_mode()
    def warm_up(self) -> None:
        size = self.preprocess.crop.size
        sample = torch.zeros((1, 3, *size), dtype=torch.uint8)
        self.model(self.preprocess.normalize(sample, self.device))

    @torch.inference_mode()
    def predict(self, path: Path) -> dict[str, float]:
        pixels = self.preprocess.load(path).unsqueeze(0)
        probabilities = self.model(self.preprocess.normalize(pixels, self.device)).softmax(1)[0]
        return dict(zip(CLASSES, probabilities.tolist()))

    @torch.inference_mode()
    def embed(self, image) -> torch.Tensor:
        pixels = self.preprocess.transform(image).unsqueeze(0)
        features = self.model.features(self.preprocess.normalize(pixels, self.device))
        return self.model.classifier[:-1](self.model.avgpool(features))
