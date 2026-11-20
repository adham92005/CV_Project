"""Bird crops from a TorchVision detector, in original image coordinates."""

from math import ceil, floor

import torch
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)


class BirdDetector:
    def __init__(self, device, weights_file=None, score_threshold=0.20):
        weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
        self.device = device
        self.score_threshold = score_threshold
        categories = weights.meta["categories"]
        self.transform = weights.transforms()
        if weights_file is None:
            self.model = ssdlite320_mobilenet_v3_large(weights=weights)
        else:
            state = torch.load(weights_file, map_location="cpu", weights_only=True)
            if "model" in state:
                categories = [name.lower().strip("_") for name in state["classes"]]
                if not categories or categories[0] != "background" or "bird" not in categories:
                    raise ValueError("The SSDLite checkpoint must list Background first and include Bird.")
                state = state["model"]
            self.model = ssdlite320_mobilenet_v3_large(
                weights=None, weights_backbone=None, num_classes=len(categories),
            )
            self.model.load_state_dict(state)
        self.bird_label = categories.index("bird")
        self.model.to(device).eval()

    @torch.inference_mode()
    def crop(self, images):
        predictions = self.model([self.transform(image).to(self.device) for image in images])
        return [crop_best_bird(image, result, self.bird_label, self.score_threshold)
                for image, result in zip(images, predictions)]


def crop_best_bird(image, result, bird_label, threshold):
    valid = (result["labels"] == bird_label) & (result["scores"] >= threshold)
    if not valid.any():
        return None
    index = result["scores"].masked_fill(~valid, -1).argmax()
    x1, y1, x2, y2 = result["boxes"][index].tolist()
    if x2 <= x1 or y2 <= y1:
        return None
    dx, dy = 0.10 * (x2 - x1), 0.10 * (y2 - y1)
    left, top = max(0, floor(x1 - dx)), max(0, floor(y1 - dy))
    right, bottom = min(image.width, ceil(x2 + dx)), min(image.height, ceil(y2 + dy))
    return image.crop((left, top, right, bottom)) if left < right and top < bottom else None
