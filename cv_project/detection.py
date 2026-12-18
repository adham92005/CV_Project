"""Bird detection with our fine-tuned YOLOv8 (weights: artifacts/yolo_bird.pt, trained by detection_train.py)."""
from __future__ import annotations

import os
from pathlib import Path

from PIL import Image

from .data import ARTIFACTS, ROOT
from .preprocessing import padded_crop

# Keep every file ultralytics wants to write (settings, fonts, pretrained weights) inside our project.
YOLO_HOME = ROOT / ".work" / "yolo"
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_HOME / "config"))
os.environ.setdefault("YOLO_AUTOINSTALL", "False")       # never let ultralytics pip-install packages by itself

WEIGHTS = ARTIFACTS / "yolo_bird.pt"
DEFAULT_CONFIDENCE = 0.25       # standard YOLO score cut-off; not tuned on the test split


def load_yolo(weights):
    from ultralytics import YOLO, settings

    settings.update({"sync": False, "weights_dir": str(YOLO_HOME / "weights")})   # no telemetry, local weights
    return YOLO(str(weights))


class BirdDetector:
    """Wraps the trained YOLO model. Boxes are returned in ORIGINAL image pixels (x1, y1, x2, y2)."""

    def __init__(self, device=None, weights: Path | None = None, confidence: float = DEFAULT_CONFIDENCE,
                 imgsz: int = 640) -> None:
        self.model = load_yolo(weights or WEIGHTS)
        self.confidence, self.imgsz = confidence, imgsz
        self.device = None if device is None else str(device)

    def detect(self, image: Image.Image):
        """The highest-confidence bird box as ((x1, y1, x2, y2), score), or None if nothing is found."""
        result = self.model.predict(image, imgsz=self.imgsz, conf=self.confidence, device=self.device, verbose=False)[0]
        if len(result.boxes) == 0:
            return None
        best = int(result.boxes.conf.argmax())
        return tuple(result.boxes.xyxy[best].tolist()), float(result.boxes.conf[best])

    def crop(self, images: list[Image.Image]) -> list[Image.Image | None]:
        return [crop_best_bird(image, self) for image in images]


_default_detector: BirdDetector | None = None


def crop_best_bird(image: Image.Image, detector: BirdDetector | None = None) -> Image.Image | None:
    """Crop the most confident bird from the ORIGINAL-resolution image with 10% padding (clipped to the
    image). Returns None when the detector finds no bird."""
    global _default_detector
    if detector is None:
        _default_detector = _default_detector or BirdDetector()
        detector = _default_detector
    found = detector.detect(image)
    return None if found is None else padded_crop(image, found[0], pad=0.10)
