"""Every pixel-level input policy of the project, in one place.

Training and inference import the SAME functions from here, so the model never sees
a different pixel pipeline at test time than during training.

Per-stage policy
----------------
* Loading        : PIL, EXIF orientation applied, RGB.           (load_rgb)
* Masks          : binary 0/255 -> threshold 128 -> class id from the image's folder
                   (Background 0, Bird 1, Cat 2, Dog 3).          (load_image_and_mask)
* Stage-1 class. : resize 256 + center crop 224 + ImageNet norm.   (classifier_*_transform)
* Segmentation   : letterbox to a square (aspect kept, padded), ImageNet norm,
                   padding ignored in the loss/metrics.            (segmentation_input / _target)
* Detector       : YOLO does its own letterbox; the crop is cut from the ORIGINAL
                   image with 10% padding, clipped.                (padded_crop)
* Few-shot/breed : pad to square (never a center crop) then resize. (fewshot_*_transform)
* Segmented view : foreground pixels unchanged, everything else exactly 0.  (foreground_image)
"""
from __future__ import annotations

from math import ceil, floor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
LABELS = ("Background", "Bird", "Cat", "Dog")          # segmentation class ids 0..3
LABEL_IDS = {name: index for index, name in enumerate(LABELS)}
IGNORE = 255                                           # padding pixels in segmentation targets
MASK_THRESHOLD = 128                                   # masks are stored as 0 / 255
CLASSIFIER_SIZE = 224
SEGMENTATION_FILL = (124, 116, 104)                    # roughly the ImageNet mean colour


# --------------------------------------------------------------------------- loading
def load_rgb(path: Path) -> Image.Image:
    """Open an image, apply its EXIF rotation (so pixels match what a viewer shows), force RGB."""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def _sibling(relative: str | Path, folder: str, suffix: str, dataset: Path) -> Path:
    # Birds/images/<subclass>/<file>.jpg  ->  Birds/<folder>/<subclass>/<file><suffix>
    parts = Path(relative).parts
    return (dataset / parts[0] / folder / Path(*parts[2:])).with_suffix(suffix)


def mask_path(dataset: Path, relative: str | Path) -> Path:
    return _sibling(relative, "masks", ".png", dataset)


def bbox_path(dataset: Path, relative: str | Path) -> Path:
    return _sibling(relative, "bboxes", ".txt", dataset)


def load_bbox(path: Path) -> tuple[float, float, float, float]:
    """Bird boxes are one line 'x1 y1 x2 y2' in pixels (checked on all 11,430 files)."""
    x1, y1, x2, y2 = (float(value) for value in path.read_text().split()[:4])
    return x1, y1, x2, y2


def load_image_and_mask(dataset: Path, row: dict) -> tuple[Image.Image, Image.Image]:
    """RGB image and a class-id mask ('L', values 0..3) that is pixel-aligned with it."""
    relative = Path(row["path"])
    with Image.open(dataset / relative) as source, Image.open(mask_path(dataset, relative)) as mask:
        if source.size != mask.size:
            raise ValueError(f"Image and mask sizes differ for {relative}: {source.size} vs {mask.size}")
        # Rotate the mask with the image's EXIF tag so both stay aligned.
        binary = mask.convert("L")
        binary.info["exif"] = source.getexif().tobytes()
        binary = ImageOps.exif_transpose(binary)
        image = ImageOps.exif_transpose(source).convert("RGB")
    # The mask only says foreground/background; the class comes from the folder the image is in.
    class_id = LABEL_IDS[row["label"]]
    return image, binary.point(lambda value: class_id if value >= MASK_THRESHOLD else 0)


# --------------------------------------------------------------------------- Stage-1 classifier
def _to_normalized_tensor():
    return [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]


def classifier_eval_transform(size: int = CLASSIFIER_SIZE):
    """Validation / inference: resize + center crop (deterministic)."""
    return T.Compose([T.Resize(round(size * 256 / 224)), T.CenterCrop(size), *_to_normalized_tensor()])


def classifier_train_transform(size: int = CLASSIFIER_SIZE):
    """Training only: random crop, horizontal flip, light colour jitter."""
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.5, 1.0)), T.RandomHorizontalFlip(),
        T.ColorJitter(0.2, 0.2, 0.2), *_to_normalized_tensor(),
    ])


# --------------------------------------------------------------------------- segmentation
def letterbox(image: Image.Image, size: int, fill, resample) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Fit the whole image into a size x size square, keeping aspect ratio. Returns canvas and the
    (left, top, right, bottom) box where the image sits, which is needed to map predictions back."""
    scale = size / max(image.size)
    width, height = (max(1, round(side * scale)) for side in image.size)
    left, top = (size - width) // 2, (size - height) // 2
    canvas = Image.new(image.mode, (size, size), fill)
    canvas.paste(image.resize((width, height), resample), (left, top))
    return canvas, (left, top, left + width, top + height)


def segmentation_input(image: Image.Image, size: int):
    canvas, box = letterbox(image, size, SEGMENTATION_FILL, Image.Resampling.BILINEAR)
    pixels = T.Compose(_to_normalized_tensor())(canvas)
    return pixels, box


def segmentation_target(mask: Image.Image, size: int) -> torch.Tensor:
    canvas, _ = letterbox(mask, size, IGNORE, Image.Resampling.NEAREST)   # padding -> ignore index
    return torch.from_numpy(np.array(canvas)).long()


_SEGMENTATION_JITTER = T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10)


def augment_segmentation(image: Image.Image, mask: Image.Image):
    """Training only. The flip is applied to image AND mask; colour jitter only changes the image."""
    if torch.rand(()).item() < 0.5:
        image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
    if torch.rand(()).item() < 0.5:
        image = _SEGMENTATION_JITTER(image)
    return image, mask


# --------------------------------------------------------------------------- few-shot / breed models
FEWSHOT_SIZE = 224


class PadToSquare:
    """Pad the shorter side with black so the whole animal stays visible (no center crop)."""

    def __call__(self, image: Image.Image) -> Image.Image:
        side = max(image.size)
        canvas = Image.new("RGB", (side, side), (0, 0, 0))
        canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
        return canvas


def fewshot_eval_transform(size: int = FEWSHOT_SIZE):
    return T.Compose([PadToSquare(), T.Resize((size, size)), *_to_normalized_tensor()])


def fewshot_train_transform(size: int = FEWSHOT_SIZE):
    """Same pad-to-square first, then mild random crop / flip / colour jitter (training only)."""
    return T.Compose([
        PadToSquare(), T.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(1.0, 1.0)),
        T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.2), *_to_normalized_tensor(),
    ])


def fewshot_strong_train_transform(size: int = FEWSHOT_SIZE):
    """Stronger augmentation for models trained from scratch (same policy for both bird variants): wider random
    crops, slight rotation, stronger colour jitter and random erasing. Training only."""
    return T.Compose([
        PadToSquare(), T.RandomResizedCrop(size, scale=(0.35, 1.0), ratio=(0.8, 1.25)),
        T.RandomHorizontalFlip(), T.RandomRotation(15), T.ColorJitter(0.4, 0.4, 0.4, 0.05),
        *_to_normalized_tensor(), T.RandomErasing(p=0.25, scale=(0.02, 0.2)),
    ])


# --------------------------------------------------------------------------- foreground / crops
def foreground_image(image: Image.Image, labels: Image.Image, animal: str) -> Image.Image:
    """Keep the pixels whose label is `animal` unchanged and set every other pixel to exactly 0."""
    keep = np.asarray(labels) == LABEL_IDS[animal]
    return Image.fromarray(np.where(keep[..., None], np.asarray(image), np.uint8(0)))


def has_foreground(labels: Image.Image, animal: str) -> bool:
    return bool((np.asarray(labels) == LABEL_IDS[animal]).any())


def padded_crop(image: Image.Image, box, pad: float = 0.10) -> Image.Image | None:
    """Crop `box` (x1, y1, x2, y2 in ORIGINAL pixels) with `pad` extra on each side, clipped to the image."""
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return None
    dx, dy = pad * (x2 - x1), pad * (y2 - y1)
    left, top = max(0, floor(x1 - dx)), max(0, floor(y1 - dy))
    right, bottom = min(image.width, ceil(x2 + dx)), min(image.height, ceil(y2 + dy))
    return image.crop((left, top, right, bottom)) if left < right and top < bottom else None


def crop_to_foreground(image: Image.Image, labels: Image.Image, animal: str) -> Image.Image:
    """Crop to the bounding box of the `animal` pixels in a predicted mask (needs at least one such pixel)."""
    rows, columns = np.nonzero(np.asarray(labels) == LABEL_IDS[animal])
    return image.crop((int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1))


def limit_side(image: Image.Image, max_side: int = 448) -> Image.Image:
    """Shrink very large images (a few photos are 3000+ px) so cached crops stay small. Same rule everywhere."""
    if max(image.size) <= max_side:
        return image
    scale = max_side / max(image.size)
    return image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
