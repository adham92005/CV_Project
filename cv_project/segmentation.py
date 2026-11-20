from __future__ import annotations

import argparse
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import normalize, pil_to_tensor
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from .checkpoints import load_checkpoint
from .data import ARTIFACTS, CLASSES, DATASET, MANIFEST, load_rgb, read_json, write_json
from .train import save_checkpoint

LABELS = ("Background", *CLASSES)
LABEL_IDS = {name: index for index, name in enumerate(LABELS)}
COLORS = np.array([(23, 31, 34), (107, 217, 166), (241, 180, 105), (130, 172, 241)], dtype=np.uint8)
CHECKPOINT = ARTIFACTS / "segformer_b0.pt"
METRICS = ARTIFACTS / "segmentation_validation.json"
PRETRAINED = "nvidia/segformer-b0-finetuned-ade-512-512"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
LOG = logging.getLogger(__name__)


def mask_path(dataset: Path, relative: Path) -> Path:
    return (dataset / relative.parts[0] / "masks" / Path(*relative.parts[2:])).with_suffix(".png")


def image_and_mask(dataset: Path, row: dict) -> tuple[Image.Image, Image.Image]:
    relative = Path(row["path"])
    with Image.open(dataset / relative) as source, Image.open(mask_path(dataset, relative)) as mask:
        if source.size != mask.size:
            raise ValueError(f"Image and mask dimensions differ for {relative}: {source.size} vs {mask.size}")
        # Apply the source EXIF orientation to both arrays to keep pixels aligned.
        binary = mask.convert("L")
        binary.info["exif"] = source.getexif().tobytes()
        target = ImageOps.exif_transpose(binary)
        return ImageOps.exif_transpose(source).convert("RGB"), target


def resize_image(image: Image.Image, size: int) -> torch.Tensor:
    return pil_to_tensor(image.resize((size, size), Image.Resampling.BILINEAR))


def normalize_batch(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    return normalize(images.to(device=device, dtype=torch.float32).div_(255), MEAN, STD, inplace=True)


def dense_logits(model, pixels: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    logits = model(pixel_values=pixels).logits
    return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)


class MaskDataset(Dataset):
    def __init__(self, root: Path, rows: list[dict], size: int) -> None:
        self.root, self.rows, self.size = root, rows, size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        image, mask = image_and_mask(self.root, row)
        foreground = pil_to_tensor(mask.resize((self.size, self.size), Image.Resampling.NEAREST))[0] >= 128
        return resize_image(image, self.size), foreground.long() * LABEL_IDS[row["label"]]


class AnimalSegmenter:
    def __init__(self, checkpoint: Path = CHECKPOINT, device: torch.device | None = None) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        state = load_checkpoint(checkpoint)
        if tuple(state["labels"]) != LABELS:
            raise ValueError("SegFormer checkpoint labels do not match the project.")
        self.size = state["image_size"]
        self.model = SegformerForSemanticSegmentation(SegformerConfig.from_dict(state["config"]))
        self.model.load_state_dict(state["model"])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def logits(self, images: list[Image.Image]) -> torch.Tensor:
        pixels = torch.stack([resize_image(image, self.size) for image in images])
        return self.model(pixel_values=normalize_batch(pixels, self.device)).logits

    @staticmethod
    def pixel_labels(logits: torch.Tensor, image: Image.Image) -> Image.Image:
        resized = F.interpolate(logits[None], size=(image.height, image.width), mode="bilinear", align_corners=False)
        return Image.fromarray(resized[0].argmax(0).cpu().numpy().astype(np.uint8))

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> Image.Image:
        return self.pixel_labels(self.logits([image])[0], image)


def foreground_image(image: Image.Image, labels: Image.Image, animal: str) -> Image.Image:
    keep = np.asarray(labels) == LABEL_IDS[animal]
    return Image.fromarray(np.where(keep[..., None], np.asarray(image), np.uint8(0)))


@torch.inference_mode()
def validate(model, loader, device) -> dict:
    model.eval()
    confusion = torch.zeros(len(LABELS) ** 2, dtype=torch.int64, device=device)
    loss_sum, pixels_seen = 0.0, 0
    for images, masks in loader:
        masks = masks.to(device)
        logits = dense_logits(model, normalize_batch(images, device), masks.shape[-2:])
        loss_sum += F.cross_entropy(logits, masks, reduction="sum").item()
        pixels_seen += masks.numel()
        predicted = logits.argmax(1)
        confusion += torch.bincount((masks * len(LABELS) + predicted).flatten(), minlength=confusion.numel())
    matrix = confusion.reshape(len(LABELS), len(LABELS)).cpu()
    correct = matrix.diag()
    union = matrix.sum(0) + matrix.sum(1) - correct
    present = union > 0
    iou = correct[present].double() / union[present]
    return {
        "loss": loss_sum / pixels_seen,
        "pixel_accuracy": correct.sum().item() / pixels_seen,
        "mean_iou": iou.mean().item(),
        "per_class_iou": {label: correct[i].item() / union[i].item() if present[i] else None
                          for i, label in enumerate(LABELS)},
        "confusion_matrix": matrix.tolist(),
    }


def render_examples(segmenter: AnimalSegmenter, dataset: Path, rows: list[dict], path: Path) -> None:
    sheet = Image.new("RGB", (772, 644), "#172125")
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 15), "SegFormer-B0  /  Validation examples", fill="#F0F6F4", font_size=23)
    columns = ("Original image", "Ground-truth mask", "Predicted mask", "Predicted foreground")
    for index, column in enumerate(columns):
        draw.text((20 + index * 186, 63), column, fill="#A6BAB9", font_size=15)
    for index, name in enumerate(CLASSES):
        row = next(row for row in rows if row["label"] == name)
        image, mask = image_and_mask(dataset, row)
        predicted = segmenter.predict(image)
        truth = (np.asarray(mask) >= 128).astype(np.uint8) * LABEL_IDS[name]
        panels = (image, Image.fromarray(COLORS[truth]), Image.fromarray(COLORS[np.asarray(predicted)]),
                  foreground_image(image, predicted, name))
        y = 94 + index * 177
        draw.text((20, y), name, fill=tuple(COLORS[LABEL_IDS[name]].tolist()), font_size=16)
        for column, panel in enumerate(panels):
            tile = ImageOps.contain(panel, (174, 144),
                                    Image.Resampling.NEAREST if column in (1, 2) else Image.Resampling.LANCZOS)
            sheet.paste(tile, (20 + column * 186 + (174 - tile.width) // 2, y + 24 + (144 - tile.height) // 2))
    sheet.save(path)


def train(args: argparse.Namespace) -> None:
    started = perf_counter()
    manifest = read_json(args.manifest)
    torch.manual_seed(manifest["seed"])
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOG.info("SegFormer-B0 | %s | %dx%d | %s encoder", device, args.size, args.size,
             "fine-tuned" if args.fine_tune_encoder else "frozen")
    config = SegformerConfig.from_pretrained(args.pretrained)
    config.id2label = dict(enumerate(LABELS))
    config.label2id = LABEL_IDS
    model = SegformerForSemanticSegmentation.from_pretrained(
        args.pretrained, config=config, ignore_mismatched_sizes=True,
    ).to(device)
    model.segformer.requires_grad_(args.fine_tune_encoder)
    training = MaskDataset(args.dataset, manifest["splits"]["train"], args.size)
    validation = MaskDataset(args.dataset, manifest["splits"]["validation"], args.size)
    train_loader = DataLoader(training, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(validation, batch_size=args.batch_size)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.decode_head.parameters(), "lr": 0.001},
            {"params": (p for p in model.segformer.parameters() if p.requires_grad), "lr": 0.00006},
        ]
    )
    history = []
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        if not args.fine_tune_encoder:
            model.segformer.eval()
        train_loss = 0.0
        for step, (images, masks) in enumerate(train_loader, start=1):
            masks = masks.to(device)
            if torch.rand(()).item() < 0.5:
                images, masks = images.flip((-1,)), masks.flip((-1,))
            optimizer.zero_grad(set_to_none=True)
            logits = dense_logits(model, normalize_batch(images, device), masks.shape[-2:])
            loss = F.cross_entropy(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.shape[0]
            if step == 1 or step % 50 == 0 or step == len(train_loader):
                LOG.info("Epoch %d/%d | batch %d/%d | loss %.4f", epoch, args.epochs, step, len(train_loader), loss.item())
        scores = validate(model, val_loader, device)
        scores.update(epoch=epoch, train_loss=train_loss / len(training))
        history.append(scores)
        LOG.info("Epoch %d | train loss %.4f | validation loss %.4f | pixel accuracy %.2f%% | mIoU %.2f%%",
                 epoch, scores["train_loss"], scores["loss"], 100 * scores["pixel_accuracy"], 100 * scores["mean_iou"])
        if best is None or scores["mean_iou"] > best["mean_iou"]:
            best = scores
            save_checkpoint(args.checkpoint, {
                "image_size": args.size, "labels": LABELS, "config": model.config.to_dict(),
                "model": {key: value.cpu() for key, value in model.state_dict().items()},
            })

    segmenter = AnimalSegmenter(args.checkpoint, device)
    preview = args.metrics.with_name("segmentation_examples.png")
    render_examples(segmenter, args.dataset, validation.rows, preview)
    write_json(args.metrics, {
        "model": "SegFormer-B0", "pretrained": PRETRAINED if Path(args.pretrained).is_dir() else args.pretrained,
        "labels": LABELS, "image_size": args.size, "seed": manifest["seed"], "device": str(device),
        "encoder_frozen": not args.fine_tune_encoder, "train_count": len(training),
        "validation_count": len(validation), "training_seconds": round(perf_counter() - started, 1),
        "best": best, "history": history,
    }, indent=2)
    LOG.info("Best checkpoint: epoch %d | mIoU %.2f%% | %s", best["epoch"], 100 * best["mean_iou"], args.checkpoint)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or use four-class SegFormer-B0.")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--pretrained", default=PRETRAINED, help="NVIDIA Hub model or local model directory.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--metrics", type=Path, default=METRICS)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--fine-tune-encoder", action="store_true")
    parser.add_argument("--image", type=Path, help="Use the saved model to segment one image.")
    parser.add_argument("--output", type=Path, default=ARTIFACTS / "segmentation_mask.png")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.size < 32:
        parser.error("Epochs, batch size and threads must be positive and image size must be at least 32.")
    if args.image:
        torch.set_num_threads(args.threads)
        mask = AnimalSegmenter(args.checkpoint).predict(load_rgb(args.image))
        mask.putpalette(COLORS.flatten().tolist())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        mask.save(args.output, format="PNG")
        print(f"Saved segmentation mask to {args.output}")
        return
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.metrics.with_suffix(".log"), mode="w", encoding="utf-8")])
    train(args)


if __name__ == "__main__":
    main()
