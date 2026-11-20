from __future__ import annotations

import argparse
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch
from torch.nn import CrossEntropyLoss, functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import normalize, pil_to_tensor
from torchvision.transforms import ColorJitter
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from .checkpoints import load_checkpoint
from .data import ARTIFACTS, CLASSES, DATASET, MANIFEST, load_rgb, read_json, write_json
from .segmentation_results import best_segmentation, segmentation_paths
from .train import save_checkpoint

LABELS = ("Background", *CLASSES)
LABEL_IDS = {name: index for index, name in enumerate(LABELS)}
COLORS = np.array([(23, 31, 34), (107, 217, 166), (241, 180, 105), (130, 172, 241)], dtype=np.uint8)
CHECKPOINT = ARTIFACTS / "segformer_b0.pt"
METRICS = ARTIFACTS / "segmentation_validation.json"
IGNORE = 255
VALIDATION_SIZE = 128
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


def whole_image_box(dimensions: tuple[int, int], size: int) -> tuple[int, int, int, int]:
    scale = size / max(dimensions)
    width, height = (max(1, round(value * scale)) for value in dimensions)
    left, top = (size - width) // 2, (size - height) // 2
    return left, top, left + width, top + height


def letterbox(image, size, box, fill, resampling):
    left, top, right, bottom = box
    canvas = Image.new(image.mode, (size, size), fill)
    canvas.paste(image.resize((right - left, bottom - top), resampling), (left, top))
    return canvas


def resize_image(image: Image.Image, size: int, preserve_aspect=False) -> torch.Tensor:
    if preserve_aspect:
        box = whole_image_box(image.size, size)
        return pil_to_tensor(letterbox(image, size, box, (124, 116, 104), Image.Resampling.BILINEAR))
    return pil_to_tensor(image.resize((size, size), Image.Resampling.BILINEAR))


def normalize_batch(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    return normalize(images.to(device=device, dtype=torch.float32).div_(255), MEAN, STD, inplace=True)


def dense_logits(model, pixels: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    logits = model(pixel_values=pixels).logits
    return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    valid = target != IGNORE
    ground_truth = F.one_hot(target.masked_fill(~valid, 0), num_classes=len(LABELS)).movedim(-1, 1)
    ground_truth = ground_truth[:, 1:] * valid[:, None]
    probabilities = logits.float().softmax(dim=1)[:, 1:] * valid[:, None]
    dimensions = (0, 2, 3)
    support = ground_truth.sum(dimensions)
    intersection = (probabilities * ground_truth).sum(dimensions)
    dice = (2 * intersection + 1e-6) / (probabilities.sum(dimensions) + support + 1e-6)
    present = support > 0
    return ((1 - dice) * present).sum() / present.sum().clamp_min(1)


def combined_loss(logits, targets, cross_entropy, dice_weight):
    return cross_entropy(logits, targets) + dice_weight * dice_loss(logits, targets)


class MaskDataset(Dataset):
    def __init__(self, root: Path, rows: list[dict], size: int, *, training: bool = False) -> None:
        self.root, self.rows, self.size = root, rows, size
        self.training = training
        self.jitter = ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image, mask = image_and_mask(self.root, row)
        if self.training:
            if torch.rand(()).item() < 0.5:
                image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
            if torch.rand(()).item() < 0.5:
                image = self.jitter(image)
        box = whole_image_box(image.size, self.size)
        # The source mask is binary. Convert it to class IDs before putting it on the padded canvas.
        target = mask.point(lambda value: LABEL_IDS[row["label"]] if value >= 128 else 0)
        if self.training:
            target = letterbox(target, self.size, box, IGNORE, Image.Resampling.NEAREST)
        else:
            target = target.resize((VALIDATION_SIZE, VALIDATION_SIZE), Image.Resampling.NEAREST)
        return resize_image(image, self.size, preserve_aspect=True), pil_to_tensor(target)[0].long(), torch.tensor(box)


class AnimalSegmenter:
    def __init__(self, checkpoint: Path = CHECKPOINT, device: torch.device | None = None) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        state = load_checkpoint(checkpoint)
        if tuple(state["labels"]) != LABELS:
            raise ValueError("SegFormer checkpoint labels do not match the project.")
        self.size = state["image_size"]
        self.preserve_aspect = state.get("geometry") == "letterbox"
        self.name = state.get("model_name", "SegFormer-B0")
        self.model = SegformerForSemanticSegmentation(SegformerConfig.from_dict(state["config"]))
        self.model.load_state_dict(state["model"])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def logits(self, images: list[Image.Image]) -> torch.Tensor:
        pixels = torch.stack([resize_image(image, self.size, self.preserve_aspect) for image in images])
        return self.model(pixel_values=normalize_batch(pixels, self.device)).logits

    def pixel_labels(self, logits: torch.Tensor, image: Image.Image) -> Image.Image:
        logits = logits[None]
        if self.preserve_aspect:
            left, top, right, bottom = whole_image_box(image.size, self.size)
            logits = F.interpolate(logits, size=(self.size, self.size), mode="bilinear", align_corners=False)
            logits = logits[..., top:bottom, left:right]
        resized = F.interpolate(logits, size=(image.height, image.width), mode="bilinear", align_corners=False)
        return Image.fromarray(resized[0].argmax(0).cpu().numpy().astype(np.uint8))

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> Image.Image:
        return self.pixel_labels(self.logits([image])[0], image)


def foreground_image(image: Image.Image, labels: Image.Image, animal: str) -> Image.Image:
    keep = np.asarray(labels) == LABEL_IDS[animal]
    return Image.fromarray(np.where(keep[..., None], np.asarray(image), np.uint8(0)))


@torch.inference_mode()
def validate(model, loader, device, input_size, cross_entropy, dice_weight) -> dict:
    model.eval()
    confusion = torch.zeros(len(LABELS) ** 2, dtype=torch.int64, device=device)
    loss_sum, pixels_seen = 0.0, 0
    for images, masks, boxes in loader:
        masks = masks.to(device)
        canvas = dense_logits(model, normalize_batch(images, device), (input_size, input_size))
        logits = torch.cat([
            F.interpolate(canvas[index:index + 1, :, top:bottom, left:right], size=masks.shape[-2:],
                          mode="bilinear", align_corners=False)
            for index, (left, top, right, bottom) in enumerate(boxes.tolist())
        ])
        loss_sum += combined_loss(logits, masks, cross_entropy, dice_weight).item() * masks.numel()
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
    draw.text((20, 15), f"{segmenter.name}  /  Validation examples", fill="#F0F6F4", font_size=23)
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


def trainable_encoder(model, scope):
    encoder = model.segformer
    encoder.requires_grad_(scope == "all")
    if scope == "last":
        if hasattr(encoder, "stages"):
            encoder.stages[-1].requires_grad_(True)
        else:
            for layers in (encoder.encoder.block, encoder.encoder.layer_norm, encoder.encoder.patch_embeddings):
                layers[-1].requires_grad_(True)
    return (parameter for parameter in encoder.parameters() if parameter.requires_grad)


def train(args: argparse.Namespace) -> None:
    started = perf_counter()
    manifest = read_json(args.manifest)
    torch.manual_seed(manifest["seed"])
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = f"SegFormer-{args.variant.upper()}"
    LOG.info("%s | %s | %dx%d | encoder training scope: %s", name, device, args.size, args.size, args.encoder_scope)
    LOG.info("Whole-image letterboxing, paired horizontal flip and RGB jitter | CE smoothing %.3f + %.2f × Dice",
             args.label_smoothing, args.dice_weight)
    config = SegformerConfig.from_pretrained(args.pretrained)
    config.id2label = dict(enumerate(LABELS))
    config.label2id = LABEL_IDS
    model = SegformerForSemanticSegmentation.from_pretrained(
        args.pretrained, config=config, ignore_mismatched_sizes=True,
    ).to(device)
    encoder_parameters = trainable_encoder(model, args.encoder_scope)
    training = MaskDataset(args.dataset, manifest["splits"]["train"], args.size, training=True)
    validation = MaskDataset(args.dataset, manifest["splits"]["validation"], args.size)
    train_loader = DataLoader(training, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(validation, batch_size=args.batch_size)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.decode_head.parameters(), "lr": 0.001},
            {"params": encoder_parameters, "lr": 0.00006},
        ]
    )
    history = []
    best = None
    cross_entropy = CrossEntropyLoss(ignore_index=IGNORE, label_smoothing=args.label_smoothing)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.encoder_scope != "all":
            model.segformer.eval()
        train_loss = 0.0
        for step, (images, masks, _) in enumerate(train_loader, start=1):
            masks = masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                logits = dense_logits(model, normalize_batch(images, device), masks.shape[-2:])
                loss = combined_loss(logits, masks, cross_entropy, args.dice_weight)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * images.shape[0]
            if step == 1 or step % 50 == 0 or step == len(train_loader):
                LOG.info("Epoch %d/%d | batch %d/%d | loss %.4f", epoch, args.epochs, step, len(train_loader), loss.item())
        scores = validate(model, val_loader, device, args.size, cross_entropy, args.dice_weight)
        scores.update(epoch=epoch, train_loss=train_loss / len(training))
        history.append(scores)
        LOG.info("Epoch %d | train loss %.4f | validation loss %.4f | pixel accuracy %.2f%% | mIoU %.2f%%",
                 epoch, scores["train_loss"], scores["loss"], 100 * scores["pixel_accuracy"], 100 * scores["mean_iou"])
        if best is None or scores["mean_iou"] > best["mean_iou"]:
            best = scores
            best_state = {key: value.detach().to(device="cpu", copy=True) for key, value in model.state_dict().items()}

    save_checkpoint(args.checkpoint, {
        "image_size": args.size, "geometry": "letterbox", "model_name": name, "labels": LABELS,
        "config": model.config.to_dict(), "model": best_state,
    })
    segmenter = AnimalSegmenter(args.checkpoint, device)
    preview = args.metrics.with_name(segmentation_paths(args.variant)[2].name)
    render_examples(segmenter, args.dataset, validation.rows, preview)
    write_json(args.metrics, {
        "model": name, "pretrained": args.pretrained,
        "labels": LABELS, "image_size": args.size, "seed": manifest["seed"], "device": str(device),
        "validation_reference_size": VALIDATION_SIZE,
        "geometry": "letterbox", "label_smoothing": args.label_smoothing, "dice_weight": args.dice_weight,
        "encoder_training_scope": args.encoder_scope, "train_count": len(training),
        "validation_count": len(validation), "training_seconds": round(perf_counter() - started, 1),
        "best": best, "history": history,
    }, indent=2)
    LOG.info("Best checkpoint: epoch %d | mIoU %.2f%% | %s", best["epoch"], 100 * best["mean_iou"], args.checkpoint)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or use four-class SegFormer.")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--variant", choices=("b0", "b1", "b2"), help="Defaults to B2 for training.")
    parser.add_argument("--pretrained", help="NVIDIA Hub model or local model directory.")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--size", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=8)
    encoder = parser.add_mutually_exclusive_group()
    encoder.add_argument("--fine-tune-encoder", dest="encoder_scope", action="store_const", const="all")
    encoder.add_argument("--fine-tune-last-stage", dest="encoder_scope", action="store_const", const="last")
    parser.set_defaults(encoder_scope="frozen")
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--image", type=Path, help="Use the saved model to segment one image.")
    parser.add_argument("--output", type=Path, default=ARTIFACTS / "segmentation_mask.png")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.size < 32:
        parser.error("Epochs, batch size and threads must be positive and image size must be at least 32.")
    if not 0 <= args.label_smoothing < 1 or args.dice_weight < 0:
        parser.error("Label smoothing must be in [0, 1) and the Dice weight must be nonnegative.")
    if args.image:
        torch.set_num_threads(args.threads)
        best_path = segmentation_paths(args.variant)[0] if args.variant else best_segmentation()[0]
        mask = AnimalSegmenter(args.checkpoint or best_path).predict(load_rgb(args.image))
        mask.putpalette(COLORS.flatten().tolist())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        mask.save(args.output, format="PNG")
        print(f"Saved segmentation mask to {args.output}")
        return
    args.variant = args.variant or "b2"
    default_checkpoint, default_metrics, _ = segmentation_paths(args.variant)
    args.pretrained = args.pretrained or f"nvidia/segformer-{args.variant}-finetuned-ade-512-512"
    args.checkpoint = args.checkpoint or default_checkpoint
    args.metrics = args.metrics or default_metrics
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.metrics.with_suffix(".log"), mode="w", encoding="utf-8")])
    train(args)


if __name__ == "__main__":
    main()
