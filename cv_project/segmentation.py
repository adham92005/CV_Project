"""Task 2: four-class segmentation (Background, Bird, Cat, Dog) with SegFormer-B2.

    python -m cv_project.segmentation                    train (validation mIoU selects the epoch)
    python -m cv_project.segmentation --evaluate-test    final numbers on the TEST split
    python -m cv_project.segmentation --image a.jpg      save the predicted mask of one image

Ground truth: every source mask is binary (0/255). The class id is taken from the folder the image
is in (Birds -> 1, Cats -> 2, Dogs -> 3), so the whole foreground of a Cat image is class "Cat".
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from torch.nn import CrossEntropyLoss, functional as F
from torch.utils.data import Dataset
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from .data import (CLASSES, DATASET, SEGMENTATION_EXAMPLES, SEGMENTATION_METRICS, SEGMENTER_CHECKPOINT, limit_rows,
                   load_manifest, rows_of, write_json)
from .preprocessing import (IGNORE, LABEL_IDS, LABELS, augment_segmentation, foreground_image,  # noqa: F401
                            load_image_and_mask, load_rgb, segmentation_input, segmentation_target)
from .training import dataloader, cosine_with_warmup, get_device, set_seed, setup_logging

# ---------------------------------------------------------------- config (hyperparameters live here)
PRETRAINED = "nvidia/segformer-b2-finetuned-ade-512-512"   # SegFormer-B2 pretrained on ADE20K (Hugging Face)
CONFIG = {
    "seed": 42,
    "epochs": 20,
    "image_size": 320,         # letterboxed square input
    "batch_size": 8,           # fits 6 GB with mixed precision at 320 px (peak memory is logged)
    "accum_steps": 1,
    "lr_encoder": 6e-5,        # pretrained encoder: small steps
    "lr_decoder": 6e-4,        # decoder head is re-initialised for 4 classes: 10x larger
    "weight_decay": 0.01,
    "warmup_epochs": 1,
    "label_smoothing": 0.05,
    "dice_weight": 1.0,
    "freeze_encoder": False,   # default: the whole network is fine-tuned
    "workers": 4,
}
COLORS = np.array([(23, 31, 34), (107, 217, 166), (241, 180, 105), (130, 172, 241)], dtype=np.uint8)
LOG = logging.getLogger("cv_project")


# ---------------------------------------------------------------- data
class MaskDataset(Dataset):
    def __init__(self, rows: list[dict], size: int, training: bool = False) -> None:
        self.rows, self.size, self.training = rows, size, training

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        image, mask = load_image_and_mask(DATASET, self.rows[index])
        if self.training:
            image, mask = augment_segmentation(image, mask)    # same flip for image and mask
        pixels, _ = segmentation_input(image, self.size)
        return pixels, segmentation_target(mask, self.size)    # padding pixels get the ignore index


# ---------------------------------------------------------------- loss and metrics
def dense_logits(model, pixels: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """SegFormer predicts at 1/4 resolution; upsample the logits to the target size."""
    return F.interpolate(model(pixel_values=pixels).logits, size=size, mode="bilinear", align_corners=False)


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1 - Dice over the foreground classes; helps because foreground is a minority of pixels."""
    valid = target != IGNORE
    truth = F.one_hot(target.masked_fill(~valid, 0), num_classes=len(LABELS)).movedim(-1, 1)[:, 1:] * valid[:, None]
    probs = logits.float().softmax(dim=1)[:, 1:] * valid[:, None]
    dims = (0, 2, 3)
    support = truth.sum(dims)
    dice = (2 * (probs * truth).sum(dims) + 1e-6) / (probs.sum(dims) + support + 1e-6)
    present = support > 0
    return ((1 - dice) * present).sum() / present.sum().clamp_min(1)


def combined_loss(logits, target, cross_entropy, dice_weight):
    return cross_entropy(logits, target) + dice_weight * dice_loss(logits, target)


@torch.inference_mode()
def validate(model, loader, device, cross_entropy, dice_weight) -> dict:
    """Loss, pixel accuracy, mean IoU and per-class IoU on the letterboxed grid (padding ignored)."""
    model.eval()
    confusion = torch.zeros(len(LABELS) ** 2, dtype=torch.int64, device=device)
    loss_sum, batches = 0.0, 0
    for pixels, target in loader:
        pixels, target = pixels.to(device), target.to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = dense_logits(model, pixels, target.shape[-2:])
        loss_sum += combined_loss(logits.float(), target, cross_entropy, dice_weight).item()
        batches += 1
        valid = target != IGNORE
        confusion += torch.bincount((target[valid] * len(LABELS) + logits.argmax(1)[valid]), minlength=confusion.numel())
    matrix = confusion.reshape(len(LABELS), len(LABELS)).cpu()
    correct = matrix.diag()
    union = matrix.sum(0) + matrix.sum(1) - correct
    present = union > 0
    iou = correct[present].double() / union[present]
    return {"loss": loss_sum / batches, "pixel_accuracy": correct.sum().item() / matrix.sum().item(),
            "mean_iou": iou.mean().item(),
            "per_class_iou": {label: (correct[i].item() / union[i].item() if present[i] else None)
                              for i, label in enumerate(LABELS)},
            "confusion_matrix": matrix.tolist()}


# ---------------------------------------------------------------- inference
class AnimalSegmenter:
    """Loads a trained checkpoint; maps predictions back to the ORIGINAL image size."""

    def __init__(self, checkpoint: Path = SEGMENTER_CHECKPOINT, device: torch.device | None = None) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if tuple(saved["labels"]) != LABELS:
            raise ValueError("SegFormer checkpoint labels do not match the project.")
        self.size = saved["image_size"]
        self.name = saved.get("model_name", "SegFormer-B2")
        self.model = SegformerForSemanticSegmentation(SegformerConfig.from_dict(saved["config"]))
        self.model.load_state_dict(saved["model"])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict_batch(self, images: list[Image.Image]) -> list[Image.Image]:
        """One label map per image ('L', values 0..3) at the image's own width and height."""
        inputs = [segmentation_input(image, self.size) for image in images]        # same policy as training
        pixels = torch.stack([p for p, _ in inputs]).to(self.device)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            logits = self.model(pixel_values=pixels).logits
        logits = F.interpolate(logits.float(), size=(self.size, self.size), mode="bilinear", align_corners=False)
        masks = []
        for image, (_, (left, top, right, bottom)), one in zip(images, inputs, logits):
            one = one[None, :, top:bottom, left:right]                              # drop the letterbox padding
            one = F.interpolate(one, size=(image.height, image.width), mode="bilinear", align_corners=False)
            masks.append(Image.fromarray(one[0].argmax(0).cpu().numpy().astype(np.uint8)))
        return masks

    def predict(self, image: Image.Image) -> Image.Image:
        return self.predict_batch([image])[0]


# ---------------------------------------------------------------- reporting
def render_examples(segmenter: AnimalSegmenter, rows: list[dict], path: Path) -> None:
    """One validation example per class: image, ground-truth mask, predicted mask, predicted foreground."""
    sheet = Image.new("RGB", (4 * 190 + 10, 3 * 170 + 40), "#172125")
    draw = ImageDraw.Draw(sheet)
    for column, title in enumerate(("Original", "Ground truth", "Predicted mask", "Predicted foreground")):
        draw.text((10 + column * 190, 10), title, fill="#F0F6F4")
    for line, name in enumerate(CLASSES):
        row = next(r for r in rows if r["label"] == name)
        image, truth = load_image_and_mask(DATASET, row)
        predicted = segmenter.predict(image)
        panels = (image, Image.fromarray(COLORS[np.asarray(truth)]), Image.fromarray(COLORS[np.asarray(predicted)]),
                  foreground_image(image, predicted, name))
        for column, panel in enumerate(panels):
            tile = ImageOps.contain(panel, (180, 160))
            sheet.paste(tile, (10 + column * 190, 35 + line * 170))
    sheet.save(path)


def time_inference(segmenter: AnimalSegmenter, rows: list[dict], count: int = 50) -> float:
    """End-to-end milliseconds per image (load excluded): letterbox, B2, map back to original size."""
    images = [load_rgb(DATASET / row["path"]) for row in rows[:count]]
    segmenter.predict(images[0])                                                    # warm-up
    start = perf_counter()
    for image in images:
        segmenter.predict(image)
    if segmenter.device.type == "cuda":
        torch.cuda.synchronize()
    return 1000 * (perf_counter() - start) / len(images)


# ---------------------------------------------------------------- training
def train(args) -> None:
    cfg = {**CONFIG, **{k: v for k, v in (("epochs", args.epochs), ("batch_size", args.batch_size),
                                          ("image_size", args.size)) if v}}
    cfg["freeze_encoder"] = cfg["freeze_encoder"] or args.freeze_encoder
    set_seed(cfg["seed"])
    manifest = load_manifest()
    train_rows = limit_rows(rows_of(manifest, "train"), args.limit)
    val_rows = limit_rows(rows_of(manifest, "validation"), args.limit)
    LOG.info("SegFormer-B2 | pretrained: %s", args.pretrained)
    LOG.info("Config: %s | train %d, validation %d images", cfg, len(train_rows), len(val_rows))
    device = get_device()

    config = SegformerConfig.from_pretrained(args.pretrained)
    config.id2label, config.label2id = dict(enumerate(LABELS)), LABEL_IDS
    model = SegformerForSemanticSegmentation.from_pretrained(
        args.pretrained, config=config, ignore_mismatched_sizes=True).to(device)   # new 4-class decoder head
    model.segformer.requires_grad_(not cfg["freeze_encoder"])
    train_loader = dataloader(MaskDataset(train_rows, cfg["image_size"], True), cfg["batch_size"], cfg["workers"],
                              shuffle=True, drop_last=True)
    val_loader = dataloader(MaskDataset(val_rows, cfg["image_size"]), cfg["batch_size"], cfg["workers"])
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in model.segformer.parameters() if p.requires_grad], "lr": cfg["lr_encoder"]},
         {"params": model.decode_head.parameters(), "lr": cfg["lr_decoder"]}], weight_decay=cfg["weight_decay"])
    accum = cfg["accum_steps"]
    steps = len(train_loader) // accum
    scheduler = cosine_with_warmup(optimizer, cfg["epochs"] * steps, cfg["warmup_epochs"] * steps)
    cross_entropy = CrossEntropyLoss(ignore_index=IGNORE, label_smoothing=cfg["label_smoothing"])
    val_entropy = CrossEntropyLoss(ignore_index=IGNORE)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best = [], None
    started = perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        epoch_start = perf_counter()
        model.train()
        loss_sum, seen = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for step, (pixels, target) in enumerate(train_loader, start=1):
            pixels, target = pixels.to(device, non_blocking=True), target.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = dense_logits(model, pixels, target.shape[-2:])
                loss = combined_loss(logits.float(), target, cross_entropy, cfg["dice_weight"])
            scaler.scale(loss / accum).backward()
            if step % accum == 0:
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            loss_sum += loss.item() * len(target)
            seen += len(target)
        scores = validate(model, val_loader, device, val_entropy, cfg["dice_weight"])
        scores.update(epoch=epoch, train_loss=loss_sum / seen, seconds=round(perf_counter() - epoch_start, 1))
        history.append(scores)
        LOG.info("Epoch %02d/%02d | train loss %.4f | val loss %.4f | pixel acc %.2f%% | mIoU %.2f%% | %s | %.0fs",
                 epoch, cfg["epochs"], scores["train_loss"], scores["loss"], 100 * scores["pixel_accuracy"],
                 100 * scores["mean_iou"], {k: round(v, 3) for k, v in scores["per_class_iou"].items() if v is not None},
                 scores["seconds"])
        if best is None or scores["mean_iou"] > best["mean_iou"]:
            best = scores
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    training_seconds = perf_counter() - started
    if use_amp:
        LOG.info("Peak GPU memory: %.2f GiB", torch.cuda.max_memory_allocated() / 2**30)

    torch.save({"image_size": cfg["image_size"], "model_name": "SegFormer-B2", "labels": list(LABELS),
                "config": model.config.to_dict(), "model": best_state, "pretrained": args.pretrained}, args.checkpoint)
    segmenter = AnimalSegmenter(args.checkpoint, device)
    render_examples(segmenter, val_rows, args.metrics.with_name(SEGMENTATION_EXAMPLES.name if args.metrics == SEGMENTATION_METRICS
                                                                else args.metrics.stem + "_examples.png"))
    inference_ms = time_inference(segmenter, val_rows)
    write_json(args.metrics, {
        "model": "SegFormer-B2", "pretrained": args.pretrained, "labels": list(LABELS), "image_size": cfg["image_size"],
        "seed": cfg["seed"], "device": str(device), "config": cfg, "class_ids_from": "image folder (binary masks)",
        "train_count": len(train_rows), "validation_count": len(val_rows), "selection_metric": "validation mIoU",
        "training_seconds": round(training_seconds, 1), "inference_ms_per_image": round(inference_ms, 1),
        "inference_note": "end-to-end predict() per image at original resolution, image loading excluded",
        "best": best, "history": history}, indent=2)
    LOG.info("Best epoch %d | mIoU %.2f%% | training %.1fs | inference %.1f ms/img | %s",
             best["epoch"], 100 * best["mean_iou"], training_seconds, inference_ms, args.checkpoint)


def evaluate_test(args) -> None:
    """Final report numbers on the TEST split (only read here)."""
    set_seed(CONFIG["seed"])
    rows = limit_rows(rows_of(load_manifest(), "test"), args.limit)
    segmenter = AnimalSegmenter(args.checkpoint)
    loader = dataloader(MaskDataset(rows, segmenter.size), CONFIG["batch_size"], CONFIG["workers"])
    scores = validate(segmenter.model, loader, segmenter.device, CrossEntropyLoss(ignore_index=IGNORE), CONFIG["dice_weight"])
    write_json(args.metrics.with_name(args.metrics.stem + "_test.json"), {"split": "test", "count": len(rows), **scores}, indent=2)
    LOG.info("TEST | mIoU %.2f%% | pixel acc %.2f%% | %s", 100 * scores["mean_iou"], 100 * scores["pixel_accuracy"],
             {k: round(v, 3) for k, v in scores["per_class_iou"].items() if v is not None})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pretrained", default=PRETRAINED, help="Hugging Face id or local folder of SegFormer-B2")
    parser.add_argument("--checkpoint", type=Path, default=SEGMENTER_CHECKPOINT)
    parser.add_argument("--metrics", type=Path, default=SEGMENTATION_METRICS)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--size", type=int, help="letterboxed input size (256-320 recommended)")
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--limit", type=int, help="smoke test: only the first N images of every class")
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--image", type=Path, help="segment one image and save a coloured mask PNG")
    parser.add_argument("--output", type=Path, default=Path("segmentation_mask.png"))
    args = parser.parse_args()
    if args.image:
        mask = AnimalSegmenter(args.checkpoint).predict(load_rgb(args.image))
        Image.fromarray(COLORS[np.asarray(mask)]).save(args.output)
        print("saved", args.output)
        return
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(args.metrics.with_suffix(".test.log" if args.evaluate_test else ".log"))
    (evaluate_test if args.evaluate_test else train)(args)


if __name__ == "__main__":
    main()
