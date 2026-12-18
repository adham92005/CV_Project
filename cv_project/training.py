"""Small helpers shared by every training script: seeds, device, logging, and the
fine-tuning loop used by both the parent classifier and the breed classifier."""
from __future__ import annotations

import logging
import math
import random
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .data import DATASET, flat_name, read_json, write_json
from .preprocessing import load_rgb

LOG = logging.getLogger("cv_project")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        LOG.info("Device: %s (%.1f GiB VRAM), mixed precision ON", props.name, props.total_memory / 2**30)
    else:
        LOG.info("Device: CPU (mixed precision off, training will be slow)")
    return device


def setup_logging(log_path: Path) -> None:
    """Log to the console AND to a .log file next to the metrics JSON."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for noisy in ("httpx", "httpcore", "huggingface_hub"):   # download chatter would bury the epoch lines
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", force=True,
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_path, mode="w", encoding="utf-8")])


class FileDataset(Dataset):
    """Images from a list of file paths (originals or cached PNGs), with an optional integer label each."""

    def __init__(self, files: list[Path], transform, labels: list[int] | None = None) -> None:
        self.files, self.transform, self.labels = files, transform, labels or [0] * len(files)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        return self.transform(load_rgb(self.files[index])), self.labels[index]   # load_rgb: EXIF-corrected RGB


def build_cache(name: str, rows: list[dict], cache_dir: Path, weights: Path, make_preparer) -> dict:
    """Prepare slow inputs (detector crops, segmented images) once and store them as PNG files.

    `make_preparer()` loads the model and returns `prepare(images, rows) -> list of PIL image or None`.
    Returns {row path: cached file or None}. The cache is rebuilt if the weights file changes."""
    folder = cache_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    index_file = folder / "index.json"
    signature = {"name": weights.name, "size": weights.stat().st_size}
    index = read_json(index_file) if index_file.exists() else None
    if index is None or index["weights"] != signature:
        for old in folder.glob("*.png"):
            old.unlink()
        index = {"weights": signature, "files": {}, "seconds": 0.0, "images": 0}
    todo = [row for row in rows if row["path"] not in index["files"]]
    if todo:
        LOG.info("Preparing %d %s images (cached as PNG in %s)", len(todo), name, folder)
        prepare = make_preparer()
        for start in range(0, len(todo), 16):
            batch = todo[start:start + 16]
            began = perf_counter()
            prepared = prepare([load_rgb(DATASET / row["path"]) for row in batch], batch)
            for row, image in zip(batch, prepared):
                file = flat_name(row["path"]) + ".png"
                if image is not None:
                    image.save(folder / file)
                index["files"][row["path"]] = file if image is not None else None
            index["seconds"] += perf_counter() - began
            index["images"] += len(batch)
            if (start // 16) % 50 == 0:
                LOG.info("  prepared %d/%d", start + len(batch), len(todo))
        write_json(index_file, index)
    return {path: (folder / file if file else None) for path, file in index["files"].items()}


def dataloader(dataset, batch_size, workers, *, shuffle=False, sampler=None, drop_last=False) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, sampler=sampler, drop_last=drop_last,
                      num_workers=workers, pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)


def balanced_sampler(labels: list[int], seed: int) -> WeightedRandomSampler:
    """Draw every class equally often: a sample's weight is 1 / (size of its class).
    This counters the Bird >> Dog >> Cat imbalance without changing the loss."""
    counts = Counter(labels)
    weights = [1.0 / counts[label] for label in labels]
    return WeightedRandomSampler(weights, num_samples=len(labels), replacement=True,
                                 generator=torch.Generator().manual_seed(seed))


def cosine_with_warmup(optimizer, total_steps: int, warmup_steps: int):
    """Learning rate rises linearly for `warmup_steps`, then follows a half cosine down to 0."""
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def classification_report(y_true, y_pred, names: list[str]) -> dict:
    """Accuracy, macro-F1, per-class precision/recall/F1 and the confusion matrix (rows = actual)."""
    ids = list(range(len(names)))
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=ids, zero_division=0)
    return {
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "macro_f1": float(f1.mean()),
        "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                             "f1": float(f1[i]), "support": int(support[i])} for i, name in enumerate(names)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=ids).tolist(),
    }


@torch.no_grad()
def predict_logits(model, loader, device):
    """Run the model over a loader; returns (logits, labels, seconds)."""
    model.eval()
    logits, labels = [], []
    start = perf_counter()
    for images, targets in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(images.to(device, non_blocking=True))
        logits.append(out.float().cpu())
        labels.append(targets)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return torch.cat(logits), torch.cat(labels), perf_counter() - start


def save_prediction_grid(rows, truths, predictions, confidences, path: Path, columns: int = 4, tile: int = 200) -> None:
    """Contact sheet of validation images, captioned 'actual -> predicted (confidence)'."""
    from PIL import Image, ImageDraw, ImageOps

    from .data import DATASET
    from .preprocessing import load_rgb

    height = tile + 34
    sheet = Image.new("RGB", (columns * tile, ((len(rows) + columns - 1) // columns) * height), "#172125")
    draw = ImageDraw.Draw(sheet)
    for index, (row, truth, prediction, confidence) in enumerate(zip(rows, truths, predictions, confidences)):
        x, y = (index % columns) * tile, (index // columns) * height
        picture = ImageOps.contain(load_rgb(DATASET / row["path"]), (tile, tile))
        sheet.paste(picture, (x + (tile - picture.width) // 2, y + (tile - picture.height) // 2))
        colour = "#9CDEC0" if prediction == truth else "#F4BD91"
        draw.text((x + 4, y + tile + 2), f"{truth[:26]}", fill="#F0F6F4")
        draw.text((x + 4, y + tile + 16), f"-> {prediction[:22]} ({confidence:.0%})", fill=colour)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def fine_tune_classifier(model, train_set, val_set, train_labels, class_names, cfg, device):
    """Fine-tune the WHOLE network (backbone + new head) and keep the epoch with the best validation macro-F1.

    Recipe: AdamW with a smaller learning rate for the pretrained backbone than for the new head,
    cosine schedule with warm-up, label smoothing, class-balanced sampling, mixed precision, and
    optional gradient accumulation when the batch does not fit in VRAM.
    """
    model.to(device)
    sampler = balanced_sampler(train_labels, cfg["seed"])
    before = dict(Counter(class_names[i] for i in train_labels))
    after = dict(Counter(class_names[train_labels[i]] for i in balanced_sampler(train_labels, cfg["seed"])))
    LOG.info("Class counts in the train split (before): %s", before)
    LOG.info("Class counts drawn in one epoch by the balanced sampler (after): %s", after)

    train_loader = dataloader(train_set, cfg["batch_size"], cfg["workers"], sampler=sampler, drop_last=True)
    val_loader = dataloader(val_set, cfg["batch_size"], cfg["workers"])
    head = list(model.classifier[-1].parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": cfg["lr_backbone"]},
                                   {"params": head, "lr": cfg["lr_head"]}], weight_decay=cfg["weight_decay"])
    accum = cfg.get("accum_steps", 1)
    steps_per_epoch = len(train_loader) // accum
    scheduler = cosine_with_warmup(optimizer, cfg["epochs"] * steps_per_epoch, cfg["warmup_epochs"] * steps_per_epoch)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    eval_criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best = [], {"macro_f1": -1.0, "loss": float("inf")}
    started = perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        epoch_start = perf_counter()
        model.train()
        loss_sum = correct = seen = 0
        optimizer.zero_grad(set_to_none=True)
        for step, (images, targets) in enumerate(train_loader, start=1):
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)
            scaler.scale(loss / accum).backward()
            if step % accum == 0:
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            loss_sum += loss.item() * len(targets)
            correct += (logits.argmax(1) == targets).sum().item()
            seen += len(targets)
        logits, labels, _ = predict_logits(model, val_loader, device)
        report = classification_report(labels.numpy(), logits.argmax(1).numpy(), class_names)
        val_loss = eval_criterion(logits, labels).item()
        row = {"epoch": epoch, "train_loss": loss_sum / seen, "train_accuracy": correct / seen,
               "validation_loss": val_loss, "validation_accuracy": report["accuracy"],
               "validation_macro_f1": report["macro_f1"], "seconds": round(perf_counter() - epoch_start, 1)}
        history.append(row)
        LOG.info("Epoch %02d/%02d | train loss %.4f acc %.2f%% | val loss %.4f acc %.2f%% macro-F1 %.4f | %.0fs",
                 epoch, cfg["epochs"], row["train_loss"], 100 * row["train_accuracy"], val_loss,
                 100 * report["accuracy"], report["macro_f1"], row["seconds"])
        if (report["macro_f1"], -val_loss) > (best["macro_f1"], -best["loss"]):
            best = {"macro_f1": report["macro_f1"], "loss": val_loss, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    training_seconds = perf_counter() - started
    if device.type == "cuda":
        LOG.info("Peak GPU memory: %.2f GiB", torch.cuda.max_memory_allocated() / 2**30)

    model.load_state_dict(best["state"])
    logits, labels, seconds = predict_logits(model, val_loader, device)   # final pass with the best weights
    return {"state": best["state"], "best_epoch": best["epoch"], "history": history, "logits": logits,
            "labels": labels, "training_seconds": round(training_seconds, 1),
            "inference_ms_per_image": round(1000 * seconds / len(labels), 2),
            "class_counts_before": before, "class_counts_after_sampler": after}
