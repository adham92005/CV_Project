from __future__ import annotations

import argparse
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from .classifier import CHECKPOINT, METRICS, ImagePreprocessor, build_model
from .data import CLASSES, DATASET, IMAGE_SIZE, MANIFEST, read_json, write_json

LOG = logging.getLogger(__name__)


class AnimalImages(Dataset):
    def __init__(self, dataset: Path, rows: list[dict], preprocess: ImagePreprocessor) -> None:
        self.dataset = dataset
        self.rows = rows
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        return self.preprocess.load(self.dataset / row["path"]), CLASSES.index(row["label"])


@torch.no_grad()
def extract_features(model, loader, preprocess, device, split):
    features, labels = [], []
    for step, (images, targets) in enumerate(loader, start=1):
        pixels = preprocess.normalize(images, device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            embeddings = model.classifier[:-1](model.avgpool(model.features(pixels)))
        features.append(embeddings.float())
        labels.append(targets.to(device))
        if step == 1 or step % 25 == 0 or step == len(loader):
            LOG.info("%s features | batch %d/%d", split, step, len(loader))
    return torch.cat(features), torch.cat(labels)


def save_checkpoint(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(data, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def train(args: argparse.Namespace) -> dict:
    started = perf_counter()
    manifest = read_json(args.manifest)
    seed = manifest["seed"]
    torch.manual_seed(seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOG.info("ConvNeXt-Tiny | %s | %dx%d | seed %d", device, args.image_size, args.image_size, seed)
    LOG.info("ImageNet-pretrained backbone frozen | training the three-class linear head")
    model = build_model(pretrained=True, weights_file=args.weights_file)
    model.to(device=device, memory_format=torch.channels_last).eval()
    model.requires_grad_(False)
    head = model.classifier[-1].requires_grad_(True)
    preprocess = ImagePreprocessor(args.image_size)

    prepared = {}
    for split in ("train", "validation"):
        dataset = AnimalImages(args.dataset, manifest["splits"][split], preprocess)
        loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers)
        prepared[split] = extract_features(model, loader, preprocess, device, split)

    train_features, train_labels = prepared["train"]
    val_features, val_labels = prepared["validation"]
    train_loader = DataLoader(TensorDataset(train_features, train_labels), batch_size=256, shuffle=True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.003)
    criterion = nn.CrossEntropyLoss()
    history = []
    best_accuracy = -1.0
    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        training_loss = 0.0
        training_correct = 0
        for features, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = head(features)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            training_loss += loss.item() * len(targets)
            training_correct += (logits.argmax(1) == targets).sum().item()
        with torch.no_grad():
            val_logits = head(val_features)
            val_loss = criterion(val_logits, val_labels).item()
            val_accuracy = (val_logits.argmax(1) == val_labels).float().mean().item()
        result = {
            "epoch": epoch,
            "train_loss": training_loss / len(train_labels),
            "train_accuracy": training_correct / len(train_labels),
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
        }
        history.append(result)
        LOG.info("Epoch %02d/%02d | train accuracy %.2f%% | validation accuracy %.2f%% | validation loss %.4f",
                 epoch, args.epochs, 100 * result["train_accuracy"], 100 * val_accuracy, val_loss)
        if (val_accuracy, -val_loss) > (best_accuracy, -best_loss):
            best_accuracy, best_loss, best_epoch = val_accuracy, val_loss, epoch
            best_head = {key: value.detach().clone() for key, value in head.state_dict().items()}

    head.load_state_dict(best_head)
    with torch.no_grad():
        probabilities = head(val_features).softmax(1)
        predictions = probabilities.argmax(1)
        matrix = torch.bincount(val_labels * len(CLASSES) + predictions, minlength=len(CLASSES) ** 2)
        matrix = matrix.reshape(len(CLASSES), len(CLASSES)).tolist()
        confidences = probabilities.max(1).values.tolist()
    examples = []
    covered = set()
    for row, prediction, confidence in zip(manifest["splits"]["validation"], predictions.tolist(), confidences):
        label = row["label"]
        if label not in covered:
            examples.append({**row, "prediction": CLASSES[prediction], "confidence": confidence})
            covered.add(label)

    correct = sum(matrix[index][index] for index in range(len(CLASSES)))
    result = {
        "model": "ConvNeXt-Tiny",
        "training": "ImageNet-pretrained frozen backbone with a trained linear head",
        "classes": list(CLASSES),
        "device": str(device),
        "image_size": args.image_size,
        "seed": seed,
        "split_counts": manifest["counts"],
        "best_epoch": best_epoch,
        "validation_accuracy": correct / len(val_labels),
        "validation_correct": correct,
        "validation_count": len(val_labels),
        "confusion_matrix": matrix,
        "examples": examples,
        "history": history,
        "training_seconds": round(perf_counter() - started, 1),
    }
    save_checkpoint(args.checkpoint, {
        "classes": list(CLASSES),
        "image_size": args.image_size,
        "model": model.cpu().state_dict(),
    })
    write_json(args.metrics, result, indent=2)
    LOG.info("Best validation accuracy %.2f%% (%d/%d) at epoch %d",
             100 * result["validation_accuracy"], correct, len(val_labels), best_epoch)
    LOG.info("Training time %.1f seconds", result["training_seconds"])
    LOG.info("Checkpoint %s", args.checkpoint)
    LOG.info("Validation metrics %s", args.metrics)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and validate the Part A ConvNeXt-Tiny classifier.")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--metrics", type=Path, default=METRICS)
    parser.add_argument("--weights-file", type=Path, help="Local ImageNet-1K ConvNeXt-Tiny weights.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.image_size < 32 or args.workers < 0:
        parser.error("Epochs, batch size and threads must be positive, image size must be at least 32, and workers cannot be negative.")
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(args.metrics.with_suffix(".log"), mode="w", encoding="utf-8")],
    )
    train(args)


if __name__ == "__main__":
    main()
