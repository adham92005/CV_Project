"""Task 1: fine-tune the Stage-1 parent classifier (ConvNeXt-Tiny, Bird / Cat / Dog).

Train + select the epoch on VALIDATION macro-F1:   python -m cv_project.train
Final numbers on the held-out TEST split (once):   python -m cv_project.train --evaluate-test
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from time import perf_counter

import torch

from .classifier import CHECKPOINT, METRICS, PRETRAINED, build_convnext
from .data import CLASSES, ManifestDataset, limit_rows, load_manifest, rows_of, write_json
from .preprocessing import CLASSIFIER_SIZE, classifier_eval_transform, classifier_train_transform
from .training import (classification_report, dataloader, fine_tune_classifier, get_device,
                       predict_logits, save_prediction_grid, set_seed, setup_logging)

# ---------------------------------------------------------------- config (hyperparameters live here)
CONFIG = {
    "seed": 42,
    "epochs": 12,
    "warmup_epochs": 1,
    "batch_size": 32,          # fits a 6 GB GPU with mixed precision (peak memory is logged)
    "accum_steps": 1,          # raise to 2 and halve batch_size if the GPU runs out of memory
    "lr_backbone": 1e-4,       # small: the pretrained features only need gentle adjustment
    "lr_head": 1e-3,           # larger: the new 3-way head starts from random weights
    "weight_decay": 0.05,
    "label_smoothing": 0.1,
    "workers": 4,
    "image_size": CLASSIFIER_SIZE,
}
LOG = logging.getLogger("cv_project")


def label_of(row: dict) -> int:
    return CLASSES.index(row["label"])


def make_set(rows, size, training):
    transform = classifier_train_transform(size) if training else classifier_eval_transform(size)
    return ManifestDataset(rows, transform, label_of)


def train(args) -> None:
    cfg = {**CONFIG, "epochs": args.epochs or CONFIG["epochs"], "batch_size": args.batch_size or CONFIG["batch_size"]}
    set_seed(cfg["seed"])
    manifest = load_manifest()
    train_rows = limit_rows(rows_of(manifest, "train"), args.limit)
    val_rows = limit_rows(rows_of(manifest, "validation"), args.limit)
    LOG.info("Config: %s", cfg)
    LOG.info("Pretrained weights: %s | train %d images, validation %d images", PRETRAINED, len(train_rows), len(val_rows))
    device = get_device()
    model = build_convnext(len(CLASSES), pretrained=True)
    result = fine_tune_classifier(
        model, make_set(train_rows, cfg["image_size"], True), make_set(val_rows, cfg["image_size"], False),
        [label_of(r) for r in train_rows], list(CLASSES), cfg, device)

    predictions = result["logits"].argmax(1).numpy()
    report = classification_report(result["labels"].numpy(), predictions, list(CLASSES))
    probabilities = result["logits"].softmax(1)
    confidences = probabilities.max(1).values.tolist()
    # Example predictions: the first 4 validation images of every class, with the model's confidence.
    chosen = [i for name in CLASSES for i in [j for j, r in enumerate(val_rows) if r["label"] == name][:4]]
    examples = [{**val_rows[i], "prediction": CLASSES[predictions[i]], "confidence": confidences[i]} for i in chosen]
    save_prediction_grid([val_rows[i] for i in chosen], [val_rows[i]["label"] for i in chosen],
                         [CLASSES[predictions[i]] for i in chosen], [confidences[i] for i in chosen],
                         args.metrics.with_name(args.metrics.stem + "_examples.png"))

    torch.save({"classes": list(CLASSES), "image_size": cfg["image_size"], "model": result["state"],
                "pretrained": PRETRAINED}, args.checkpoint)
    correct = int(round(report["accuracy"] * len(val_rows)))
    write_json(args.metrics, {
        "model": "ConvNeXt-Tiny", "pretrained": PRETRAINED, "training": "full fine-tuning (backbone unfrozen)",
        "classes": list(CLASSES), "device": str(device), "image_size": cfg["image_size"], "seed": cfg["seed"],
        "config": cfg, "train_count": len(train_rows), "validation_count": len(val_rows),
        "selection_metric": "validation macro-F1", "best_epoch": result["best_epoch"],
        "validation_accuracy": report["accuracy"], "validation_correct": correct, "macro_f1": report["macro_f1"],
        "per_class": report["per_class"], "confusion_matrix": report["confusion_matrix"],
        "class_counts_before": result["class_counts_before"], "class_counts_after_sampler": result["class_counts_after_sampler"],
        "examples": examples, "history": result["history"], "training_seconds": result["training_seconds"],
        "inference_ms_per_image": result["inference_ms_per_image"],
        "inference_note": "validation pass time per image, includes image loading + preprocessing",
    }, indent=2)
    LOG.info("Best epoch %d | val accuracy %.2f%% | macro-F1 %.4f | training time %.1fs | inference %.1f ms/img",
             result["best_epoch"], 100 * report["accuracy"], report["macro_f1"], result["training_seconds"],
             result["inference_ms_per_image"])
    LOG.info("Checkpoint %s | metrics %s", args.checkpoint, args.metrics)


def evaluate_test(args) -> None:
    """Final report numbers: the test split is only read here, never during training."""
    cfg = CONFIG
    set_seed(cfg["seed"])
    manifest = load_manifest()
    rows = limit_rows(rows_of(manifest, "test"), args.limit)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_convnext(len(CLASSES))
    model.load_state_dict(saved["model"])
    device = get_device()
    loader = dataloader(make_set(rows, saved["image_size"], False), cfg["batch_size"], cfg["workers"])
    logits, labels, seconds = predict_logits(model.to(device), loader, device)
    report = classification_report(labels.numpy(), logits.argmax(1).numpy(), list(CLASSES))
    out = args.metrics.with_name(args.metrics.stem + "_test.json")
    write_json(out, {"split": "test", "count": len(rows), **report, "inference_ms_per_image": round(1000 * seconds / len(rows), 2)}, indent=2)
    LOG.info("TEST | accuracy %.2f%% | macro-F1 %.4f | %s", 100 * report["accuracy"], report["macro_f1"], out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--metrics", type=Path, default=METRICS)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--limit", type=int, help="smoke test: only the first N images of every class")
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(args.metrics.with_suffix(".test.log" if args.evaluate_test else ".log"))
    started = perf_counter()
    (evaluate_test if args.evaluate_test else train)(args)
    LOG.info("Total wall time %.1fs", perf_counter() - started)


if __name__ == "__main__":
    main()
