"""Task 5: cat and dog BREED recognition, one fine-tuned ConvNeXt-Tiny per input variant.

    python -m cv_project.breed --variant original      A: the original image
    python -m cv_project.breed --variant segmented     B: SegFormer-B2 predicted foreground, black background
    python -m cv_project.breed --variant original --evaluate-test        final numbers (test split, once)

One model classifies ALL 30 breeds (9 cat + 21 dog) together. Stage 1 already tells us the parent class, so
at inference the logits of the other parent's breeds are removed before the softmax (see BreedClassifier).
Each breed has about 100 training images, which is enough for plain fine-tuning; the metric-learning fallback
of Task 4 is not needed. Recipe, augmentation, class balancing and macro-F1 selection are the same as Task 1.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image

from .classifier import PRETRAINED, build_convnext
from .data import ARTIFACTS, DATASET, SEGMENTER_CHECKPOINT as SEGMENTER_WEIGHTS, load_manifest, rows_of, write_json
from .few_shot import calibrate_threshold, embed_files, select
from .preprocessing import (FEWSHOT_SIZE, fewshot_eval_transform, fewshot_train_transform, foreground_image,
                            has_foreground)
from .segmentation import AnimalSegmenter
from .training import (FileDataset, build_cache, classification_report, dataloader, fine_tune_classifier,
                       get_device, predict_logits, save_prediction_grid, set_seed, setup_logging)

# ---------------------------------------------------------------- config (hyperparameters live here)
CONFIG = {
    "seed": 42,
    "epochs": 15,
    "warmup_epochs": 1,
    "batch_size": 32,
    "accum_steps": 1,
    "lr_backbone": 1e-4,
    "lr_head": 1e-3,
    "weight_decay": 0.05,
    "label_smoothing": 0.1,
    "workers": 4,
}
VARIANTS = ("original", "segmented")
PARENTS = ("Cat", "Dog")
LOG = logging.getLogger("cv_project")


def default_checkpoint(variant: str) -> Path:
    return ARTIFACTS / f"breed_{variant}.pt"


def breed_classes(manifest: dict) -> tuple[list[str], list[str]]:
    """All breed names (cats first, then dogs, each sorted) and the parent class of each."""
    names, parents = [], []
    for parent in PARENTS:
        for breed in sorted({r["subclass"] for r in rows_of(manifest, "train", parent)}):
            names.append(breed)
            parents.append(parent)
    assert len(set(names)) == len(names), "breed names must be unique across cats and dogs"
    return names, parents


def segmented_input(image: Image.Image, mask: Image.Image, parent: str) -> Image.Image | None:
    """Variant B: predicted pixels of the parent class kept, everything else black. None if the mask has none."""
    return foreground_image(image, mask, parent) if has_foreground(mask, parent) else None


def breed_preparer(weights: Path):
    def make():
        segmenter = AnimalSegmenter(weights)
        return lambda images, rows: [segmented_input(image, mask, row["label"])
                                     for image, mask, row in zip(images, segmenter.predict_batch(images), rows)]
    return make


def parent_mask(parents: list[str], parent: str) -> torch.Tensor:
    """True for the breeds of `parent`; the rest are removed from the logits at inference."""
    return torch.tensor([p == parent for p in parents])


def masked_predictions(logits: torch.Tensor, rows: list[dict], parents: list[str]) -> torch.Tensor:
    keep = torch.stack([parent_mask(parents, row["label"]) for row in rows])
    return logits.masked_fill(~keep, float("-inf")).argmax(1)


def files_for(variant: str, rows: list[dict], cache: dict | None):
    """Rows that have an input for this variant, and the file of each (original image or cached PNG)."""
    if variant == "original":
        return rows, [DATASET / r["path"] for r in rows]
    kept = [r for r in rows if cache[r["path"]] is not None]
    return kept, [cache[r["path"]] for r in kept]


def prepare_rows(args, cfg, manifest, splits):
    names, parents = breed_classes(manifest)
    rows = {s: select([r for r in rows_of(manifest, s) if r["label"] in PARENTS], set(names), args.limit) for s in splits}
    cache = None
    if args.variant == "segmented":
        everything = [r for s in splits for r in rows[s]]
        cache = build_cache("breed_segmented", everything, args.out / "breed_cache", args.segmenter, breed_preparer(args.segmenter))
    out, cover = {}, {}
    for split, split_rows in rows.items():
        out[split] = files_for(args.variant, split_rows, cache)
        cover[split] = {"rows": len(split_rows), "used": len(out[split][0]), "missed": len(split_rows) - len(out[split][0])}
    return names, parents, out, cover


def make_set(files, rows, names, training):
    transform = fewshot_train_transform(FEWSHOT_SIZE) if training else fewshot_eval_transform(FEWSHOT_SIZE)
    return FileDataset(files, transform, [names.index(r["subclass"]) for r in rows])


def reports(logits, labels, rows, names, parents):
    """Unmasked (30-way) and parent-known (other parent's breeds removed) reports, plus accuracy per parent."""
    plain = classification_report(labels.numpy(), logits.argmax(1).numpy(), names)
    guided_predictions = masked_predictions(logits, rows, parents)
    guided = classification_report(labels.numpy(), guided_predictions.numpy(), names)
    guided["per_parent_accuracy"] = {p: float(sum(int(guided_predictions[i]) == int(labels[i]) for i, r in enumerate(rows) if r["label"] == p)
                                              / max(1, sum(r["label"] == p for r in rows))) for p in PARENTS}
    plain["breed_in_wrong_parent"] = float(sum(parents[int(logits.argmax(1)[i])] != r["label"] for i, r in enumerate(rows)) / len(rows))
    return plain, guided


def train(args) -> None:
    cfg = {**CONFIG, **{k: v for k, v in (("epochs", args.epochs), ("batch_size", args.batch_size)) if v}}
    set_seed(cfg["seed"])
    manifest = load_manifest()
    names, parents, data, cover = prepare_rows(args, cfg, manifest, ("train", "validation"))
    (train_rows, train_files), (val_rows, val_files) = data["train"], data["validation"]
    LOG.info("Breed classifier, variant %s | %d breeds (%d cat, %d dog) | config %s", args.variant, len(names),
             parents.count("Cat"), parents.count("Dog"), cfg)
    LOG.info("Pretrained weights: %s | coverage %s", PRETRAINED, cover)
    device = get_device()
    model = build_convnext(len(names), pretrained=True)
    train_labels = [names.index(r["subclass"]) for r in train_rows]
    result = fine_tune_classifier(model, make_set(train_files, train_rows, names, True),
                                  make_set(val_files, val_rows, names, False), train_labels, names, cfg, device)
    plain, guided = reports(result["logits"], result["labels"], val_rows, names, parents)

    # Examples with the parent known (what the pipeline does): first 12 validation images of distinct breeds.
    guided_predictions = masked_predictions(result["logits"], val_rows, parents)
    confidences = result["logits"].masked_fill(~torch.stack([parent_mask(parents, r["label"]) for r in val_rows]),
                                               float("-inf")).softmax(1).max(1).values
    first = {}
    for i, r in enumerate(val_rows):
        first.setdefault(r["subclass"], i)
    chosen = list(first.values())[:12] + list(first.values())[-12:]
    save_prediction_grid([val_rows[i] for i in chosen], [val_rows[i]["subclass"] for i in chosen],
                         [names[int(guided_predictions[i])] for i in chosen], [float(confidences[i]) for i in chosen],
                         args.metrics.with_name(args.metrics.stem + "_examples.png"), columns=6)

    # Threshold for test_individual.py (cosine similarity of penultimate features of two images of the SAME breed),
    # calibrated per parent on VALIDATION pairs of the breeds this model was trained on -> optimistic for unseen breeds.
    model.load_state_dict(result["state"])
    model.to(device)
    vectors = embed_files(model, val_files, device, cfg["workers"], features=penultimate, transform=fewshot_eval_transform(FEWSHOT_SIZE))
    calibration = {}
    for parent in PARENTS:
        indices = [i for i, r in enumerate(val_rows) if r["label"] == parent]
        calibration[parent] = calibrate_threshold(vectors[indices], [val_rows[i] for i in indices])
    torch.save({"variant": args.variant, "classes": names, "parents": parents, "image_size": FEWSHOT_SIZE,
                "model": result["state"], "thresholds": {p: c["threshold"] for p, c in calibration.items()}, "calibration": calibration,
                "pretrained": PRETRAINED, "prepared_with": str(args.segmenter) if args.variant == "segmented" else None},
               args.checkpoint)
    index_file = args.out / "breed_cache" / "breed_segmented" / "index.json"
    prepare_ms = None
    if args.variant == "segmented":
        from .data import read_json
        info = read_json(index_file)
        prepare_ms = round(1000 * info["seconds"] / max(1, info["images"]), 1)
    write_json(args.metrics, {
        "model": "ConvNeXt-Tiny", "variant": args.variant, "pretrained": PRETRAINED, "training": "full fine-tuning",
        "input": "original image" if args.variant == "original" else "SegFormer-B2 predicted foreground, black background",
        "prepared_with": str(args.segmenter) if args.variant == "segmented" else None, "device": str(device), "config": cfg,
        "classes": names, "parents": parents, "coverage": cover, "selection_metric": "validation macro-F1 (30-way)",
        "best_epoch": result["best_epoch"], "validation_30way": plain, "validation_parent_known": guided,
        "class_counts_before": result["class_counts_before"], "class_counts_after_sampler": result["class_counts_after_sampler"],
        "threshold_calibration": calibration,
        "threshold_note": "per-parent cosine threshold calibrated on validation pairs of the TRAINED breeds; "
                          "optimistic for truly unseen breeds",
        "training_seconds": result["training_seconds"], "inference_ms_per_image": result["inference_ms_per_image"],
        "inference_note": "validation pass per image, includes image loading + preprocessing",
        "prepare_ms_per_image": prepare_ms, "history": result["history"]}, indent=2)
    LOG.info("Best epoch %d | 30-way accuracy %.2f%% macro-F1 %.4f | parent known: accuracy %.2f%% macro-F1 %.4f | training %.1fs",
             result["best_epoch"], 100 * plain["accuracy"], plain["macro_f1"], 100 * guided["accuracy"], guided["macro_f1"],
             result["training_seconds"])


def evaluate_test(args) -> None:
    """Final report numbers on the TEST split (only read here)."""
    cfg = CONFIG
    set_seed(cfg["seed"])
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    names, parents, data, cover = prepare_rows(args, cfg, load_manifest(), ("test",))
    rows, files = data["test"]
    model = build_convnext(len(names))
    model.load_state_dict(saved["model"])
    device = get_device()
    loader = dataloader(make_set(files, rows, names, False), cfg["batch_size"], cfg["workers"])
    logits, labels, seconds = predict_logits(model.to(device), loader, device)
    plain, guided = reports(logits, labels, rows, names, parents)
    write_json(args.metrics.with_name(args.metrics.stem + "_test.json"),
               {"split": "test", "variant": args.variant, "coverage": cover, "test_30way": plain, "test_parent_known": guided,
                "inference_ms_per_image": round(1000 * seconds / len(rows), 2)}, indent=2)
    LOG.info("TEST | 30-way accuracy %.2f%% macro-F1 %.4f | parent known: accuracy %.2f%% macro-F1 %.4f",
             100 * plain["accuracy"], plain["macro_f1"], 100 * guided["accuracy"], guided["macro_f1"])


# ---------------------------------------------------------------- inference
def penultimate(model, images):
    """The 768-d feature vector right before the final linear layer (the breed 'embedding')."""
    return model.classifier[:-1](model.avgpool(model.features(images)))


class BreedClassifier:
    """Loads one trained checkpoint (A or B). Inputs are already-prepared PIL images (the original image for
    A, the black-background foreground for B)."""

    def __init__(self, checkpoint: Path, device: torch.device | None = None) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.classes, self.parents, self.thresholds = saved["classes"], saved["parents"], saved["thresholds"]
        self.calibration = saved.get("calibration")
        self.model = build_convnext(len(self.classes))
        self.model.load_state_dict(saved["model"])
        self.model.to(self.device).eval()
        self.transform = fewshot_eval_transform(saved["image_size"])      # same transform as training-time evaluation

    def _pixels(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def predict(self, image: Image.Image, parent: str, top: int = 3) -> list[tuple[str, float]]:
        """Top breeds of `parent`: the other parent's logits are removed before the softmax."""
        logits = self.model(self._pixels(image))[0].cpu()
        logits = logits.masked_fill(~parent_mask(self.parents, parent), float("-inf"))
        values, indices = logits.softmax(0).topk(top)
        return [(self.classes[i], v) for i, v in zip(indices.tolist(), values.tolist())]

    @torch.inference_mode()
    def embed(self, image: Image.Image) -> torch.Tensor:
        """L2-normalised penultimate features, used to compare breeds the model was never trained on."""
        return torch.nn.functional.normalize(penultimate(self.model, self._pixels(image))[0], dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--out", type=Path, default=ARTIFACTS, help="where checkpoints, metrics and the cache go")
    parser.add_argument("--segmenter", type=Path, default=SEGMENTER_WEIGHTS)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--limit", type=int, help="smoke test: at most N images per breed and split")
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.checkpoint = args.out / f"breed_{args.variant}.pt"
    args.metrics = args.out / f"breed_{args.variant}.json"
    setup_logging(args.metrics.with_suffix(".test.log" if args.evaluate_test else ".log"))
    started = perf_counter()
    (evaluate_test if args.evaluate_test else train)(args)
    LOG.info("Total wall time %.1fs", perf_counter() - started)


if __name__ == "__main__":
    main()
