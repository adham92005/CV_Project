"""Task 4: bird SPECIES recognition by metric learning (few-shot), trained twice with identical settings.

    python -m cv_project.few_shot --variant detected     A: input = YOLO bird crop
    python -m cv_project.few_shot --variant segmented    B: input = SegFormer-B2 bird, black background
    python -m cv_project.few_shot --variant detected --evaluate-test      final numbers (test split, once)

Idea
----
A ConvNeXt-Tiny (ImageNet-pretrained) with a 256-d projection head maps an image to an L2-normalised
embedding. It is trained on BASE species only with a batch-hard TRIPLET loss: every batch holds P species x
K images; for each image the farthest image of the same species (hardest positive) must be closer than the
closest image of another species (hardest negative) by a margin. 20% of the species are NOVEL: never used
in a gradient step. They simulate unseen species: a novel species is described by the L2-normalised mean
embedding (prototype) of K support images from the train split, and a query is assigned to the prototype
with the highest cosine similarity. Validation = N-way K-shot episodes on novel species (queries from the
validation split). The same-species vs different-species cosine similarities of novel validation images
also calibrate the "same species" threshold used by test_individual.py.
"""
from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .classifier import PRETRAINED, build_convnext
from .data import ARTIFACTS, SEGMENTER_CHECKPOINT as SEGMENTER_WEIGHTS, fingerprint, load_manifest, read_json, rows_of, write_json
from .detection import WEIGHTS as DETECTOR_WEIGHTS, BirdDetector
from .preprocessing import (FEWSHOT_SIZE, crop_to_foreground, fewshot_eval_transform, fewshot_train_transform,
                            foreground_image, has_foreground, limit_side, padded_crop)
from .segmentation import AnimalSegmenter
from .training import FileDataset, build_cache, cosine_with_warmup, get_device, set_seed, setup_logging

# ---------------------------------------------------------------- config (hyperparameters live here)
CONFIG = {
    "seed": 42,
    "epochs": 25,
    "classes_per_batch": 8,        # P: species per batch
    "images_per_class": 4,         # K: images per species  -> batch of 32, fits 6 GB with mixed precision
    "margin": 0.3,                 # triplet margin (Euclidean distance between unit vectors, range 0..2)
    "embedding_dim": 256,
    "lr_backbone": 1e-4,
    "lr_head": 1e-3,
    "weight_decay": 0.05,
    "warmup_epochs": 1,
    "novel_fraction": 0.2,         # 39 of 195 bird species are held out as "unseen"
    "ways": 5,                     # N of the N-way K-shot episodes
    "queries": 5,                  # query images per species in an episode (validation has >= 6 per species)
    "val_episodes": 200,           # per-epoch validation (fast)
    "final_episodes": 1000,        # final report
    "prototype_shots": 5,          # support images per species stored in the checkpoint
    "workers": 4,
}
VARIANTS = ("detected", "segmented")
SPLIT_FILE = ARTIFACTS / "fewshot_subclass_split.json"
LOG = logging.getLogger("cv_project")


# ---------------------------------------------------------------- base / novel species split
def default_checkpoint(variant: str) -> Path:
    return ARTIFACTS / f"bird_fewshot_{variant}.pt"


def subclass_split(manifest: dict, path: Path, fraction: float, seed: int) -> dict:
    """Deterministic base/novel split of the bird SPECIES (not of images). It is written once and checked
    against a fresh derivation every time afterwards; splits.json is never touched."""
    names = sorted({row["subclass"] for row in rows_of(manifest, "train", "Bird")})
    shuffled = names[:]
    random.Random(seed).shuffle(shuffled)
    novel_count = round(fraction * len(names))
    split = {"seed": seed, "novel_fraction": fraction, "manifest_sha256": fingerprint()["sha256"],
             "base": sorted(shuffled[novel_count:]), "novel": sorted(shuffled[:novel_count])}
    if path.exists():
        if read_json(path) != split:
            raise SystemExit(f"{path} does not match the deterministic split derived from splits.json. Investigate.")
    else:
        write_json(path, split, indent=1)
    return split


# ---------------------------------------------------------------- input preparation (same code for training and inference)
def detected_input_from_box(image: Image.Image, box) -> Image.Image | None:
    """Variant A input: the detector box + 10% padding, cut from the ORIGINAL image."""
    crop = padded_crop(image, box, pad=0.10)
    return None if crop is None else limit_side(crop)


def detected_input(image: Image.Image, detector: BirdDetector) -> Image.Image | None:
    """Variant A: crop of the most confident bird box. None if no bird is found."""
    found = detector.detect(image)
    return None if found is None else detected_input_from_box(image, found[0])


def segmented_input(image: Image.Image, mask: Image.Image) -> Image.Image | None:
    """Variant B: predicted bird pixels kept, everything else black, cropped to the mask's bounding box.
    None if the mask has no bird pixel."""
    if not has_foreground(mask, "Bird"):
        return None
    return limit_side(crop_to_foreground(foreground_image(image, mask, "Bird"), mask, "Bird"))


def bird_preparer(variant: str, weights: Path):
    """Factory for training.build_cache: loads the detector (A) or segmenter (B) and prepares a batch."""
    def make():
        if variant == "detected":
            detector = BirdDetector(weights=weights)
            return lambda images, rows: [detected_input(image, detector) for image in images]
        segmenter = AnimalSegmenter(weights)
        return lambda images, rows: [segmented_input(image, mask) for image, mask in zip(images, segmenter.predict_batch(images))]
    return make


# ---------------------------------------------------------------- model
class Embedder(nn.Module):
    """ConvNeXt-Tiny whose last linear layer is a `dim`-d projection; output is L2-normalised."""

    def __init__(self, dim: int, pretrained: bool = True) -> None:
        super().__init__()
        self.net = build_convnext(dim, pretrained)

    def backbone_features(self, x):        # 768-d pooled features: the "no fine-tuning" baseline
        return self.net.classifier[:-1](self.net.avgpool(self.net.features(x)))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


@torch.no_grad()
def embed_files(model, files: list[Path], device, workers: int, features=None, transform=None) -> torch.Tensor:
    """L2-normalised embeddings (n, D) of prepared images, with the deterministic eval transform.
    `features(model, images)` picks what to embed (default: model(images))."""
    model.eval()
    features = features or (lambda m, x: m(x))
    loader = DataLoader(FileDataset(files, transform or fewshot_eval_transform()), batch_size=64, num_workers=workers)
    out = []
    for images, _ in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            vectors = features(model, images.to(device))
        out.append(F.normalize(vectors.float(), dim=-1).cpu())
    return torch.cat(out)


# ---------------------------------------------------------------- training pieces
class PKBatchSampler:
    """Every batch: P random species x K random images of each (so triplets always exist)."""

    def __init__(self, labels: list[int], p: int, k: int, batches: int, seed: int) -> None:
        self.by_class: dict[int, list[int]] = {}
        for index, label in enumerate(labels):
            self.by_class.setdefault(label, []).append(index)
        self.p, self.k, self.batches, self.rng = p, k, batches, random.Random(seed)

    def __len__(self) -> int:
        return self.batches

    def __iter__(self):
        for _ in range(self.batches):
            batch = []
            for label in self.rng.sample(sorted(self.by_class), self.p):
                pool = self.by_class[label]
                batch += self.rng.sample(pool, self.k) if len(pool) >= self.k else self.rng.choices(pool, k=self.k)
            yield batch


def batch_hard_triplet(embeddings: torch.Tensor, labels: torch.Tensor, margin: float):
    """loss_i = max(0, d(anchor, hardest positive) - d(anchor, hardest negative) + margin). Returns the mean
    loss and the fraction of anchors that still violate the margin."""
    distance = torch.cdist(embeddings, embeddings)
    same = labels[:, None] == labels[None, :]
    positive = (distance * (same & ~torch.eye(len(labels), dtype=torch.bool, device=labels.device))).max(1).values
    negative = distance.masked_fill(same, float("inf")).min(1).values
    loss = F.relu(positive - negative + margin)
    return loss.mean(), (loss > 0).float().mean()


# ---------------------------------------------------------------- few-shot evaluation
def group_by_class(embeddings: torch.Tensor, rows: list[dict]) -> dict[str, torch.Tensor]:
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["subclass"], []).append(index)
    return {name: embeddings[indices] for name, indices in groups.items()}


def run_episodes(support_pool, query_pool, classes, ways, shots, queries, count, seed) -> dict:
    """N-way K-shot episodes. Prototype = L2-normalised mean of the K support embeddings; the query goes to the
    most similar prototype (cosine). Also reports 1-nearest-neighbour over the K support vectors (ablation)."""
    rng = random.Random(seed)
    targets = torch.arange(ways).repeat_interleave(queries)
    proto_acc, nn_acc = [], []
    for _ in range(count):
        chosen = rng.sample(classes, ways)
        support = [support_pool[c][rng.sample(range(len(support_pool[c])), shots)] for c in chosen]
        query = torch.cat([query_pool[c][rng.sample(range(len(query_pool[c])), queries)] for c in chosen])
        prototypes = F.normalize(torch.stack([s.mean(0) for s in support]), dim=-1)
        proto_acc.append(((query @ prototypes.T).argmax(1) == targets).float().mean().item())
        nearest = (query @ torch.cat(support).T).view(len(query), ways, shots).max(2).values
        nn_acc.append((nearest.argmax(1) == targets).float().mean().item())
    return {"mean": float(np.mean(proto_acc)), "std": float(np.std(proto_acc)),
            "ci95": float(1.96 * np.std(proto_acc) / np.sqrt(count)), "nn_mean": float(np.mean(nn_acc)), "episodes": count}


def top_k_accuracy(support_pool, query_pool, classes, shots, seed) -> dict:
    """Classify every query among ALL `classes` using prototypes from `shots` random support images each."""
    rng = random.Random(seed)
    picked = {c: sorted(rng.sample(range(len(support_pool[c])), shots)) for c in classes}
    prototypes = F.normalize(torch.stack([support_pool[c][picked[c]].mean(0) for c in classes]), dim=-1)
    queries = torch.cat([query_pool[c] for c in classes])
    labels = torch.cat([torch.full((len(query_pool[c]),), i) for i, c in enumerate(classes)])
    top = (queries @ prototypes.T).topk(min(3, len(classes)), dim=1).indices
    return {"top1": (top[:, 0] == labels).float().mean().item(), "top3": (top == labels[:, None]).any(1).float().mean().item(),
            "queries": len(labels), "classes": len(classes), "prototypes": prototypes, "support_indices": picked}


def calibrate_threshold(embeddings: torch.Tensor, rows: list[dict]) -> dict:
    """Pick the cosine threshold that best separates SAME-species from DIFFERENT-species image pairs
    (maximum F1 for 'same'). Uses only validation images of the held-out (novel) species."""
    labels = np.array([row["subclass"] for row in rows])
    similarity = (embeddings @ embeddings.T).numpy()
    upper = np.triu_indices(len(labels), k=1)
    sims, same = similarity[upper], (labels[:, None] == labels[None, :])[upper]
    order = np.argsort(-sims)
    sims, same = sims[order], same[order]
    true_positive = np.cumsum(same)
    predicted = np.arange(1, len(sims) + 1)
    precision, recall = true_positive / predicted, true_positive / same.sum()
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = int(f1.argmax())
    false_positive_rate = (predicted - true_positive) / (~same).sum()
    eer_index = int(np.argmin(np.abs(false_positive_rate - (1 - recall))))
    return {"threshold": float((sims[best] + sims[min(best + 1, len(sims) - 1)]) / 2), "f1": float(f1[best]),
            "precision": float(precision[best]), "recall": float(recall[best]), "method": "max F1 on same-species pairs",
            "equal_error_rate_threshold": float(sims[eer_index]), "equal_error_rate": float(1 - recall[eer_index]),
            "same_pairs": int(same.sum()), "different_pairs": int((~same).sum()),
            "mean_same_similarity": float(sims[same].mean()), "mean_different_similarity": float(sims[~same].mean())}


def pair_scores_at(embeddings, rows, threshold) -> dict:
    """Pair precision/recall/F1 of an already-chosen threshold (used on the test split: no re-calibration)."""
    labels = np.array([row["subclass"] for row in rows])
    similarity = (embeddings @ embeddings.T).numpy()
    upper = np.triu_indices(len(labels), k=1)
    predicted, same = similarity[upper] >= threshold, (labels[:, None] == labels[None, :])[upper]
    tp = int((predicted & same).sum())
    precision, recall = tp / max(1, predicted.sum()), tp / max(1, same.sum())
    return {"threshold": threshold, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(1e-12, precision + recall)}


def evaluate(model, device, cfg, classes, novel, support_rows, query_rows, files, baseline=False, threshold=None) -> dict:
    features = Embedder.backbone_features if baseline else None
    """Everything reported for one model: novel-species episodes, top-1/top-3, threshold calibration."""
    usable = lambda rows: [r for r in rows if files[r["path"]] is not None]
    support_rows, query_rows = usable(support_rows), usable(query_rows)
    support_pool = group_by_class(embed_files(model, [files[r["path"]] for r in support_rows], device, cfg["workers"], features), support_rows)
    query_embeddings = embed_files(model, [files[r["path"]] for r in query_rows], device, cfg["workers"], features)
    query_pool = group_by_class(query_embeddings, query_rows)
    episodes = cfg["final_episodes"]
    result = {"novel_5way_1shot": run_episodes(support_pool, query_pool, novel, cfg["ways"], 1, cfg["queries"], episodes, cfg["seed"]),
              "novel_5way_5shot": run_episodes(support_pool, query_pool, novel, cfg["ways"], 5, cfg["queries"], episodes, cfg["seed"] + 1)}
    novel_all = top_k_accuracy(support_pool, query_pool, novel, 5, cfg["seed"] + 2)
    result["novel_all_way_5shot"] = {k: v for k, v in novel_all.items() if k in ("top1", "top3", "queries", "classes")}
    everything = top_k_accuracy(support_pool, query_pool, classes, cfg["prototype_shots"], cfg["seed"] + 3)
    result["all_species_5shot"] = {k: v for k, v in everything.items() if k in ("top1", "top3", "queries", "classes")}
    novel_set = set(novel)
    novel_rows = [r for r in query_rows if r["subclass"] in novel_set]
    novel_embeddings = query_embeddings[[i for i, r in enumerate(query_rows) if r["subclass"] in novel_set]]
    result["pairs"] = (calibrate_threshold(novel_embeddings, novel_rows) if threshold is None
                       else pair_scores_at(novel_embeddings, novel_rows, threshold))
    result["_prototypes"], result["_support_indices"], result["_support_rows"] = (
        everything["prototypes"], everything["support_indices"], support_rows)
    return result


def public(result: dict) -> dict:
    return {k: v for k, v in result.items() if not k.startswith("_")}


# ---------------------------------------------------------------- train
def select(rows: list[dict], classes: set[str], cap: int | None = None) -> list[dict]:
    kept, seen = [], {}
    for row in rows:
        if row["subclass"] in classes and (cap is None or seen.get(row["subclass"], 0) < cap):
            seen[row["subclass"]] = seen.get(row["subclass"], 0) + 1
            kept.append(row)
    return kept


def setup(args):
    """Shared by training and test evaluation: config, species split, rows."""
    cfg = {**CONFIG, **{k: v for k, v in (("epochs", args.epochs),) if v}}
    manifest = load_manifest()
    split = subclass_split(manifest, args.out / SPLIT_FILE.name, cfg["novel_fraction"], cfg["seed"])
    base, novel = split["base"], split["novel"]
    cap = None
    if args.smoke:                                   # tiny run: 12 base + 8 novel species, <= 12 train images each
        base, novel, cap = base[:12], novel[:8], 12
    return cfg, manifest, base, novel, cap


def coverage(rows, files):
    used = sum(files[r["path"]] is not None for r in rows)
    return {"rows": len(rows), "prepared": used, "missed": len(rows) - used}


def fit(model, loader, batches: int, quick_validation, cfg: dict, device) -> tuple[list, dict, float]:
    """Triplet-loss training. The new head learns 10x faster than the pretrained backbone. After every epoch the
    novel-species validation decides which weights are kept. Returns (history, best epoch + weights, seconds)."""
    head = list(model.net.classifier[-1].parameters())
    head_ids = {id(p) for p in head}
    optimizer = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": cfg["lr_backbone"]},
                                   {"params": head, "lr": cfg["lr_head"]}], weight_decay=cfg["weight_decay"])
    scheduler = cosine_with_warmup(optimizer, cfg["epochs"] * batches, cfg["warmup_epochs"] * batches)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history, best, started = [], {"five": -1.0}, perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        epoch_start = perf_counter()
        model.train()
        loss_sum = active_sum = 0.0
        for images, targets in loader:
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                embeddings = model(images)
            loss, active = batch_hard_triplet(embeddings.float(), targets, cfg["margin"])
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item()
            active_sum += active.item()
        one, five = quick_validation()
        row = {"epoch": epoch, "train_triplet_loss": loss_sum / batches, "train_active_triplets": active_sum / batches,
               "novel_5way_1shot": one, "novel_5way_5shot": five, "seconds": round(perf_counter() - epoch_start, 1)}
        history.append(row)
        LOG.info("Epoch %02d/%02d | train triplet loss %.4f (violating %.0f%%) | novel val 5-way 1-shot %.2f%% 5-shot %.2f%% | %.0fs",
                 epoch, cfg["epochs"], row["train_triplet_loss"], 100 * row["train_active_triplets"], 100 * one, 100 * five, row["seconds"])
        if five > best["five"]:
            best = {"five": five, "epoch": epoch, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    return history, best, perf_counter() - started


def train(args) -> None:
    variant = args.variant
    cfg, manifest, base, novel, cap = setup(args)
    set_seed(cfg["seed"])
    classes = sorted(base + novel)
    weights = args.detector if variant == "detected" else args.segmenter
    LOG.info("Variant %s (%s) | %d base + %d novel species | config %s", variant,
             "YOLO bird crops" if variant == "detected" else "SegFormer-B2 predicted bird, black background",
             len(base), len(novel), cfg)
    LOG.info("Pretrained weights: %s | prepared with %s", PRETRAINED, weights)
    device = get_device()
    train_rows = select(rows_of(manifest, "train", "Bird"), set(classes), cap)
    val_rows = select(rows_of(manifest, "validation", "Bird"), set(classes))
    files = build_cache(variant, train_rows + val_rows, args.out / "fewshot_cache", weights, bird_preparer(variant, weights))
    cover = {"train": coverage(train_rows, files), "validation": coverage(val_rows, files)}
    LOG.info("Coverage (images where detector/segmenter found a bird): %s", cover)

    base_set, novel_set = set(base), set(novel)
    base_rows = [r for r in train_rows if r["subclass"] in base_set and files[r["path"]] is not None]
    label_of = {name: i for i, name in enumerate(base)}
    labels = [label_of[r["subclass"]] for r in base_rows]
    batches = max(1, len(base_rows) // (cfg["classes_per_batch"] * cfg["images_per_class"]))
    loader = DataLoader(FileDataset([files[r["path"]] for r in base_rows], fewshot_train_transform(), labels),
                        batch_sampler=PKBatchSampler(labels, cfg["classes_per_batch"], cfg["images_per_class"], batches, cfg["seed"]),
                        num_workers=cfg["workers"], pin_memory=device.type == "cuda", persistent_workers=cfg["workers"] > 0)
    model = Embedder(cfg["embedding_dim"]).to(device)
    usable = lambda rows: [r for r in rows if files[r["path"]] is not None]
    support_rows = usable([r for r in train_rows if r["subclass"] in novel_set])      # novel support: prototypes only
    query_rows = usable([r for r in val_rows if r["subclass"] in novel_set])

    def quick_validation(baseline=False):
        features = Embedder.backbone_features if baseline else None
        support = group_by_class(embed_files(model, [files[r["path"]] for r in support_rows], device, cfg["workers"], features), support_rows)
        query = group_by_class(embed_files(model, [files[r["path"]] for r in query_rows], device, cfg["workers"], features), query_rows)
        return (run_episodes(support, query, novel, cfg["ways"], 1, cfg["queries"], cfg["val_episodes"], cfg["seed"])["mean"],
                run_episodes(support, query, novel, cfg["ways"], 5, cfg["queries"], cfg["val_episodes"], cfg["seed"] + 1)["mean"])

    one, five = quick_validation(baseline=True)
    LOG.info("Epoch 00 (no fine-tuning, pretrained ConvNeXt features) | novel 5-way 1-shot %.2f%% 5-shot %.2f%%", 100 * one, 100 * five)
    history, best, training_seconds = fit(model, loader, batches, quick_validation, cfg, device)
    if device.type == "cuda":
        LOG.info("Peak GPU memory: %.2f GiB", torch.cuda.max_memory_allocated() / 2**30)

    model.load_state_dict(best["state"])
    LOG.info("Final evaluation with the best epoch (%d)", best["epoch"])
    baseline_model = Embedder(cfg["embedding_dim"]).to(device)       # pretrained and untouched: the baseline
    baseline = public(evaluate(baseline_model, device, cfg, classes, novel, train_rows, val_rows, files, baseline=True))
    began = perf_counter()
    final = evaluate(model, device, cfg, classes, novel, train_rows, val_rows, files)
    inference_ms = 1000 * (perf_counter() - began) / max(1, len(usable(val_rows)) + len(usable(train_rows)))
    picked, support_used = final["_support_indices"], final["_support_rows"]
    by_class = {}
    for row in support_used:
        by_class.setdefault(row["subclass"], []).append(row["path"])
    index = read_json(args.out / "fewshot_cache" / variant / "index.json")
    torch.save({"variant": variant, "state": best["state"], "classes": classes, "prototypes": final["_prototypes"],
                "support_images": {c: [by_class[c][i] for i in picked[c]] for c in classes},
                "threshold": final["pairs"]["threshold"], "calibration": final["pairs"], "embedding_dim": cfg["embedding_dim"], "image_size": FEWSHOT_SIZE,
                "base": base, "novel": novel, "pretrained": PRETRAINED, "prepared_with": str(weights)}, args.checkpoint)
    write_json(args.metrics, {
        "model": "ConvNeXt-Tiny + 256-d embedding, batch-hard triplet loss", "variant": variant,
        "input": "YOLO bird crop (10% padding)" if variant == "detected" else "SegFormer-B2 predicted bird, black background, cropped to mask box",
        "pretrained": PRETRAINED, "prepared_with": str(weights), "device": str(device), "config": cfg,
        "split_file": str(args.out / SPLIT_FILE.name), "base_species": len(base), "novel_species": len(novel),
        "coverage": cover, "selection": "best validation novel 5-way 5-shot accuracy", "best_epoch": best["epoch"],
        "validation": public(final), "baseline_no_finetuning": baseline,
        "threshold_calibration": final["pairs"],
        "threshold_note": "calibrated on same/different-species pairs of NOVEL validation images",
        "training_seconds": round(training_seconds, 1), "inference_ms_per_image": round(inference_ms, 2),
        "inference_note": "embedding forward incl. image loading, per prepared image",
        "prepare_ms_per_image": round(1000 * index["seconds"] / max(1, index["images"]), 1), "history": history}, indent=2)
    v, b = final["novel_5way_5shot"], baseline["novel_5way_5shot"]
    LOG.info("Novel 5-way 1-shot %.2f%% +- %.2f | 5-shot %.2f%% +- %.2f (baseline 5-shot %.2f%%) | threshold %.3f | training %.1fs",
             100 * final["novel_5way_1shot"]["mean"], 100 * final["novel_5way_1shot"]["std"], 100 * v["mean"], 100 * v["std"],
             100 * b["mean"], final["pairs"]["threshold"], training_seconds)


def evaluate_test(args) -> None:
    """Final report numbers: novel-species episodes on TEST images; support from the train split;
    the saved validation threshold is applied as is."""
    cfg, manifest, base, novel, cap = setup(args)
    set_seed(cfg["seed"])
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    device = get_device()
    model = Embedder(saved["embedding_dim"], pretrained=False)
    model.load_state_dict(saved["state"])
    model.to(device)
    classes = sorted(base + novel)
    weights = args.detector if args.variant == "detected" else args.segmenter
    train_rows = select(rows_of(manifest, "train", "Bird"), set(classes), cap)
    test_rows = select(rows_of(manifest, "test", "Bird"), set(classes))
    files = build_cache(args.variant, train_rows + test_rows, args.out / "fewshot_cache", weights, bird_preparer(args.variant, weights))
    result = public(evaluate(model, device, cfg, classes, novel, train_rows, test_rows, files, threshold=saved["threshold"]))
    write_json(args.metrics.with_name(args.metrics.stem + "_test.json"),
               {"split": "test", "variant": args.variant, "coverage": coverage(test_rows, files), **result}, indent=2)
    LOG.info("TEST | novel 5-way 1-shot %.2f%% 5-shot %.2f%% | all-species top-1 %.2f%% top-3 %.2f%%",
             100 * result["novel_5way_1shot"]["mean"], 100 * result["novel_5way_5shot"]["mean"],
             100 * result["all_species_5shot"]["top1"], 100 * result["all_species_5shot"]["top3"])


# ---------------------------------------------------------------- inference
class BirdRecognizer:
    """Loads one trained checkpoint (A or B). `rank` compares an already-prepared bird image with the
    prototypes of all known species; `embed` is used by test_individual.py for unseen species."""

    def __init__(self, checkpoint: Path, device: torch.device | None = None) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = Embedder(saved["embedding_dim"], pretrained=False)
        self.model.load_state_dict(saved["state"])
        self.model.to(self.device).eval()
        self.classes, self.prototypes, self.threshold = saved["classes"], saved["prototypes"].to(self.device), saved["threshold"]
        self.calibration = saved.get("calibration")
        self.transform = fewshot_eval_transform(saved["image_size"])      # same transform as training-time evaluation

    @torch.inference_mode()
    def embed(self, prepared: Image.Image) -> torch.Tensor:
        return self.model(self.transform(prepared.convert("RGB")).unsqueeze(0).to(self.device))[0]

    def rank(self, prepared: Image.Image, top: int = 3) -> list[tuple[str, float]]:
        scores = self.prototypes @ self.embed(prepared)
        values, indices = scores.topk(min(top, len(scores)))
        return [(self.classes[i], v) for i, v in zip(indices.tolist(), values.tolist())]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--out", type=Path, default=ARTIFACTS, help="where checkpoints, metrics, split file and cache go")
    parser.add_argument("--detector", type=Path, default=DETECTOR_WEIGHTS)
    parser.add_argument("--segmenter", type=Path, default=SEGMENTER_WEIGHTS)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--smoke", action="store_true", help="tiny run: 12 base + 8 novel species")
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.checkpoint = args.out / f"bird_fewshot_{args.variant}.pt"
    args.metrics = args.out / f"bird_fewshot_{args.variant}.json"
    setup_logging(args.metrics.with_suffix(".test.log" if args.evaluate_test else ".log"))
    (evaluate_test if args.evaluate_test else train)(args)


if __name__ == "__main__":
    main()
