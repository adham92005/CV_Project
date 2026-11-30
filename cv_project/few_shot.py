"""ViT-B/14 few-shot subclass recognition.

The parent classifier, detector, and segmenter are separate project stages. This
module only distinguishes subclasses within the parent class supplied by those
stages. It uses pretrained DINOv2 ViT-B/14 CLS embeddings and a standard
five-shot prototypical classifier; ConvNeXt fine-tuning and the MLP head are not
part of this stage.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import logging
from math import isfinite
from pathlib import Path
from random import Random
from statistics import mean, pstdev
from time import perf_counter

import torch
from torch.nn import functional as F
from transformers import AutoImageProcessor, AutoModel

from .checkpoints import load_checkpoint
from .data import ARTIFACTS, CLASSES, DATASET, MANIFEST, ROOT, load_rgb, read_json, write_json
from .detection import BirdDetector
from .segmentation import CHECKPOINT as SEGFORMER_CHECKPOINT, LABEL_IDS, AnimalSegmenter, foreground_image
from .segmentation_results import best_segmentation
from .train import save_checkpoint

CHECKPOINT = ARTIFACTS / "vit_b14_few_shot.pt"
METRICS = ARTIFACTS / "vit_b14_few_shot_validation.json"
MODEL_ID = "facebook/dinov2-base"
INPUTS = {"Bird": ("detected", "segmented"), "Cat": ("original", "segmented"), "Dog": ("original", "segmented")}
WAYS = {"Bird": 5, "Cat": 3, "Dog": 5}
SHOTS = 5
QUERIES = 5
BIRD_SCORE = 0.20
EXPERIMENTS = tuple(f"{parent}/{variant}" for parent, inputs in INPUTS.items() for variant in inputs)
LOG = logging.getLogger(__name__)


def checkpoint_reference(path: Path | None) -> str | None:
    if path is None:
        return None
    resolved = path.resolve()
    return resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else str(resolved)


def saved_path(reference: str | None) -> Path | None:
    return ROOT / reference if reference else None


def load_vit(model_id: str, device: torch.device):
    """Load the official DINOv2 ViT-B/14 backbone and its matching processor."""
    try:
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id)
    except OSError as error:
        raise RuntimeError(
            f"Could not load {model_id}. Connect to the internet once so Transformers can download "
            "the ViT-B/14 weights, then run the command again."
        ) from error
    return model.to(device).eval(), processor


def prepare_images(images, parent, variant, *, segmenter=None, detector=None):
    """Use the same original/detected/segmented input policy in training and inference."""
    if variant == "original":
        return images
    if variant == "detected":
        return detector.crop(images)
    prepared = []
    for image, logits in zip(images, segmenter.logits(images)):
        mask = segmenter.pixel_labels(logits, image)
        has_foreground = mask.histogram()[LABEL_IDS[parent]]
        prepared.append(foreground_image(image, mask, parent) if has_foreground else None)
    return prepared


@torch.inference_mode()
def vit_embeddings(model, processor, images, device: torch.device) -> torch.Tensor:
    """Return L2-normalized ViT-B/14 CLS embeddings for a non-empty image batch."""
    pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
    cls = model(pixel_values=pixels).last_hidden_state[:, 0]
    return F.normalize(cls, dim=-1)


@torch.inference_mode()
def collect_embeddings(args, rows, parent, variant, model, processor, device, *, segmenter=None, detector=None):
    features, paths = defaultdict(list), defaultdict(list)
    batches = range(0, len(rows), args.batch_size)
    total = len(batches)
    for batch, start in enumerate(batches, start=1):
        items = rows[start:start + args.batch_size]
        images = [load_rgb(args.dataset / row["path"]) for row in items]
        prepared = prepare_images(images, parent, variant, segmenter=segmenter, detector=detector)
        present = [(row, image) for row, image in zip(items, prepared) if image is not None]
        if present:
            vectors = vit_embeddings(model, processor, [image for _, image in present], device).cpu()
            for (row, _), vector in zip(present, vectors):
                features[row["subclass"]].append(vector)
                paths[row["subclass"]].append(row["path"])
        if batch == 1 or batch % 25 == 0 or batch == total:
            LOG.info("  ViT embeddings | batch %d/%d", batch, total)
    return {name: torch.stack(items) for name, items in features.items()}, paths


def split_subclasses(training, validation, parent, seed):
    eligible = sorted(name for name, samples in training.items() if len(samples) >= SHOTS + QUERIES
                      and name in validation and len(validation[name]) >= QUERIES)
    novel_count = max(WAYS[parent], round(len(eligible) * 0.2))
    if len(eligible) - novel_count < WAYS[parent]:
        raise ValueError(f"{parent} needs at least {2 * WAYS[parent]} classes with {SHOTS + QUERIES} training "
                         f"and {QUERIES} validation images after preprocessing. Found {len(eligible)}.")
    Random(seed).shuffle(eligible)
    return sorted(eligible[novel_count:]), sorted(eligible[:novel_count])


def sample_episode(support_pool, query_pool, subclasses, ways, rng):
    support, query = [], []
    for name in rng.sample(subclasses, ways):
        support.append(support_pool[name][rng.sample(range(len(support_pool[name])), SHOTS)])
        query.append(query_pool[name][rng.sample(range(len(query_pool[name])), QUERIES)])
    return torch.stack(support), torch.stack(query)


def prototypes(support: torch.Tensor) -> torch.Tensor:
    return F.normalize(support.mean(dim=1), dim=-1)


def prototype_scores(query: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    return query @ centers.T


def rank_features(feature: torch.Tensor, centers: torch.Tensor, classes: list[str]):
    scores = prototype_scores(F.normalize(feature, dim=-1)[0], centers)
    values, indices = scores.topk(min(3, len(scores)))
    return [(classes[index], score) for index, score in zip(indices.tolist(), values.tolist())]


def evaluate_experiment(training, validation, paths, parent, variant, args, seed):
    """Build five-shot prototypes and measure novel- and known-subclass accuracy."""
    started = perf_counter()
    base, novel = split_subclasses(training, validation, parent, seed)
    ways = WAYS[parent]
    targets = torch.arange(ways).repeat_interleave(QUERIES)
    rng = Random(seed + 1)
    episodic_scores = []
    for _ in range(args.episodes):
        support, query = sample_episode(training, validation, novel, ways, rng)
        scores = prototype_scores(query.flatten(0, 1), prototypes(support))
        episodic_scores.append((scores.argmax(1) == targets).float().mean().item())

    classes = sorted(name for name, vectors in training.items() if len(vectors) >= SHOTS and name in validation)
    support_rng = Random(seed + 2)
    support_indices = {name: support_rng.sample(range(len(training[name])), SHOTS) for name in classes}
    support = torch.stack([training[name][support_indices[name]] for name in classes])
    centers = prototypes(support)
    queries = torch.cat([validation[name] for name in classes])
    known_targets = torch.arange(len(classes)).repeat_interleave(torch.tensor([len(validation[name]) for name in classes]))
    all_accuracy = (prototype_scores(queries, centers).argmax(1) == known_targets).float().mean().item()
    state = {
        "classes": classes,
        "support_images": {name: [paths[name][index] for index in support_indices[name]] for name in classes},
        "prototypes": centers,
    }
    metrics = {
        "parent": parent, "input": variant, "ways": ways, "shots": SHOTS, "queries_per_class": QUERIES,
        "base_subclasses": base, "novel_subclasses": novel, "validation_episodes": args.episodes,
        "novel_validation_accuracy": mean(episodic_scores), "novel_validation_std": pstdev(episodic_scores),
        "all_subclass_validation_accuracy": all_accuracy, "all_subclass_validation_count": len(known_targets),
        "evaluation_seconds": round(perf_counter() - started, 1),
    }
    LOG.info("%s %s | novel episodic validation %.2f%% | all-subclass validation %.2f%%",
             parent, variant, 100 * metrics["novel_validation_accuracy"], 100 * all_accuracy)
    return state, metrics


def train(args):
    started = perf_counter()
    manifest = read_json(args.manifest)
    seed = manifest["seed"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, processor = load_vit(args.model_id, device)
    selected = args.experiment or EXPERIMENTS
    segmenter = AnimalSegmenter(args.segformer, device) if any(key.endswith("/segmented") for key in selected) else None
    detector = BirdDetector(device, args.detector_weights, args.bird_score) if "Bird/detected" in selected else None
    settings = {
        "architecture": "DINOv2 ViT-B/14 prototypical few-shot classifier", "model_id": args.model_id,
        "embedding_size": model.config.hidden_size, "segmenter": checkpoint_reference(args.segformer),
        "detector_weights": checkpoint_reference(args.detector_weights), "bird_score": args.bird_score,
        "segmenter_model": segmenter.name if segmenter is not None else None,
        "detector_model": "SSDLite320 MobileNetV3" if detector is not None else None,
    }
    LOG.info("%s | %s | %d-dimensional CLS embeddings | %d-shot prototypes | seed %d",
             args.model_id, device, model.config.hidden_size, SHOTS, seed)
    models, metrics = {}, []
    for key in selected:
        parent, variant = key.split("/")
        pools, coverage = {}, {}
        for split in ("train", "validation"):
            rows = [row for row in manifest["splits"][split] if row["label"] == parent]
            LOG.info("%s | %s input preparation", key, split)
            pools[split], paths = collect_embeddings(args, rows, parent, variant, model, processor, device,
                                                      segmenter=segmenter, detector=detector)
            used = sum(len(items) for items in pools[split].values())
            coverage[split] = {"total": len(rows), "usable": used, "missed": len(rows) - used}
            if split == "train":
                training_paths = paths
        state, result = evaluate_experiment(pools["train"], pools["validation"], training_paths,
                                            parent, variant, args, seed)
        models[key] = state
        result["coverage"] = coverage
        metrics.append(result)
    save_checkpoint(args.checkpoint, {"format_version": 3, "settings": settings, "experiments": models, "shots": SHOTS})
    write_json(args.metrics, {
        "model": "DINOv2 ViT-B/14 CLS embeddings with five-shot prototypes", "settings": settings,
        "device": str(device), "seed": seed, "training_seconds": round(perf_counter() - started, 1),
        "experiments": metrics,
    }, indent=2)
    LOG.info("Checkpoint %s | validation metrics %s", args.checkpoint, args.metrics)


class SubclassRecognizer:
    def __init__(self, device, checkpoint=None, *, classifier=None, segmenter=None, detector_weights=None,
                 bird_score=None, model_id=None):
        self.device = device
        self.checkpoint = checkpoint or CHECKPOINT
        bundle = load_checkpoint(self.checkpoint)
        if bundle.get("format_version") != 3:
            raise ValueError("This is not a ViT-B/14 few-shot checkpoint. Run cv_project.few_shot to create one.")
        self.experiments = bundle["experiments"]
        self.settings = bundle["settings"]
        self.model_id = model_id or self.settings.get("model_id", MODEL_ID)
        self.segmenter_path = segmenter or saved_path(self.settings.get("segmenter")) or SEGFORMER_CHECKPOINT
        self.detector_weights = detector_weights or saved_path(self.settings.get("detector_weights"))
        self.bird_score = bird_score if bird_score is not None else self.settings.get("bird_score", BIRD_SCORE)
        self.model = self.processor = self.segmenter = self.detector = None

    def source_for(self, parent, variant):
        return self if f"{parent}/{variant}" in self.experiments else None

    def _ensure_vit(self):
        if self.model is None:
            self.model, self.processor = load_vit(self.model_id, self.device)

    @torch.inference_mode()
    def predict(self, image, parent, variant):
        key = f"{parent}/{variant}"
        if key not in self.experiments:
            raise ValueError(f"The ViT-B/14 checkpoint has no {key} experiment. Train that experiment to use it.")
        if variant == "segmented" and self.segmenter is None:
            self.segmenter = AnimalSegmenter(self.segmenter_path, self.device)
        if variant == "detected" and self.detector is None:
            self.detector = BirdDetector(self.device, self.detector_weights, self.bird_score)
        prepared, = prepare_images([image], parent, variant, segmenter=self.segmenter, detector=self.detector)
        if prepared is None:
            return []
        self._ensure_vit()
        experiment = self.experiments[key]
        feature = vit_embeddings(self.model, self.processor, [prepared], self.device)
        return rank_features(feature, experiment["prototypes"].to(self.device), experiment["classes"])


def recognize(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recognizer = SubclassRecognizer(device, args.checkpoint, segmenter=args.segformer,
                                    detector_weights=args.detector_weights, bird_score=args.bird_score,
                                    model_id=args.model_id)
    matches = recognizer.predict(load_rgb(args.image), args.parent, args.variant)
    if not matches:
        reason = "The detector found no bird" if args.variant == "detected" else f"SegFormer found no {args.parent.lower()} foreground"
        raise ValueError(f"{reason} in this image.")
    for name, score in matches:
        print(f"{name}  (ViT cosine similarity {score:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or use ViT-B/14 few-shot subclass recognition.")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--model-id", default=MODEL_ID, help="Hugging Face DINOv2 ViT-B/14 model ID.")
    parser.add_argument("--segformer", type=Path)
    parser.add_argument("--detector-weights", type=Path, help="Local SSDLite state dict or model/classes bundle.")
    parser.add_argument("--bird-score", type=float, help="Minimum bird detector score (default: 0.20).")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--episodes", "--val-episodes", dest="episodes", type=int, default=200,
                        help="Number of novel-subclass validation episodes.")
    parser.add_argument("--experiment", action="append", choices=EXPERIMENTS,
                        help="Evaluate a subset. Repeat to select several; requires explicit output paths.")
    parser.add_argument("--image", type=Path, help="Use the saved recognition model on one image.")
    parser.add_argument("--parent", choices=CLASSES, help="Parent class for an input image.")
    parser.add_argument("--variant", choices=("original", "segmented", "detected"), default="segmented")
    args = parser.parse_args()
    if min(args.batch_size, args.threads, args.episodes) < 1:
        parser.error("Batch size, threads, and episode count must be positive.")
    if args.bird_score is not None and (not isfinite(args.bird_score) or not 0 <= args.bird_score <= 1):
        parser.error("Bird detector score must be in [0, 1].")
    torch.set_num_threads(args.threads)
    if args.image:
        if args.parent is None or args.variant not in INPUTS[args.parent]:
            parser.error("Use Bird with detected/segmented, or Cat/Dog with original/segmented.")
        try:
            recognize(args)
        except (ValueError, FileNotFoundError, RuntimeError) as error:
            parser.exit(1, f"{error}\n")
        return
    if args.experiment and (args.checkpoint is None or args.metrics is None):
        parser.error("--experiment requires --checkpoint and --metrics so partial runs have their own outputs.")
    args.experiment = tuple(dict.fromkeys(args.experiment)) if args.experiment else None
    args.checkpoint = args.checkpoint or CHECKPOINT
    args.metrics = args.metrics or METRICS
    args.segformer = args.segformer or best_segmentation()[0]
    args.bird_score = BIRD_SCORE if args.bird_score is None else args.bird_score
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.metrics.with_suffix(".log"), mode="w", encoding="utf-8")])
    train(args)


if __name__ == "__main__":
    main()
