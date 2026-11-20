from __future__ import annotations

import argparse
from collections import defaultdict, deque
from copy import deepcopy
import logging
from math import isfinite
from pathlib import Path
from random import Random
from statistics import mean, pstdev
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoints import load_checkpoint
from .classifier import CHECKPOINT as CONVNEXT_CHECKPOINT, ImagePreprocessor, build_model
from .data import ARTIFACTS, CLASSES, DATASET, MANIFEST, ROOT, load_rgb, read_json, write_json
from .detection import BirdDetector
from .segmentation import CHECKPOINT as SEGFORMER_CHECKPOINT, LABEL_IDS, AnimalSegmenter, foreground_image, resize_image
from .segmentation_results import best_segmentation
from .train import save_checkpoint

CHECKPOINT = ARTIFACTS / "convnext_few_shot.pt"
FINETUNED_CHECKPOINT = ARTIFACTS / "convnext_few_shot_finetuned.pt"
FINETUNED_METRICS = ARTIFACTS / "few_shot_validation_finetuned.json"
INPUTS = {"Bird": ("detected", "segmented"), "Cat": ("original", "segmented"), "Dog": ("original", "segmented")}
WAYS = {"Bird": 5, "Cat": 3, "Dog": 5}
SHOTS = 5
QUERIES = 5
EMBEDDING_SIZE = 256
SCALE = 18.0
BIRD_SCORE = 0.20
EXPERIMENTS = tuple(f"{parent}/{variant}" for parent, inputs in INPUTS.items() for variant in inputs)
LOG = logging.getLogger(__name__)


def preferred_checkpoint():
    bundled = ARTIFACTS / "bundled"
    return FINETUNED_CHECKPOINT if any(path.is_file() for path in (
        FINETUNED_CHECKPOINT, bundled / FINETUNED_CHECKPOINT.name,
        bundled / FINETUNED_CHECKPOINT.with_suffix(".pt.gz").name,
    )) else CHECKPOINT


def checkpoint_reference(path):
    if path is None:
        return None
    resolved = path.resolve()
    return resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else str(resolved)


def saved_path(reference):
    return ROOT / reference if reference else None


def load_encoder(path: Path, device: torch.device):
    checkpoint = load_checkpoint(path)
    model = build_model()
    model.load_state_dict(checkpoint["model"])
    model.classifier[-1] = nn.Identity()
    model.to(device=device, memory_format=torch.channels_last).eval().requires_grad_(False)
    return model, ImagePreprocessor(checkpoint["image_size"])


def split_encoder(model, stages):
    # Each ConvNeXt stage is preceded by an input stem or a downsampling block.
    boundary = len(model.features) - 2 * stages + 1
    return model.features[:boundary], nn.Sequential(model.features[boundary:], model.avgpool, model.classifier[:-1])


def projection_head(width, embedding_size, dropout):
    return nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width), nn.GELU(),
                         nn.Dropout(dropout), nn.Linear(width, embedding_size))


def prepare_images(images, parent, variant, *, segmenter=None, detector=None):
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


def normalized_images(images, preprocess, device, size=None):
    pixels = [preprocess.transform(image) if size is None else resize_image(image, size, preserve_aspect=True)
              for image in images]
    return preprocess.normalize(torch.stack(pixels), device)


@torch.no_grad()
def collect_embeddings(args, rows, parent, variant, prefix, preprocess, device, *, segmenter=None, detector=None):
    """Cache only activations from layers that stay frozen during episodic training."""
    features, paths = defaultdict(list), defaultdict(list)
    batches = range(0, len(rows), args.batch_size)
    for batch, start in enumerate(batches, start=1):
        items = rows[start:start + args.batch_size]
        images = [load_rgb(args.dataset / row["path"]) for row in items]
        inputs = prepare_images(images, parent, variant, segmenter=segmenter, detector=detector)
        present = [(row, image) for row, image in zip(items, inputs) if image is not None]
        if present:
            pixels = normalized_images([image for _, image in present], preprocess, device, args.image_size)
            for (row, _), activation in zip(present, prefix(pixels).cpu()):
                features[row["subclass"]].append(activation)
                paths[row["subclass"]].append(row["path"])
        if batch == 1 or batch % 50 == 0 or batch == len(batches):
            LOG.info("  Frozen prefix | batch %d/%d", batch, len(batches))
    return {name: torch.stack(items) for name, items in features.items()}, paths


def split_subclasses(training, validation, parent, seed):
    # Detection misses can leave a rare class without enough disjoint shots and queries.
    eligible = sorted(name for name, samples in training.items() if len(samples) >= SHOTS + QUERIES
                      and name in validation and len(validation[name]) >= QUERIES)
    novel_count = max(WAYS[parent], round(len(eligible) * 0.2))
    if len(eligible) - novel_count < WAYS[parent]:
        raise ValueError(f"{parent} needs at least {2 * WAYS[parent]} classes with "
                         f"{SHOTS + QUERIES} training and {QUERIES} validation inputs after preprocessing."
                         f" Found {len(eligible)}.")
    Random(seed).shuffle(eligible)
    return sorted(eligible[novel_count:]), sorted(eligible[:novel_count])


def sample_episode(support_pool, query_pool, subclasses, ways, rng, *, shared_pool=False):
    support, query = [], []
    for name in rng.sample(subclasses, ways):
        if shared_pool:
            indices = rng.sample(range(len(support_pool[name])), SHOTS + QUERIES)
            support_indices, query_indices = indices[:SHOTS], indices[SHOTS:]
        else:
            support_indices = rng.sample(range(len(support_pool[name])), SHOTS)
            query_indices = rng.sample(range(len(query_pool[name])), QUERIES)
        support.append(support_pool[name][support_indices])
        query.append(query_pool[name][query_indices])
    return torch.stack(support), torch.stack(query)


def prototypes(support):
    return F.normalize(support.mean(dim=1), dim=-1)


def episode_logits(support, query, scale):
    return query.flatten(0, 1) @ prototypes(support).T * scale


@torch.no_grad()
def project_pool(model, pool, batch_size, device):
    return {
        name: torch.cat([F.normalize(model(batch.to(device)), dim=-1).cpu() for batch in samples.split(batch_size)])
        for name, samples in pool.items()
    }


def fit_experiment(tail, training, validation, paths, parent, variant, args, seed, device):
    started = perf_counter()
    base, novel = split_subclasses(training, validation, parent, seed)
    ways = WAYS[parent]
    tail = deepcopy(tail).requires_grad_(True)
    torch.manual_seed(seed)
    with torch.no_grad():
        width = tail(training[base[0]][:1].to(device)).shape[1]
    projection = projection_head(width, args.embedding_size, args.dropout).to(device)
    model = nn.Sequential(tail, projection).train()
    optimizer = torch.optim.AdamW([
        {"params": tail.parameters(), "lr": args.backbone_lr},
        {"params": projection.parameters(), "lr": args.head_lr},
    ])
    targets = torch.arange(ways, device=device).repeat_interleave(QUERIES)
    rng = Random(seed)
    train_scores = deque(maxlen=200)
    LOG.info("%s/%s | %d-way %d-shot | %d base, %d novel subclasses | encoder LR %.2g, head LR %.2g, scale %.1f",
             parent, variant, ways, SHOTS, len(base), len(novel), args.backbone_lr, args.head_lr, args.scale)
    for step in range(1, args.train_episodes + 1):
        support, query = sample_episode(training, training, base, ways, rng, shared_pool=True)
        episode = torch.cat((support, query), dim=1).flatten(0, 1).to(device)
        embedding = F.normalize(model(episode), dim=-1).reshape(ways, SHOTS + QUERIES, -1)
        logits = episode_logits(embedding[:, :SHOTS], embedding[:, SHOTS:], args.scale)
        loss = F.cross_entropy(logits, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        train_scores.append((logits.detach().argmax(1) == targets).float().mean().item())
        if step == 1 or step % 200 == 0 or step == args.train_episodes:
            LOG.info("  episode %d/%d | train accuracy (last %d) %.2f%% | loss %.4f",
                     step, args.train_episodes, len(train_scores), 100 * mean(train_scores), loss.item())

    # Recompute embeddings with the updated tail before either validation protocol.
    model.eval()
    names = sorted(name for name in training if len(training[name]) >= SHOTS)
    rng = Random(seed + 2)
    support_indices = {name: rng.sample(range(len(training[name])), SHOTS) for name in names}
    support_samples = {
        name: training[name] if name in novel else training[name][support_indices[name]]
        for name in names
    }
    train_vectors = project_pool(model, support_samples, args.batch_size, device)
    val_vectors = project_pool(model, {name: validation[name] for name in names if name in validation},
                               args.batch_size, device)
    with torch.no_grad():
        rng = Random(seed + 1)
        validation_scores = []
        validation_targets = targets.cpu()
        for _ in range(args.val_episodes):
            support, query = sample_episode(train_vectors, val_vectors, novel, ways, rng)
            logits = episode_logits(support, query, args.scale)
            validation_scores.append((logits.argmax(1) == validation_targets).float().mean().item())
        support_bank = torch.stack([
            train_vectors[name][support_indices[name]] if name in novel else train_vectors[name] for name in names
        ])
        centers = prototypes(support_bank)
        queries = torch.cat([val_vectors[name] for name in names if name in val_vectors])
        known_targets = torch.arange(len(names)).repeat_interleave(
            torch.tensor([len(val_vectors[name]) if name in val_vectors else 0 for name in names]))
        scores = subclass_scores(queries, centers, support_bank, args.nearest_support_weight)
        known_accuracy = (scores.argmax(1) == known_targets).float().mean().item()

    LOG.info("%s %s | novel episodic validation %.2f%% | all-subclass validation %.2f%%",
             parent, variant, 100 * mean(validation_scores), 100 * known_accuracy)
    checkpoint = {
        "classes": names, "support_images": {name: [paths[name][i] for i in support_indices[name]] for name in names},
        "encoder_tail": tail.cpu().state_dict(), "projection": projection.cpu().state_dict(), "prototypes": centers,
        "head": {"width": width, "embedding_size": args.embedding_size, "dropout": args.dropout},
        "support_embeddings": support_bank, "nearest_support_weight": args.nearest_support_weight,
    }
    metrics = {
        "parent": parent, "input": variant, "ways": ways, "shots": SHOTS, "queries_per_class": QUERIES,
        "base_subclasses": base, "novel_subclasses": novel, "train_episodes": args.train_episodes,
        "validation_episodes": args.val_episodes, "train_accuracy_last_episodes": mean(train_scores),
        "novel_validation_accuracy": mean(validation_scores), "novel_validation_std": pstdev(validation_scores),
        "all_subclass_validation_accuracy": known_accuracy, "all_subclass_validation_count": len(known_targets),
        "nearest_support_weight": args.nearest_support_weight,
        "episodic_seconds": round(perf_counter() - started, 1),
    }
    return checkpoint, metrics


def train(args):
    started = perf_counter()
    manifest = read_json(args.manifest)
    seed = manifest["seed"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder, preprocess = load_encoder(args.convnext, device)
    prefix, tail = split_encoder(encoder, args.unfreeze_stages)
    args.image_size = args.image_size or preprocess.crop.size[0]
    selected = args.experiment or EXPERIMENTS
    segmenter = AnimalSegmenter(args.segformer, device) if any(key.endswith("/segmented") for key in selected) else None
    detector = (BirdDetector(device, args.detector_weights, args.bird_score)
                if "Bird/detected" in selected else None)
    settings = {
        "convnext": checkpoint_reference(args.convnext), "segmenter": checkpoint_reference(args.segformer),
        "detector_weights": checkpoint_reference(args.detector_weights), "bird_score": args.bird_score,
        "segmenter_model": segmenter.name if segmenter is not None else None,
        "detector_model": "SSDLite320 MobileNetV3" if detector is not None else None,
        "image_size": args.image_size, "unfreeze_stages": args.unfreeze_stages, "scale": args.scale,
        "embedding_size": args.embedding_size, "dropout": args.dropout,
        "backbone_lr": args.backbone_lr, "head_lr": args.head_lr,
        "nearest_support_weight": args.nearest_support_weight,
    }
    LOG.info("ConvNeXt-Tiny | %s | unfreeze %d stage(s) | %d-dimensional embedding | %dpx | seed %d",
             device, args.unfreeze_stages, args.embedding_size, args.image_size, seed)
    if detector is not None:
        LOG.info("Bird crops | SSDLite | confidence >= %.2f | weights %s",
                 args.bird_score, args.detector_weights or "COCO_V1")
    if segmenter is not None:
        LOG.info("Segmented inputs | %s | %s", segmenter.name, args.segformer)
    models, metrics = {}, []
    for key in selected:
        parent, variant = key.split("/")
        pools, coverage = {}, {}
        for split in ("train", "validation"):
            rows = [row for row in manifest["splits"][split] if row["label"] == parent]
            LOG.info("%s | %s input preparation", key, split)
            pools[split], paths = collect_embeddings(args, rows, parent, variant, prefix, preprocess, device,
                                                      segmenter=segmenter, detector=detector)
            used = sum(len(items) for items in pools[split].values())
            coverage[split] = {"total": len(rows), "usable": used, "missed": len(rows) - used}
            LOG.info("  %d/%d images produced usable %s inputs", used, len(rows), variant)
            if split == "train":
                training_paths = paths
        state, result = fit_experiment(tail, pools["train"], pools["validation"], training_paths,
                                       parent, variant, args, seed, device)
        models[key] = state
        result["coverage"] = coverage
        metrics.append(result)
    save_checkpoint(args.checkpoint, {"format_version": 2, "settings": settings, "experiments": models, "shots": SHOTS})
    write_json(args.metrics, {
        "model": "ConvNeXt-Tiny with fine-tuned upper stages and a normalized MLP embedding",
        "settings": settings, "device": str(device), "seed": seed,
        "training_seconds": round(perf_counter() - started, 1), "experiments": metrics,
    }, indent=2)
    LOG.info("Checkpoint %s | validation metrics %s", args.checkpoint, args.metrics)


def restore_projection(experiment, device):
    if "head" in experiment:
        projection = projection_head(**experiment["head"])
    else:
        weights = experiment["projection"]["weight"]
        projection = nn.Linear(weights.shape[1], weights.shape[0], bias="bias" in experiment["projection"])
    projection.load_state_dict(experiment["projection"])
    return projection.to(device).eval()


def subclass_scores(query, centers, support=None, nearest_weight=0.0):
    scores = query @ centers.T
    if support is not None and nearest_weight:
        nearest = torch.einsum("...d,csd->...cs", query, support).amax(dim=-1)
        scores = scores.lerp(nearest, nearest_weight)
    return scores


def rank_features(feature, projection, centers, classes, support=None, nearest_weight=0.0):
    query = F.normalize(projection(feature), dim=-1)[0]
    scores = subclass_scores(query, centers, support, nearest_weight)
    values, indices = scores.topk(min(3, len(scores)))
    return [(classes[index], score) for index, score in zip(indices.tolist(), values.tolist())]


@torch.inference_mode()
def rank_subclasses(feature, experiment, device):
    support = experiment.get("support_embeddings")
    return rank_features(feature, restore_projection(experiment, device), experiment["prototypes"].to(device),
                         experiment["classes"], support.to(device) if support is not None else None,
                         experiment.get("nearest_support_weight", 0.0))


class SubclassRecognizer:
    def __init__(self, device, checkpoint=None, *, classifier=None, convnext=None, segmenter=None,
                 detector_weights=None, bird_score=None):
        self.device = device
        selected_checkpoint = checkpoint or preferred_checkpoint()
        bundle = load_checkpoint(selected_checkpoint)
        if bundle.get("format_version", 1) not in (1, 2):
            raise ValueError("Unsupported few-shot checkpoint format.")
        self.experiments = bundle["experiments"]
        self.settings = bundle.get("settings", {})
        self.classifier = classifier
        self.convnext = convnext or saved_path(self.settings.get("convnext")) or CONVNEXT_CHECKPOINT
        self.segmenter_path = segmenter or saved_path(self.settings.get("segmenter")) or SEGFORMER_CHECKPOINT
        self.detector_weights = detector_weights or saved_path(self.settings.get("detector_weights"))
        self.bird_score = bird_score if bird_score is not None else self.settings.get("bird_score", BIRD_SCORE)
        self.encoder = self.segmenter = self.detector = None
        self.active_experiment = None
        self.use_bundled_fallback = checkpoint is None and selected_checkpoint != CHECKPOINT
        self.overrides = dict(convnext=convnext, segmenter=segmenter, detector_weights=detector_weights,
                              bird_score=bird_score)
        self.fallback = None

    def source_for(self, parent, variant):
        key = f"{parent}/{variant}"
        if key in self.experiments:
            return self
        if self.use_bundled_fallback:
            if self.fallback is None:
                self.fallback = SubclassRecognizer(self.device, CHECKPOINT, classifier=self.classifier, **self.overrides)
            if key in self.fallback.experiments:
                return self.fallback
        return None

    @torch.inference_mode()
    def predict(self, image, parent, variant):
        key = f"{parent}/{variant}"
        source = self.source_for(parent, variant)
        if source is None:
            raise ValueError(f"The selected checkpoint has no {key} experiment. Train that experiment to use it.")
        if source is not self:
            return source.predict(image, parent, variant)
        experiment = self.experiments[key]
        if variant == "segmented" and self.segmenter is None:
            self.segmenter = AnimalSegmenter(self.segmenter_path, self.device)
        if variant == "detected" and self.detector is None:
            self.detector = BirdDetector(self.device, self.detector_weights, self.bird_score)
        prepared, = prepare_images([image], parent, variant, segmenter=self.segmenter, detector=self.detector)
        if prepared is None:
            return []
        if self.encoder is None:
            if self.classifier is not None and self.convnext.resolve() == CONVNEXT_CHECKPOINT:
                self.encoder, self.preprocess = self.classifier.model, self.classifier.preprocess
            else:
                self.encoder, self.preprocess = load_encoder(self.convnext, self.device)
        if self.active_experiment != key:
            self.configure_experiment(experiment)
            self.active_experiment = key
        if "encoder_tail" in experiment:
            pixels = normalized_images([prepared], self.preprocess, self.device, self.settings["image_size"])
            feature = self.tail(self.prefix(pixels))
        elif self.encoder is getattr(self.classifier, "model", None):
            feature = self.classifier.embed(prepared)
        else:
            feature = self.encoder(normalized_images([prepared], self.preprocess, self.device))
        return rank_features(feature, self.projection, self.centers, experiment["classes"],
                             self.support_embeddings, self.nearest_support_weight)

    def configure_experiment(self, experiment):
        if "encoder_tail" in experiment:
            self.prefix, tail = split_encoder(self.encoder, self.settings["unfreeze_stages"])
            self.tail = deepcopy(tail).eval()
            self.tail.load_state_dict(experiment["encoder_tail"])
        self.projection = restore_projection(experiment, self.device)
        self.centers = experiment["prototypes"].to(self.device)
        support = experiment.get("support_embeddings")
        self.support_embeddings = support.to(self.device) if support is not None else None
        self.nearest_support_weight = experiment.get("nearest_support_weight", 0.0)


def recognize(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recognizer = SubclassRecognizer(device, args.checkpoint, convnext=args.convnext, segmenter=args.segformer,
                                    detector_weights=args.detector_weights, bird_score=args.bird_score)
    matches = recognizer.predict(load_rgb(args.image), args.parent, args.variant)
    if not matches:
        reason = "The detector found no bird" if args.variant == "detected" else f"SegFormer found no {args.parent.lower()} foreground"
        raise ValueError(f"{reason} in this image.")
    for name, score in matches:
        print(f"{name}  (cosine similarity {score:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or use ConvNeXt-Tiny few-shot subclass recognition.")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--convnext", type=Path)
    parser.add_argument("--segformer", type=Path)
    parser.add_argument("--detector-weights", type=Path, help="Local SSDLite state dict or model/classes bundle.")
    parser.add_argument("--bird-score", type=float, help="Minimum bird detector score (default: 0.20).")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for input preparation and evaluation.")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--train-episodes", type=int, default=600)
    parser.add_argument("--val-episodes", type=int, default=200)
    parser.add_argument("--unfreeze-stages", type=int, choices=(1, 2), default=1)
    parser.add_argument("--backbone-lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=7.5e-4)
    parser.add_argument("--embedding-size", type=int, choices=(256, 512), default=EMBEDDING_SIZE)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--scale", type=float, default=SCALE)
    parser.add_argument("--nearest-support-weight", type=float, default=0.0,
                        help="Training option for all-subclass ranking (0 = prototype, 1 = nearest of five examples).")
    parser.add_argument("--image-size", type=int, help="Letterbox size for new training (defaults to the Part A size).")
    parser.add_argument("--experiment", action="append", choices=EXPERIMENTS,
                        help="Train a subset. Repeat to select several; requires explicit output paths.")
    parser.add_argument("--image", type=Path, help="Use the saved recognition model on one image.")
    parser.add_argument("--parent", choices=CLASSES, help="Parent class for an input image.")
    parser.add_argument("--variant", choices=("original", "segmented", "detected"), default="segmented")
    args = parser.parse_args()
    if min(args.batch_size, args.threads, args.train_episodes, args.val_episodes) < 1:
        parser.error("Batch size, threads and episode counts must be positive.")
    if any(not isfinite(value) or value <= 0 for value in (args.backbone_lr, args.head_lr, args.scale)):
        parser.error("Learning rates and the cosine scale must be finite and positive.")
    if not 0 <= args.dropout < 1 or (args.bird_score is not None and not 0 <= args.bird_score <= 1):
        parser.error("Dropout must be in [0, 1) and the bird detector score must be in [0, 1].")
    if not 0 <= args.nearest_support_weight <= 1:
        parser.error("Nearest support weight must be in [0, 1].")
    if args.image_size is not None and args.image_size < 32:
        parser.error("Image size must be at least 32.")
    torch.set_num_threads(args.threads)
    if args.image:
        if args.parent is None or args.variant not in INPUTS[args.parent]:
            parser.error("Use Bird with detected/segmented, or Cat/Dog with original/segmented.")
        try:
            recognize(args)
        except (ValueError, FileNotFoundError) as error:
            parser.exit(1, f"{error}\n")
        return
    if args.experiment and (args.checkpoint is None or args.metrics is None):
        parser.error("--experiment requires --checkpoint and --metrics so partial runs have their own outputs.")
    args.experiment = tuple(dict.fromkeys(args.experiment)) if args.experiment else None
    args.checkpoint = args.checkpoint or FINETUNED_CHECKPOINT
    args.metrics = args.metrics or FINETUNED_METRICS
    args.convnext = args.convnext or CONVNEXT_CHECKPOINT
    args.segformer = args.segformer or best_segmentation()[0]
    args.bird_score = BIRD_SCORE if args.bird_score is None else args.bird_score
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.metrics.with_suffix(".log"), mode="w", encoding="utf-8")])
    train(args)


if __name__ == "__main__":
    main()
