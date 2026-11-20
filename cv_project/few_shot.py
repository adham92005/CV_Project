from __future__ import annotations

import argparse
from collections import defaultdict
import logging
from pathlib import Path
from random import Random
from statistics import mean, pstdev
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoints import load_checkpoint
from .classifier import CHECKPOINT as CONVNEXT_CHECKPOINT, ImagePreprocessor, build_model
from .data import ARTIFACTS, CLASSES, DATASET, MANIFEST, load_rgb, read_json, write_json
from .segmentation import CHECKPOINT as SEGFORMER_CHECKPOINT, LABEL_IDS, AnimalSegmenter, foreground_image
from .train import save_checkpoint

CHECKPOINT = ARTIFACTS / "convnext_few_shot.pt"
METRICS = ARTIFACTS / "few_shot_validation.json"
INPUTS = {"Bird": ("segmented",), "Cat": ("original", "segmented"), "Dog": ("original", "segmented")}
WAYS = {"Bird": 5, "Cat": 3, "Dog": 5}
SHOTS = 5
QUERIES = 5
EMBEDDING_SIZE = 128
LOG = logging.getLogger(__name__)


def load_encoder(path: Path, device: torch.device):
    checkpoint = load_checkpoint(path)
    model = build_model()
    model.load_state_dict(checkpoint["model"])
    model.classifier[-1] = nn.Identity()
    model.to(device=device, memory_format=torch.channels_last).eval().requires_grad_(False)
    return model, ImagePreprocessor(checkpoint["image_size"])


def encode_images(model, preprocess, images, device):
    pixels = torch.stack([preprocess.transform(image) for image in images])
    return model(preprocess.normalize(pixels, device))


def segment_images(segmenter, images, parent):
    return [
        foreground_image(image, segmenter.pixel_labels(logits, image), parent)
        for image, logits in zip(images, segmenter.logits(images))
    ]


@torch.no_grad()
def collect_embeddings(args, manifest, encoder, preprocess, segmenter, device):
    all_embeddings, all_paths = {}, {}
    for split in ("train", "validation"):
        rows = manifest["splits"][split]
        for parent, variants in INPUTS.items():
            selected = [row for row in rows if row["label"] == parent]
            chunks = {variant: defaultdict(list) for variant in variants}
            paths = defaultdict(list)
            batches = range(0, len(selected), args.batch_size)
            for batch, start in enumerate(batches, start=1):
                batch_rows = selected[start:start + args.batch_size]
                images = [load_rgb(args.dataset / row["path"]) for row in batch_rows]
                segmented = segment_images(segmenter, images, parent)
                inputs = {"original": images, "segmented": segmented}
                for variant in variants:
                    batch_features = encode_images(encoder, preprocess, inputs[variant], device).cpu()
                    for row, embedding in zip(batch_rows, batch_features):
                        chunks[variant][row["subclass"]].append(embedding)
                for row in batch_rows:
                    paths[row["subclass"]].append(row["path"])
                if batch == 1 or batch % 25 == 0 or batch == len(batches):
                    LOG.info("ConvNeXt embeddings | %s %s | batch %d/%d", split, parent, batch, len(batches))
            for variant in variants:
                all_embeddings[split, parent, variant] = {
                    name: torch.stack(features) for name, features in chunks[variant].items()
                }
            all_paths[split, parent] = paths
    return all_embeddings, all_paths


def split_subclasses(training, validation, parent, seed):
    subclasses = sorted(training)
    if set(subclasses) != set(validation):
        raise ValueError(f"The {parent} train and validation splits must cover the same subclasses.")
    if any(len(training[name]) < SHOTS + QUERIES or len(validation[name]) < QUERIES for name in subclasses):
        raise ValueError(f"Each {parent} subclass needs at least {SHOTS + QUERIES} train and {QUERIES} validation images.")
    ways = WAYS[parent]
    novel_count = max(ways, round(len(subclasses) * 0.2))
    if len(subclasses) - novel_count < ways:
        raise ValueError(f"At least {ways * 2} {parent} subclasses are required for class-disjoint episodes.")
    Random(seed).shuffle(subclasses)
    return sorted(subclasses[novel_count:]), sorted(subclasses[:novel_count])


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


def prototypes(projection, support):
    return F.normalize(projection(support).mean(dim=1), dim=-1)


def classify_embeddings(projection, query, centers):
    return F.normalize(projection(query), dim=-1) @ centers.T * 10.0


def episode_logits(projection, support, query, device):
    centers = prototypes(projection, support.to(device))
    return classify_embeddings(projection, query.flatten(0, 1).to(device), centers)


def fit_experiment(training, validation, paths, parent, variant, args, seed, device):
    started = perf_counter()
    base, novel = split_subclasses(training, validation, parent, seed)
    width = next(iter(training.values())).shape[1]
    ways = WAYS[parent]
    torch.manual_seed(seed)
    projection = nn.Linear(width, EMBEDDING_SIZE).to(device)
    optimizer = torch.optim.AdamW(projection.parameters(), lr=0.001)
    targets = torch.arange(ways, device=device).repeat_interleave(QUERIES)
    rng = Random(seed)
    train_scores = []
    LOG.info("%s %s | %d-way %d-shot | %d base and %d novel subclasses",
             parent, variant, ways, SHOTS, len(base), len(novel))
    for step in range(1, args.train_episodes + 1):
        support, query = sample_episode(training, training, base, ways, rng, shared_pool=True)
        logits = episode_logits(projection, support, query, device)
        loss = F.cross_entropy(logits, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        train_scores.append((logits.detach().argmax(1) == targets).float().mean().item())
        if step == 1 or step % 200 == 0 or step == args.train_episodes:
            LOG.info("  episode %d/%d | train accuracy (last %d) %.2f%% | loss %.4f",
                     step, args.train_episodes, min(step, 200), 100 * mean(train_scores[-200:]), loss.item())

    projection.eval()
    with torch.inference_mode():
        validation_scores = []
        rng = Random(seed + 1)
        for _ in range(args.val_episodes):
            support, query = sample_episode(training, validation, novel, ways, rng)
            logits = episode_logits(projection, support, query, device)
            validation_scores.append((logits.argmax(1) == targets).float().mean().item())

        rng = Random(seed + 2)
        names = sorted(training)
        support_indices = {name: rng.sample(range(len(training[name])), SHOTS) for name in names}
        all_support = torch.stack([training[name][support_indices[name]] for name in names]).to(device)
        centers = prototypes(projection, all_support)
        predictions = classify_embeddings(projection, torch.cat([validation[name] for name in names]).to(device), centers)
        known_targets = torch.repeat_interleave(torch.arange(len(names), device=device),
                                               torch.tensor([len(validation[name]) for name in names], device=device))
        known_accuracy = (predictions.argmax(1) == known_targets).float().mean().item()

    LOG.info("%s %s | novel episodic validation %.2f%% | all-subclass validation %.2f%%",
             parent, variant, 100 * mean(validation_scores), 100 * known_accuracy)
    checkpoint = {
        "classes": names, "support_images": {name: [paths[name][i] for i in support_indices[name]] for name in names},
        "projection": projection.cpu().state_dict(), "prototypes": centers.cpu(),
    }
    metrics = {
        "parent": parent, "input": variant, "ways": ways, "shots": SHOTS, "queries_per_class": QUERIES,
        "base_subclasses": base, "novel_subclasses": novel, "train_episodes": args.train_episodes,
        "validation_episodes": args.val_episodes, "train_accuracy_last_episodes": mean(train_scores[-200:]),
        "novel_validation_accuracy": mean(validation_scores), "novel_validation_std": pstdev(validation_scores),
        "all_subclass_validation_accuracy": known_accuracy, "all_subclass_validation_count": len(known_targets),
        "episodic_seconds": round(perf_counter() - started, 1),
    }
    return checkpoint, metrics


def train(args):
    started = perf_counter()
    manifest = read_json(args.manifest)
    seed = manifest["seed"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder, preprocess = load_encoder(args.convnext, device)
    segmenter = AnimalSegmenter(args.segformer, device)
    LOG.info("ConvNeXt-Tiny frozen encoder | %s | %d-shot prototypes | seed %d", device, SHOTS, seed)
    features, paths = collect_embeddings(args, manifest, encoder, preprocess, segmenter, device)
    models, metrics = {}, []
    for parent, variants in INPUTS.items():
        for variant in variants:
            state, result = fit_experiment(features["train", parent, variant], features["validation", parent, variant],
                                           paths["train", parent], parent, variant, args, seed, device)
            models[f"{parent}/{variant}"] = state
            metrics.append(result)
    save_checkpoint(args.checkpoint, {"experiments": models, "shots": SHOTS})
    write_json(args.metrics, {
        "model": "ConvNeXt-Tiny with episodically trained projections and class prototypes",
        "device": str(device), "seed": seed, "training_seconds": round(perf_counter() - started, 1),
        "experiments": metrics,
    }, indent=2)
    LOG.info("Checkpoint %s | validation metrics %s", args.checkpoint, args.metrics)


@torch.inference_mode()
def rank_subclasses(feature, experiment, device):
    weights = experiment["projection"]["weight"]
    projection = nn.Linear(weights.shape[1], weights.shape[0], device=device)
    projection.load_state_dict(experiment["projection"])
    scores = classify_embeddings(projection, feature, experiment["prototypes"].to(device))[0] / 10
    values, indices = scores.topk(min(3, len(scores)))
    return [(experiment["classes"][index], score) for score, index in zip(values.tolist(), indices.tolist())]


@torch.inference_mode()
def recognize(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = load_checkpoint(args.checkpoint)["experiments"]
    experiment = state[f"{args.parent}/{args.variant}"]
    encoder, preprocess = load_encoder(args.convnext, device)
    image = load_rgb(args.image)
    if args.variant == "segmented":
        segmenter = AnimalSegmenter(args.segformer, device)
        mask = segmenter.predict(image)
        if not mask.histogram()[LABEL_IDS[args.parent]]:
            raise ValueError(f"SegFormer found no {args.parent.lower()} foreground in the image.")
        image = foreground_image(image, mask, args.parent)
    feature = encode_images(encoder, preprocess, [image], device)
    for name, score in rank_subclasses(feature, experiment, device):
        print(f"{name}  (cosine similarity {score:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or use ConvNeXt-Tiny few-shot subclass recognition.")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--convnext", type=Path, default=CONVNEXT_CHECKPOINT)
    parser.add_argument("--segformer", type=Path, default=SEGFORMER_CHECKPOINT)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--metrics", type=Path, default=METRICS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--train-episodes", type=int, default=600)
    parser.add_argument("--val-episodes", type=int, default=200)
    parser.add_argument("--image", type=Path, help="Use the saved recognition model on one image.")
    parser.add_argument("--parent", choices=CLASSES, help="Parent class for an input image.")
    parser.add_argument("--variant", choices=("original", "segmented"), default="segmented")
    args = parser.parse_args()
    if min(args.batch_size, args.threads, args.train_episodes, args.val_episodes) < 1:
        parser.error("Batch size, threads and episode counts must be positive.")
    torch.set_num_threads(args.threads)
    if args.image:
        if args.parent is None or args.variant not in INPUTS[args.parent]:
            parser.error("Specify the parent class for inference. Bird uses the segmented variant.")
        recognize(args)
        return
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.metrics.with_suffix(".log"), mode="w", encoding="utf-8")])
    train(args)


if __name__ == "__main__":
    main()
