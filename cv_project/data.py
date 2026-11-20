from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "CVDatasetFall26"
ARTIFACTS = ROOT / "artifacts"
MANIFEST = ARTIFACTS / "splits.json"
CLASS_FOLDERS = {"Birds": "Bird", "Cats": "Cat", "Dogs": "Dog"}
CLASSES = tuple(CLASS_FOLDERS.values())
SPLITS = ("train", "validation", "test")
IMAGE_SIZE = 224
SEED = 42
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict, *, indent: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def scan_image(path: Path) -> tuple[str | None, str | None]:
    try:
        contents = path.read_bytes()
        with Image.open(BytesIO(contents)) as image:
            image.load()
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        return None, str(error)
    return sha256(contents).hexdigest(), None


def stratification(rows: list[dict]) -> list[str]:
    labels = [f"{row['label']}/{row['subclass']}" for row in rows]
    counts = Counter(labels)
    if min(counts.values()) >= 7:
        return labels
    return [row["label"] for row in rows]


def prepare(dataset: Path, destination: Path, seed: int = SEED) -> dict:
    from sklearn.model_selection import train_test_split

    paths = []
    for folder in CLASS_FOLDERS:
        image_dir = dataset / folder / "images"
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Missing image folder: {image_dir}")
        paths.extend(
            sorted(path for path in image_dir.rglob("*") if path.suffix.lower() in IMAGE_TYPES and path.is_file())
        )
    print(f"Checking {len(paths):,} image files", flush=True)
    rows = []
    excluded = []
    seen = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, (path, (digest, error)) in enumerate(zip(paths, pool.map(scan_image, paths)), start=1):
            relative = path.relative_to(dataset)
            label = CLASS_FOLDERS[relative.parts[0]]
            if error:
                excluded.append({"path": relative.as_posix(), "reason": error})
            elif digest in seen:
                source = seen[digest]
                if source["label"] != label:
                    raise ValueError(f"Conflicting labels for duplicate images: {relative} and {source['path']}")
                excluded.append({"path": relative.as_posix(), "duplicate_of": source["path"]})
            else:
                row = {"path": relative.as_posix(), "label": label, "subclass": "/".join(relative.parts[2:-1])}
                seen[digest] = row
                rows.append(row)
            if index % 2000 == 0:
                print(f"  Checked {index:,}/{len(paths):,}", flush=True)

    if set(row["label"] for row in rows) != set(CLASSES):
        raise ValueError("Usable images are required for each of Bird, Cat, and Dog.")
    development, test = train_test_split(
        rows, test_size=0.30, random_state=seed, stratify=stratification(rows)
    )
    train, validation = train_test_split(
        development, test_size=0.20, random_state=seed, stratify=stratification(development)
    )
    splits = dict(zip(SPLITS, (train, validation, test)))
    counts = {
        split: dict(Counter(row["label"] for row in items)) for split, items in splits.items()
    }
    manifest = {"seed": seed, "counts": counts, "excluded": excluded, "splits": splits}
    write_json(destination, manifest)
    print(f"Usable images: {len(rows):,} | Excluded: {len(excluded):,}")
    for split, items in splits.items():
        print(f"{split.title():<11} {len(items):>6,}  ({len(items) / len(rows):.2%})  {counts[split]}")
    print(f"Manifest: {destination}", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate animal images and create the 56/14/30 splits.")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    prepare(args.dataset, args.manifest, args.seed)


if __name__ == "__main__":
    main()
