"""Dataset paths, the FROZEN split manifest (splits.json) and its fingerprint check.

`python -m cv_project.data fingerprint`   write (first time) or verify artifacts/splits.sha256
`python -m cv_project.data prepare`       how splits.json was made (refuses to overwrite it)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from .preprocessing import load_rgb  # noqa: F401  (re-exported: the GUI imports it from here)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "CVDatasetFall26"
ARTIFACTS = ROOT / "artifacts"
MANIFEST = ARTIFACTS / "splits.json"
# SegFormer-B2 (the only segmentation model). Kept here, not in segmentation.py, so app.py can read the
# paths without importing PyTorch at start-up.
SEGMENTER_CHECKPOINT = ARTIFACTS / "segformer_b2.pt"
SEGMENTATION_METRICS = ARTIFACTS / "segmentation_validation_b2.json"
SEGMENTATION_EXAMPLES = ARTIFACTS / "segmentation_examples_b2.png"
FINGERPRINT = ARTIFACTS / "splits.sha256"
CLASS_FOLDERS = {"Birds": "Bird", "Cats": "Cat", "Dogs": "Dog"}
CLASSES = tuple(CLASS_FOLDERS.values())
SPLITS = ("train", "validation", "test")
SEED = 42
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict, *, indent: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- frozen manifest
def fingerprint(path: Path = MANIFEST) -> dict:
    """SHA-256 of the manifest file plus per-split and per-label counts."""
    manifest = read_json(path)
    counts = {split: dict(Counter(row["label"] for row in rows)) for split, rows in manifest["splits"].items()}
    return {"sha256": sha256(path.read_bytes()).hexdigest(), "split_counts": {s: sum(c.values()) for s, c in counts.items()},
            "label_counts": counts}


def write_fingerprint() -> dict:
    info = fingerprint()
    lines = [f"{info['sha256']}  splits.json",
             f"# split counts: {json.dumps(info['split_counts'])}",
             f"# per-label counts: {json.dumps(info['label_counts'])}"]
    FINGERPRINT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return info


def load_manifest(path: Path = MANIFEST) -> dict:
    """Load splits.json after checking it still matches the stored fingerprint.
    Every training and evaluation script starts with this call, so a changed split aborts the run."""
    if not FINGERPRINT.is_file():
        raise SystemExit("artifacts/splits.sha256 is missing. Run: python -m cv_project.data fingerprint")
    expected = FINGERPRINT.read_text().split()[0]
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"ABORT: {path.name} changed (sha256 {actual[:12]}... != {expected[:12]}...). "
                         "The split is frozen; restore the original file.")
    return read_json(path)


def flat_name(relative: str) -> str:
    """'Birds/images/<subclass>/<file>.jpg' -> '<subclass>__<file>.jpg' (unique, usable as one file name)."""
    return relative.split("/", 2)[2].replace("/", "__")


def rows_of(manifest: dict, split: str, label: str | None = None) -> list[dict]:
    """All rows of a split, optionally only one parent class. Never moves rows between splits."""
    return [row for row in manifest["splits"][split] if label is None or row["label"] == label]


def limit_rows(rows: list[dict], per_label: int | None) -> list[dict]:
    """Debug helper for smoke tests: first `per_label` rows of every label (deterministic)."""
    if not per_label:
        return rows
    seen = Counter()
    kept = []
    for row in rows:
        if seen[row["label"]] < per_label:
            seen[row["label"]] += 1
            kept.append(row)
    return kept


class ManifestDataset(Dataset):
    """Images listed in manifest rows. `target_fn(row)` turns a row into the training target."""

    def __init__(self, rows: list[dict], transform, target_fn) -> None:
        self.rows, self.transform, self.target_fn = rows, transform, target_fn

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        return self.transform(load_rgb(DATASET / row["path"])), self.target_fn(row)


# --------------------------------------------------------------------------- creating the split (done once)
def scan_image(path: Path) -> tuple[str | None, str | None]:
    """Decode the file fully; return (sha256 of bytes, None) or (None, error text)."""
    try:
        contents = path.read_bytes()
        with Image.open(BytesIO(contents)) as image:
            image.load()
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        return None, str(error)
    return sha256(contents).hexdigest(), None


def stratification(rows: list[dict]) -> list[str]:
    labels = [f"{row['label']}/{row['subclass']}" for row in rows]
    return labels if min(Counter(labels).values()) >= 7 else [row["label"] for row in rows]


def prepare(destination: Path = MANIFEST, seed: int = SEED) -> None:
    from sklearn.model_selection import train_test_split

    if destination.exists():
        raise SystemExit(f"{destination} already exists and is frozen. Delete it by hand if you really want a new split.")
    paths = []
    for folder in CLASS_FOLDERS:
        paths.extend(sorted(p for p in (DATASET / folder / "images").rglob("*") if p.suffix.lower() in IMAGE_TYPES))
    rows, excluded, seen = [], [], {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for path, (digest, error) in zip(paths, pool.map(scan_image, paths)):
            relative = path.relative_to(DATASET)
            label = CLASS_FOLDERS[relative.parts[0]]
            if error:
                excluded.append({"path": relative.as_posix(), "reason": error})
            elif digest in seen:  # byte-identical copy of an image we already kept
                excluded.append({"path": relative.as_posix(), "duplicate_of": seen[digest]["path"]})
            else:
                seen[digest] = {"path": relative.as_posix(), "label": label, "subclass": "/".join(relative.parts[2:-1])}
                rows.append(seen[digest])
    # 30% test first, then 20% of the rest as validation -> 56 / 14 / 30, stratified by subclass.
    development, test = train_test_split(rows, test_size=0.30, random_state=seed, stratify=stratification(rows))
    train, validation = train_test_split(development, test_size=0.20, random_state=seed,
                                         stratify=stratification(development))
    splits = dict(zip(SPLITS, (train, validation, test)))
    counts = {split: dict(Counter(row["label"] for row in items)) for split, items in splits.items()}
    write_json(destination, {"seed": seed, "counts": counts, "excluded": excluded, "splits": splits})
    print(f"usable {len(rows)} | excluded {len(excluded)} | {counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("fingerprint", "prepare"))
    command = parser.parse_args().command
    if command == "prepare":
        prepare()
    elif FINGERPRINT.is_file():
        load_manifest()
        print("splits.json matches", FINGERPRINT.name, "->", fingerprint())
    else:
        print("wrote", FINGERPRINT.name, "->", write_fingerprint())


if __name__ == "__main__":
    main()
