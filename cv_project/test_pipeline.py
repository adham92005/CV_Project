"""Task 6: run the whole pipeline on a folder of images.

    python -m cv_project.test_pipeline --input <folder_or_image> [--output <folder>]

For every image a.jpg the files are written NEXT TO IT (or into --output if given):
    a.txt              line 1: Bird | Cat | Dog          (Stage-1 classifier)
                       line 2: Bird -> "detected: <species>, segmented: <species>"
                               Cat/Dog -> "original: <breed>, segmented: <breed>"
    a_detection.png    (Bird only) original with the detected box and score
    a_segmentation.png colour-coded 4-class mask         (Bird, Cat and Dog)
All models are loaded once. A failing image is logged, gets an a.txt with an error note, and the run continues.
Files this script wrote (names ending in _detection / _segmentation) are never used as input, so a second run on
the same folder does not process its own outputs. Original images are never modified. If an image's folder is not
writable the files go to --output, or else to ./pipeline_output, and the log says so. An existing a.txt is replaced.
"""
from __future__ import annotations

import argparse
import logging
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image, ImageDraw

from .classifier import AnimalClassifier
from .data import IMAGE_TYPES
from .inference import RecognitionStages, default_paths, variant_inputs
from .preprocessing import load_rgb
from .segmentation import COLORS

LOG = logging.getLogger("cv_project")
GENERATED_ENDINGS = ("_detection", "_segmentation")      # files written by this script
FALLBACK_FOLDER = "pipeline_output"


class Timer:
    """Collects the time of every pipeline stage (GPU work is synchronised so the numbers are real)."""

    def __init__(self) -> None:
        self.seconds: dict[str, list[float]] = defaultdict(list)

    @contextmanager
    def stage(self, name: str):
        start = perf_counter()
        yield
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.seconds[name].append(perf_counter() - start)


def top_name(ranking) -> str:
    return ranking[0][0]


def draw_detection(image: Image.Image, found) -> Image.Image:
    shown = image.copy()
    draw = ImageDraw.Draw(shown)
    size = max(14, image.width // 30)
    if found is None:
        draw.text((8, 8), "no bird detected", fill="#F4BD91", font_size=size)
        return shown
    box, score = found
    draw.rectangle(box, outline="#F4BD91", width=max(2, image.width // 150))
    draw.text((box[0] + 4, box[1] + 4), f"bird {score:.2f}", fill="#F4BD91", font_size=size)
    return shown


def process(path: Path, out_stem: Path, stages: RecognitionStages, timer: Timer, state: dict) -> tuple[str, str]:
    """Returns the two lines of the .txt file; writes the visualisations. May raise (state keeps the parent)."""
    image = load_rgb(path)
    with timer.stage("1 classify (ConvNeXt)"):
        probabilities = stages.classifier.predict_image(image)
    parent = state["parent"] = max(probabilities, key=probabilities.get)
    with timer.stage("2 segment (SegFormer-B2)"):
        mask = stages.segmenter.predict(image)
    Image.fromarray(COLORS[np.asarray(mask)]).save(out_stem.with_name(out_stem.name + "_segmentation.png"))

    if parent == "Bird":
        with timer.stage("3 detect (YOLO)"):
            found = stages.detector.detect(image)
        draw_detection(image, found).save(out_stem.with_name(out_stem.name + "_detection.png"))
        inputs = variant_inputs(image, parent, mask, found)
        if inputs["detected"] is None:
            detected = "no bird detected by the detector"
        else:
            with timer.stage("4 bird species A (detected crop)"):
                detected = top_name(stages.recognizers["detected"].rank(inputs["detected"]))
        if inputs["segmented"] is None:
            segmented = "no bird pixels in the predicted mask"
        else:
            with timer.stage("5 bird species B (segmented)"):
                segmented = top_name(stages.recognizers["segmented"].rank(inputs["segmented"]))
        return parent, f"detected: {detected}, segmented: {segmented}"

    inputs = variant_inputs(image, parent, mask)
    with timer.stage("4 breed A (original)"):
        original = top_name(stages.breeds["original"].predict(inputs["original"], parent))
    if inputs["segmented"] is None:
        segmented = f"no {parent.lower()} pixels in the predicted mask"
    else:
        with timer.stage("5 breed B (segmented)"):
            segmented = top_name(stages.breeds["segmented"].predict(inputs["segmented"], parent))
    return parent, f"original: {original}, segmented: {segmented}"


def is_generated(path: Path) -> bool:
    """True for the pictures this script writes (a_detection.png, a_segmentation.png): never an input."""
    return path.stem.lower().endswith(GENERATED_ENDINGS)


def output_stems(files: list[Path], output: Path | None = None) -> dict[Path, Path]:
    """a.jpg -> <next to it, or --output>/a. If two files would share a name (a.jpg and a.png in the same folder)
    the extension is kept in the name."""
    target = {f: (output or f.parent) for f in files}
    names = [(target[f], f.stem) for f in files]
    return {f: target[f] / (f.stem if names.count((target[f], f.stem)) == 1 else f"{f.stem}_{f.suffix[1:].lower()}")
            for f in files}


def find_images(location: Path) -> tuple[list[Path], list[Path]]:
    """(images to process, generated pictures skipped). `location` is a folder (not searched recursively) or one image."""
    candidates = [location] if location.is_file() else sorted(p for p in location.iterdir() if p.is_file())
    images = [p for p in candidates if p.suffix.lower() in IMAGE_TYPES]
    return [p for p in images if not is_generated(p)], [p for p in images if is_generated(p)]


def check_models(paths) -> None:
    """The pipeline needs every trained model; say which ones are missing instead of failing image by image."""
    missing = [f"{name}: {getattr(paths, name)}" for name in vars(default_paths()) if not Path(getattr(paths, name)).is_file()]
    if missing:
        raise FileNotFoundError("Missing model files (train the stage first or pass the path):\n  " + "\n  ".join(missing))


def load_models(paths) -> RecognitionStages:
    check_models(paths)
    return RecognitionStages(AnimalClassifier(paths.classifier), paths)


class Result(NamedTuple):
    parent: str              # line 1 of the .txt
    line: str                # line 2 of the .txt
    error: str | None
    stem: Path               # where the files really went (next to the image, --output or the fallback folder)
    notes: list[str]         # things worth telling the user (fallback used, previous result replaced)


def is_writable(folder: Path) -> bool:
    try:
        with tempfile.TemporaryFile(dir=folder):
            return True
    except OSError:
        return False


def sibling(stem: Path, suffix: str) -> Path:
    return stem.with_name(stem.name + suffix)            # not with_suffix: a name like "my.photo" has a dot


def run_one(path: Path, stem: Path, stages: RecognitionStages, timer: Timer, fallback: Path | None = None) -> Result:
    """Process one image and write <stem>.txt (+ pictures). Never raises: a failure becomes an error note in the
    .txt. If stem's folder is not writable, everything goes to `fallback` (default ./pipeline_output) instead."""
    notes, state, error_text = [], {}, None
    if not is_writable(stem.parent):
        target = fallback or Path.cwd() / FALLBACK_FOLDER
        notes.append(f"cannot write to {stem.parent}; the results for {path.name} go to {target} instead")
        LOG.error("%s: %s", path.name, notes[-1])
        stem = target / stem.name
    try:
        stem.parent.mkdir(parents=True, exist_ok=True)
        first, second = process(path, stem, stages, timer, state)
    except Exception as error:                      # keep going: one bad file must not stop the run
        error_text = f"{type(error).__name__}: {error}".replace("\n", " ")
        first, second = state.get("parent", "ERROR"), f"error: {error_text}"
    result_file = sibling(stem, ".txt")
    if result_file.exists():
        notes.append(f"replacing the previous result {result_file}")
    try:
        result_file.write_text(f"{first}\n{second}\n", encoding="utf-8")
    except OSError as error:
        error_text = error_text or f"could not write {result_file}: {error}"
        notes.append(f"could not write {result_file}: {error}")
    return Result(first, second, error_text, stem, notes)


def timing_lines(timer: Timer, images: int, total: float) -> list[str]:
    lines = [f"{'stage':<34} {'calls':>7} {'ms / call':>10}"]
    for name in sorted(timer.seconds):
        times = timer.seconds[name]
        lines.append(f"{name:<34} {len(times):>7} {1000 * sum(times) / len(times):>10.1f}")
    lines.append(f"{'whole pipeline per image':<34} {images:>7} {1000 * total / max(1, images):>10.1f}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="a folder of images or one image")
    parser.add_argument("--output", type=Path, help="write the results here instead of next to each image")
    defaults = default_paths()
    for name in vars(defaults):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, default=getattr(defaults, name))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not args.input.exists():
        raise SystemExit(f"{args.input} does not exist")
    files, generated = find_images(args.input)
    if generated:
        LOG.info("Skipping %d picture(s) written by an earlier run (*_detection / *_segmentation)", len(generated))
    if not files:
        raise SystemExit(f"No input images ({', '.join(sorted(IMAGE_TYPES))}) found in {args.input}")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)

    started = perf_counter()
    try:
        stages = load_models(args)
    except FileNotFoundError as error:
        raise SystemExit(str(error))
    load_seconds = perf_counter() - started
    timer, failures, folders = Timer(), [], set()
    stems = output_stems(files, args.output)
    started = perf_counter()
    for number, path in enumerate(files, start=1):
        result = run_one(path, stems[path], stages, timer, args.output)
        folders.add(result.stem.parent)
        for note in result.notes:
            LOG.info("   %s", note)
        if result.error:
            LOG.error("[%d/%d] %s FAILED: %s", number, len(files), path.name, result.error)
            failures.append(path.name)
        LOG.info("[%d/%d] %s -> %s | %s", number, len(files), path.name, result.parent, result.line)
    total = perf_counter() - started

    LOG.info("\nProcessed %d images (%d failed) on %s in %.1fs; models loaded in %.1fs", len(files), len(failures),
             stages.device, total, load_seconds)
    LOG.info("Results written to: %s", ", ".join(sorted(str(f) for f in folders)))
    LOG.info("\n".join(timing_lines(timer, len(files), total)))
    if failures:
        LOG.info("Failed: %s", ", ".join(failures))


if __name__ == "__main__":
    main()
