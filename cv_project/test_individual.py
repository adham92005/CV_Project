"""Task 7: which of these candidates is the SAME category as the anchor, for categories we never trained on?

    python -m cv_project.test_individual --folder <folder> [--threshold T] [--output <folder>]

(result.txt and rankings.txt are written into --folder, next to the anchor, unless --output is given)

The folder holds one image `anchor.<ext>` and several candidate images named after their category
(`Atlantic_Puffin.jpg` -> "Atlantic Puffin"). The categories are NOT in our training data, so nothing is
classified: we compare embeddings.
  1. Stage 1 gives the anchor's parent class (Bird / Cat / Dog).
  2. Bird: embeddings of the trained few-shot models A (detector crop) and B (segmented bird).
     Cat/Dog: penultimate features of the breed models A (original) and B (segmented).
  3. Cosine similarity anchor <-> every candidate; the most similar candidate is the answer, or "no match"
     if even the best similarity is below the threshold.
The threshold is NOT hard-coded: it was calibrated during training on same- vs different-category image pairs of
held-out validation images and is stored in each checkpoint. --threshold overrides it for both variants.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch

from .breed import BreedClassifier
from .classifier import AnimalClassifier
from .data import IMAGE_TYPES
from .detection import BirdDetector
from .few_shot import BirdRecognizer
from .inference import default_paths, variant_inputs
from .preprocessing import load_rgb
from .segmentation import AnimalSegmenter
from .test_pipeline import is_writable

NO_MATCH = "no match"


def display_name(path: Path) -> str:
    """'Atlantic_Puffin_2.jpg' -> 'Atlantic Puffin' (extension, underscores and trailing numbering removed)."""
    stem = re.sub(r"[\s_\-]*\(?\d+\)?$", "", path.stem)
    return stem.replace("_", " ").strip() or path.stem


def choose(similarities: list[tuple[str, float]], threshold: float) -> str:
    """The most similar candidate, or NO_MATCH if its similarity is below the threshold."""
    best_name, best_score = max(similarities, key=lambda item: item[1])
    return best_name if best_score >= threshold else NO_MATCH


def prepared_inputs(image, parent: str, models: dict) -> dict:
    """The input each model variant would see for this image (None = could not be prepared)."""
    mask = models["segmenter"].predict(image)
    found = models["detector"].detect(image) if parent == "Bird" else None
    return variant_inputs(image, parent, mask, found)


def load_models(args, parent: str, device) -> tuple[dict, dict]:
    """Loads only what this parent class needs. Returns (models, {variant: (embedder, threshold, calibration)})."""
    if parent == "Bird":
        needed = {"detector": args.detector, "bird A": args.bird_a, "bird B": args.bird_b}
    else:
        needed = {"breed A": args.breed_a, "breed B": args.breed_b}
    missing = [f"{name}: {path}" for name, path in needed.items() if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("Missing model files (train the stage first or pass the path):\n  " + "\n  ".join(missing))
    models = {"segmenter": AnimalSegmenter(args.segmenter, device)}
    if parent == "Bird":
        models["detector"] = BirdDetector(device, args.detector)
        a, b = BirdRecognizer(args.bird_a, device), BirdRecognizer(args.bird_b, device)
        return models, {"detected": (a, a.threshold, a.calibration), "segmented": (b, b.threshold, b.calibration)}
    a, b = BreedClassifier(args.breed_a, device), BreedClassifier(args.breed_b, device)
    return models, {"original": (a, a.thresholds[parent], (a.calibration or {}).get(parent)),
                    "segmented": (b, b.thresholds[parent], (b.calibration or {}).get(parent))}


def describe_calibration(threshold: float, calibration: dict | None, overridden: bool) -> str:
    if overridden:
        return f"threshold {threshold:.3f} (set with --threshold)"
    if not calibration:
        return f"threshold {threshold:.3f} (calibrated during training; details not stored in this checkpoint)"
    return (f"threshold {threshold:.3f} (calibrated: {calibration.get('method', 'max F1')}; F1 {calibration['f1']:.3f}, "
            f"precision {calibration['precision']:.3f}, recall {calibration['recall']:.3f}, equal-error-rate "
            f"{calibration.get('equal_error_rate', float('nan')):.3f}; mean similarity same {calibration.get('mean_same_similarity', float('nan')):.3f} "
            f"vs different {calibration.get('mean_different_similarity', float('nan')):.3f})")


OPTIMISTIC_NOTE = "calibrated on breeds seen in training, so optimistic for truly unseen breeds"


def read_folder(folder: Path) -> tuple[Path, list[Path]]:
    """(anchor image, candidate images). The anchor is the one image whose name is `anchor`."""
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_TYPES)
    anchors = [p for p in files if p.stem.lower() == "anchor"]
    candidates = [p for p in files if p.stem.lower() != "anchor"]
    if len(anchors) != 1 or not candidates:
        raise ValueError("The folder needs exactly one image named anchor.<ext> and at least one other image.")
    return anchors[0], candidates


def open_session(folder: Path, args, device, classifier: AnimalClassifier | None = None) -> dict:
    """Stage 1 on the anchor, then load the models its parent class needs. Slow part; do it once per folder.
    session["thresholds"] holds the calibrated threshold of every variant."""
    anchor_path, candidates = read_folder(folder)
    anchor = load_rgb(anchor_path)
    probabilities = (classifier or AnimalClassifier(args.classifier)).predict_image(anchor)
    parent = max(probabilities, key=probabilities.get)
    models, variants = load_models(args, parent, device)
    return {"anchor_path": anchor_path, "anchor": anchor, "candidates": candidates, "parent": parent,
            "confidence": probabilities[parent], "models": models, "variants": variants,
            "thresholds": {variant: calibrated for variant, (_, calibrated, _) in variants.items()}}


def compare(session: dict, thresholds: dict | None = None) -> dict:
    """Cosine similarity of the anchor against every candidate, per variant.
    `thresholds` ({variant: value}) overrides the calibrated ones; missing variants keep theirs."""
    parent, models = session["parent"], session["models"]
    anchor_inputs = prepared_inputs(session["anchor"], parent, models)
    candidate_inputs = [prepared_inputs(load_rgb(p), parent, models) for p in session["candidates"]]
    results = {}
    for variant, (embedder, calibrated, calibration) in session["variants"].items():
        override = (thresholds or {}).get(variant)
        overridden = override is not None and abs(override - calibrated) > 1e-6
        threshold = override if override is not None else calibrated
        entry = {"threshold": threshold, "calibrated": calibrated, "overridden": overridden,
                 "description": describe_calibration(threshold, calibration, overridden),
                 "note": OPTIMISTIC_NOTE if parent != "Bird" else None,
                 "ranking": [], "skipped": [], "answer": None, "detail": None, "message": None}
        results[variant] = entry
        if anchor_inputs[variant] is None:
            entry["message"] = ("no result: the anchor could not be prepared for this variant "
                                "(no bird detected, or no pixels of the parent class in the predicted mask)")
            continue
        anchor_embedding = embedder.embed(anchor_inputs[variant])
        for path, inputs in zip(session["candidates"], candidate_inputs):
            if inputs[variant] is None:
                entry["skipped"].append(display_name(path))
            else:
                entry["ranking"].append((display_name(path), float(anchor_embedding @ embedder.embed(inputs[variant]))))
        entry["ranking"].sort(key=lambda item: -item[1])
        if not entry["ranking"]:
            entry["message"] = "no result: no candidate could be prepared"
            continue
        entry["answer"] = choose(entry["ranking"], threshold)
        best_name, best_score = entry["ranking"][0]
        entry["detail"] = (f"best similarity {best_score:.4f} >= threshold {threshold:.3f}" if entry["answer"] != NO_MATCH
                           else f"best similarity {best_score:.4f} < threshold {threshold:.3f} ({best_name})")
    return {"anchor": session["anchor_path"].name, "parent": parent, "confidence": session["confidence"], "variants": results}


def table_text(result: dict) -> list[str]:
    """The ranked tables as printable lines (also written to rankings.txt)."""
    lines = []
    for variant, entry in result["variants"].items():
        header = f"[{variant}] {entry['description']}" + (f"  | NOTE: {entry['note']}" if entry["note"] else "")
        lines += ["", header]
        if entry["message"]:
            lines.append("  " + entry["message"])
            continue
        lines += [f"  {rank}. {name:<30} cosine similarity {score:.4f}" for rank, (name, score) in enumerate(entry["ranking"], start=1)]
        lines += [f"  -  {name:<30} skipped (could not be prepared for this variant)" for name in entry["skipped"]]
        lines.append(f"  -> predicted category: {entry['answer']} ({entry['detail']})")
    return lines


def write_results(result: dict, output: Path) -> Path:
    """Writes result.txt and rankings.txt into `output` (the folder holding the anchor by default). If that folder
    is not writable they go to ./individual_output instead. Returns the folder that was really used."""
    output.mkdir(parents=True, exist_ok=True)
    if not is_writable(output):
        print(f"ERROR: cannot write to {output}; writing the results to ./individual_output instead")
        output = Path.cwd() / "individual_output"
        output.mkdir(parents=True, exist_ok=True)
    answers = [f"{variant}: {entry['message'] or f'{entry['answer']} ({entry['detail']})'}" for variant, entry in result["variants"].items()]
    (output / "result.txt").write_text("\n".join([f"Parent class: {result['parent']}", *answers]) + "\n", encoding="utf-8")
    (output / "rankings.txt").write_text("\n".join([f"Anchor: {result['anchor']} -> {result['parent']}", *table_text(result)]) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--threshold", type=float, help="override the calibrated threshold")
    parser.add_argument("--output", type=Path, help="default: the --folder itself (next to the anchor)")
    defaults = default_paths()
    for name in vars(defaults):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, default=getattr(defaults, name))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        session = open_session(args.folder, args, device)
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error))
    print(f"Anchor {session['anchor_path'].name}: Stage-1 parent class = {session['parent']} ({session['confidence']:.1%})")
    result = compare(session, None if args.threshold is None else {v: args.threshold for v in session["variants"]})
    output = write_results(result, args.output or args.folder)
    print("\n".join(table_text(result)))
    print(f"\nWrote {output / 'result.txt'} and {output / 'rankings.txt'}")


if __name__ == "__main__":
    main()
