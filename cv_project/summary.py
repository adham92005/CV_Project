"""Prints one table with the validation (and, if present, test) result and the training time of every model.

    python -m cv_project.summary

It only reads the metrics JSON files in artifacts/; nothing is evaluated or trained here.
"""
from __future__ import annotations

from .data import ARTIFACTS, read_json
from .few_shot import artifact_stem


def load(name: str) -> dict | None:
    path = ARTIFACTS / name
    return read_json(path) if path.is_file() else None


def minutes(run: dict | None) -> str:
    return "-" if not run else f"{run['training_seconds'] / 60:.1f} min"


def percent(value) -> str:
    return "-" if value is None else f"{100 * value:.1f}%"


def rows() -> list[tuple[str, str, str, str, str]]:
    """(model, metric, validation, test, training time)"""
    table = []
    run, test = load("validation.json"), load("validation_test.json")
    if run:
        table.append(("1 Parent classifier (ConvNeXt-T)", "accuracy / macro-F1",
                      f"{percent(run['validation_accuracy'])} / {run['macro_f1']:.3f}",
                      "-" if not test else f"{percent(test['accuracy'])} / {test['macro_f1']:.3f}", minutes(run)))
    run, test = load("segmentation_validation_b2.json"), load("segmentation_validation_b2_test.json")
    if run:
        table.append(("2 Segmentation (SegFormer-B2)", "mean IoU / pixel acc.",
                      f"{percent(run['best']['mean_iou'])} / {percent(run['best']['pixel_accuracy'])}",
                      "-" if not test else f"{percent(test['mean_iou'])} / {percent(test['pixel_accuracy'])}", minutes(run)))
    run = load("yolo_bird_validation.json")
    if run:
        test = load("yolo_bird_validation_test.json")
        table.append(("3 Bird detector (YOLOv8)", "mAP50 / mAP50-95",
                      f"{percent(run['validation']['mAP50'])} / {percent(run['validation']['mAP50_95'])}",
                      "-" if not test else f"{percent(test['mAP50'])} / {percent(test['mAP50_95'])}", minutes(run)))
    for variant, init in (("detected", "scratch"), ("segmented", "scratch"), ("detected", "finetuned"), ("segmented", "finetuned")):
        stem = artifact_stem(variant, init)
        run, test = load(f"{stem}.json"), load(f"{stem}_test.json")
        if run:
            def cell(result):
                return f"{percent(result['novel_5way_1shot']['mean'])} (1-shot) / {percent(result['novel_5way_5shot']['mean'])} (5-shot)"
            table.append((f"4 Bird species, {variant}, " + ("from scratch (required)" if init == "scratch" else "fine-tuned (extra)"), "unseen species, 5-way", cell(run["validation"]),
                          "-" if not test else cell(test), minutes(run)))
    for variant in ("original", "segmented"):
        run, test = load(f"breed_{variant}.json"), load(f"breed_{variant}_test.json")
        if run:
            known = run["validation_parent_known"]
            table.append((f"5 Cat/dog breed, {variant}", "accuracy / macro-F1 (parent known)",
                          f"{percent(known['accuracy'])} / {known['macro_f1']:.3f}",
                          "-" if not test else f"{percent(test['test_parent_known']['accuracy'])} / {test['test_parent_known']['macro_f1']:.3f}",
                          minutes(run)))
    return table


def main() -> None:
    table = rows()
    if not table:
        raise SystemExit("No metrics found in artifacts/ yet.")
    header = ("model", "metric", "validation", "test", "training")
    widths = [max(len(str(row[i])) for row in [header, *table]) for i in range(5)]
    for row in [header, *table]:
        print("  ".join(str(cell).ljust(width) for cell, width in zip(row, widths)))
    print("\nTest numbers appear only after the matching --evaluate-test run (test split is never used for selection).")


if __name__ == "__main__":
    main()
