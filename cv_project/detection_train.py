"""Task 3: fine-tune a COCO-pretrained YOLOv8 on OUR bird boxes (single class "bird").

    python -m cv_project.detection_train                 build YOLO folder from splits.json, train, validate
    python -m cv_project.detection_train --evaluate-test final numbers on the TEST split (once)

How the YOLOv8 training loop works (for the oral discussion)
-----------------------------------------------------------
* Backbone : CSPDarknet-style CNN (C2f blocks) turns the 640x640 image into feature maps at strides 8/16/32.
* Neck     : PAN-FPN mixes those maps top-down and bottom-up so small and large birds both get strong features.
* Head     : decoupled and anchor-free; at every grid cell of every scale one branch predicts the box
             (left/top/right/bottom distances as a distribution) and one predicts the class score (here: bird).
* Loss     : CIoU box loss (overlap, centre distance, aspect ratio) + Distribution Focal Loss for the box
             edges + BCE classification loss. A task-aligned assigner picks which cells are "responsible"
             for each ground-truth box. YOLOv8 has no separate objectness score.
* Training : pretrained COCO weights are fine-tuned with mosaic / flip / scale / HSV augmentation
             (ultralytics defaults, training only), AdamW-style auto optimiser, cosine-free linear LR decay,
             mixed precision, early stopping when validation fitness stops improving.
* Inference: every cell proposes a box; low scores are dropped and NMS removes duplicates, keeping the best of
             each overlapping group.
* mAP@0.5  : for the "bird" class, sort predictions by score, count a prediction as correct if its IoU with a
             ground-truth box is >= 0.5, and take the area under the precision-recall curve.
  mAP@0.5:0.95 averages that area over IoU thresholds 0.5, 0.55, ..., 0.95 (a stricter, localisation-sensitive score).
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import shutil
from collections import Counter
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw

from .data import ARTIFACTS, DATASET, flat_name, limit_rows, load_manifest, rows_of, write_json
from .detection import YOLO_HOME, BirdDetector, load_yolo
from .preprocessing import bbox_path, load_bbox, load_rgb
from .training import get_device, set_seed, setup_logging

# ---------------------------------------------------------------- config (hyperparameters live here)
CONFIG = {
    "seed": 42,
    "model": "yolov8s.pt",     # COCO-pretrained; use --model yolov8n.pt if too slow / too big for the GPU
    "imgsz": 640,
    "epochs": 40,
    "patience": 10,            # stop when validation fitness has not improved for 10 epochs
    "batch": 16,               # fits 6 GB with mixed precision (peak memory is logged)
    "workers": 4,
}
LOG = logging.getLogger("cv_project")
SPLIT_FOLDERS = {"train": "train", "validation": "val", "test": "test"}   # our name -> ultralytics name


# ---------------------------------------------------------------- dataset: our splits -> YOLO folder layout
def oriented_size(path: Path) -> tuple[int, int, bool]:
    """Width, height AFTER the EXIF rotation, and whether the file has a rotation tag.
    The dataset's boxes are in these rotated (as displayed) coordinates (checked: mask-box IoU 0.99)."""
    with Image.open(path) as image:
        width, height = image.size
        orientation = image.getexif().get(274, 1)
    return (height, width, True) if orientation in (5, 6, 7, 8) else (width, height, orientation != 1)


def place_image(source: Path, target: Path, rotated: bool) -> None:
    """Hard-link (else copy) the image. EXIF-rotated files are re-saved upright so no tool can disagree
    about their orientation. The original dataset is never modified."""
    if target.exists():
        return
    if rotated:
        load_rgb(source).save(target, quality=95)
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def yolo_label(box, width: int, height: int) -> str:
    """'class cx cy w h', all normalised to 0..1, from a pixel xyxy box."""
    x1, y1, x2, y2 = box
    return f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"


def build_dataset(manifest: dict, out: Path, limit: int | None) -> tuple[dict, list[str]]:
    """Create out/{images,labels}/{train,val,test} from the frozen splits. Birds without a valid box are
    skipped (and counted); no image ever changes split."""
    report, rotated_names = {}, []
    for split, folder in SPLIT_FOLDERS.items():
        (out / "images" / folder).mkdir(parents=True, exist_ok=True)
        (out / "labels" / folder).mkdir(parents=True, exist_ok=True)
        rows = limit_rows(rows_of(manifest, split, "Bird"), limit)
        dropped = Counter()
        for row in rows:
            box_file = bbox_path(DATASET, row["path"])
            if not box_file.is_file():
                dropped["missing_bbox_file"] += 1
                continue
            width, height, rotated = oriented_size(DATASET / row["path"])
            box = load_bbox(box_file)
            if box[2] <= box[0] or box[3] <= box[1]:
                dropped["zero_area"] += 1
            elif box[0] < 0 or box[1] < 0 or box[2] > width or box[3] > height:
                dropped["out_of_bounds"] += 1
            else:
                name = flat_name(row["path"])
                place_image(DATASET / row["path"], out / "images" / folder / name, rotated)
                if rotated and folder == "train":
                    rotated_names.append(name)
                (out / "labels" / folder / Path(name).with_suffix(".txt")).write_text(yolo_label(box, width, height) + "\n")
        report[folder] = {"bird_rows": len(rows), "used": len(rows) - sum(dropped.values()), "dropped": dict(dropped)}
        LOG.info("YOLO data | %-5s bird rows %d | used %d | dropped %d %s", folder, len(rows),
                 report[folder]["used"], sum(dropped.values()), dict(dropped))
    # ultralytics reads this file; paths are absolute so it never looks anywhere else.
    (out / "data.yaml").write_text(f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
                                   "test: images/test\nnames:\n  0: bird\n")
    return report, rotated_names


def draw_label_check(out: Path, rotated_names: list[str], count: int = 8) -> Path:
    """Visual proof that the conversion is right: boxes redrawn from the YOLO txt files onto the images
    (the first 4 are EXIF-rotated images, the hardest case)."""
    plain = [p for p in sorted((out / "images" / "train").glob("*")) if p.name not in set(rotated_names)]
    chosen = [out / "images" / "train" / n for n in rotated_names[:4]] + plain[: count - len(rotated_names[:4])]
    tile = 220
    sheet = Image.new("RGB", (4 * tile, ((len(chosen) + 3) // 4) * tile), "#172125")
    for index, path in enumerate(chosen):
        image = Image.open(path).convert("RGB")
        w, h = image.size
        cx, cy, bw, bh = map(float, (out / "labels" / "train" / path.with_suffix(".txt").name).read_text().split()[1:])
        ImageDraw.Draw(image).rectangle(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h),
                                        outline="#F4BD91", width=max(2, w // 100))
        image.thumbnail((tile, tile))
        sheet.paste(image, ((index % 4) * tile, (index // 4) * tile))
    target = out / "label_check.png"
    sheet.save(target)
    return target


# ---------------------------------------------------------------- reporting helpers
def log_epoch(trainer) -> None:
    """Called by ultralytics after every epoch: one line to the console AND the .log file."""
    m, t = trainer.metrics, trainer.label_loss_items(trainer.tloss, prefix="train")
    if "val/box_loss" not in m:          # ultralytics also fires this callback after the final best.pt evaluation
        return
    LOG.info("Epoch %d/%d | train box %.3f cls %.3f dfl %.3f | val box %.3f cls %.3f dfl %.3f | "
             "P %.3f R %.3f mAP50 %.4f mAP50-95 %.4f", trainer.epoch + 1, trainer.epochs,
             t["train/box_loss"], t["train/cls_loss"], t["train/dfl_loss"], m["val/box_loss"], m["val/cls_loss"],
             m["val/dfl_loss"], m["metrics/precision(B)"], m["metrics/recall(B)"], m["metrics/mAP50(B)"],
             m["metrics/mAP50-95(B)"])


def box_metrics(metrics) -> dict:
    return {"precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
            "mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map),
            "speed_ms_per_image": {k: round(v, 2) for k, v in metrics.speed.items()}}


def save_examples(weights: Path, out: Path, rows: list[dict], path: Path, count: int = 8) -> None:
    """Validation predictions: ground truth in green, prediction in orange with its score."""
    detector = BirdDetector(weights=weights)
    tile = 250
    sheet = Image.new("RGB", (4 * tile, ((min(count, len(rows)) + 3) // 4) * tile), "#172125")
    for index, row in enumerate(rows[:count]):
        image = load_rgb(DATASET / row["path"])
        draw = ImageDraw.Draw(image)
        width = max(2, image.width // 100)
        draw.rectangle(load_bbox(bbox_path(DATASET, row["path"])), outline="#59d98e", width=width)
        found = detector.detect(image)
        if found:
            draw.rectangle(found[0], outline="#F4BD91", width=width)
            draw.text((found[0][0] + 4, found[0][1] + 4), f"{found[1]:.2f}", fill="#F4BD91", font_size=max(14, image.width // 25))
        image.thumbnail((tile, tile))
        sheet.paste(image, ((index % 4) * tile, (index // 4) * tile))
    sheet.save(path)


def plot_curves(history: list[dict], path: Path) -> None:
    """Training curves from results.csv (this ultralytics version writes an .svg, we want a .png)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for key in ("train/box_loss", "val/box_loss", "train/cls_loss", "val/cls_loss"):
        axes[0].plot(epochs, [row[key] for row in history], label=key)
    for key in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)", "metrics/recall(B)"):
        axes[1].plot(epochs, [row[key] for row in history], label=key)
    for axis, title in zip(axes, ("losses", "validation metrics")):
        axis.set_title(title)
        axis.set_xlabel("epoch")
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def read_history(csv_path: Path) -> list[dict]:
    with csv_path.open() as handle:
        return [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(handle)]


# ---------------------------------------------------------------- train / evaluate
def train(args) -> None:
    cfg = {**CONFIG, **{k: v for k, v in (("model", args.model), ("epochs", args.epochs), ("batch", args.batch)) if v}}
    set_seed(cfg["seed"])
    manifest = load_manifest()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    LOG.info("Config: %s", cfg)
    device = get_device()
    data_report, rotated_names = build_dataset(manifest, out / "yolo_data", args.limit)
    LOG.info("Label check image: %s", draw_label_check(out / "yolo_data", rotated_names))
    if args.prepare_only:
        return

    pretrained = YOLO_HOME / "weights" / cfg["model"]
    pretrained.parent.mkdir(parents=True, exist_ok=True)
    model = load_yolo(pretrained)                                  # downloads COCO weights into .work/yolo/weights
    model.add_callback("on_fit_epoch_end", log_epoch)
    started = perf_counter()
    model.train(data=str(out / "yolo_data" / "data.yaml"), imgsz=cfg["imgsz"], epochs=cfg["epochs"],
                patience=cfg["patience"], batch=cfg["batch"], workers=cfg["workers"], seed=cfg["seed"],
                deterministic=True, amp=True, device=0 if device.type == "cuda" else "cpu",
                project=str(out / "yolo_runs"), name="bird", exist_ok=True, plots=True, verbose=False)
    training_seconds = perf_counter() - started
    run = out / "yolo_runs" / "bird"
    shutil.copyfile(run / "weights" / "best.pt", args.weights)     # best = highest validation fitness
    shutil.copyfile(run / "results.csv", out / "yolo_bird_results.csv")
    plot_curves(read_history(out / "yolo_bird_results.csv"), out / "yolo_bird_results.png")

    validation = box_metrics(load_yolo(args.weights).val(data=str(out / "yolo_data" / "data.yaml"), split="val",
                                                         imgsz=cfg["imgsz"], batch=cfg["batch"], verbose=False,
                                                         project=str(out / "yolo_runs"), name="bird_val", exist_ok=True))
    val_rows = limit_rows(rows_of(manifest, "validation", "Bird"), args.limit)
    save_examples(args.weights, out, val_rows, out / "yolo_bird_examples.png")
    peak = None
    if device.type == "cuda":
        import torch
        peak = round(torch.cuda.max_memory_reserved() / 2**30, 2)
        LOG.info("Peak GPU memory reserved by this process: %.2f GiB", peak)
    write_json(args.metrics, {
        "model": cfg["model"].replace(".pt", ""), "pretrained": f"{cfg['model']} (ultralytics, COCO)",
        "task": "single-class bird detection", "device": str(device), "seed": cfg["seed"], "config": cfg,
        "selection": "ultralytics best.pt = best validation fitness (0.1 mAP50 + 0.9 mAP50-95)",
        "dataset": data_report, "validation": validation, "training_seconds": round(training_seconds, 1),
        "inference_ms_per_image": round(sum(validation["speed_ms_per_image"].values()), 2),
        "history": read_history(out / "yolo_bird_results.csv"), "peak_gpu_gib": peak,
        "files": {"weights": str(args.weights), "curves": str(out / "yolo_bird_results.png"),
                  "examples": str(out / "yolo_bird_examples.png")}}, indent=2)
    LOG.info("Validation | P %.3f R %.3f mAP50 %.4f mAP50-95 %.4f | training %.1fs | weights %s",
             validation["precision"], validation["recall"], validation["mAP50"], validation["mAP50_95"],
             training_seconds, args.weights)


def evaluate_test(args) -> None:
    """Final report numbers on the TEST split (only read here, never during training)."""
    data = args.out / "yolo_data"
    build_dataset(load_manifest(), data, args.limit)                # idempotent; makes sure test/ exists
    metrics = box_metrics(load_yolo(args.weights).val(data=str(data / "data.yaml"), split="test", imgsz=CONFIG["imgsz"],
                                                      batch=CONFIG["batch"], verbose=False, project=str(args.out / "yolo_runs"),
                                                      name="bird_test", exist_ok=True))
    write_json(args.metrics.with_name(args.metrics.stem + "_test.json"), {"split": "test", **metrics}, indent=2)
    LOG.info("TEST | P %.3f R %.3f mAP50 %.4f mAP50-95 %.4f", metrics["precision"], metrics["recall"],
             metrics["mAP50"], metrics["mAP50_95"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ARTIFACTS, help="where yolo_data/, yolo_runs/ and outputs go")
    parser.add_argument("--weights", type=Path, help="default: <out>/yolo_bird.pt")
    parser.add_argument("--metrics", type=Path, help="default: <out>/yolo_bird_validation.json")
    parser.add_argument("--model", help="yolov8s.pt (default) or yolov8n.pt")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--limit", type=int, help="smoke test: only the first N birds of every split")
    parser.add_argument("--prepare-only", action="store_true", help="only build the YOLO folder + label check image")
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()
    args.weights = args.weights or args.out / "yolo_bird.pt"
    args.metrics = args.metrics or args.out / "yolo_bird_validation.json"
    args.out.mkdir(parents=True, exist_ok=True)
    setup_logging(args.metrics.with_suffix(".test.log" if args.evaluate_test else ".log"))
    (evaluate_test if args.evaluate_test else train)(args)


if __name__ == "__main__":
    main()
