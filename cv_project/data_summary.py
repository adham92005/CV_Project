"""Task 0: data preparation summary for the report.

    python -m cv_project.data_summary

Writes artifacts/data_summary.json and artifacts/data_preparation_samples.png and prints the summary.
Reads every image header, mask and bbox file once (about a minute). Nothing is modified.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .data import (ARTIFACTS, CLASS_FOLDERS, CLASSES, DATASET, IMAGE_TYPES, SPLITS, load_manifest,
                   rows_of, write_json)
from .preprocessing import (IGNORE, LABEL_IDS, MASK_THRESHOLD, bbox_path, foreground_image, letterbox,
                            load_bbox, load_image_and_mask, mask_path)

SEGMENTATION_SIZE = 256        # only used to draw the letterbox example
PALETTE = np.array([(23, 31, 34), (107, 217, 166), (241, 180, 105), (130, 172, 241)], dtype=np.uint8)


def inspect_row(row: dict) -> dict:
    """Facts about one image: size after EXIF, orientation tag, mask values, bbox validity."""
    relative = Path(row["path"])
    out = {"label": row["label"]}
    with Image.open(DATASET / relative) as image:
        raw_w, raw_h = image.size
        orientation = image.getexif().get(274, 1)
    swapped = orientation in (5, 6, 7, 8)             # EXIF rotations by 90 degrees swap width and height
    width, height = (raw_h, raw_w) if swapped else (raw_w, raw_h)
    out.update(width=width, height=height, rotated=orientation != 1)

    with Image.open(mask_path(DATASET, relative)) as mask:
        values = np.unique(np.asarray(mask))
        out.update(mask_values=values.tolist(), mask_size_ok=mask.size == (raw_w, raw_h),
                   mask_empty=not (np.asarray(mask) >= MASK_THRESHOLD).any())
    if out["rotated"]:                                 # the mask must follow the image's EXIF rotation
        image, ids = load_image_and_mask(DATASET, row)
        out["rotation_aligned"] = image.size == ids.size

    if row["label"] == "Bird":
        path = bbox_path(DATASET, relative)
        if not path.is_file():
            out["bbox"] = "missing"
        else:
            x1, y1, x2, y2 = load_bbox(path)
            inside = lambda w, h: x1 >= 0 and y1 >= 0 and x2 <= w and y2 <= h
            out["bbox"] = ("zero_area" if x2 <= x1 or y2 <= y1 else "ok" if inside(width, height) else "out_of_bounds")
            if out["rotated"]:                         # does the box match the rotated or the raw pixel grid?
                fits = (inside(width, height), inside(raw_w, raw_h))
                out["bbox_fits"] = {(True, True): "both", (True, False): "rotated_only",
                                    (False, True): "raw_only", (False, False): "neither"}[fits]
    return out


def size_stats(values: list[int]) -> dict:
    return {"min": min(values), "median": median(values), "max": max(values)}


def visualization(rows: list[dict], path: Path) -> None:
    """One row per sample: original | letterboxed input | mask | bbox | segmented (black background)."""
    tile = 190
    titles = ("Original", f"Letterbox {SEGMENTATION_SIZE}", "Mask (class ids)", "Bounding box", "Segmented (GT mask)")
    sheet = Image.new("RGB", (len(titles) * tile, 28 + len(rows) * (tile + 4)), "#172125")
    draw = ImageDraw.Draw(sheet)
    for column, title in enumerate(titles):
        draw.text((column * tile + 6, 8), title, fill="#F0F6F4")
    for index, row in enumerate(rows):
        image, ids = load_image_and_mask(DATASET, row)
        boxed = image.copy()
        if row["label"] == "Bird":
            ImageDraw.Draw(boxed).rectangle(load_bbox(bbox_path(DATASET, row["path"])), outline="#F4BD91", width=4)
        padded, _ = letterbox(image, SEGMENTATION_SIZE, (124, 116, 104), Image.Resampling.BILINEAR)
        panels = (image, padded, Image.fromarray(PALETTE[np.asarray(ids)]),
                  boxed if row["label"] == "Bird" else Image.new("RGB", (tile, tile), "#10191C"),
                  foreground_image(image, ids, row["label"]))
        for column, panel in enumerate(panels):
            small = ImageOps.contain(panel, (tile - 6, tile - 6))
            sheet.paste(small, (column * tile + 3, 28 + index * (tile + 4) + (tile - small.height) // 2))
    sheet.save(path)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    manifest = load_manifest()
    usable = [row for split in SPLITS for row in rows_of(manifest, split)]
    on_disk = {name: sum(1 for p in (DATASET / folder / "images").rglob("*") if p.suffix.lower() in IMAGE_TYPES)
               for folder, name in CLASS_FOLDERS.items()}
    excluded = manifest["excluded"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        facts = list(pool.map(inspect_row, usable))
    birds = [f for f in facts if "bbox" in f]

    per_split = {s: {c: sum(r["label"] == c for r in rows_of(manifest, s)) for c in CLASSES} for s in SPLITS}
    per_subclass = defaultdict(lambda: defaultdict(dict))
    for split in SPLITS:
        for (label, sub), n in Counter((r["label"], r["subclass"]) for r in rows_of(manifest, split)).items():
            per_subclass[label][sub][split] = n
    summary = {
        "files_on_disk": {**on_disk, "total": sum(on_disk.values())},
        "usable_images": len(usable),
        "excluded": {"total": len(excluded), "duplicates": sum("duplicate_of" in e for e in excluded),
                     "corrupt": sum("reason" in e for e in excluded), "files": excluded},
        "images_per_class_per_split": per_split,
        "images_per_subclass_per_split": {label: dict(subs) for label, subs in per_subclass.items()},
        "image_size_after_exif": {"width": size_stats([f["width"] for f in facts]),
                                  "height": size_stats([f["height"] for f in facts])},
        "exif_rotated_images": sum(f["rotated"] for f in facts),
        "rotated_masks_aligned": all(f["rotation_aligned"] for f in facts if "rotation_aligned" in f),
        "mask_check": {"pixel_values_found": sorted({v for f in facts for v in f["mask_values"]}),
                       "threshold": MASK_THRESHOLD, "size_mismatch": sum(not f["mask_size_ok"] for f in facts),
                       "empty_masks": sum(f["mask_empty"] for f in facts),
                       "empty_masks_per_class": dict(Counter(f["label"] for f in facts if f["mask_empty"])),
                       "ignore_index_used_for_padding": IGNORE, "class_ids": LABEL_IDS},
        "bbox_check": {"bird_images": len(birds), **dict(Counter(f["bbox"] for f in birds)),
                       "format": "x1 y1 x2 y2, pixels, xyxy, one box per image",
                       "rotated_images_box_fits": dict(Counter(f["bbox_fits"] for f in birds if "bbox_fits" in f))},
    }
    write_json(ARTIFACTS / "data_summary.json", summary, indent=2)
    samples = [rows_of(manifest, "train", c)[i] for c, i in (("Bird", 0), ("Bird", 7), ("Cat", 0), ("Dog", 0))]
    visualization(samples, ARTIFACTS / "data_preparation_samples.png")

    print("DATA PREPARATION SUMMARY")
    print(f"  files on disk {summary['files_on_disk']} | usable {len(usable)} | excluded {len(excluded)} "
          f"(duplicates {summary['excluded']['duplicates']}, corrupt {summary['excluded']['corrupt']})")
    for split in SPLITS:
        print(f"  {split:<10} {per_split[split]} total {sum(per_split[split].values())}")
    for label, subs in per_subclass.items():
        print(f"  {label}: {len(subs)} subclasses, train images per subclass "
              f"{size_stats([v.get('train', 0) for v in subs.values()])}")
    print(f"  image size after EXIF: {summary['image_size_after_exif']} | EXIF-rotated: {summary['exif_rotated_images']}")
    print(f"  masks: {summary['mask_check']}")
    print(f"  bboxes: {summary['bbox_check']}")
    print("  wrote artifacts/data_summary.json and artifacts/data_preparation_samples.png")


if __name__ == "__main__":
    main()
