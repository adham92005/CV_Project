from pathlib import Path

from .data import ARTIFACTS, read_json


def segmentation_paths(variant: str) -> tuple[Path, Path, Path]:
    suffix = "" if variant == "b0" else f"_{variant}"
    return (
        ARTIFACTS / f"segformer_{variant}.pt",
        ARTIFACTS / f"segmentation_validation{suffix}.json",
        ARTIFACTS / f"segmentation_examples{suffix}.png",
    )


def best_segmentation() -> tuple[Path, Path, Path]:
    baseline = segmentation_paths("b0")
    available = [
        paths for variant in ("b0", "b1", "b2")
        if (paths := segmentation_paths(variant))[1].is_file()
        and any(candidate.is_file() for candidate in (
            paths[0], ARTIFACTS / "bundled" / paths[0].name,
            ARTIFACTS / "bundled" / paths[0].with_suffix(".pt.gz").name,
        ))
    ]
    return max(available, key=lambda paths: read_json(paths[1])["best"]["mean_iou"], default=baseline)
