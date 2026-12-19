r"""Compares the REQUIRED scratch-trained bird few-shot models (ResNet-18) with the EXTRA fine-tuned ones (ConvNeXt-Tiny).

    .\.venv\Scripts\python.exe report\compare_bird_models.py

Reads artifacts/bird_fewshot_{scratch_,}{detected,segmented}{,_test}.json and writes
artifacts/bird_fewshot_comparison.json and artifacts/bird_fewshot_comparison.md. Nothing is trained or evaluated here.
"""
import json
from pathlib import Path

ART = Path(__file__).resolve().parent.parent / "artifacts"
MODELS = {"scratch": "bird_fewshot_scratch_{v}", "finetuned": "bird_fewshot_{v}"}
METRICS = (("novel_5way_1shot", "5-way 1-shot"), ("novel_5way_5shot", "5-way 5-shot"))


DIFFERENCES = (
    ("initialisation", "random, no pretrained weights", "ImageNet-1K pretrained ConvNeXt-Tiny, fine-tuned"),
    ("architecture", "ResNet-18 (BatchNorm) + 256-d head", "ConvNeXt-Tiny (LayerNorm) + 256-d head"),
    ("input size", "160 px", "224 px"),
    ("augmentation", "strong: wide crops, rotation, colour jitter, random erasing", "mild: crop, flip, colour jitter"),
    ("loss", "batch-all triplet (margin 0.2) + cosine-softmax classification over the 156 base species", "batch-hard triplet (margin 0.3) only"),
    ("batch (species x images)", "16 x 4", "8 x 4"),
    ("epochs / warm-up", "40 / 3", "25 / 1"),
    ("learning rate / clipping", "5e-4 for all weights, gradient clip 5", "1e-4 backbone, 1e-3 head, no clipping"),
)


def load(name):
    path = ART / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def main() -> None:
    rows, out = [], {}
    for variant in ("detected", "segmented"):
        for init, pattern in MODELS.items():
            stem = pattern.format(v=variant)
            val, test = load(stem), load(stem + "_test")
            if not val:
                continue
            entry = {"variant": variant, "init": init, "pretrained": val["pretrained"], "epochs": val["config"]["epochs"],
                     "best_epoch": val["best_epoch"], "lr": [val["config"]["lr_backbone"], val["config"]["lr_head"]],
                     "training_minutes": round(val["training_seconds"] / 60, 1),
                     "validation": {k: val["validation"][k]["mean"] for k, _ in METRICS},
                     "validation_all_species_top1": val["validation"]["all_species_5shot"]["top1"],
                     "validation_episodes": val["validation"]["novel_5way_1shot"]["episodes"],
                     "test": None if not test else {k: test[k]["mean"] for k, _ in METRICS},
                     "test_all_species_top1": None if not test else test["all_species_5shot"]["top1"],
                     "test_episodes": None if not test else test["novel_5way_1shot"]["episodes"],
                     "test_queries_all_species": None if not test else test["all_species_5shot"]["queries"]}
            out[f"{variant}/{init}"] = entry
            pct = lambda x: "-" if x is None else f"{100 * x:.1f}%"
            rows.append(f"| {variant} | {init} | {entry['epochs']} (best {entry['best_epoch']}) | {entry['training_minutes']} min | "
                        f"{pct(entry['validation']['novel_5way_1shot'])} / {pct(entry['validation']['novel_5way_5shot'])} | "
                        f"{pct(None if not test else entry['test']['novel_5way_1shot'])} / {pct(None if not test else entry['test']['novel_5way_5shot'])} | "
                        f"{pct(entry['test_all_species_top1'])} |")
    header = ("| input | initialisation | epochs | training | validation 1-shot / 5-shot | test 1-shot / 5-shot | test all-species top-1 |\n"
              "|---|---|---|---|---|---|---|")
    note = ("\nWhat is the same for every row: the species split (artifacts/fewshot_subclass_split.json: 156 base / 39 novel species), "
            "the prepared inputs (detector crop or segmented bird), 5-way episodes with 5 queries per class, 1000 final episodes with the same seeds, "
            "supports from the train split, the checkpoint rule (best validation novel 5-way 5-shot over 200 episodes) and the threshold method.\n"
            "\nWhat is DIFFERENT between the required scratch models and the extra fine-tuned models (all of it, not only the initialisation):\n\n"
            "| | scratch (required) | fine-tuned (extra) |\n|---|---|---|\n" + "\n".join(f"| {k} | {a_} | {b_} |" for k, a_, b_ in DIFFERENCES) + "\n"
            "\n**Consequence:** the accuracy gap between the two groups cannot be attributed to initialisation alone; architecture, input size, "
            "losses, mining, schedule and augmentation all differ. No ablation that changes only the initialisation was run. "
            "Each row is one training run with one seed.\n")
    (ART / "bird_fewshot_comparison.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (ART / "bird_fewshot_comparison.md").write_text(header + "\n" + "\n".join(rows) + "\n" + note, encoding="utf-8")
    print(header + "\n" + "\n".join(rows) + note)


if __name__ == "__main__":
    main()
