r"""Builds report/Final_Report.docx from the repository artifacts (every number is read from artifacts/*.json).

    .\.venv\Scripts\python.exe report\build_report.py

The PDF is produced from the DOCX with Microsoft Word (see report/make_pdf.ps1).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_bird_models import DIFFERENCES      # the same protocol-difference table as artifacts/bird_fewshot_comparison.md
ART = ROOT / "artifacts"
OUT = ROOT / "report"
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)


def J(name: str) -> dict:
    return json.loads((ART / f"{name}.json").read_text(encoding="utf-8"))


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def mins(s):
    return f"{s / 60:.1f} min"


# ------------------------------------------------------------------ load every metrics file
CLS, CLS_T = J("validation"), J("validation_test")
SEG, SEG_T = J("segmentation_validation_b2"), J("segmentation_validation_b2_test")
YOLO, YOLO_T = J("yolo_bird_validation"), J("yolo_bird_validation_test")
SA, SA_T = J("bird_fewshot_scratch_detected"), J("bird_fewshot_scratch_detected_test")      # required, from scratch
SB, SB_T = J("bird_fewshot_scratch_segmented"), J("bird_fewshot_scratch_segmented_test")
BA, BA_T = J("bird_fewshot_detected"), J("bird_fewshot_detected_test")      # extra experiment, pretrained + fine-tuned
BB, BB_T = J("bird_fewshot_segmented"), J("bird_fewshot_segmented_test")
CA, CA_T = J("breed_original"), J("breed_original_test")
CB, CB_T = J("breed_segmented"), J("breed_segmented_test")
DATA = J("data_summary")
SPLIT = json.loads((ART / "fewshot_subclass_split.json").read_text(encoding="utf-8"))
SHA = (ART / "splits.sha256").read_text().split()[0]
LABELS = ["Background", "Bird", "Cat", "Dog"]

# ------------------------------------------------------------------ generated figures
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def cm_plot(ax, cm, names, title, normalise=False):
    cm = np.array(cm, dtype=float)
    shown = cm / cm.sum(1, keepdims=True) if normalise else cm
    ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalise else cm.max())
    ax.set_xticks(range(len(names)), names, rotation=30)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(names)):
        for j in range(len(names)):
            text = f"{100 * shown[i, j]:.1f}%" if normalise else f"{int(cm[i, j])}"
            ax.text(j, i, text, ha="center", va="center", color="white" if shown[i, j] > 0.5 * shown.max() else "black")


def fig_classifier():
    h = CLS["history"]
    e = [r["epoch"] for r in h]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    ax[0].plot(e, [r["train_loss"] for r in h], label="train loss")
    ax[0].plot(e, [r["validation_loss"] for r in h], label="validation loss")
    ax[0].set_xlabel("Epoch"); ax[0].set_title("Loss"); ax[0].legend()
    cm_plot(ax[1], CLS["confusion_matrix"], ["Bird", "Cat", "Dog"], f"Validation (n={CLS['validation_count']})")
    cm_plot(ax[2], CLS_T["confusion_matrix"], ["Bird", "Cat", "Dog"], f"Test (n={CLS_T['count']})")
    fig.tight_layout(); fig.savefig(FIG / "classifier.png", dpi=170); plt.close(fig)


def fig_segmentation():
    h = SEG["history"]
    e = [r.get("epoch", i + 1) for i, r in enumerate(h)]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    ax[0].plot(e, [r["train_loss"] for r in h], label="train loss")
    ax[0].plot(e, [r["loss"] for r in h], label="validation loss")
    ax[0].set_xlabel("Epoch"); ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(e, [r["mean_iou"] for r in h], color="tab:green", label="validation mIoU")
    ax[1].axvline(SEG["best"]["epoch"], ls="--", color="grey", label=f"selected epoch {SEG['best']['epoch']}")
    ax[1].set_xlabel("Epoch"); ax[1].set_title("Validation mIoU"); ax[1].legend()
    cm_plot(ax[2], SEG_T["confusion_matrix"], LABELS, "Test, row-normalised pixels", normalise=True)
    fig.tight_layout(); fig.savefig(FIG / "segmentation.png", dpi=170); plt.close(fig)


def fig_fewshot():
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for a, key, title in ((ax[0], "novel_5way_1shot", "Novel species, 5-way 1-shot"), (ax[1], "novel_5way_5shot", "Novel species, 5-way 5-shot")):
        for run, name, col, style in ((SA, "A scratch (detector crop)", "tab:blue", "-"), (SB, "B scratch (segmented bird)", "tab:orange", "-"),
                                      (BA, "A fine-tuned, extra", "tab:blue", "--"), (BB, "B fine-tuned, extra", "tab:orange", "--")):
            a.plot([r["epoch"] for r in run["history"]], [r[key] for r in run["history"]], style, label=name, color=col, alpha=1 if style == "-" else 0.6)
            a.plot(run["best_epoch"], run["history"][run["best_epoch"] - 1][key], "o", color=col)
        a.set_title(title); a.set_xlabel("Epoch")
    ax[0].legend(fontsize=7); ax[0].set_ylabel("Episode accuracy")
    fig.tight_layout(); fig.savefig(FIG / "fewshot.png", dpi=170); plt.close(fig)


def fig_breed():
    fig, ax = plt.subplots(1, 1, figsize=(5.5, 3.2))
    for run, name, col in ((CA, "A: original image", "tab:blue"), (CB, "B: segmented foreground", "tab:orange")):
        ax.plot([r["epoch"] for r in run["history"]], [r["validation_accuracy"] for r in run["history"]], label=name, color=col)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation accuracy (30-way)"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "breed.png", dpi=170); plt.close(fig)


fig_classifier(); fig_segmentation(); fig_fewshot(); fig_breed()

# ------------------------------------------------------------------ document helpers
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)  # A4
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(1))

st = doc.styles
st["Normal"].font.name = "Calibri"
st["Normal"].element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st["Normal"].font.size = Pt(11)
st["Normal"].paragraph_format.space_after = Pt(6)
st["Normal"].paragraph_format.line_spacing = 1.1
for name, size, before in (("Heading 1", 16, 18), ("Heading 2", 13, 12), ("Heading 3", 11.5, 8)):
    s = st[name]
    s.font.name = "Calibri"; s.font.size = Pt(size); s.font.bold = True
    s.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    s.element.rPr.rFonts.set(qn("w:ascii"), "Calibri"); s.element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(6)
    s.paragraph_format.keep_with_next = True

counters = {"Figure": 0, "Table": 0}


def add_runs(p, text, bold=False, italic=False, size=None):
    """Text with **bold** segments."""
    for i, part in enumerate(text.split("**")):
        if not part:
            continue
        r = p.add_run(part)
        r.bold = bold or i % 2 == 1
        r.italic = italic
        if size:
            r.font.size = Pt(size)


def P(text="", bold=False, italic=False, align=None, size=None, after=None, keep=False):
    p = doc.add_paragraph()
    add_runs(p, text, bold, italic, size)
    if align is not None:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    if keep:
        p.paragraph_format.keep_with_next = True
    return p


def H(text, level=1):
    return doc.add_heading(text, level=level)


def B(text):
    p = doc.add_paragraph(style="List Bullet")
    add_runs(p, text)
    p.paragraph_format.space_after = Pt(3)
    return p


def shade(cell, color):
    pr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), color)
    pr.append(sh)


def caption(kind, text):
    counters[kind] += 1
    p = doc.add_paragraph()
    r = p.add_run(f"{kind} {counters[kind]}. ")
    r.bold = True; r.font.size = Pt(9.5)
    r2 = p.add_run(text); r2.italic = True; r2.font.size = Pt(9.5)
    p.paragraph_format.space_after = Pt(10)
    return p


def table(header, rows, widths, cap=None, size=9):
    if cap:  # table captions go above the table
        c = caption("Table", cap)
        c.paragraph_format.keep_with_next = True
        c.paragraph_format.space_after = Pt(3)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(size)
        shade(cell, "D9E2F3")
    th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); t.rows[0]._tr.get_or_add_trPr().append(th)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            add_runs(cells[i].paragraphs[0], str(v), size=size)
    for row in t.rows:
        cant = OxmlElement("w:cantSplit"); cant.set(qn("w:val"), "true"); row._tr.get_or_add_trPr().append(cant)
        for i, w in enumerate(widths):
            row.cells[i].width = Inches(w)
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(0)
    if len(t.rows) <= 9:  # keep short tables on one page
        for row in t.rows[:-1]:
            for c in row.cells:
                for p in c.paragraphs:
                    p.paragraph_format.keep_with_next = True
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return t


def figure(path, width, cap):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Inches(width))
    c = caption("Figure", cap)
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def fld(paragraph, instr, size=None):
    parts = [("begin", None), ("instr", instr), ("separate", None), ("text", "(update field to build the table of contents)"), ("end", None)]
    for kind, txt in parts:
        r = paragraph.add_run()
        if size:
            r.font.size = Pt(size)
        if kind in ("begin", "separate", "end"):
            fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), kind); r._r.append(fc)
        elif kind == "instr":
            it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr; r._r.append(it)
        else:
            r.text = txt


# footer with page number
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = fp.add_run("Fine-Grained Animal Recognition | Page "); r.font.size = Pt(9)
for kind in ("begin", "instr", "end"):
    rr = fp.add_run(); rr.font.size = Pt(9)
    if kind == "instr":
        it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = "PAGE"; rr._r.append(it)
    else:
        fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), kind); rr._r.append(fc)

# ------------------------------------------------------------------ title page
for _ in range(5):
    P("")
P("Fine-Grained Animal Recognition", bold=True, size=28, align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
P("Parent classification, segmentation, bird detection, few-shot bird species recognition (trained from scratch) and cat/dog breed recognition", italic=True, size=13, align=WD_ALIGN_PARAGRAPH.CENTER, after=30)
P("Computer Vision, Fall 2026 - Final Project Report", bold=True, size=14, align=WD_ALIGN_PARAGRAPH.CENTER, after=30)
for label, value in (("Students:", "[Student name(s) and ID(s) - to be filled in]"),
                     ("Instructor:", "[Instructor name - to be filled in]"),
                     ("Submission date:", "[to be filled in]"),
                     ("Report prepared:", "19 December 2026, from the repository state of that date"),
                     ("Code repository:", "CV_Project (package cv_project)")):
    P(f"**{label}** {value}", align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
P("")
P("The repository does not record student names, the instructor or the submission date, so they are left as placeholders.", italic=True, size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER)
page_break()

P("Contents", bold=True, size=16)
fld(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u')
page_break()

# ------------------------------------------------------------------ 1 abstract
H("1. Abstract and objectives")
P("This report describes a PyTorch pipeline that recognises animals in photographs on three levels: a parent class (Bird, Cat or Dog), "
  "a pixel-level segmentation into Background, Bird, Cat and Dog, and a fine-grained subclass (195 bird species, 9 cat breeds, 21 dog breeds). "
  "Birds are located by a YOLOv8s detector and their species are recognised by a few-shot (metric-learning) model in two parallel experiments: "
  "one fed with the detector crop and one fed with the SegFormer-segmented bird on a black background. Cats and dogs are recognised by a "
  "breed classifier, also in two variants (original image and segmented foreground). Two test scripts expose the pipeline: an integrated "
  "pipeline over a folder of images and an individual script that compares an anchor image against candidates of unseen categories.")
P("**Rule followed.** Pretrained weights with fine-tuning are allowed for every task except the bird few-shot models; those two required models are trained "
  "**from random initialisation** (no pretrained weights at any point). Pretrained weights without fine-tuning are not used for any task. "
  "An earlier ImageNet-pretrained, fine-tuned bird few-shot pair is kept only as an **extra experiment** for comparison; the command-line test scripts never load it.")
P("All results below are read from the metrics files stored in the repository. The data were split once (56% train / 14% validation / 30% test, "
  "seed 42); models were selected on the validation split and the test split was evaluated separately with the --evaluate-test commands.")
P("**Headline results (test split unless stated).**", after=2)
B(f"Parent classification: accuracy {pct(CLS_T['accuracy'])} on {CLS_T['count']} test images (validation {pct(CLS['validation_accuracy'])} on {CLS['validation_count']}).")
B(f"Segmentation (SegFormer-B2): mean IoU {pct(SEG_T['mean_iou'])}, pixel accuracy {pct(SEG_T['pixel_accuracy'])} (validation mIoU {pct(SEG['best']['mean_iou'])}).")
B(f"Bird detection (YOLOv8s): mAP@0.5 {pct(YOLO_T['mAP50'])}, mAP@0.5:0.95 {pct(YOLO_T['mAP50_95'])}.")
B(f"**Bird species, trained from scratch (required)**, 39 held-out species, 5-way 1-shot / 5-shot: detector crop {pct(SA_T['novel_5way_1shot']['mean'])} / {pct(SA_T['novel_5way_5shot']['mean'])}; "
  f"segmented bird {pct(SB_T['novel_5way_1shot']['mean'])} / {pct(SB_T['novel_5way_5shot']['mean'])}. Over all 195 species (top-1) they reach only {pct(SA_T['all_species_5shot']['top1'])} and {pct(SB_T['all_species_5shot']['top1'])}.")
B(f"Extra experiment, ImageNet-pretrained and fine-tuned: detector crop {pct(BA_T['novel_5way_1shot']['mean'])} / {pct(BA_T['novel_5way_5shot']['mean'])}; "
  f"segmented bird {pct(BB_T['novel_5way_1shot']['mean'])} / {pct(BB_T['novel_5way_5shot']['mean'])}. The gap to the scratch models cannot be attributed to initialisation alone (Section 6.3).")
B(f"Cat/dog breed (30 breeds, parent known): original {pct(CA_T['test_parent_known']['accuracy'])}, segmented {pct(CB_T['test_parent_known']['accuracy'])}.")
P("**A first from-scratch attempt failed** (ConvNeXt-Tiny with batch-hard triplet loss collapsed to a single point and stayed at chance). It is reported as a negative result in Section 6.6; "
  "the recipe was then redesigned and the models reported above were trained with it.")

# ------------------------------------------------------------------ 2 checklist
page_break()
H("2. Assignment requirements and evidence")
P("The checklist maps every minimum requirement and deliverable of ProjectDescriptionFall2026.pdf and the instructor's clarification to the implementation and to the evidence found in the repository. "
  "\"Done\" means the artefact exists and was checked while preparing this report; items that are not completed are marked **Incomplete**.")
table(["ID", "Requirement", "Implementation", "Evidence", "Status"], [
    ["a", "At least one classification model (first stage)", "ConvNeXt-Tiny Bird/Cat/Dog classifier, ImageNet-pretrained and fine-tuned (train.py, classifier.py)", "artifacts/validation.json, validation_test.json, .log", "Done"],
    ["b", "At least one object detector for birds", "YOLOv8s single-class detector, COCO-pretrained and fine-tuned (detection_train.py)", "artifacts/yolo_bird_validation.json, _test.json, yolo_bird_results.csv", "Done"],
    ["c", "At least one multiclass segmentation model (bird, cat, dog)", "SegFormer-B2, 4 classes, ADE20K-pretrained and fine-tuned (segmentation.py)", "artifacts/segmentation_validation_b2.json, _test.json", "Done"],
    ["d", "Few-shot bird model using the detected bird", "Model A: ResNet-18 + 256-d embedding, random init, triplet + auxiliary classification loss (few_shot.py --variant detected)", "artifacts/bird_fewshot_scratch_detected.json, _test.json, .log, .pt", "Done (from scratch)"],
    ["e", "Few-shot bird model using the segmented bird", "Model B: same recipe on the SegFormer foreground (few_shot.py --variant segmented)", "artifacts/bird_fewshot_scratch_segmented.json, _test.json, .log, .pt", "Done (from scratch)"],
    ["f", "Cat/dog classification or few-shot, original image", "30-way ConvNeXt-Tiny breed classifier, variant A (breed.py), pretrained and fine-tuned", "artifacts/breed_original.json, _test.json", "Done (classification option)"],
    ["g", "Cat/dog model on the segmented image", "Same model trained on the SegFormer foreground, variant B", "artifacts/breed_segmented.json, _test.json", "Done (classification option)"],
    ["h", "Two test scripts", "cv_project/test_pipeline.py, cv_project/test_individual.py (also GUI tabs in app.py)", "Section 7; pipeline_demo/, individual_demo/", "Done; individual-test evidence is one no-match case (Section 7.2)"],
    ["D1", "Full code of all parts", "cv_project/, tests/, app.py, README.md", "Repository", "Done"],
    ["D2", "Notebook with saved logs, or screenshots of the training process (IDE)", "Training ran from the command line; per-epoch logs are saved (artifacts/*.log, report/evidence/) and curves as PNG", "artifacts/*.log, *_curves.png", "**Incomplete**: logs and curves exist, no IDE screenshots were captured"],
    ["D3", "Integrated test pipeline (txt, detection/segmentation images)", "test_pipeline.py", "Section 7.1; pipeline_demo/", "Done"],
    ["D4", "Individual test script (anchor vs unseen categories, or no match)", "test_individual.py", "Section 7.2; individual_demo/", "Done"],
    ["D5", "Report with training and testing times for each model", "Section 6.5 (training_seconds, inference_ms_per_image from the metrics files)", "artifacts/*.json, report/evidence/pipeline_timing.txt", "Done"],
    ["-", "Split data into training and validation for each task", "Frozen manifest artifacts/splits.json (plus an extra held-out test split)", "artifacts/splits.sha256", "Done"],
    ["-", "Instructor: few-shot bird models trained from the beginning; fine-tuning allowed elsewhere", "Required bird models are randomly initialised; both test scripts and the GUI default load them; the fine-tuned pair is an extra experiment only", "bird_fewshot_scratch_*.json (\"init\": scratch, \"pretrained\": null); tests/test_few_shot.py", "Done"],
    ["-", "No pretrained weights without fine-tuning, for any task", "Every pretrained network is fine-tuned end to end; the scratch models load no weights; the diagnostic baseline stored in the extra experiment's metrics is not used by any script or result", "Section 4", "Done"],
    ["-", "Test split not used for training, selection, tuning or calibration", "Frozen split; --evaluate-test only; thresholds calibrated on validation", "Section 3.2; artifacts/splits.sha256", "Done"],
    ["-", "Accuracy of the from-scratch bird models", "Reported as measured (Section 6); clearly lower than the fine-tuned extra model, and top-1 over all 195 species is only 32.4% / 44.1%", "bird_fewshot_scratch_*_test.json", "Done, with weak all-species accuracy"],
    ["-", "Student names, instructor, submission date on the title page", "Placeholders (not recorded in the repository)", "Title page", "**Incomplete**"],
], [0.35, 1.45, 1.8, 1.55, 1.0], cap="Requirement checklist.", size=8)

# ------------------------------------------------------------------ 3 data
H("3. Dataset and preparation")
d = DATA
P(f"The course dataset (folder CVDatasetFall26) has three animal folders: Birds (images, masks and bounding boxes, one folder per species), Cats and Dogs (images and masks, one folder per breed). "
  f"There are {d['files_on_disk']['total']} image files on disk ({d['files_on_disk']['Bird']} Bird, {d['files_on_disk']['Cat']} Cat, {d['files_on_disk']['Dog']} Dog). "
  f"The upstream origin of the dataset is not documented in the repository.")
H("3.1 Cleaning and preprocessing", 2)
ex = d["excluded"]["files"][0]
B(f"**Exclusions:** {d['excluded']['duplicates']} exact duplicate image ({Path(ex['path']).name}, a duplicate of {Path(ex['duplicate_of']).name}) and {d['excluded']['corrupt']} corrupt files were excluded, leaving {d['usable_images']} usable images. No near-duplicate analysis is recorded.")
B(f"**EXIF orientation:** {d['exif_rotated_images']} images carry an EXIF rotation; images are loaded upright and their masks and boxes were checked to be aligned.")
B(f"**Masks:** every mask is binary (values {d['mask_check']['pixel_values_found']}, threshold {d['mask_check']['threshold']}); there are no size mismatches and {d['mask_check']['empty_masks']} empty masks (8 Dog, 5 Cat). "
  "The class id of a mask is taken from the folder of its image (Background 0, Bird 1, Cat 2, Dog 3); padding is ignored (255) in the loss and metrics.")
B(f"**Boxes:** {d['bbox_check']['ok']} of {d['bbox_check']['bird_images']} bird boxes are valid (format x1 y1 x2 y2, one box per image).")
B(f"**Image size after orientation:** width {d['image_size_after_exif']['width']['min']}-{d['image_size_after_exif']['width']['max']} px (median {d['image_size_after_exif']['width']['median']}), height {d['image_size_after_exif']['height']['min']}-{d['image_size_after_exif']['height']['max']} px (median {d['image_size_after_exif']['height']['median']}).")
B("**Per-stage input policy** (cv_project/preprocessing.py, shared by training and inference): classifier = resize 256 + centre crop 224 + ImageNet normalisation; segmentation = letterbox to 320x320 with padding ignored; "
  "detector = YOLO letterbox at 640, crops cut from the original image with 10% padding; breed models = pad to square then resize to 224, scratch bird few-shot models = pad to square then resize to 160 (extra fine-tuned: 224), no centre crop; "
  "segmented view = foreground pixels unchanged, all other pixels exactly 0.")
H("3.2 Train / validation / test split", 2)
ip = d["images_per_class_per_split"]
tot = {s: sum(ip[s].values()) for s in ip}
table(["Split", "Bird", "Cat", "Dog", "Total", "Share"],
      [[s.capitalize(), ip[s]["Bird"], ip[s]["Cat"], ip[s]["Dog"], tot[s], pct(tot[s] / d["usable_images"], 0)] for s in ("train", "validation", "test")]
      + [["All", sum(ip[s]["Bird"] for s in ip), sum(ip[s]["Cat"] for s in ip), sum(ip[s]["Dog"] for s in ip), d["usable_images"], "100%"]],
      [1.2, 1.0, 1.0, 1.0, 1.0, 1.0], cap="Images per class and split (artifacts/data_summary.json).")
P(f"The split is stratified by subclass, drawn once with seed 42 and stored in artifacts/splits.json. Its SHA-256 ({SHA[:16]}...) is stored in artifacts/splits.sha256 and re-checked at the start of every training, evaluation and test script, so a changed split is detected. "
  "The 56/14 train/validation shares correspond to an 80/20 split of the non-test data. The additional 30% test split goes beyond the written assignment (which asks only for training and validation) and was kept separate: "
  "it is used only by the --evaluate-test commands and never for training, model selection or threshold calibration. The bird few-shot models additionally use their own species split (Section 4.4).")
figure(ART / "data_preparation_samples.png", 4.6, "Preprocessing illustration for four training-split samples (two birds, one cat, one dog): original, 256 px letterbox, class-id mask, bounding box (birds only) and the segmented view built from the ground-truth mask (artifacts/data_preparation_samples.png).")

# ------------------------------------------------------------------ 4 methods
H("4. Methods")
P("The table below summarises the models. Software: Python 3.13, PyTorch 2.14.1 (CUDA 13.0 build), torchvision 0.29.1, transformers 5.19, ultralytics 8.4.245. All training ran on one laptop GPU (NVIDIA RTX 4050, 6 GB) with mixed precision; seed 42 everywhere.")
table(["Stage", "Model", "Initial weights", "Trained here", "Input"], [
    ["1 Parent class", "ConvNeXt-Tiny + new 3-way linear head", "ImageNet-1K (torchvision)", "Whole network fine-tuned", "Original image"],
    ["2 Segmentation", "SegFormer-B2, new 4-class decoder head", "ADE20K (nvidia/segformer-b2-finetuned-ade-512-512)", "Whole network fine-tuned", "Original image"],
    ["3 Bird detection", "YOLOv8s, 1 class", "COCO (yolov8s.pt)", "Whole network fine-tuned", "Original image"],
    ["4A Bird species (required)", "ResNet-18 + 256-d L2-normalised embedding", "**None: random initialisation**", "Trained from scratch (triplet + auxiliary classification loss)", "Detector crop, 160 px"],
    ["4B Bird species (required)", "Same as 4A", "**None: random initialisation**", "Trained from scratch", "Segmented bird, black background, 160 px"],
    ["4X-A / 4X-B Bird species (extra experiment)", "ConvNeXt-Tiny + 256-d L2-normalised embedding", "ImageNet-1K (torchvision)", "Whole network fine-tuned (batch-hard triplet loss)", "Detector crop / segmented bird, 224 px"],
    ["5A Cat/dog breed", "ConvNeXt-Tiny + 30-way head (9 cat + 21 dog)", "ImageNet-1K (torchvision)", "Whole network fine-tuned", "Original image"],
    ["5B Cat/dog breed", "Same as 5A", "ImageNet-1K (torchvision)", "Whole network fine-tuned", "Segmented foreground, black background"],
], [1.1, 1.5, 1.35, 1.25, 1.1], cap="Models and initialisation (verified in cv_project/classifier.py, segmentation.py, detection_train.py, few_shot.py, breed.py).", size=8)

H("4.1 Parent classifier (Bird / Cat / Dog)", 2)
c = CLS["config"]
P(f"A torchvision ConvNeXt-Tiny with ImageNet-1K weights; the 1000-way head is replaced by a 3-way linear layer and the whole network is fine-tuned for {c['epochs']} epochs "
  f"(batch {c['batch_size']}, AdamW, learning rate {c['lr_backbone']} for the backbone and {c['lr_head']} for the head, weight decay {c['weight_decay']}, one warm-up epoch then cosine decay, label smoothing {c['label_smoothing']}, mixed precision). "
  f"Training augmentation: random resized crop (scale 0.5-1), horizontal flip and colour jitter. A weighted random sampler balances the classes (images drawn per epoch: Bird {CLS['class_counts_after_sampler']['Bird']}, Cat {CLS['class_counts_after_sampler']['Cat']}, Dog {CLS['class_counts_after_sampler']['Dog']}, against train counts {CLS['class_counts_before']['Bird']}/{CLS['class_counts_before']['Cat']}/{CLS['class_counts_before']['Dog']}). "
  f"The epoch with the best validation macro-F1 is kept (ties broken by lower validation loss); this was epoch {CLS['best_epoch']}.")
H("4.2 Four-class segmentation", 2)
c = SEG["config"]
P(f"SegFormer-B2 (Hugging Face, ADE20K-pretrained) with a new 4-class decoder head, fine-tuned end to end for {c['epochs']} epochs at 320x320 (aspect-preserving letterbox), batch {c['batch_size']}, "
  f"AdamW with learning rate {c['lr_encoder']} (encoder) and {c['lr_decoder']} (decoder), weight decay {c['weight_decay']}, warm-up then cosine decay. "
  f"The loss is cross-entropy (label smoothing {c['label_smoothing']}, padding ignored) plus Dice loss (weight {c['dice_weight']}). Augmentation is a joint geometric transform of image and mask plus mild colour jitter. "
  f"The epoch with the best validation mIoU was kept (epoch {SEG['best']['epoch']}). At inference the argmax class map is resized to the original resolution; the predicted foreground of a class (e.g. Bird) is the set of pixels with that label, "
  "and the segmented view keeps the original RGB values there and sets everything else to zero. Only the B2 size was trained.")
H("4.3 Bird detection", 2)
c = YOLO["config"]
P(f"YOLOv8s (Ultralytics) initialised from COCO weights and fine-tuned for a single class \"bird\" on the {YOLO['dataset']['train']['used']} training boxes ({c['epochs']} epochs, early-stopping patience {c['patience']}, image size {c['imgsz']}, batch {c['batch']}, mixed precision, Ultralytics default augmentation "
  "including mosaic, flip, scale and HSV jitter). The YOLO dataset folder is built from the frozen splits. The best checkpoint is chosen by the Ultralytics fitness on the validation split (0.1 mAP@0.5 + 0.9 mAP@0.5:0.95). "
  "At inference the highest-scoring box above a confidence of 0.25 is used and the bird is cropped from the original image with 10% padding. Training ran for all 40 epochs (no early stop).")
H("4.4 Bird species recognition (few-shot, two parallel experiments, trained from scratch)", 2)
c = SA["config"]
P(f"**Model.** A torchvision ResNet-18 built with weights=None (random initialisation, BatchNorm) whose classifier layer is replaced by a {c['embedding_dim']}-d projection; embeddings are L2-normalised in float32, so cosine similarity is a dot product. "
  f"**Training objective.** Batch-all triplet loss (margin {c['margin']}: every valid triplet of a batch, averaged over the violating ones) plus an auxiliary cosine-softmax classification loss (scale {c['cls_scale']}, weight {c['cls_weight']}) "
  f"over the {SA['base_species']} BASE species only; the classification head exists only during training and is dropped at inference. Novel species are never used for training. "
  f"Batches contain P x K = {c['classes_per_batch']} species x {c['images_per_class']} images; AdamW (learning rate {c['lr_backbone']} for all weights, weight decay {c['weight_decay']}), {c['warmup_epochs']} warm-up epochs then cosine decay, gradient clipping at {c['grad_clip']}, "
  f"{c['epochs']} epochs, input {c['image_size']} px with strong augmentation (random resized crop scale 0.35-1, flip, rotation 15 degrees, colour jitter, random erasing p=0.25). Both variants use the identical recipe.")
P(f"**Few-shot protocol (unchanged from the extra experiment).** 20% of the species ({SA['novel_species']} of {SA['base_species'] + SA['novel_species']}, seed {SPLIT['seed']}, stored in artifacts/fewshot_subclass_split.json) are \"novel\": none of their images is used in a gradient step. "
  f"The remaining {SA['base_species']} base species are used for training. A species is described by the L2-normalised mean embedding (prototype) of K support images taken from the train split; a query image (from the validation or test split) is assigned to the species with the highest cosine similarity. "
  "Validation uses 5-way K-shot episodes on the novel species (5 queries per class, 200 episodes per epoch); the epoch with the best validation novel 5-way 5-shot accuracy is kept "
  f"(A: epoch {SA['best_epoch']}, B: epoch {SB['best_epoch']}). A cosine threshold for \"same species\" is calibrated on same/different-species pairs of novel validation images (maximum F1) and is used by the individual test script. "
  "Experiment A feeds the detector crop (YOLO, 10% padding); experiment B feeds the SegFormer-B2 bird foreground on a black background, cropped to the mask box. "
  f"The stored prototypes of all 195 species ({c['prototype_shots']} train images each) serve the integrated pipeline. The final test evaluation uses 1000 episodes; test images are never used for training, selection or the threshold.")
P("**Initialisation - precise statement.** cv_project/few_shot.py builds these models with make_model(arch, dim, pretrained=False); for ResNet-18 a request for pretrained weights raises an error, "
  "and unit tests check that no weights are requested and that the layers are random. The checkpoints and metrics record \"init\": \"scratch\" and \"pretrained\": null. "
  "The required test scripts and the GUI default load these checkpoints (artifacts/bird_fewshot_scratch_detected.pt and _segmented.pt).")
P("**Safeguards added after the first failed attempt (Section 6.6).** (1) A collapse guard logs the mean pairwise cosine and embedding standard deviation each epoch and aborts training, writing nothing, if for three consecutive post-warm-up epochs the loss equals the margin with 100% violating triplets (or the mean cosine is 0.99 or higher). "
  "(2) Threshold calibration prints and stores a warning if the threshold is 0.999 or higher or all similarities are identical; both stored scratch models have no warnings. "
  "(3) A quick sanity command (python -m cv_project.few_shot --variant detected --sanity: 20 base species, 12 epochs, about two minutes) must show the loss falling clearly below the margin before a long run is started. "
  "Its pass criteria were fixed after an earlier 8-epoch trial narrowly missed them (the epochs were then raised to 12); the check demonstrates learning on a small subset and is not an accuracy result.")
P("**Extra experiment (not required).** The earlier pair uses an ImageNet-pretrained ConvNeXt-Tiny fine-tuned end to end (batch-hard triplet loss, margin 0.3, 224 px, 25 epochs, learning rates 1e-4 backbone / 1e-3 head, P x K = 8 x 4). "
  "Its code path (--init finetuned) is kept so the extra checkpoints can still be evaluated and retrained. Its metrics file also stores a diagnostic baseline with the untouched ImageNet backbone (no fine-tuning); this is not used by any script, test or headline result, and the scratch models have no such baseline.")

H("4.5 Cat/dog breed recognition", 2)
c = CA["config"]
P(f"The assignment allows classic classification for cats and dogs. One ConvNeXt-Tiny (ImageNet-1K weights, whole network fine-tuned, {c['epochs']} epochs, batch {c['batch_size']}, AdamW, label smoothing {c['label_smoothing']}) is trained over all 30 breeds (9 cat, 21 dog); "
  "at inference the logits of breeds belonging to the other parent class are masked out, so the parent decided by Stage 1 restricts the choice. Variant A trains on the original images; variant B trains on the SegFormer-B2 predicted foreground on black. "
  f"Selection uses validation macro-F1 (A: epoch {CA['best_epoch']}, B: epoch {CB['best_epoch']}). The penultimate 768-d feature, L2-normalised, is used as an embedding by test_individual.py; per-parent cosine thresholds are calibrated on validation pairs of the trained breeds "
  "(this makes them optimistic for truly unseen breeds, as recorded in the metrics files). This is a closed-set classifier, not a few-shot model.")
H("4.6 Integrated inference flow", 2)
P("Stage 1 predicts Bird / Cat / Dog. For a bird, YOLOv8s finds the box and the crop goes to few-shot model A; SegFormer-B2 produces the mask and the black-background bird goes to few-shot model B; "
  "both species are reported. For a cat or dog, SegFormer-B2 produces the mask, and the original image and the segmented foreground go to breed models A and B. "
  "Models are loaded once and shared by the scripts and by the GUI (app.py). The GUI has a selector that switches the bird few-shot models between \"From scratch (required)\" (default) and \"Pretrained + fine-tuned (extra experiment)\" "
  "for its Few-shot, Pipeline test and Individual test tabs; the command-line scripts always use the scratch models.")

# ------------------------------------------------------------------ 5 results
H("5. Results: classification, segmentation, detection")
H("5.1 Parent classification", 2)
P(f"The classifier made no error on the {CLS['validation_count']} validation images or the {CLS_T['count']} test images (Figure 2). The perfect scores are reported as recorded: the confusion matrices show no misclassification, "
  "and the result does not by itself say anything about generalisation beyond this dataset's splits. The selected epoch was the first one (epoch 1 already reached 100% validation accuracy); later epochs stayed at 99.9-100% validation accuracy (final epoch "
  f"{pct(CLS['history'][-1]['validation_accuracy'], 2)}).")
table(["Split", "Images", "Accuracy", "Macro-F1", "Bird (P/R/F1)", "Cat (P/R/F1)", "Dog (P/R/F1)"], [
    ["Validation", CLS["validation_count"], pct(CLS["validation_accuracy"]), f"{CLS['macro_f1']:.3f}"] + [f"{CLS['per_class'][k]['precision']:.2f}/{CLS['per_class'][k]['recall']:.2f}/{CLS['per_class'][k]['f1']:.2f}" for k in ("Bird", "Cat", "Dog")],
    ["Test", CLS_T["count"], pct(CLS_T["accuracy"]), f"{CLS_T['macro_f1']:.3f}"] + [f"{CLS_T['per_class'][k]['precision']:.2f}/{CLS_T['per_class'][k]['recall']:.2f}/{CLS_T['per_class'][k]['f1']:.2f}" for k in ("Bird", "Cat", "Dog")],
], [0.9, 0.65, 0.8, 0.75, 1.05, 1.05, 1.05], cap="Parent classifier results (artifacts/validation.json, validation_test.json).")
figure(FIG / "classifier.png", 6.3, "Parent classifier: training and validation loss per epoch, and confusion matrices on the validation and test splits.")
figure(ART / "validation_examples.png", 4.3, "Validation-set examples with the predicted class and confidence (artifacts/validation_examples.png; first validation images per class as stored by the training script, not a hand-picked selection).")

H("5.2 Four-class segmentation", 2)
b = SEG["best"]
P(f"The selected epoch ({b['epoch']}) reaches {pct(b['mean_iou'])} validation mIoU; the test split gives {pct(SEG_T['mean_iou'])}. Pixel accuracy is computed on valid (non-padding) pixels. "
  "Bird is the lowest class on both splits (IoU 91.7%). Because the class of a mask comes from the folder of its image, an image with the wrong predicted animal class loses its foreground for the intended class. "
  "The confusion matrix (Figure 4) shows that Cat and Dog pixels are almost never confused with each other; the errors are mainly between the background and the animal class (missed or extra pixels, typically at boundaries).")
table(["Split", "Images", "Pixel acc.", "mIoU", "IoU Background", "IoU Bird", "IoU Cat", "IoU Dog"], [
    ["Validation (epoch %d)" % b["epoch"], SEG["validation_count"], pct(b["pixel_accuracy"]), pct(b["mean_iou"])] + [pct(b["per_class_iou"][k]) for k in LABELS],
    ["Test", SEG_T["count"], pct(SEG_T["pixel_accuracy"]), pct(SEG_T["mean_iou"])] + [pct(SEG_T["per_class_iou"][k]) for k in LABELS],
], [1.2, 0.6, 0.7, 0.6, 0.85, 0.65, 0.65, 0.65], cap="Segmentation results (artifacts/segmentation_validation_b2.json, _test.json).", size=8.5)
figure(FIG / "segmentation.png", 6.3, "SegFormer-B2: loss per epoch, validation mIoU per epoch (dashed line = selected epoch) and the row-normalised pixel confusion matrix on the test split.")
figure(ART / "segmentation_examples_b2.png", 4.3, "Validation examples: original image, ground-truth mask, predicted mask and the predicted foreground on black (artifacts/segmentation_examples_b2.png; first validation image of each class).")

H("5.3 Bird detection", 2)
v, t = YOLO["validation"], YOLO_T
P("Detection uses one box per image (every image contains one annotated bird). Precision and recall are computed by Ultralytics at its default operating point; the same weights are used for validation and test.")
table(["Split", "Images", "Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"], [
    ["Validation (best.pt)", YOLO["dataset"]["val"]["used"], pct(v["precision"]), pct(v["recall"]), pct(v["mAP50"]), pct(v["mAP50_95"])],
    ["Test", YOLO["dataset"]["test"]["used"], pct(t["precision"]), pct(t["recall"]), pct(t["mAP50"]), pct(t["mAP50_95"])],
], [1.5, 0.8, 0.9, 0.9, 0.9, 1.1], cap="Bird detection results (artifacts/yolo_bird_validation.json, yolo_bird_validation_test.json).")
figure(ART / "yolo_bird_results.png", 6.3, "Ultralytics training curves (artifacts/yolo_bird_results.png; 40 epochs).")
figure(ART / "yolo_bird_examples.png", 5.0, "First eight validation images with the detector output (artifacts/yolo_bird_examples.png): ground-truth box in green, predicted box in orange with its confidence score. The lowest-confidence example (0.42, bottom right) is a hummingbird.")

# ------------------------------------------------------------------ 6 few-shot & breed
H("6. Results: bird species and cat/dog breed")
H("6.1 Bird species from scratch (required), validation", 2)


def fs_row(name, d_):
    return [name, f"{pct(d_['novel_5way_1shot']['mean'])} +/- {100 * d_['novel_5way_1shot']['std']:.1f}", f"{pct(d_['novel_5way_5shot']['mean'])} +/- {100 * d_['novel_5way_5shot']['std']:.1f}",
            f"{pct(d_['novel_all_way_5shot']['top1'])} / {pct(d_['novel_all_way_5shot']['top3'])}", f"{pct(d_['all_species_5shot']['top1'])} / {pct(d_['all_species_5shot']['top3'])}"]


table(["Model (validation)", "Novel 5-way 1-shot", "Novel 5-way 5-shot", "39 novel, 5-shot top-1 / top-3", "All 195, 5-shot top-1 / top-3"], [
    fs_row("A detected crop (scratch)", SA["validation"]), fs_row("B segmented bird (scratch)", SB["validation"]),
], [1.7, 1.1, 1.1, 1.2, 1.2], cap="Bird species from scratch, validation split (mean +/- std in points over 1000 episodes; 317 novel-species queries; all-species queries: A 1590, B 1593). The epoch was selected on the validation split, so these numbers are slightly optimistic.")
P(f"Both from-scratch models learn useful species embeddings: in 5-way episodes on species never seen in training they reach {pct(SA['validation']['novel_5way_1shot']['mean'], 0)} (A) and {pct(SB['validation']['novel_5way_1shot']['mean'], 0)} (B) with one support image, against 20% chance. "
  f"The training curves below show no collapse: the triplet loss falls from the margin to {SA['history'][-1]['train_triplet_loss']:.3f} (A) / {SB['history'][-1]['train_triplet_loss']:.3f} (B) and the violating fraction to {pct(SA['history'][-1]['train_active_triplets'], 0)} / {pct(SB['history'][-1]['train_active_triplets'], 0)}; "
  f"the mean pairwise cosine of the embeddings drops to {SA['history'][-1]['mean_pairwise_cosine']:.2f} / {SB['history'][-1]['mean_pairwise_cosine']:.2f}.")
figure(FIG / "fewshot.png", 6.2, "Validation episode accuracy on novel species per epoch (200 episodes per epoch). Solid: from-scratch models (required); dashed: pretrained + fine-tuned extra models. Dots mark the selected epochs.")
figure(ART / "bird_fewshot_scratch_detected_curves.png", 6.0, "Training curves of the from-scratch model A (artifacts/bird_fewshot_scratch_detected_curves.png): losses, collapse indicators (mean pairwise cosine, margin) and novel-species accuracy.")
figure(ART / "bird_fewshot_scratch_segmented_curves.png", 6.0, "Training curves of the from-scratch model B (artifacts/bird_fewshot_scratch_segmented_curves.png).")

H("6.2 Bird species, held-out test split", 2)
table(["Model (test)", "Novel 5-way 1-shot", "Novel 5-way 5-shot", "39 novel, 5-shot top-1 / top-3", "All 195, 5-shot top-1 / top-3", "Images prepared"], [
    fs_row("A detected crop, scratch (required)", SA_T) + [f"{SA_T['coverage']['prepared']} / {SA_T['coverage']['rows']}"],
    fs_row("B segmented bird, scratch (required)", SB_T) + [f"{SB_T['coverage']['prepared']} / {SB_T['coverage']['rows']}"],
    fs_row("A detected crop, fine-tuned (extra)", BA_T) + [f"{BA_T['coverage']['prepared']} / {BA_T['coverage']['rows']}"],
    fs_row("B segmented bird, fine-tuned (extra)", BB_T) + [f"{BB_T['coverage']['prepared']} / {BB_T['coverage']['rows']}"],
], [1.45, 1.0, 1.0, 1.1, 1.1, 0.75], cap="Bird species, held-out test split (1000 episodes; queries from the test split, supports from the train split). Images the preparation step could not process (no box / no bird pixels) are excluded from the accuracies.")
P(f"On the test split the from-scratch models reach {pct(SA_T['novel_5way_1shot']['mean'])} (A) and {pct(SB_T['novel_5way_1shot']['mean'])} (B) in 5-way 1-shot episodes and {pct(SA_T['novel_5way_5shot']['mean'])} / {pct(SB_T['novel_5way_5shot']['mean'])} with 5 shots. "
  f"Their top-1 accuracy over **all 195 species** is only {pct(SA_T['all_species_5shot']['top1'])} (A) and {pct(SB_T['all_species_5shot']['top1'])} (B); the 195-way task is much harder than 5-way episodes and includes both seen and novel species. "
  f"Unlike the extra fine-tuned models, the segmented input (B) is clearly better than the detector crop (A) for the scratch models (5-way 1-shot {100 * (SB_T['novel_5way_1shot']['mean'] - SA_T['novel_5way_1shot']['mean']):.1f} points higher), "
  "but this is one training run per variant with one seed, so the ranking of A and B is not established. "
  f"The calibrated same-species thresholds are A {SA['threshold_calibration']['threshold']:.3f} and B {SB['threshold_calibration']['threshold']:.3f}; on novel validation pairs the F1 at these thresholds is only {SA['threshold_calibration']['f1']:.2f} (A) and {SB['threshold_calibration']['f1']:.2f} (B) "
  f"(precision {SA['threshold_calibration']['precision']:.2f} / {SB['threshold_calibration']['precision']:.2f}, recall {SA['threshold_calibration']['recall']:.2f} / {SB['threshold_calibration']['recall']:.2f}), so \"no match\" decisions are far less reliable than the episode accuracies suggest.")

H("6.3 Scratch versus pretrained + fine-tuned: what the comparison does and does not show", 2)
P("Same for all four models: the species split (156 base / 39 novel species), the prepared inputs (detector crop or segmented bird), 5-way episodes with 5 queries per class, 1000 final test episodes with the same seeds, "
  "supports from the train split, the checkpoint rule (best validation novel 5-way 5-shot) and the threshold method. The two groups differ in **all** of the following:")
table(["Aspect", "Scratch (required)", "Fine-tuned (extra)"], [list(row) for row in DIFFERENCES],
      [1.3, 2.7, 2.5], cap="Every protocol difference between the required scratch models and the extra fine-tuned models.", size=8.5)
table(["Input", "Model", "Test 5-way 1-shot", "Test 5-way 5-shot", "Test all-species top-1", "Training time"], [
    ["Detected crop", "scratch", pct(SA_T["novel_5way_1shot"]["mean"]), pct(SA_T["novel_5way_5shot"]["mean"]), pct(SA_T["all_species_5shot"]["top1"]), mins(SA["training_seconds"])],
    ["Detected crop", "fine-tuned", pct(BA_T["novel_5way_1shot"]["mean"]), pct(BA_T["novel_5way_5shot"]["mean"]), pct(BA_T["all_species_5shot"]["top1"]), mins(BA["training_seconds"])],
    ["Segmented bird", "scratch", pct(SB_T["novel_5way_1shot"]["mean"]), pct(SB_T["novel_5way_5shot"]["mean"]), pct(SB_T["all_species_5shot"]["top1"]), mins(SB["training_seconds"])],
    ["Segmented bird", "fine-tuned", pct(BB_T["novel_5way_1shot"]["mean"]), pct(BB_T["novel_5way_5shot"]["mean"]), pct(BB_T["all_species_5shot"]["top1"]), mins(BB["training_seconds"])],
], [1.2, 1.0, 1.1, 1.1, 1.3, 0.9], cap="Test-split comparison (artifacts/bird_fewshot_comparison.md is generated by report/compare_bird_models.py).")
P("**The accuracy gap cannot be attributed to initialisation alone.** Architecture (ResNet-18 vs ConvNeXt-Tiny), input size, augmentation, loss, mining, batch composition, schedule and learning rates all differ, and no ablation changing only the initialisation was run. "
  "What the numbers do show: with this recipe a randomly initialised ResNet-18 reaches 70-76% (1-shot) on unseen species, 15-20 points below the fine-tuned ConvNeXt, and its all-species top-1 is less than half of the fine-tuned model's.")

H("6.4 Cat/dog breed, validation and test", 2)


def breed_row(d_, k):
    g = d_[f"{k}_30way"]; pk = d_[f"{k}_parent_known"]
    return [pct(g["accuracy"]), pct(pk["accuracy"]), f"{pk['macro_f1']:.3f}", pct(pk["per_parent_accuracy"]["Cat"]), pct(pk["per_parent_accuracy"]["Dog"])]


table(["Model / split", "Images", "30-way accuracy", "Accuracy, parent known", "Macro-F1 (parent known)", "Cat acc.", "Dog acc."], [
    ["A original, validation", CA["coverage"]["validation"]["used"]] + breed_row(CA, "validation"),
    ["B segmented, validation", CB["coverage"]["validation"]["used"]] + breed_row(CB, "validation"),
    ["A original, test", CA_T["coverage"]["test"]["used"]] + breed_row(CA_T, "test"),
    ["B segmented, test", CB_T["coverage"]["test"]["used"]] + breed_row(CB_T, "test"),
], [1.45, 0.55, 0.85, 0.95, 1.0, 0.7, 0.7], cap="Cat/dog breed results (artifacts/breed_original.json, breed_segmented.json and their _test.json files). Variant B excludes images for which SegFormer found no foreground of the expected class (validation 5, test 1 images).", size=8.5)
for var, run in (("A (original)", CA), ("B (segmented)", CB)):
    pc = run["validation_parent_known"]["per_class"]
    worst = sorted(pc.items(), key=lambda kv: kv[1]["f1"])[:4]
    P(f"Lowest validation F1 per breed, variant {var}: " + "; ".join(f"{n.replace('_', ' ')} {v['f1']:.2f} (n={v['support']})" for n, v in worst) + ".", after=2)
P("Both variants reach about 95.5% on validation and 95.4% on test; the segmented variant does not improve on the original-image variant in these measurements (the two are essentially equal). "
  "The weakest breeds are the visually similar Staffordshire bull terrier / American pit bull terrier pair and the cat breeds Ragdoll and Birman.")
figure(FIG / "breed.png", 4.0, "Validation accuracy (30-way) per epoch for the two breed variants.")
figure(ART / "breed_original_examples.png", 5.2, "Variant A (original image), validation examples with the parent class known: true breed, then predicted breed and confidence (artifacts/breed_original_examples.png; the first image of 12 breeds and of the last 12 breeds in validation order).")
figure(ART / "breed_segmented_examples.png", 5.2, "Variant B (segmented foreground), same selection of validation images (artifacts/breed_segmented_examples.png). The tiles show the original photo; the model input is the segmented foreground.")

H("6.5 Training and inference time", 2)
table(["Model", "Training time", "Epochs run", "Inference, ms / image (as recorded)", "Notes"], [
    ["Parent classifier", mins(CLS["training_seconds"]), CLS["config"]["epochs"], f"{CLS['inference_ms_per_image']} (val) / {CLS_T['inference_ms_per_image']} (test)", "Includes image loading and preprocessing"],
    ["SegFormer-B2", mins(SEG["training_seconds"]), SEG["config"]["epochs"], f"{SEG['inference_ms_per_image']} (val)", "predict() at original resolution, loading excluded"],
    ["YOLOv8s", mins(YOLO["training_seconds"]), YOLO["config"]["epochs"], f"{YOLO['inference_ms_per_image']} (val)", f"Ultralytics val speed: {YOLO['validation']['speed_ms_per_image']['inference']} ms inference only; peak GPU {YOLO['peak_gpu_gib']} GiB"],
    ["Bird few-shot A, scratch (detected)", mins(SA["training_seconds"]), SA["config"]["epochs"], f"{SA['inference_ms_per_image']} (embedding) + {SA['prepare_ms_per_image']} (crop preparation)", "Preparation = detector + crop; peak GPU 0.61 GiB"],
    ["Bird few-shot B, scratch (segmented)", mins(SB["training_seconds"]), SB["config"]["epochs"], f"{SB['inference_ms_per_image']} (embedding) + {SB['prepare_ms_per_image']} (segmentation preparation)", "Preparation = SegFormer + masking"],
    ["Bird few-shot A, fine-tuned (extra)", mins(BA["training_seconds"]), BA["config"]["epochs"], f"{BA['inference_ms_per_image']} (embedding) + {BA['prepare_ms_per_image']} (crop preparation)", ""],
    ["Bird few-shot B, fine-tuned (extra)", mins(BB["training_seconds"]), BB["config"]["epochs"], f"{BB['inference_ms_per_image']} (embedding) + {BB['prepare_ms_per_image']} (segmentation preparation)", ""],
    ["Breed A (original)", mins(CA["training_seconds"]), CA["config"]["epochs"], f"{CA['inference_ms_per_image']} (val) / {CA_T['inference_ms_per_image']} (test)", "Includes image loading"],
    ["Breed B (segmented)", mins(CB["training_seconds"]), CB["config"]["epochs"], f"{CB['inference_ms_per_image']} (val) + {CB['prepare_ms_per_image']} (segmentation)", "Segmented inputs prepared before training"],
], [1.5, 0.75, 0.5, 2.0, 1.45], cap="Training and inference times on the RTX 4050 laptop GPU (training_seconds and inference_ms_per_image from the metrics files). The values are not directly comparable: the definition of \"inference\" differs by stage. "
      "The from-scratch models were trained in 14.2 / 7.7 minutes; the very different times of A and B come from the logs (epochs of about 17 s vs 10 s).", size=8.5)
P("**Integrated pipeline timing** (report/evidence/pipeline_timing.txt, measured on 19 December 2026 over the 9 demonstration images, including warm-up effects): "
  "about 316 ms per image in total; per call: classifier 58 ms, SegFormer-B2 137 ms, YOLO 198 ms, bird species A 31 ms, bird species B 7 ms, breed models 11-12 ms; models loaded in 2.5 s. "
  "Nine images are too few for stable timings.")

H("6.6 Negative result: ConvNeXt-Tiny from scratch with batch-hard triplet loss collapsed", 2)
FAILED = {"detected": dict(val1=22.74, val5=26.42, test1=22.46, test5=26.78, top1=1.08, thr="1.000", best=2, sec=6120.3),
          "segmented": dict(val1=38.56, val5=41.80, test1=38.09, test5=41.15, top1=1.84, thr="1.000", best=55, sec=9905.6)}
P("The first from-scratch attempt reused the extra experiment's recipe without its pretrained weights: ConvNeXt-Tiny (LayerNorm), batch-hard triplet loss (margin 0.3), 224 px, 8 x 4 batches, learning rate 5e-4 for all weights, 60 epochs, no auxiliary loss. "
  "Both variants collapsed. The detected run (6120 s) never left chance level; the segmented run (9906 s) crept to about 38% 5-way 1-shot, still far below the redesigned recipe.")
P("Evidence (report/evidence/failed_convnext_batchhard_detected.log): the triplet loss sits at the margin from epoch 2 with 100% violating triplets, i.e. every embedding was identical.", after=2)
log_lines = (OUT / "evidence" / "failed_convnext_batchhard_detected.log").read_text(encoding="utf-8").splitlines()
keep = [ln.split("| ", 1)[1] for ln in log_lines if any(f"Epoch {n:02d}/60" in ln for n in (1, 2, 3, 10, 30, 60))]
keep.append([ln.split("| ", 1)[1] for ln in log_lines if "threshold 1.000" in ln][-1])
for line in keep:
    p = doc.add_paragraph()
    r = p.add_run(line); r.font.name = "Consolas"; r.font.size = Pt(7)
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
    p.paragraph_format.space_after = Pt(0); p.paragraph_format.left_indent = Inches(0.15)
P("")
figure(FIG / "failed_detected_curves.png", 6.0, "Failed run, detected input (curves saved by the training script at the time): the loss is flat at the margin and the accuracy stays at chance.")
table(["Failed run", "Val 5-way 1 / 5-shot", "Test 5-way 1 / 5-shot", "Test all-species top-1", "Calibrated threshold", "Training time"], [
    ["Detected", f"{FAILED['detected']['val1']}% / {FAILED['detected']['val5']}%", f"{FAILED['detected']['test1']}% / {FAILED['detected']['test5']}%", f"{FAILED['detected']['top1']}%", FAILED["detected"]["thr"], "102 min"],
    ["Segmented", f"{FAILED['segmented']['val1']}% / {FAILED['segmented']['val5']}%", f"{FAILED['segmented']['test1']}% / {FAILED['segmented']['test5']}%", f"{FAILED['segmented']['top1']}%", FAILED["segmented"]["thr"], "165 min"],
], [0.9, 1.15, 1.15, 1.05, 1.1, 0.8], cap="Failed ConvNeXt batch-hard runs (numbers copied from the logs of those runs; the checkpoints and metrics files were removed after this report was written).")
P("**Diagnosis.** Batch-hard mining from random weights lets all embeddings drift to one point, where every distance is zero and the loss equals the margin; the gradient then carries no information. "
  "Likely contributing factors (not isolated by an ablation): ConvNeXt's tiny initial outputs, one learning rate for all weights, half-precision embeddings and no auxiliary signal. "
  "The calibrated threshold of 1.000 (all same-species similarities 0.99999) and the all-species top-1 of about 1% confirm that the model was unusable, and the model was never used by any script. "
  "The collapse guard and threshold warning of Section 4.4 would have stopped these runs within the first few epochs.")
P("**Cost of the failure.** About 4.5 hours of training were spent before the failure was recognised; the redesigned recipe then trained in 14 and 8 minutes. "
  "The redesign changed several things at once (architecture, loss, mining, schedule, input size), so the report does not claim which single change fixed the collapse.")

# ------------------------------------------------------------------ 7 test scripts
H("7. Test scripts")
H("7.1 Integrated test pipeline (cv_project/test_pipeline.py)", 2)
P("Usage: python -m cv_project.test_pipeline --input <folder or image> [--output <folder>]. For every image it writes, next to the source image unless --output is given:")
B("**<name>.txt** - exactly two lines. Line 1: Bird, Cat or Dog. Line 2: for birds \"detected: <species>, segmented: <species>\", for cats/dogs \"original: <breed>, segmented: <breed>\"; a clear message replaces line 2 if no bird is detected or no mask pixels are found.")
B("**<name>_detection.png** (birds): the detected box and its score.  **<name>_segmentation.png** (all animals): the predicted four-class mask.")
P("Generated *_detection and *_segmentation pictures are skipped when the folder is run again; original images are never modified; an existing txt is replaced and logged; an image that fails is reported and the run continues. "
  "By default the script loads the from-scratch bird models. The GUI tab \"Pipeline test\" calls the same functions and shows which bird checkpoint is loaded.")
P("**Real output.** The folder pipeline_demo/ holds the result of running the script over some_images/ (3 bird, 3 cat and 3 dog pictures copied from the dataset), reproduced here exactly:", after=2)
demo_rows = []
score = {"bird": [0, 0, 0], "animal": [0, 0, 0]}          # [images, first model correct, segmented model correct]
for txt in sorted((ROOT / "pipeline_demo").glob("*.txt")):
    parent, line = txt.read_text(encoding="utf-8").splitlines()[:2]
    truth = txt.stem.rsplit("_", 2)[0] if parent == "Bird" else txt.stem.rsplit("_", 1)[0]      # the file name carries the true species / breed
    parts = dict(item.strip().split(": ", 1) for item in line.split(", "))
    demo_rows.append([txt.stem + ".txt", parent, line])
    row = score["bird" if parent == "Bird" else "animal"]
    row[0] += 1
    row[1] += parts.get("detected", parts.get("original")) == truth
    row[2] += parts.get("segmented") == truth
table(["Output file", "Line 1", "Line 2"], demo_rows, [2.3, 0.6, 3.6], cap="Contents of the .txt files in pipeline_demo/.", size=8)
P(f"File names carry the true species or breed, so the demo can be scored by eye: bird model A (detected) {score['bird'][1]}/{score['bird'][0]} and B (segmented) {score['bird'][2]}/{score['bird'][0]}; "
  f"cat/dog model A (original) {score['animal'][1]}/{score['animal'][0]} and B (segmented) {score['animal'][2]}/{score['animal'][0]}. "
  "**These nine images come from the dataset itself (they may belong to the training split), so they are not an accuracy measurement**; they only demonstrate the file formats and the end-to-end flow. The accuracies of Section 6 come from the held-out test split.")
sample = Image.open(ROOT / "some_images" / "Acadian_Flycatcher_0003_29094.jpg").convert("RGB")
tiles = [sample, Image.open(ROOT / "pipeline_demo" / "Acadian_Flycatcher_0003_29094_detection.png").convert("RGB"),
         Image.open(ROOT / "pipeline_demo" / "Acadian_Flycatcher_0003_29094_segmentation.png").convert("RGB"),
         Image.open(ROOT / "some_images" / "Birman_1.jpg").convert("RGB"), Image.open(ROOT / "pipeline_demo" / "Birman_1_segmentation.png").convert("RGB")]
height = 260
tiles = [t.resize((int(t.width * height / t.height), height)) for t in tiles]
canvas = Image.new("RGB", (sum(t.width for t in tiles) + 8 * (len(tiles) - 1), height), "white")
x = 0
for t in tiles:
    canvas.paste(t, (x, 0)); x += t.width + 8
canvas.save(FIG / "pipeline_demo_sample.png")
figure(FIG / "pipeline_demo_sample.png", 6.4, "Real pipeline_demo output. Left to right: bird original, detection (box and score), predicted segmentation; cat original, predicted segmentation.")

H("7.2 Individual test (cv_project/test_individual.py)", 2)
P("Usage: python -m cv_project.test_individual --folder <folder> [--threshold T] [--output <folder>]. The folder holds anchor.<ext> and N candidate images named by their (unseen) category. Stage 1 gives the parent class of the anchor; birds are compared with the from-scratch few-shot embeddings (detected and segmented), "
  "cats and dogs with the breed-model embeddings (original and segmented). Candidates are ranked by cosine similarity and the best one is returned, or \"no match\" if its similarity is below the threshold calibrated and stored inside the loaded checkpoint (overridable with --threshold). "
  "result.txt and rankings.txt are written into the folder (or --output). In the GUI the threshold boxes start at the calibrated value of the model chosen in the selector.")
ranking = (ROOT / "individual_demo" / "rankings.txt").read_text(encoding="utf-8")
result = (ROOT / "individual_demo" / "result.txt").read_text(encoding="utf-8").strip().splitlines()
P("**Real output (individual_demo/result.txt).**", after=2)
for line in result:
    p = doc.add_paragraph()
    r = p.add_run(line); r.font.name = "Consolas"; r.font.size = Pt(8)
    p.paragraph_format.space_after = Pt(0); p.paragraph_format.left_indent = Inches(0.15)
P("")


def ranking_rows(tag):
    block = ranking.split(f"[{tag}]")[1].split("->")[0]
    return [[ln.split(".", 1)[0].strip(), ln.split(". ", 1)[1].rsplit("cosine similarity", 1)[0].strip(), ln.rsplit(" ", 1)[1]] for ln in block.splitlines() if ln.strip()[:1].isdigit()]


a_rows, b_rows = ranking_rows("detected"), ranking_rows("segmented")
table(["Rank", "Candidate (detected, threshold 0.686)", "Cosine", "Candidate (segmented, threshold 0.697)", "Cosine"],
      [[a[0], a[1], a[2], b[1], b[2]] for a, b in zip(a_rows, b_rows)], [0.45, 2.0, 0.7, 2.0, 0.7],
      cap="Rankings of the 10 candidates against the anchor (individual_demo/rankings.txt).", size=8.5)
P("The anchor is a bird image from the user's own folder ind-test/ (anchor.webp, with 10 candidate pictures named after their species). **The true identity of the anchor is unknown**, so the report does not state whether \"no match\" was the right answer. "
  "In both variants the best candidate was \"Great Tit\", but its similarity (0.4437 for A, 0.6458 for B) was below the calibrated threshold (0.686, 0.697), so the output is \"no match\". "
  "The thresholds were not modified, tuned or checked against this folder. The result.txt and rankings.txt that are also in ind-test/ date from before the scratch models existed (18 December, earlier fine-tuned models) and are not used here.")

# ------------------------------------------------------------------ 8 limitations
H("8. Limitations and open points")
B("**(a) Demo images are not a measurement.** The nine pipeline_demo images come from the dataset itself, so they show the output format and flow, not accuracy. Accuracy is reported only on the held-out test split (Sections 5 and 6).")
B(f"**(b) The from-scratch bird models are weak over all species.** Top-1 over all 195 species on the test split is only {pct(SA_T['all_species_5shot']['top1'])} (detected) and {pct(SB_T['all_species_5shot']['top1'])} (segmented), and the same-species threshold has an F1 of only {SA['threshold_calibration']['f1']:.2f} / {SB['threshold_calibration']['f1']:.2f}. "
  "Novel-species 5-way episodes (70-87%) look much better than the open 195-way task; both numbers are real and answer different questions.")
B("**(c) Individual demo: \"no match\".** In individual_demo/ the best candidate was \"Great Tit\" in both variants, but the best similarity (0.4437 detected, 0.6458 segmented) was below the calibrated thresholds (0.686, 0.697), so the output was \"no match\". "
  "The true identity of the anchor is unknown, so correctness is not claimed. No threshold was changed or tuned on this folder. This is one case; there is no stored evidence for a correct match with the scratch models, nor for cats and dogs.")
B("**(d) One run, one seed.** The scratch A and B models, and the extra pair, were each trained once with seed 42 and one species split. Differences between A and B (and the 15-20 point gap to the fine-tuned model) have no variance estimate over seeds or splits.")
B("**(e) Cat/dog thresholds were calibrated on seen breeds.** The breed models were trained on all 30 breeds, so no breed is held out; the cosine thresholds used by the individual test for cats and dogs are calibrated on breeds the model has seen and are probably optimistic for truly unseen breeds. They are closed-set classifiers, not few-shot models.")
B("**Comparison confounded.** The scratch and fine-tuned bird models differ in architecture, input size, loss, mining, augmentation, batch, schedule and learning rate (Section 6.3); the comparison does not isolate the effect of pretraining.")
B("**Sanity check.** The quick sanity command passes on a 20-species subset; its pass criteria were set after an earlier trial missed them narrowly, so it shows that training does not collapse, not that the full model is good. The first sanity attempt also ran about 25 minutes before it was stopped because of a data-loading overhead, which was then removed.")
B("**Pretrained models elsewhere.** The classifier, breed models, segmenter and detector are initialised from pretrained weights (ImageNet, ADE20K, COCO) and fine-tuned end to end, which the rule allows for every task except bird few-shot.")
B("**Training screenshots.** The repository stores per-epoch logs (artifacts/*.log, report/evidence/) and curves but no IDE screenshots; if screenshots are required they must be captured from a re-run (**incomplete**).")
B("**Validation versus test.** Models were selected on the validation split, so validation numbers are somewhat optimistic. The test split was used only by the evaluation commands.")
B("**Very high parent-classification scores** (100% on 2417 validation and 5179 test images) are reported as recorded. No error analysis beyond the confusion matrices exists and no near-duplicate check across splits is recorded.")
B("**Segmentation dependency.** Masks carry only a binary foreground; the class comes from the image folder. Predicted-class errors or missed foreground propagate to the segmented variants.")
B("**Timing.** Times come from one laptop GPU and one run per model; the inference definition differs per stage, and the pipeline timing includes warm-up effects over only nine images.")
B("**GUI.** The bird-model selector was exercised by driving the real window programmatically (switching, reload, banners, thresholds); it was not clicked through by a person.")

H("9. Conclusion and next steps")
P("The project implements every minimum requirement of the assignment: a parent classifier, a four-class segmenter, a bird detector, two bird few-shot models trained from scratch (fed by the detector crop and the segmented bird), two cat/dog breed models (original and segmented inputs), "
  "and the two test scripts, which load the from-scratch bird models by default. "
  f"On the held-out test split the parent classifier made no error, the segmenter reached {pct(SEG_T['mean_iou'])} mIoU, the detector {pct(YOLO_T['mAP50'])} mAP@0.5, and the from-scratch bird models {pct(SA_T['novel_5way_1shot']['mean'], 0)} / {pct(SB_T['novel_5way_1shot']['mean'], 0)} in 5-way 1-shot episodes "
  f"({pct(SA_T['all_species_5shot']['top1'], 0)} / {pct(SB_T['all_species_5shot']['top1'], 0)} top-1 over all 195 species). The pretrained + fine-tuned bird models are clearly more accurate but are an extra experiment and are not used by the required scripts.")
P("Not completed: training screenshots, student/instructor placeholders, evidence for correct matches in the individual test, variance over seeds. "
  "Suggested next steps: (1) a controlled ablation that changes only the initialisation (same ResNet-18 recipe with and without ImageNet weights); (2) repeat the scratch runs with several seeds and species splits; "
  "(3) evaluate the individual test on several saved unseen-category cases per parent class; (4) try longer training or a larger input for the scratch models.")

H("10. Reproducibility")
P("All commands are run from the repository root in Windows PowerShell (Python 3.13 virtual environment; the dataset folder CVDatasetFall26 must be present). Never run \"cv_project.data prepare\": it would regenerate the frozen split. "
  "Caches (artifacts/fewshot_cache, breed_cache, yolo_data) are rebuilt automatically by the commands that need them. The failed ConvNeXt run is kept only as evidence in this report and in report/evidence/.")
for cmd in [
    "python -m venv .venv ; .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt",
    ".\\.venv\\Scripts\\python.exe -m cv_project.data fingerprint  # verify the frozen split",
    ".\\.venv\\Scripts\\python.exe -m cv_project.data_summary",
    ".\\.venv\\Scripts\\python.exe -m cv_project.train  # add --evaluate-test for the test split",
    ".\\.venv\\Scripts\\python.exe -m cv_project.segmentation",
    ".\\.venv\\Scripts\\python.exe -m cv_project.detection_train",
    ".\\.venv\\Scripts\\python.exe -m cv_project.few_shot --variant detected --sanity  # ~2 min check, writes to artifacts\\sanity_check",
    ".\\.venv\\Scripts\\python.exe -m cv_project.few_shot --variant detected  # REQUIRED model A, from scratch (~15 min)",
    ".\\.venv\\Scripts\\python.exe -m cv_project.few_shot --variant segmented  # REQUIRED model B, from scratch (~8 min)",
    ".\\.venv\\Scripts\\python.exe -m cv_project.few_shot --variant detected --evaluate-test  # and --variant segmented",
    ".\\.venv\\Scripts\\python.exe -m cv_project.few_shot --variant detected --init finetuned --evaluate-test  # extra experiment (retraining needs --force)",
    ".\\.venv\\Scripts\\python.exe -m cv_project.breed --variant original  # and --variant segmented",
    ".\\.venv\\Scripts\\python.exe -m cv_project.summary  # table of all recorded metrics",
    ".\\.venv\\Scripts\\python.exe report\\compare_bird_models.py  # scratch vs fine-tuned table",
    ".\\.venv\\Scripts\\python.exe -m cv_project.test_pipeline --input .\\some_images --output .\\pipeline_demo",
    ".\\.venv\\Scripts\\python.exe -m cv_project.test_individual --folder .\\ind-test --output .\\individual_demo",
    ".\\.venv\\Scripts\\python.exe app.py  # GUI; the selector at the top picks the bird few-shot model",
    ".\\.venv\\Scripts\\python.exe report\\build_report.py  # rebuild this report (DOCX), then report\\make_pdf.ps1 for the PDF",
]:
    p = doc.add_paragraph()
    r = p.add_run(cmd); r.font.name = "Consolas"; r.font.size = Pt(7.5)
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
    p.paragraph_format.space_after = Pt(1); p.paragraph_format.left_indent = Inches(0.2)
P("")
P("Unit tests: .\\.venv\\Scripts\\python.exe -m unittest discover -s tests. "
  "Trained checkpoints are in artifacts/ (convnext_tiny.pt, segformer_b2.pt, yolo_bird.pt, bird_fewshot_scratch_*.pt (required), bird_fewshot_detected.pt / _segmented.pt (extra), breed_*.pt). "
  "The time estimates in the commands above are the durations measured in this project, not guarantees.")

H("11. References, software and licences")
refs = [
    "Liu, Z. et al. A ConvNet for the 2020s. CVPR 2022 (ConvNeXt).",
    "He, K., Zhang, X., Ren, S., Sun, J. Deep Residual Learning for Image Recognition. CVPR 2016 (ResNet-18).",
    "Xie, E. et al. SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. NeurIPS 2021.",
    "Jocher, G., Chaurasia, A., Qiu, J. Ultralytics YOLOv8. https://github.com/ultralytics/ultralytics (AGPL-3.0).",
    "Hermans, A., Beyer, L., Leibe, B. In Defense of the Triplet Loss for Person Re-Identification. arXiv:1703.07737, 2017.",
    "Schroff, F., Kalenichenko, D., Philbin, J. FaceNet: A Unified Embedding for Face Recognition and Clustering. CVPR 2015.",
    "Ranjan, R., Castillo, C. D., Chellappa, R. L2-constrained Softmax Loss for Discriminative Face Verification. arXiv:1703.09507, 2017.",
    "Snell, J., Swersky, K., Zemel, R. Prototypical Networks for Few-shot Learning. NeurIPS 2017.",
    "Loshchilov, I., Hutter, F. Decoupled Weight Decay Regularization (AdamW). ICLR 2019.",
    "Milletari, F., Navab, N., Ahmadi, S.-A. V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation (Dice loss). 3DV 2016.",
    "Szegedy, C. et al. Rethinking the Inception Architecture for Computer Vision (label smoothing). CVPR 2016.",
    "Russakovsky, O. et al. ImageNet Large Scale Visual Recognition Challenge. IJCV 2015.",
    "Zhou, B. et al. Scene Parsing through ADE20K Dataset. CVPR 2017.",
    "Lin, T.-Y. et al. Microsoft COCO: Common Objects in Context. ECCV 2014.",
    "Paszke, A. et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 2019.",
    "Wolf, T. et al. Transformers: State-of-the-Art Natural Language Processing. EMNLP 2020 (Hugging Face).",
]
for i, r_ in enumerate(refs, 1):
    p = P(f"[{i}] {r_}", size=9.5, after=2)
    p.paragraph_format.left_indent = Inches(0.3); p.paragraph_format.first_line_indent = Inches(-0.3)
P("")
P("**Model licences as documented in the repository (README.md, licenses/):** SegFormer-B2 weights (NVIDIA, non-commercial research use; licenses/LICENSE-SegFormer.txt); "
  "ConvNeXt-Tiny weights from TorchVision (ImageNet-1K; licenses/LICENSE-TorchVision.txt); YOLOv8 by Ultralytics (AGPL-3.0). "
  "The required from-scratch bird models load no third-party weights (the ResNet-18 architecture comes from torchvision, BSD-3-Clause). The course dataset is used under the course's terms; its licence is not documented in the repository.", size=10)

doc.save(OUT / "Final_Report.docx")
print("saved", OUT / "Final_Report.docx")
