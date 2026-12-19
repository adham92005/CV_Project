from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import queue
import subprocess
import sys
import threading
from time import perf_counter
from tkinter import Canvas, filedialog

import customtkinter as ctk
from PIL import Image, ImageOps

from cv_project.data import (ARTIFACTS, CLASSES, DATASET, MANIFEST, SEGMENTATION_EXAMPLES, SEGMENTATION_METRICS, SPLITS,
                             load_rgb, read_json)

BACKGROUND = "#10171A"
SURFACE = "#172125"
INSET = "#10191C"
LINE = "#293A3F"
TEXT = "#F0F6F4"
MUTED = "#A6BAB9"
ACCENT = "#9CDEC0"
ACCENT_HOVER = "#B7ECD4"
TRAIN_COLOR = "#90B7DB"
WARNING = "#F4BD91"
METRICS = ARTIFACTS / "validation.json"
DETECTOR_METRICS = ARTIFACTS / "yolo_bird_validation.json"
BIRD_METRICS = {"detected, from scratch (required)": ARTIFACTS / "bird_fewshot_scratch_detected.json",
                "segmented, from scratch (required)": ARTIFACTS / "bird_fewshot_scratch_segmented.json",
                "detected, fine-tuned (extra)": ARTIFACTS / "bird_fewshot_detected.json",
                "segmented, fine-tuned (extra)": ARTIFACTS / "bird_fewshot_segmented.json"}
BREED_METRICS = {"original": ARTIFACTS / "breed_original.json", "segmented": ARTIFACTS / "breed_segmented.json"}
# The two bird few-shot models the GUI can use. The command-line scripts always use the first one.
BIRD_MODES = {"Bird few-shot: From scratch (required)": "scratch",
              "Bird few-shot: Pretrained + fine-tuned (extra experiment)": "finetuned"}
INIT_NAMES = {"scratch": "from scratch", "finetuned": "pretrained + fine-tuned"}
EXTRA_NOTE = "Extra experiment. The command-line test scripts always default to the from-scratch models."
WINDOWS_IMAGE_PICKER = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
$picker = New-Object System.Windows.Forms.OpenFileDialog
try {
    $picker.Title = 'Choose an animal image'
    $picker.Filter = 'Image files|*.jpg;*.jpeg;*.png;*.bmp;*.webp;*.tif;*.tiff|All files|*.*'
    $picker.CheckFileExists = $true
    if ($picker.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
        [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding
        [Console]::Write($picker.FileName)
    }
} finally {
    $picker.Dispose()
}
"""

WINDOWS_FOLDER_PICKER = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
$picker = New-Object System.Windows.Forms.FolderBrowserDialog
try {
    $picker.Description = 'TITLE'
    if ($picker.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
        [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding
        [Console]::Write($picker.SelectedPath)
    }
} finally {
    $picker.Dispose()
}
"""
VARIANT_TITLES = {("Bird", "detected"): "A · detector crop", ("Bird", "segmented"): "B · segmented bird",
                  ("Cat", "original"): "A · original image", ("Cat", "segmented"): "B · segmented cat",
                  ("Dog", "original"): "A · original image", ("Dog", "segmented"): "B · segmented dog"}


def label(parent, text, size=14, color=TEXT, weight="normal", **kwargs):
    return ctk.CTkLabel(
        parent, text=text, text_color=color, font=("Segoe UI", size, weight), **kwargs
    )


class AnimalRecognitionApp(ctk.CTk):
    def __init__(self):
        super().__init__(fg_color=BACKGROUND)
        self.title("Animal Recognition")
        self.geometry("1100x790")
        self.minsize(980, 760)
        self.manifest = read_json(MANIFEST) if MANIFEST.exists() else None
        self.metrics = read_json(METRICS) if METRICS.exists() else None
        self.segmentation_metrics, self.segmentation_examples = SEGMENTATION_METRICS, SEGMENTATION_EXAMPLES
        self.recognition_stages = None          # segmenter + detector + recognition models, built once on first use
        self.bird_init = "scratch"              # which bird few-shot models the three recognition tabs use
        self.bird_banners = []
        self.stages_lock = threading.Lock()
        self.picker_process = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.protocol("WM_DELETE_WINDOW", self.close)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=30, pady=(17, 5))
        self.build_image_controls(header)
        label(header, "Animal recognition", 32, weight="bold").pack(anchor="w")
        label(header, "Classification, segmentation and few-shot recognition", 14, MUTED).pack(anchor="w")
        self.build_bird_selector(header)

        self.tabs = ctk.CTkTabview(
            self, fg_color=BACKGROUND, corner_radius=12, anchor="nw",
            text_color=TEXT, segmented_button_fg_color=SURFACE,
            segmented_button_selected_color="#285345", segmented_button_selected_hover_color="#336553",
            segmented_button_unselected_color=SURFACE, segmented_button_unselected_hover_color=LINE,
        )
        self.tabs.pack(fill="both", expand=True, padx=24, pady=(0, 18))
        body = self.tabs.add("Classification")
        segmentation = self.tabs.add("Segmentation")
        few_shot = self.tabs.add("Few-shot")
        pipeline_test = self.tabs.add("Pipeline test")
        individual_test = self.tabs.add("Individual test")
        body.grid_columnconfigure((0, 1), weight=1, uniform="panels")
        body.grid_rowconfigure(0, weight=1)
        overview = ctk.CTkFrame(body, fg_color="transparent")
        overview.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.build_dataset(overview)
        self.build_validation(overview)
        self.build_prediction(body)
        self.build_segmentation(segmentation)
        self.build_few_shot(few_shot)
        self.individual_session = None
        self.folder_process = None
        self.build_pipeline_test(pipeline_test)
        self.build_individual_test(individual_test)
        self.status.configure(text="Loading saved model…")
        self.set_buttons("disabled")
        # Let CustomTkinter finish setting up the Windows window before importing PyTorch.
        self.after(250, self.start_model_loading)

    # ------------------------------------------------------------------ bird model selector (Few-shot, Pipeline test, Individual test)
    def build_bird_selector(self, parent):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(anchor="w", pady=(6, 0))
        self.bird_selector = ctk.CTkSegmentedButton(
            row, values=list(BIRD_MODES), command=self.choose_bird_model, selected_color="#285345", selected_hover_color="#336553",
            unselected_color=SURFACE, unselected_hover_color=LINE, fg_color=SURFACE, text_color=TEXT, font=("Segoe UI", 13, "bold"))
        self.bird_selector.set(next(iter(BIRD_MODES)))
        self.bird_selector.pack(side="left")
        self.bird_note = label(row, "", 12, WARNING)
        self.bird_note.pack(side="left", padx=12)

    def banner(self, parent, **pack):
        """A line that names the bird checkpoint in use; one per tab, all updated together."""
        text = label(parent, "", 12, ACCENT, wraplength=980, justify="left")
        text.pack(anchor="w", **pack)
        self.bird_banners.append(text)
        text.configure(text="Bird few-shot model in use: loading …")      # real text once PyTorch is imported (show_model_ready)
        return text

    def current_paths(self):
        from cv_project.inference import default_paths
        return default_paths(self.bird_init)

    def bird_banner_text(self, recognizers=None):
        paths = self.current_paths()
        parts = []
        for variant, path in (("detected", paths.bird_a), ("segmented", paths.bird_b)):
            loaded = (recognizers or {}).get(variant)
            state = (f"loaded: {INIT_NAMES[loaded.init]}, {loaded.arch}" if loaded else f"{INIT_NAMES[self.bird_init]}")
            parts.append(f"{variant} {Path(path).name} ({state})")
        return "Bird few-shot model in use · " + " · ".join(parts)

    def refresh_bird_banners(self, recognizers=None):
        if recognizers is None and self.recognition_stages is not None:
            recognizers = self.recognition_stages.recognizers
        for text in self.bird_banners:
            text.configure(text=self.bird_banner_text(recognizers))

    def choose_bird_model(self, choice):
        """Switch the bird recognisers in the background; the segmenter, detector and classifier stay loaded."""
        if not self.model_future.done():
            self.bird_selector.set(next(k for k, v in BIRD_MODES.items() if v == self.bird_init))
            return                                           # PyTorch is still loading; try again in a moment
        self.bird_init = BIRD_MODES[choice]
        self.bird_note.configure(text=EXTRA_NOTE if self.bird_init == "finetuned" else "")
        self.individual_session = None                       # it holds the previous recognisers
        self.ind_run_button.configure(state="disabled")
        for text in self.bird_banners:
            text.configure(text=f"Loading the bird model: {INIT_NAMES[self.bird_init]} …")
        self.bird_selector.configure(state="disabled")
        self.set_stage_status("Bird model changed: choose the image again.", MUTED)
        future = self.executor.submit(self.reload_bird_models, self.bird_init)
        self.after(100, self.finish_bird_switch, future)

    def reload_bird_models(self, init):
        with self.stages_lock:
            if self.recognition_stages is not None:
                self.recognition_stages.load_bird_models(self.current_paths())

    def finish_bird_switch(self, future):
        if not future.done():
            self.after(100, self.finish_bird_switch, future)
            return
        self.bird_selector.configure(state="normal")
        if future.exception():
            self.bird_note.configure(text=f"Could not load the bird model: {future.exception()}")
        self.refresh_bird_banners()
        if self.ind_folder is not None:
            self.load_individual_folder(self.ind_folder)    # reload the anchor session with the chosen models

    def start_model_loading(self):
        self.model_future = self.executor.submit(self.load_classifier)
        self.set_buttons("normal")
        self.after(70, self.show_model_ready)

    def panel(self, parent):
        return ctk.CTkFrame(parent, fg_color=SURFACE, border_color=LINE, border_width=1, corner_radius=14)

    def build_dataset(self, parent):
        panel = self.panel(parent)
        panel.pack(fill="x", pady=(0, 15))
        label(panel, "Dataset split", 20, weight="bold").pack(anchor="w", padx=19, pady=(11, 0))
        counts = self.manifest["counts"] if self.manifest else {}
        total = sum(sum(values.values()) for values in counts.values())
        subtitle = (
            f"{total:,} images · {len(self.manifest['excluded']):,} excluded · seed {self.manifest['seed']}"
            if self.manifest else "Run python -m cv_project.data to prepare the split."
        )
        label(panel, subtitle, 13, MUTED).pack(anchor="w", padx=19, pady=(0, 6))
        table = ctk.CTkFrame(panel, fg_color=INSET, corner_radius=10)
        table.pack(fill="x", padx=19, pady=(0, 15))
        table.grid_columnconfigure(0, weight=2)
        table.grid_columnconfigure((1, 2, 3, 4), weight=1)
        for column, text in enumerate(("Split", *CLASSES, "Total")):
            label(table, text, 12, MUTED, "bold", height=21).grid(
                row=0, column=column, padx=9, pady=(5, 0), sticky="w" if column == 0 else "e"
            )
        for row, (split, share) in enumerate(zip(SPLITS, (56, 14, 30)), start=1):
            values = counts.get(split, {})
            cells = [
                f"{split.title()}  {share}%",
                *(f"{values[name]:,}" if name in values else "—" for name in CLASSES),
                f"{sum(values.values()):,}" if values else "—",
            ]
            for column, text in enumerate(cells):
                label(table, text, 13, height=23).grid(
                    row=row, column=column, padx=9, pady=(0, 5 if row == len(SPLITS) else 0),
                    sticky="w" if column == 0 else "e",
                )

    def build_validation(self, parent):
        panel = self.panel(parent)
        panel.pack(fill="both", expand=True)
        label(panel, "Validation accuracy", 20, weight="bold").pack(anchor="w", padx=19, pady=(11, 0))
        if not self.metrics:
            label(panel, "Train ConvNeXt-Tiny to display validation results.", 13, MUTED).pack(anchor="w", padx=19)
            return

        metrics = self.metrics
        label(panel, f"{metrics['validation_accuracy']:.2%}", 38, ACCENT, "bold").pack(anchor="w", padx=18)
        details = (
            f"{metrics['validation_correct']:,} of {metrics['validation_count']:,} correct"
            f"   ·   Epoch {metrics['best_epoch']} of {len(metrics['history'])}"
            + (f"   ·   macro-F1 {metrics['macro_f1']:.3f}" if "macro_f1" in metrics else "")
        )
        label(panel, details, 13, MUTED).pack(anchor="w", padx=19)
        label(panel, "Confusion matrix", 14, weight="bold").pack(anchor="w", padx=19, pady=(10, 0))
        table = ctk.CTkFrame(panel, fg_color=INSET, corner_radius=10)
        table.pack(fill="x", padx=19, pady=(3, 0))
        table.grid_columnconfigure((0, 1, 2, 3), weight=1, uniform="matrix")
        for column, text in enumerate(("Actual ↓", *CLASSES)):
            label(table, text, 12, MUTED, "bold", height=21).grid(row=0, column=column, pady=(4, 0))
        for row, values in enumerate(metrics["confusion_matrix"]):
            label(table, CLASSES[row], 12, MUTED, height=22).grid(row=row + 1, column=0)
            for column, value in enumerate(values):
                label(table, f"{value:,}", 13, ACCENT if row == column else TEXT, height=22).grid(
                    row=row + 1, column=column + 1, pady=(0, 4 if row == len(CLASSES) - 1 else 0)
                )
        label(panel, "Columns show predicted classes", 12, MUTED).pack(anchor="w", padx=19)
        legend = ctk.CTkFrame(panel, fg_color="transparent")
        legend.pack(fill="x", padx=19, pady=(9, 0))
        label(legend, "Accuracy by epoch", 14, weight="bold").pack(side="left")
        label(legend, "Validation", 12, ACCENT).pack(side="right")
        label(legend, "Train", 12, TRAIN_COLOR).pack(side="right", padx=12)
        chart = Canvas(panel, height=103, background=INSET, highlightthickness=0)
        chart.pack(fill="x", padx=19, pady=(3, 12))
        chart.bind("<Configure>", lambda event: self.draw_accuracy(chart, metrics["history"]))

    @staticmethod
    def draw_accuracy(chart, history):
        chart.delete("all")
        left, top, right, bottom = 48, 14, chart.winfo_width() - 18, chart.winfo_height() - 23
        series = (("train_accuracy", TRAIN_COLOR), ("validation_accuracy", ACCENT))
        lowest = min(row[key] for row in history for key, _ in series)
        lower = max(0, min(0.99, int(lowest * 100) / 100))
        for fraction in (lower, 1.0):
            y = bottom if fraction == lower else top
            chart.create_text(left - 7, y, anchor="e", text=f"{fraction:.0%}", fill=MUTED, font=("Segoe UI", 9))
            chart.create_line(left, y, right, y, fill=LINE)
        chart.create_text(left, bottom + 13, anchor="w", text="Epoch 1", fill=MUTED, font=("Segoe UI", 9))
        if len(history) > 1:
            chart.create_text(right, bottom + 13, anchor="e", text=f"Epoch {len(history)}", fill=MUTED, font=("Segoe UI", 9))
        for key, color in series:
            points = [
                (left + index * (right - left) / max(1, len(history) - 1),
                 bottom - (row[key] - lower) * (bottom - top) / (1 - lower))
                for index, row in enumerate(history)
            ]
            if len(points) > 1:
                chart.create_line(points, fill=color, width=2)
            for x, y in points:
                chart.create_oval(x - 2, y - 2, x + 2, y + 2, fill=color, outline="")

    def build_image_controls(self, header):
        buttons = ctk.CTkFrame(header, fg_color="transparent")
        buttons.pack(side="right", pady=11)
        self.browse_button = ctk.CTkButton(
            buttons, text="Choose image", command=self.browse, width=116, height=32,
            fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color=INSET,
            font=("Segoe UI", 13, "bold"),
        )
        self.browse_button.pack(side="left")
        self.sample_buttons = []
        if self.metrics:
            samples = {example["label"]: example for example in self.metrics["examples"]}
            for name in CLASSES:
                if name in samples and (DATASET / samples[name]["path"]).is_file():
                    button = ctk.CTkButton(
                        buttons, text=name, width=48, height=32, fg_color=INSET,
                        border_width=1, border_color=LINE, text_color=TEXT, hover_color=LINE,
                        command=lambda sample=samples[name]: self.classify(DATASET / sample["path"], sample["label"]),
                    )
                    button.pack(side="left", padx=(7, 0))
                    self.sample_buttons.append(button)

    def build_prediction(self, parent):
        panel = self.panel(parent)
        panel.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        label(panel, "Parent class prediction", 20, weight="bold").pack(anchor="w", padx=19, pady=(11, 0))
        self.preview = label(panel, "Choose an image to classify", 14, MUTED, fg_color=INSET, corner_radius=10, height=252)
        self.preview.pack(fill="x", padx=19, pady=(8, 0))
        self.filename = label(panel, "", 12, MUTED, anchor="w", wraplength=380, justify="left")
        self.filename.pack(fill="x", padx=19, pady=(4, 0))
        self.prediction = label(panel, "", 25, ACCENT, "bold", anchor="w")
        self.prediction.pack(fill="x", padx=19)
        self.scores = {}
        score_rows = ctk.CTkFrame(panel, fg_color="transparent")
        score_rows.pack(fill="x", padx=19)
        score_rows.grid_columnconfigure(1, weight=1)
        for index, name in enumerate(CLASSES):
            label(score_rows, name, 13, MUTED, anchor="w", width=38).grid(row=index, column=0, sticky="w")
            bar = ctk.CTkProgressBar(score_rows, height=6, progress_color=ACCENT, fg_color=LINE)
            bar.set(0)
            bar.grid(row=index, column=1, sticky="ew", padx=10)
            value = label(score_rows, "—", 13, TEXT, anchor="e", width=54)
            value.grid(row=index, column=2, sticky="e")
            self.scores[name] = (bar, value)
        self.status = label(panel, "", 12, MUTED, anchor="w", wraplength=380, justify="left")
        self.status.pack(fill="x", padx=19, pady=(0, 9))

    def build_segmentation(self, parent):
        panel = self.panel(parent)
        panel.pack(fill="both", expand=True)
        metrics = read_json(self.segmentation_metrics) if self.segmentation_metrics.is_file() else None
        name = metrics["model"] if metrics else "SegFormer"
        label(panel, f"{name} validation", 20, weight="bold").pack(anchor="w", padx=20, pady=(12, 0))
        if metrics:
            best = metrics["best"]
            summary = (f"{best['mean_iou']:.2%} mean IoU     ·     "
                       f"{best['pixel_accuracy']:.2%} pixel accuracy     ·     "
                       f"{metrics['validation_count']:,} validation images")
            label(panel, summary, 17, ACCENT, "bold").pack(anchor="w", padx=20, pady=(4, 0))
            values = "    ·    ".join(f"{name} {value:.2%}" for name, value in best["per_class_iou"].items()
                                      if value is not None)
            label(panel, f"Per-class IoU    {values}", 13, MUTED).pack(anchor="w", padx=20)

        self.seg_status = label(panel, "Choose an image to see its predicted mask and foreground.", 13, MUTED,
                                wraplength=830, justify="left")
        self.seg_status.pack(anchor="w", padx=20, pady=(6, 0))
        self.seg_images = ctk.CTkFrame(panel, fg_color="transparent")
        self.seg_images.pack(fill="both", expand=True, padx=20, pady=(5, 15))
        self.seg_example = label(self.seg_images, "", 14)
        examples = self.segmentation_examples
        if examples.is_file():
            preview = ImageOps.contain(load_rgb(examples), (600, 410))
            self.seg_example.configure(image=ctk.CTkImage(light_image=preview, size=preview.size))
            self.seg_example.pack()
        self.seg_predictions = ctk.CTkFrame(self.seg_images, fg_color="transparent")
        self.seg_predictions.grid_columnconfigure((0, 1), weight=1, uniform="mask")
        self.seg_output = []
        for index, title in enumerate(("Predicted mask", "Retained foreground")):
            label(self.seg_predictions, title, 15, weight="bold").grid(row=0, column=index, sticky="w", padx=8)
            tile = label(self.seg_predictions, "", fg_color=INSET, corner_radius=10, height=285)
            tile.grid(row=1, column=index, sticky="ew", padx=8, pady=(5, 0))
            self.seg_output.append(tile)
        legend = ctk.CTkFrame(self.seg_predictions, fg_color="transparent")
        legend.grid(row=2, column=0, columnspan=2, sticky="w", padx=8)
        for name, color in zip(("Background", *CLASSES), (MUTED, "#6BD9A6", "#F1B469", "#82ACF1")):
            label(legend, f"● {name}", 13, color).pack(side="left", padx=(0, 14))

    def build_few_shot(self, parent):
        panel = self.panel(parent)
        panel.pack(fill="both", expand=True)
        label(panel, "Fine-grained recognition validation", 20, weight="bold").pack(anchor="w", padx=20, pady=(12, 0))
        self.banner(panel, padx=20)
        if DETECTOR_METRICS.is_file():
            box = read_json(DETECTOR_METRICS)["validation"]
            label(panel, f"Bird detector (YOLOv8)   mAP@0.5 {box['mAP50']:.1%}   ·   mAP@0.5:0.95 {box['mAP50_95']:.1%}",
                  13, MUTED).pack(anchor="w", padx=20)
        rows = self.recognition_rows()
        if rows:
            table = ctk.CTkFrame(panel, fg_color=INSET, corner_radius=10)
            table.pack(fill="x", padx=20, pady=(7, 10))
            table.grid_columnconfigure((0, 1, 2, 3), weight=1)
            for column, title in enumerate(("Model · input", "Main result", "More", "Training time")):
                label(table, title, 13, MUTED, "bold").grid(row=0, column=column, sticky="w", padx=12, pady=(5, 0))
            for index, values in enumerate(rows, start=1):
                for column, value in enumerate(values):
                    label(table, value, 13, ACCENT if column == 1 else TEXT).grid(
                        row=index, column=column, sticky="w", padx=12, pady=(0, 4))
        else:
            label(panel, "Train the bird and breed models to see their validation results here.", 13, MUTED).pack(
                anchor="w", padx=20, pady=(6, 0))
        label(panel, "Subclass predictions", 19, weight="bold").pack(anchor="w", padx=20)
        self.shot_status = label(panel, "Choose an image to see its nearest species or breed matches.", 13, MUTED,
                                 wraplength=830, justify="left")
        self.shot_status.pack(anchor="w", padx=20)
        self.shot_predictions = ctk.CTkFrame(panel, fg_color="transparent")
        self.shot_predictions.pack(fill="x", padx=20, pady=(6, 12))

    @staticmethod
    def recognition_rows():
        """Table rows from the bird (few-shot) and cat/dog (breed) validation metrics that exist."""
        rows = []
        for variant, path in BIRD_METRICS.items():
            if path.is_file():
                run = read_json(path)
                one, five, every = (run["validation"][key] for key in ("novel_5way_1shot", "novel_5way_5shot", "all_species_5shot"))
                rows.append((f"Bird · {variant}", f"unseen species 5-way 1-shot {one['mean']:.1%} ± {one['std']:.1%}",
                             f"5-shot {five['mean']:.1%} ± {five['std']:.1%} · all species top-1/top-3 {every['top1']:.1%}/{every['top3']:.1%}",
                             f"{run['training_seconds'] / 60:.1f} min"))
        for variant, path in BREED_METRICS.items():
            if path.is_file():
                run = read_json(path)
                known = run["validation_parent_known"]
                rows.append((f"Cat/Dog · {variant}", f"accuracy {known['accuracy']:.1%} (parent known)",
                             f"macro-F1 {known['macro_f1']:.3f} · 30-way {run['validation_30way']['accuracy']:.1%}",
                             f"{run['training_seconds'] / 60:.1f} min"))
        return rows

    def set_stage_status(self, text, color=MUTED):
        self.seg_status.configure(text=text, text_color=color)
        self.shot_status.configure(text=text, text_color=color)

    def analyze(self, image, parent):
        return self.get_stages().analyze(image, parent)

    def get_stages(self):
        """The models behind the Segmentation, Few-shot and Pipeline tabs. One shared copy, built on first use."""
        with self.stages_lock:
            if self.recognition_stages is None:
                from cv_project.inference import RecognitionStages

                self.recognition_stages = RecognitionStages(self.model_future.result(), self.current_paths())
            return self.recognition_stages

    def show_analysis(self, future, parent):
        if not future.done():
            self.after(70, self.show_analysis, future, parent)
            return
        self.set_buttons("normal")
        try:
            mask, foreground, rankings = future.result()
            self.refresh_bird_banners()
        except Exception as error:
            self.set_stage_status(f"Could not run the later stages. {error}", WARNING)
            return
        self.seg_example.pack_forget()
        self.seg_predictions.pack(fill="both", expand=True)
        for widget, image in zip(self.seg_output, (mask, foreground)):
            tile = ImageOps.contain(image, (420, 270))
            widget.configure(image=ctk.CTkImage(light_image=tile, size=tile.size))
        self.seg_status.configure(text=f"Retained class · {parent}")
        self.shot_status.configure(text=f"Predicted parent · {parent}     ·     Scores show cosine similarity")
        for variant, matches in rankings.items():
            card = ctk.CTkFrame(self.shot_predictions, fg_color=INSET, corner_radius=10)
            card.pack(side="left", fill="both", expand=True, padx=(0, 8))
            title = f"{variant.title()} image"
            if variant == "segmented":
                title += f" · {self.recognition_stages.segmenter.name}"
            label(card, title, 15, ACCENT, "bold").pack(anchor="w", padx=13, pady=(5, 0))
            if not matches:
                message = "No bird detected." if variant == "detected" else f"No {parent.lower()} foreground found."
                label(card, message, 13, MUTED).pack(anchor="w", padx=13)
            for index, (name, score) in enumerate(matches, start=1):
                label(card, f"{index}.  {name.replace('_', ' ')}   {score:.3f}", 14).pack(anchor="w", padx=13)

    def browse(self):
        if sys.platform != "win32":
            selection = filedialog.askopenfilename(parent=self, title="Choose an animal image")
            if selection:
                self.classify(Path(selection))
            return

        # Keep the Windows shell dialog outside the Tk process so a shell fault stays isolated.
        try:
            self.picker_process = subprocess.Popen(
                ["powershell.exe", "-NoProfile", "-STA", "-Command", WINDOWS_IMAGE_PICKER],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except OSError as error:
            self.status.configure(text=f"Could not open the Windows file picker. {error}", text_color=WARNING)
            return
        self.set_buttons("disabled")
        self.after(70, self.finish_browse)

    def finish_browse(self):
        if self.picker_process.poll() is None:
            self.after(70, self.finish_browse)
            return
        output, _ = self.picker_process.communicate()
        return_code = self.picker_process.returncode
        self.picker_process = None
        self.set_buttons("normal")
        if return_code != 0:
            self.status.configure(text="The Windows file picker closed unexpectedly. Try again.", text_color=WARNING)
        elif output:
            self.classify(Path(output.decode("utf-8")))

    def set_buttons(self, state):
        for button in [self.browse_button, *self.sample_buttons]:
            button.configure(state=state)

    def classify(self, path, actual=None):
        try:
            source = load_rgb(path)
            image = ImageOps.contain(source, (375, 238))
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            self.status.configure(text=f"Image could not be opened. {error}", text_color=WARNING)
            return
        self.preview.configure(image=ctk.CTkImage(light_image=image, size=image.size), text="")
        self.filename.configure(text=path.name + (f" · Actual {actual}" if actual else ""))
        self.prediction.configure(text="Classifying…", text_color=ACCENT)
        self.status.configure(text="" if self.model_future.done() else "Loading saved model…", text_color=MUTED)
        self.seg_predictions.pack_forget()
        for card in self.shot_predictions.winfo_children():
            card.destroy()
        self.set_stage_status("Analyzing the selected image…")
        for bar, value in self.scores.values():
            bar.set(0)
            value.configure(text="—")
        self.set_buttons("disabled")
        future = self.executor.submit(self.predict, path)
        self.after(70, self.show_prediction, future, source)

    @staticmethod
    def load_classifier():
        import torch
        from cv_project.classifier import AnimalClassifier

        torch.set_num_threads(min(torch.get_num_threads(), 4))
        classifier = AnimalClassifier()
        classifier.warm_up()
        return classifier

    def show_model_ready(self):
        if not self.model_future.done():
            self.after(70, self.show_model_ready)
            return
        self.refresh_bird_banners()
        if self.status.cget("text") != "Loading saved model…":
            return
        error = self.model_future.exception()
        if isinstance(error, FileNotFoundError):
            self.status.configure(text=str(error), text_color=WARNING)
        elif error is not None:
            self.status.configure(text=f"Could not load the saved model. {error}", text_color=WARNING)
        else:
            self.status.configure(text="")

    def predict(self, path):
        return self.model_future.result().predict(path)

    def show_prediction(self, future, image):
        if not future.done():
            self.after(70, self.show_prediction, future, image)
            return
        try:
            probabilities = future.result()
        except Exception as error:
            self.set_buttons("normal")
            self.prediction.configure(text="Classification failed", text_color=WARNING)
            self.status.configure(text=str(error), text_color=WARNING)
            self.set_stage_status("Classification must complete before segmentation and recognition.", WARNING)
        else:
            winner = max(probabilities, key=probabilities.get)
            self.prediction.configure(text=f"Predicted {winner}")
            for name, probability in probabilities.items():
                bar, value = self.scores[name]
                bar.set(probability)
                value.configure(text=f"{probability:.1%}")
            self.after(70, self.show_analysis, self.executor.submit(self.analyze, image, winner), winner)

    # ------------------------------------------------------------------ shared helpers of the two test tabs
    def pick_folder(self, title, done):
        """Native folder dialog in its own process (same approach as the image picker); done(Path) on selection."""
        if sys.platform != "win32":
            selection = filedialog.askdirectory(parent=self, title=title)
            if selection:
                done(Path(selection))
            return
        if self.folder_process is not None:
            return
        script = WINDOWS_FOLDER_PICKER.replace("TITLE", title)
        try:
            self.folder_process = subprocess.Popen(
                ["powershell.exe", "-NoProfile", "-STA", "-Command", script], stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        except OSError as error:
            self.status.configure(text=f"Could not open the folder picker. {error}", text_color=WARNING)
            return
        self.after(70, self.finish_pick_folder, done)

    def finish_pick_folder(self, done):
        if self.folder_process.poll() is None:
            self.after(70, self.finish_pick_folder, done)
            return
        output, _ = self.folder_process.communicate()
        self.folder_process = None
        if output.strip():
            done(Path(output.decode("utf-8").strip()))

    def run_in_thread(self, work, handle):
        """Runs work(post) on a background thread; handle(kind, payload) is called on the Tk thread for every
        post((kind, payload)) message, then ("error", exception) if work failed, and finally ("done", None)."""
        messages = queue.Queue()

        def target():
            try:
                work(messages.put)
            except Exception as error:
                messages.put(("error", error))
            messages.put(("done", None))

        threading.Thread(target=target, daemon=True).start()
        self.after(100, self.poll_thread, messages, handle)

    def poll_thread(self, messages, handle):
        try:
            while True:
                kind, payload = messages.get_nowait()
                handle(kind, payload)
                if kind == "done":
                    return
        except queue.Empty:
            pass
        self.after(100, self.poll_thread, messages, handle)

    @staticmethod
    def device():
        import torch
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def thumbnail(path, size):
        """PIL thumbnail (made on the worker thread); CTkImage objects are created later on the Tk thread."""
        return ImageOps.contain(load_rgb(path), size)

    def show_tile(self, parent, image, caption):
        tile = ctk.CTkFrame(parent, fg_color="transparent")
        tile.pack(side="left", padx=(0, 10))
        if image is None:
            label(tile, "—", 13, MUTED, width=190, height=130).pack()
        else:
            ctk.CTkLabel(tile, text="", image=ctk.CTkImage(light_image=image, size=image.size)).pack()
        label(tile, caption, 12, MUTED).pack()

    # ------------------------------------------------------------------ tab: Pipeline test
    def build_pipeline_test(self, parent):
        self.pipe_input = self.pipe_output = None
        self.banner(parent, pady=(0, 2))
        bar = ctk.CTkFrame(parent, fg_color="transparent")
        bar.pack(fill="x", pady=(2, 6))
        button = dict(height=34, fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color="#0E2A21", font=("Segoe UI", 14, "bold"))
        self.pipe_input_button = ctk.CTkButton(bar, text="Input folder…", width=130, command=self.choose_pipeline_input, **button)
        self.pipe_input_button.pack(side="left")
        self.pipe_output_button = ctk.CTkButton(bar, text="Output folder…", width=130, command=self.choose_pipeline_output, **button)
        self.pipe_output_button.pack(side="left", padx=8)
        self.pipe_run_button = ctk.CTkButton(bar, text="Run pipeline", width=130, command=self.run_pipeline_test, state="disabled", **button)
        self.pipe_run_button.pack(side="left")
        self.pipe_paths = label(bar, "Choose a folder of images. a.txt, a_detection.png and a_segmentation.png are saved next to each image unless you choose an output folder.",
                                13, MUTED, wraplength=520, justify="left")
        self.pipe_paths.pack(side="left", padx=14)
        self.pipe_status = label(parent, "", 13, MUTED, wraplength=980, justify="left")
        self.pipe_status.pack(anchor="w")
        self.pipe_progress = ctk.CTkProgressBar(parent, progress_color=ACCENT, fg_color=LINE)
        self.pipe_progress.set(0)
        self.pipe_progress.pack(fill="x", pady=(2, 6))
        self.pipe_results = ctk.CTkScrollableFrame(parent, fg_color=SURFACE, border_color=LINE, border_width=1, corner_radius=14)
        self.pipe_results.pack(fill="both", expand=True)

    def choose_pipeline_input(self):
        self.pick_folder("Choose the folder with the images to test", self.set_pipeline_input)

    def set_pipeline_input(self, folder):
        self.pipe_input = folder
        self.update_pipeline_paths()

    def choose_pipeline_output(self):
        self.pick_folder("Choose the output folder", self.set_pipeline_output)

    def set_pipeline_output(self, folder):
        self.pipe_output = folder
        self.update_pipeline_paths()

    def update_pipeline_paths(self):
        self.pipe_paths.configure(text=f"Input: {self.pipe_input or '—'}\nOutput: {self.pipe_output or 'next to each image (default)'}")
        self.pipe_run_button.configure(state="normal" if self.pipe_input else "disabled")

    def run_pipeline_test(self):
        input_folder, output_folder = self.pipe_input, self.pipe_output
        for widget in self.pipe_results.winfo_children():
            widget.destroy()
        self.pipe_progress.set(0)
        self.pipe_status.configure(text="Starting…", text_color=MUTED)
        for button in (self.pipe_run_button, self.pipe_input_button, self.pipe_output_button):
            button.configure(state="disabled")

        def work(post):                                   # background thread: the same functions as the command line
            from cv_project import test_pipeline as pipeline
            files, _ = pipeline.find_images(input_folder)        # skips pictures written by earlier runs
            if not files:
                raise ValueError("No input images found in the folder.")
            if output_folder:
                output_folder.mkdir(parents=True, exist_ok=True)
            post(("status", "Loading models…"))
            pipeline.check_models(self.current_paths())      # clear message if a stage was not trained yet
            stages = self.get_stages()
            timer, stems, started = pipeline.Timer(), pipeline.output_stems(files, output_folder), perf_counter()
            saved_in = set()
            for number, path in enumerate(files, start=1):
                post(("status", f"Processing {number}/{len(files)}: {path.name}"))
                first, second, error, stem, notes = pipeline.run_one(path, stems[path], stages, timer, output_folder)
                saved_in.add(stem.parent)
                if notes:
                    post(("status", " · ".join(notes)))
                tiles = []
                for source, caption in ((path, "original"), (stem.with_name(stem.name + "_detection.png"), "detection"),
                                        (stem.with_name(stem.name + "_segmentation.png"), "segmentation")):
                    try:
                        tiles.append((self.thumbnail(source, (190, 130)) if source.is_file() else None, caption))
                    except (OSError, ValueError):
                        tiles.append((None, caption))
                post(("image", (number, len(files), path.name, first, second, error, tiles)))
            per_stage = " · ".join(f"{name[2:]} {1000 * sum(times) / len(times):.0f} ms" for name, times in sorted(timer.seconds.items()))
            post(("summary", f"{len(files)} images, {perf_counter() - started:.1f}s ({per_stage}) · saved in {', '.join(sorted(map(str, saved_in)))}"))

        def handle(kind, payload):
            if kind == "status":
                self.pipe_status.configure(text=payload, text_color=MUTED)
            elif kind == "image":
                number, total, name, first, second, error, tiles = payload
                self.pipe_progress.set(number / total)
                row = ctk.CTkFrame(self.pipe_results, fg_color=INSET, corner_radius=10)
                row.pack(fill="x", padx=6, pady=4)
                text = ctk.CTkFrame(row, fg_color="transparent", width=250)
                text.pack(side="left", fill="y", padx=10, pady=6)
                label(text, name, 14, ACCENT, "bold", wraplength=230, justify="left").pack(anchor="w")
                label(text, first, 15, WARNING if error else TEXT, "bold").pack(anchor="w")
                label(text, second, 13, WARNING if error else MUTED, wraplength=230, justify="left").pack(anchor="w")
                images = ctk.CTkFrame(row, fg_color="transparent")
                images.pack(side="left", pady=6)
                for image, caption in tiles:
                    self.show_tile(images, image, caption)
            elif kind == "summary":
                self.pipe_status.configure(text=f"Finished · {payload}", text_color=ACCENT)
                self.refresh_bird_banners()
            elif kind == "error":
                self.pipe_status.configure(text=f"Pipeline test stopped: {payload}", text_color=WARNING)
            elif kind == "done":
                for button in (self.pipe_input_button, self.pipe_output_button):
                    button.configure(state="normal")
                self.update_pipeline_paths()

        self.run_in_thread(work, handle)

    # ------------------------------------------------------------------ tab: Individual test
    def build_individual_test(self, parent):
        self.ind_folder = None
        self.ind_banner = self.banner(parent, pady=(0, 2))
        bar = ctk.CTkFrame(parent, fg_color="transparent")
        bar.pack(fill="x", pady=(2, 6))
        button = dict(height=34, fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color="#0E2A21", font=("Segoe UI", 14, "bold"))
        self.ind_folder_button = ctk.CTkButton(bar, text="Folder…", width=110, command=self.choose_individual_folder, **button)
        self.ind_folder_button.pack(side="left")
        self.ind_run_button = ctk.CTkButton(bar, text="Run", width=80, command=self.run_individual_comparison, state="disabled", **button)
        self.ind_run_button.pack(side="left", padx=8)
        self.ind_entries = {}
        self.ind_threshold_labels = []
        for slot in ("first", "second"):
            caption = label(bar, "Threshold", 13, MUTED)
            caption.pack(side="left", padx=(8, 3))
            entry = ctk.CTkEntry(bar, width=80, fg_color=INSET, border_color=LINE, text_color=TEXT, state="disabled")
            entry.pack(side="left")
            self.ind_entries[slot] = entry
            self.ind_threshold_labels.append(caption)
        self.ind_path = label(bar, "Folder with anchor.<ext> and candidate images named after their category.", 13, MUTED,
                              wraplength=330, justify="left")
        self.ind_path.pack(side="left", padx=12)
        self.ind_status = label(parent, "", 13, MUTED, wraplength=980, justify="left")
        self.ind_status.pack(anchor="w")
        self.ind_results = ctk.CTkScrollableFrame(parent, fg_color=SURFACE, border_color=LINE, border_width=1, corner_radius=14)
        self.ind_results.pack(fill="both", expand=True, pady=(4, 0))

    def choose_individual_folder(self):
        self.pick_folder("Choose the folder with anchor.* and the candidate images", self.load_individual_folder)

    def load_individual_folder(self, folder):
        self.ind_folder = folder
        self.individual_session = None
        self.ind_path.configure(text=str(folder))
        for widget in self.ind_results.winfo_children():
            widget.destroy()
        self.ind_run_button.configure(state="disabled")
        self.ind_folder_button.configure(state="disabled")
        self.ind_status.configure(text="Classifying the anchor and loading the models…", text_color=MUTED)

        def work(post):
            from cv_project import test_individual as individual
            session = individual.open_session(folder, self.current_paths(), self.device(), self.model_future.result())
            post(("session", session))
            post(("result", self.compare_in_thread(session, None)))

        self.run_in_thread(work, self.handle_individual)

    def run_individual_comparison(self):
        session = self.individual_session
        try:
            thresholds = {variant: float(entry.get()) for variant, entry in zip(session["variants"], self.ind_entries.values())}
        except ValueError:
            self.ind_status.configure(text="The thresholds must be numbers.", text_color=WARNING)
            return
        self.ind_run_button.configure(state="disabled")
        self.ind_folder_button.configure(state="disabled")
        self.ind_status.configure(text="Comparing…", text_color=MUTED)
        self.run_in_thread(lambda post: post(("result", self.compare_in_thread(session, thresholds))), self.handle_individual)

    def compare_in_thread(self, session, thresholds):
        from cv_project import test_individual as individual
        result = individual.compare(session, thresholds)
        self.ind_saved_to = individual.write_results(result, self.ind_folder)
        previews = {"anchor": self.thumbnail(session["anchor_path"], (230, 170))}
        for path in session["candidates"]:
            previews[individual.display_name(path)] = self.thumbnail(path, (110, 85))
        return result, previews

    def handle_individual(self, kind, payload):
        if kind == "session":
            self.individual_session = payload
            if payload["parent"] == "Bird":                  # the models and thresholds of THIS session's checkpoints
                self.ind_banner.configure(text=self.bird_banner_text({v: e for v, (e, _, _) in payload["variants"].items()}))
            else:
                self.ind_banner.configure(text=f"{payload['parent']} anchor: the breed models are used (the bird few-shot selection does not apply).")
            for caption, entry, (variant, calibrated) in zip(self.ind_threshold_labels, self.ind_entries.values(),
                                                              payload["thresholds"].items()):
                caption.configure(text=f"Threshold {VARIANT_TITLES.get((payload['parent'], variant), variant)[0]}")
                entry.configure(state="normal")
                entry.delete(0, "end")
                entry.insert(0, f"{calibrated:.6f}")           # defaults to the calibrated value
        elif kind == "result":
            self.show_individual_result(*payload)
        elif kind == "error":
            self.ind_status.configure(text=f"Individual test stopped: {payload}", text_color=WARNING)
        elif kind == "done":
            self.ind_folder_button.configure(state="normal")
            if self.individual_session is not None:
                self.ind_run_button.configure(state="normal")

    def show_individual_result(self, result, previews):
        parent = result["parent"]
        for widget in self.ind_results.winfo_children():
            widget.destroy()
        self.ind_status.configure(
            text=f"Anchor {result['anchor']} · Stage-1 parent class {parent} ({result['confidence']:.1%}) · "
                 f"saved to {self.ind_saved_to}", text_color=MUTED)
        top = ctk.CTkFrame(self.ind_results, fg_color="transparent")
        top.pack(fill="x", padx=8, pady=6)
        anchor = previews.pop("anchor")
        self.show_tile(top, anchor, "anchor")
        candidates = ctk.CTkFrame(top, fg_color="transparent")
        candidates.pack(side="left")
        for name, image in previews.items():
            self.show_tile(candidates, image, name)
        for variant, entry in result["variants"].items():
            card = ctk.CTkFrame(self.ind_results, fg_color=INSET, corner_radius=10)
            card.pack(fill="x", padx=8, pady=5)
            label(card, VARIANT_TITLES.get((parent, variant), variant), 16, ACCENT, "bold").pack(anchor="w", padx=13, pady=(6, 0))
            label(card, entry["description"] + (f"\nNote: {entry['note']}" if entry["note"] else ""), 12, MUTED,
                  wraplength=930, justify="left").pack(anchor="w", padx=13)
            if entry["message"]:
                label(card, entry["message"], 13, WARNING, wraplength=930, justify="left").pack(anchor="w", padx=13, pady=(0, 6))
                continue
            for rank, (name, score) in enumerate(entry["ranking"], start=1):
                label(card, f"{rank}.  {name}  ·  cosine similarity {score:.4f}", 14,
                      TEXT if rank > 1 else ACCENT).pack(anchor="w", padx=13)
            for name in entry["skipped"]:
                label(card, f"-   {name}  (could not be prepared for this variant)", 13, MUTED).pack(anchor="w", padx=13)
            answer = entry["answer"]
            label(card, f"Answer: {answer}   ({entry['detail']})", 15, WARNING if answer == "no match" else ACCENT,
                  "bold", wraplength=930, justify="left").pack(anchor="w", padx=13, pady=(4, 8))

    def close(self):
        if self.folder_process is not None:
            self.folder_process.terminate()
        if self.picker_process is not None:
            self.picker_process.terminate()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.destroy()


if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    AnimalRecognitionApp().mainloop()
