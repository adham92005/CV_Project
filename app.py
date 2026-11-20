from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
from tkinter import Canvas, filedialog

import customtkinter as ctk
from PIL import Image, ImageOps

from cv_project.data import ARTIFACTS, CLASSES, DATASET, MANIFEST, SPLITS, load_rgb, read_json
from cv_project.segmentation_results import best_segmentation, segmentation_paths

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
FEW_SHOT_METRICS = ARTIFACTS / "few_shot_validation.json"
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
        self.segmentation_checkpoint, self.segmentation_metrics, self.segmentation_examples = best_segmentation()
        self.recognition_stages = None
        self.picker_process = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.protocol("WM_DELETE_WINDOW", self.close)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=30, pady=(17, 5))
        self.build_image_controls(header)
        label(header, "Animal recognition", 32, weight="bold").pack(anchor="w")
        label(header, "Classification, segmentation and few-shot recognition", 14, MUTED).pack(anchor="w")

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
        body.grid_columnconfigure((0, 1), weight=1, uniform="panels")
        body.grid_rowconfigure(0, weight=1)
        overview = ctk.CTkFrame(body, fg_color="transparent")
        overview.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.build_dataset(overview)
        self.build_validation(overview)
        self.build_prediction(body)
        self.build_segmentation(segmentation)
        self.build_few_shot(few_shot)
        self.status.configure(text="Loading saved model…")
        self.set_buttons("disabled")
        # Let CustomTkinter finish setting up the Windows window before importing PyTorch.
        self.after(250, self.start_model_loading)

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
        comparisons = [read_json(path) for variant in ("b0", "b1", "b2")
                       if (path := segmentation_paths(variant)[1]).is_file()]
        if len(comparisons) > 1:
            scores = "    ·    ".join(f"{run['model']} {run['best']['mean_iou']:.2%} mIoU" for run in comparisons)
            label(panel, scores, 13, MUTED).pack(anchor="w", padx=20)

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
        label(panel, "ConvNeXt-Tiny few-shot validation", 20, weight="bold").pack(anchor="w", padx=20, pady=(12, 0))
        updated_metrics = ARTIFACTS / "few_shot_validation_finetuned.json"
        runs = {}
        for path in (FEW_SHOT_METRICS, updated_metrics):
            if path.is_file():
                for row in read_json(path)["experiments"]:
                    runs[row["parent"], row["input"]] = row
        if runs:
            table = ctk.CTkFrame(panel, fg_color=INSET, corner_radius=10)
            table.pack(fill="x", padx=20, pady=(7, 10))
            table.grid_columnconfigure((0, 1, 2, 3), weight=1)
            headings = ("Input", "Episode", "Novel-subclass accuracy", "All-subclass accuracy")
            for column, title in enumerate(headings):
                label(table, title, 13, MUTED, "bold").grid(row=0, column=column, sticky="w", padx=12, pady=(5, 0))
            ordered = sorted(runs, key=lambda key: (CLASSES.index(key[0]), key[1]))
            for index, key in enumerate(ordered, start=1):
                row = runs[key]
                values = (f"{row['parent']} · {row['input']}", f"{row['ways']}-way, {row['shots']}-shot",
                          f"{row['novel_validation_accuracy']:.2%}", f"{row['all_subclass_validation_accuracy']:.2%}")
                for column, value in enumerate(values):
                    label(table, value, 14, ACCENT if column == 2 else TEXT).grid(
                        row=index, column=column, sticky="w", padx=12, pady=(0, 4)
                    )
        label(panel, "Subclass predictions", 19, weight="bold").pack(anchor="w", padx=20)
        self.shot_status = label(panel, "Choose an image to see its nearest species or breed matches.", 13, MUTED,
                                 wraplength=830, justify="left")
        self.shot_status.pack(anchor="w", padx=20)
        self.shot_predictions = ctk.CTkFrame(panel, fg_color="transparent")
        self.shot_predictions.pack(fill="x", padx=20, pady=(6, 12))

    def set_stage_status(self, text, color=MUTED):
        self.seg_status.configure(text=text, text_color=color)
        self.shot_status.configure(text=text, text_color=color)

    def analyze(self, image, parent):
        if self.recognition_stages is None:
            from cv_project.inference import RecognitionStages

            self.recognition_stages = RecognitionStages(self.model_future.result(), self.segmentation_checkpoint)
        return self.recognition_stages.analyze(image, parent)

    def show_analysis(self, future, parent):
        if not future.done():
            self.after(70, self.show_analysis, future, parent)
            return
        self.set_buttons("normal")
        try:
            mask, foreground, rankings = future.result()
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
                source = self.recognition_stages.recognizer.source_for(parent, variant)
                title += f" · {source.segmenter.name}"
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

    def close(self):
        if self.picker_process is not None:
            self.picker_process.terminate()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.destroy()


if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    AnimalRecognitionApp().mainloop()
