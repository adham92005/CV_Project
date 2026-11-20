from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
from tkinter import Canvas, filedialog

import customtkinter as ctk
from PIL import Image, ImageOps

from cv_project.data import ARTIFACTS, CLASSES, DATASET, MANIFEST, SPLITS, load_rgb, read_json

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
        self.title("Animal Recognition | Part A")
        self.geometry("1100x790")
        self.minsize(980, 760)
        self.manifest = read_json(MANIFEST) if MANIFEST.exists() else None
        self.metrics = read_json(METRICS) if METRICS.exists() else None
        self.picker_process = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.protocol("WM_DELETE_WINDOW", self.close)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=30, pady=(21, 13))
        label(header, "COMPUTER VISION  /  PART A", 12, ACCENT, "bold").pack(anchor="w")
        label(header, "Animal recognition", 35, weight="bold").pack(anchor="w")
        label(header, "Bird, Cat and Dog classification with ConvNeXt-Tiny", 14, MUTED).pack(anchor="w")

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=30, pady=(0, 26))
        body.grid_columnconfigure((0, 1), weight=1, uniform="panels")
        body.grid_rowconfigure(0, weight=1)
        overview = ctk.CTkFrame(body, fg_color="transparent")
        overview.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.build_dataset(overview)
        self.build_validation(overview)
        self.build_prediction(body)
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

    def build_prediction(self, parent):
        panel = self.panel(parent)
        panel.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        label(panel, "Classify an image", 20, weight="bold").pack(anchor="w", padx=19, pady=(11, 0))
        label(panel, "Upload an image or try a validation example.", 13, MUTED).pack(anchor="w", padx=19)

        buttons = ctk.CTkFrame(panel, fg_color="transparent")
        buttons.pack(fill="x", padx=19, pady=(9, 10))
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
                if name in samples:
                    button = ctk.CTkButton(
                        buttons, text=name, width=48, height=32, fg_color=INSET,
                        border_width=1, border_color=LINE, text_color=TEXT, hover_color=LINE,
                        command=lambda sample=samples[name]: self.classify(DATASET / sample["path"], sample["label"]),
                    )
                    button.pack(side="left", padx=(7, 0))
                    self.sample_buttons.append(button)
        self.preview = label(panel, "Image preview", 14, MUTED, fg_color=INSET, corner_radius=10, height=275)
        self.preview.pack(fill="x", padx=19)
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
            image = ImageOps.contain(load_rgb(path), (375, 262))
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            self.status.configure(text=f"Image could not be opened. {error}", text_color=WARNING)
            return
        self.preview.configure(image=ctk.CTkImage(light_image=image, size=image.size), text="")
        self.filename.configure(text=path.name + (f" · Actual {actual}" if actual else ""))
        self.prediction.configure(text="Classifying…", text_color=ACCENT)
        self.status.configure(text="" if self.model_future.done() else "Loading saved model…", text_color=MUTED)
        for bar, value in self.scores.values():
            bar.set(0)
            value.configure(text="—")
        self.set_buttons("disabled")
        future = self.executor.submit(self.predict, path)
        self.after(70, self.show_prediction, future)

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
            self.status.configure(text="Saved model unavailable. Run python -m cv_project.train once.", text_color=WARNING)
        elif error is not None:
            self.status.configure(text=f"Could not load the saved model. {error}", text_color=WARNING)
        else:
            self.status.configure(text="")

    def predict(self, path):
        return self.model_future.result().predict(path)

    def show_prediction(self, future):
        if not future.done():
            self.after(70, self.show_prediction, future)
            return
        self.set_buttons("normal")
        try:
            probabilities = future.result()
        except FileNotFoundError:
            self.prediction.configure(text="Model unavailable", text_color=WARNING)
            self.status.configure(text="Run python -m cv_project.train to create a checkpoint.", text_color=WARNING)
        except Exception as error:
            self.prediction.configure(text="Classification failed", text_color=WARNING)
            self.status.configure(text=str(error), text_color=WARNING)
        else:
            winner = max(probabilities, key=probabilities.get)
            self.prediction.configure(text=f"Predicted {winner}")
            for name, probability in probabilities.items():
                bar, value = self.scores[name]
                bar.set(probability)
                value.configure(text=f"{probability:.1%}")

    def close(self):
        if self.picker_process is not None:
            self.picker_process.terminate()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.destroy()


if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    AnimalRecognitionApp().mainloop()
