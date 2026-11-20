# Fine-grained animal recognition

Choose an image in the desktop GUI to run all three trained stages. **Classification** shows the parent class, **Segmentation** shows the SegFormer mask and retained foreground, and **Few-shot** shows the closest species or breed matches. Each tab also shows its validation results. The Bird, Cat, and Dog example buttons appear when the local dataset contains the corresponding validation images.

## Open the GUI

From the project directory on Windows, launch the app with your virtual environment.

```powershell
.\.venv\Scripts\python.exe app.py
```

On Windows, create `.venv` once from the project directory if it does not already exist.

```powershell
python -m venv .venv
```

Install the dependencies in that environment. You can rerun this command to reuse packages that already satisfy the requirements.

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

The repository includes all three saved models in `artifacts/bundled/`. A fresh clone can run inference after installing the dependencies. The app loads the weights from disk, and you can choose a local image without the training dataset. Training commands save new checkpoints under `artifacts/`, which take precedence over the bundled versions.

The SegFormer checkpoint uses NVIDIA's pretrained SegFormer-B0 weights and is distributed for non-commercial research and evaluation under the included [NVIDIA license](artifacts/bundled/LICENSE-SegFormer.txt). The ConvNeXt checkpoint includes the TorchVision backbone and is stored with lossless compression. See the included [TorchVision license](artifacts/bundled/LICENSE-TorchVision.txt).

## Reproduce Part A

```powershell
.\.venv\Scripts\python.exe -m cv_project.data
.\.venv\Scripts\python.exe -m cv_project.train --image-size 128
```

The first training run downloads the official ImageNet-1K weights for ConvNeXt-Tiny. In this workspace, you can use the already downloaded file by adding `--weights-file .work/weights/convnext_tiny-983f1562.pth`. Training selects CUDA when the installed PyTorch build can use it and otherwise uses the CPU.

The dataset scan decodes images and checks for byte-identical copies before splitting. It uses images under `Birds/images`, `Cats/images`, and `Dogs/images`. Seed 42 makes the split reproducible, with stratification by subclass for this dataset. The pipeline reserves 30% for testing, then splits the other 70% into 80% training and 20% validation.

| Split | Bird | Cat | Dog | Total | Share of usable images |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 6,406 | 960 | 2,301 | 9,667 | 56% |
| Validation | 1,593 | 240 | 584 | 2,417 | 14% |
| Held-out test | 3,431 | 514 | 1,234 | 5,179 | 30% |

Preprocessing corrects EXIF orientation, converts to RGB, resizes with aspect ratio preserved, center-crops, and applies ImageNet normalization. The run uses 128×128 inputs and trains a three-class linear head for 12 epochs on a frozen ConvNeXt-Tiny backbone. The highest validation accuracy selects the checkpoint, with validation loss breaking ties. The training and checkpoint selection code uses the training and validation splits.

## Recorded validation result

The best checkpoint reached **99.92% top-1 validation accuracy** (2,415 of 2,417 correct) at epoch 5. The run took 164.2 seconds on the CPU. The test set remains held out.

| Actual class | Predicted Bird | Predicted Cat | Predicted Dog |
| --- | ---: | ---: | ---: |
| Bird | 1,593 | 0 | 0 |
| Cat | 0 | 238 | 2 |
| Dog | 0 | 0 | 584 |

## Project structure

| Path | Purpose |
| --- | --- |
| `app.py` | Desktop GUI and image upload |
| `cv_project/data.py` | Dataset checks and reproducible splits |
| `cv_project/classifier.py` | Preprocessing, model construction, and inference |
| `cv_project/train.py` | ConvNeXt training and validation |
| `artifacts/splits.json` | Split assignments, class counts, and exclusion details |
| `artifacts/validation.json` | Metrics, confusion matrix, and validation examples |
| `artifacts/validation.log` | Training progress and epoch results |
| `artifacts/validation_gui.png` | Screenshot of the GUI displaying a validation prediction |
| `artifacts/convnext_tiny.pt` | Best validation checkpoint |

## SegFormer segmentation and ConvNeXt few-shot recognition

To retrain these stages, install the current requirements and place the dataset in `CVDatasetFall26/`. The training commands use the seed-42 split manifest and the Part A ConvNeXt-Tiny checkpoint. The 30% test split stays held out.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m cv_project.segmentation --variant b2 --size 160 --epochs 1 --fine-tune-last-stage
.\.venv\Scripts\python.exe -m cv_project.few_shot
```

The updated segmentation command initializes SegFormer-B2 from NVIDIA's pretrained ADE20K weights. To use the downloaded weights in this workspace, add `--pretrained .work/weights/segformer-b2`. This experiment trains the decoder and the last encoder stage with cross-entropy (0.05 label smoothing) plus foreground Dice loss, weighted equally. The training transforms are paired horizontal flips and mild RGB color jitter. Aspect-ratio-preserving resize and padding keep the full image in view. Padding is excluded from both losses.

Both runs scored the same 2,417 validation images on the same unpadded 128×128 target grid. The B2 run used 160×160 inputs and trained for one epoch on all 9,667 training images.

| Validation metric | B0 baseline | B2 experiment |
| --- | ---: | ---: |
| Mean IoU | 70.55% | **85.43%** |
| Pixel accuracy | 92.33% | **96.01%** |
| Background IoU | 93.07% | 95.49% |
| Bird IoU | 68.14% | 81.35% |
| Cat IoU | 54.25% | 79.51% |
| Dog IoU | 66.75% | 85.38% |

The GUI selects the available checkpoint with the highest mean IoU. The published segmented few-shot checkpoints still use B0 foregrounds, matching their training inputs.

The recognition command initializes ConvNeXt-Tiny from Part A and fine-tunes its final stage for each experiment. The default learning rates are `2e-5` for the upper backbone and `7.5e-4` for the projection MLP. The projection produces 256-dimensional unit vectors, and episodic training uses cosine logits scaled by 18. Five labeled support images form each class prototype, and each episode uses five query images per class. Use `--unfreeze-stages 2` to tune a second stage or `--train-episodes 1200` to run more episodes.

| Experiment | Input | Episode size |
| --- | --- | --- |
| Bird species | Bird detector crop | 5-way, 5-shot |
| Bird species | Predicted Bird foreground | 5-way, 5-shot |
| Cat breeds | Original image and predicted Cat foreground in separate runs | 3-way, 5-shot |
| Dog breeds | Original image and predicted Dog foreground in separate runs | 5-way, 5-shot |

For detected inputs, the default is TorchVision's COCO-pretrained SSDLite detector. It takes the highest-scoring bird box and adds 10% padding on each side where space permits. Use `--detector-weights` with a local COCO-format SSDLite state dict or a custom SSDLite bundle with `model` and `classes` keys, such as classes `["Background", "Bird"]`. Adjust the minimum score with `--bird-score`. For segmented inputs, the selected SegFormer checkpoint determines which RGB pixels to retain, with the remainder set to black. Training, validation, and inference share this input preparation. Coverage and missed crops or masks are recorded in the metrics.

The few-shot metrics separate **novel-subclass episodic accuracy** from **all-subclass accuracy**. Novel subclasses are held out from training the recognition encoder and projection. Episode support images come from the training split and queries come from validation. SegFormer is trained on parent-class masks from the training split, which can include images of those subclasses. All-subclass accuracy uses five saved support images per subclass and evaluates the available subclasses within the selected parent group.

The table below records the earlier bundled linear-head run.

| Experiment | Novel-subclass validation | All-subclass validation |
| --- | ---: | ---: |
| Bird, segmented | 82.88% | 35.59% across 195 species |
| Cat, original | 92.93% | 77.50% across 9 breeds |
| Cat, segmented | 84.93% | 62.50% across 9 breeds |
| Dog, original | 96.72% | 90.41% across 21 breeds |
| Dog, segmented | 86.78% | 79.97% across 21 breeds |

To use the saved models on one image, supply the image path. The segmentation command saves a color-coded PNG with pixel IDs 0–3. The recognition command takes the parent class and prints the top subclass matches.

```powershell
.\.venv\Scripts\python.exe -m cv_project.segmentation --image .\sample.jpg
.\.venv\Scripts\python.exe -m cv_project.few_shot --image .\sample.jpg --parent Bird --variant segmented
.\.venv\Scripts\python.exe -m cv_project.few_shot --image .\sample.jpg --parent Bird --variant detected
```

The detected command requires a checkpoint trained for `Bird/detected`. By default, full training writes `artifacts/convnext_few_shot_finetuned.pt` and `artifacts/few_shot_validation_finetuned.json`. The CLI and GUI load that checkpoint when available and use the bundled models for any missing variants. Use `--experiment Bird/detected` with explicit output paths to run an individual experiment.

Both updated bird variants trained for 600 episodes and use `--nearest-support-weight 0.5`. This gives equal weight to the class prototype and the closest of its five labeled examples. Across 195 species, the detected variant reached 50.03% top-1 accuracy on 1,563 validation images with a detected bird. The B2-segmented variant reached 35.05% on 1,589 validation images with a bird mask. The GUI displays the two rankings separately. The detector weights are saved locally as `artifacts/bird_detector_ssdlite.pt`.

| Path | Purpose |
| --- | --- |
| `artifacts/segformer_b0.pt` | Original SegFormer-B0 checkpoint |
| `artifacts/segformer_b2.pt` | SegFormer-B2 checkpoint produced by the updated training command |
| `artifacts/segmentation_validation.json` | Pixel accuracy, mean IoU, per-class IoU, and training history |
| `artifacts/segmentation_validation.log` | SegFormer training log |
| `artifacts/segmentation_examples.png` | Original images, ground-truth masks, predicted masks, and predicted foregrounds |
| `artifacts/segmentation_validation_b2.json` and `artifacts/segmentation_examples_b2.png` | B2 validation metrics and examples |
| `artifacts/convnext_few_shot.pt` | Trained projections and five-shot prototypes |
| `artifacts/convnext_few_shot_finetuned.pt` | Fine-tuned encoder stages, MLP projections, and five-shot prototypes |
| `artifacts/few_shot_validation_finetuned.json` | Updated experiment settings, validation metrics, and input coverage |
| `artifacts/few_shot_validation.json` | Novel-subclass episode metrics and all-subclass validation accuracy |
| `artifacts/few_shot_validation.log` | Few-shot embedding extraction and episode training log |
