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

## SegFormer segmentation and ViT-B/14 few-shot recognition

To build these stages, install the current requirements and place the dataset in `CVDatasetFall26/`. The training commands use the seed-42 split manifest; the 30% test split stays held out.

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

The GUI selects the available checkpoint with the highest mean IoU. A ViT few-shot checkpoint records the SegFormer checkpoint used to create its segmented inputs, so training and inference stay aligned.

The recognition command downloads the official `facebook/dinov2-base` DINOv2 **ViT-B/14** weights on its first run, then uses its 768-dimensional normalized CLS embeddings. For each subclass, five labeled training images form a unit-normalized prototype. Classification is cosine similarity to those prototypes: there is no ConvNeXt encoder, learned projection head, or episodic backbone training in the few-shot stage. Use `--episodes 400` to increase the number of held-out novel-subclass validation episodes.

| Experiment | Input | Episode size |
| --- | --- | --- |
| Bird species | Bird detector crop | 5-way, 5-shot |
| Bird species | Predicted Bird foreground | 5-way, 5-shot |
| Cat breeds | Original image and predicted Cat foreground in separate runs | 3-way, 5-shot |
| Dog breeds | Original image and predicted Dog foreground in separate runs | 5-way, 5-shot |

For detected inputs, the default is TorchVision's COCO-pretrained SSDLite detector. It takes the highest-scoring bird box and adds 10% padding on each side where space permits. Use `--detector-weights` with a local COCO-format SSDLite state dict or a custom SSDLite bundle with `model` and `classes` keys, such as classes `["Background", "Bird"]`. Adjust the minimum score with `--bird-score`. For segmented inputs, the selected SegFormer checkpoint determines which RGB pixels to retain, with the remainder set to black. Training, validation, and inference share this input preparation. Coverage and missed crops or masks are recorded in the metrics.

The few-shot metrics separate **novel-subclass episodic accuracy** from **all-subclass accuracy**. Novel subclasses are held out from prototype selection; episode support images come from the training split and queries come from validation. All-subclass accuracy uses five saved support images per subclass and evaluates the available subclasses within the selected parent group.

To use the saved models on one image, supply the image path. The segmentation command saves a color-coded PNG with pixel IDs 0–3. The recognition command takes the parent class and prints the top subclass matches.

```powershell
.\.venv\Scripts\python.exe -m cv_project.segmentation --image .\sample.jpg
.\.venv\Scripts\python.exe -m cv_project.few_shot --image .\sample.jpg --parent Bird --variant segmented
.\.venv\Scripts\python.exe -m cv_project.few_shot --image .\sample.jpg --parent Bird --variant detected
```

The detected command requires a checkpoint containing `Bird/detected`. By default, full training writes `artifacts/vit_b14_few_shot.pt` and `artifacts/vit_b14_few_shot_validation.json`. The GUI reads the same metrics file and shows only the variants present in the checkpoint. Use `--experiment Bird/detected` with explicit output paths to build an individual variant. The detector weights are cached locally on first use.

| Path | Purpose |
| --- | --- |
| `artifacts/segformer_b0.pt` | Original SegFormer-B0 checkpoint |
| `artifacts/segformer_b2.pt` | SegFormer-B2 checkpoint produced by the updated training command |
| `artifacts/segmentation_validation.json` | Pixel accuracy, mean IoU, per-class IoU, and training history |
| `artifacts/segmentation_validation.log` | SegFormer training log |
| `artifacts/segmentation_examples.png` | Original images, ground-truth masks, predicted masks, and predicted foregrounds |
| `artifacts/segmentation_validation_b2.json` and `artifacts/segmentation_examples_b2.png` | B2 validation metrics and examples |
| `artifacts/vit_b14_few_shot.pt` | ViT-B/14 five-shot prototypes |
| `artifacts/vit_b14_few_shot_validation.json` | ViT-B/14 validation metrics and input coverage |
| `artifacts/vit_b14_few_shot_validation.log` | ViT-B/14 feature extraction and validation log |
