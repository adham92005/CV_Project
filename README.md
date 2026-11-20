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
.\.venv\Scripts\python.exe -m cv_project.segmentation
.\.venv\Scripts\python.exe -m cv_project.few_shot
```

The segmentation command initializes SegFormer-B0 from NVIDIA's pretrained ADE20K weights. To use the downloaded weights in this workspace, add `--pretrained .work/weights/segformer-b0`. The baseline freezes the encoder and trains the decoder for four pixel labels: Background, Bird, Cat, and Dog. Model selection uses mean intersection over union averaged across the four validation labels. The supplied annotations include eight all-background masks in training and one in validation.

The best CPU run used 128×128 inputs and reached **70.55% mean IoU** and **92.33% pixel accuracy** on 2,417 validation images at epoch 3. Per-class IoUs were 93.07% for background, 68.14% for bird, 54.25% for cat, and 66.75% for dog.

The recognition command reuses the frozen ConvNeXt-Tiny backbone from Part A and trains a separate embedding projection for each experiment. Five labeled support images form each class prototype. Each episode uses five query images per class.

| Experiment | Input | Episode size |
| --- | --- | --- |
| Bird species | Predicted Bird foreground | 5-way, 5-shot |
| Cat breeds | Original image and predicted Cat foreground in separate runs | 3-way, 5-shot |
| Dog breeds | Original image and predicted Dog foreground in separate runs | 5-way, 5-shot |

For segmented inputs, SegFormer determines which source RGB pixels to retain. The other pixels become black. The few-shot metrics separate **novel-subclass episodic accuracy** from **all-subclass accuracy**. Novel subclasses are held out from training the recognition projection, with support images drawn from the training split and query images drawn from validation. SegFormer is trained on parent-class masks from the training split, which can include images of those subclasses. All-subclass accuracy uses five saved support images per subclass and predicts against every subclass within the selected parent group.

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
```

| Path | Purpose |
| --- | --- |
| `artifacts/segformer_b0.pt` | Best SegFormer checkpoint |
| `artifacts/segmentation_validation.json` | Pixel accuracy, mean IoU, per-class IoU, and training history |
| `artifacts/segmentation_validation.log` | SegFormer training log |
| `artifacts/segmentation_examples.png` | Original images, ground-truth masks, predicted masks, and predicted foregrounds |
| `artifacts/convnext_few_shot.pt` | Trained projections and five-shot prototypes |
| `artifacts/few_shot_validation.json` | Novel-subclass episode metrics and all-subclass validation accuracy |
| `artifacts/few_shot_validation.log` | Few-shot embedding extraction and episode training log |
