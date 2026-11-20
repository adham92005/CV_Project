# Fine-grained animal recognition

Part A classifies an original image into one of three parent classes: **Bird**, **Cat**, or **Dog**. The desktop GUI displays the data split, validation accuracy, confusion matrix, and per-epoch accuracy. You can choose an image from your computer or try one of the labeled validation examples.

## Open the GUI

From the project directory on Windows, use the local environment prepared for this workspace.

```powershell
.\.venv\Scripts\python.exe app.py
```

To set up dependencies on Windows, run this from the project directory. The script creates `.venv` when needed and reuses it on later runs. Pip keeps installed packages that already satisfy the requirements.

```powershell
.\setup.ps1
```

If you already have the environment and want to run pip directly, use `.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt`. The `-r` flag tells pip to read the package list from the file.

The GUI loads and initializes `artifacts/convnext_tiny.pt` in the background when it starts. This is inference setup. Training runs only when you explicitly run the training command below, which you need once if the checkpoint is missing or whenever you want to retrain.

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
