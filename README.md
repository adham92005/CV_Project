# Fine-grained animal recognition

Pipeline: (1) parent classifier Bird / Cat / Dog, (2) SegFormer-B2 segmentation (background, bird, cat, dog), (3) YOLOv8 bird detector, (4) bird species recognition with a one/few-shot embedding model, trained twice (A: detected crop, B: segmented bird on black), (5) cat/dog breed classifier, trained twice (A: original image, B: segmented animal on black). The two REQUIRED bird few-shot models are trained **from scratch** (random initialisation, no pretrained weights); every other model is fine-tuned from the pretrained weights named in its metrics JSON and log. The original ImageNet-pretrained, fine-tuned bird few-shot models are kept as an EXTRA experiment: the test scripts never use them, and the GUI uses them only when you pick them in the selector at the top of the window. The desktop GUI (`app.py`) runs the stages on one image and shows their validation results.

## Setup (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The dataset goes in `CVDatasetFall26/` (`Birds`, `Cats`, `Dogs`, each with `images/` and `masks/`; birds also `bboxes/`).

## Frozen splits

`artifacts/splits.json` (seed 42, 56 / 14 / 30 % train / validation / test) is final. Its SHA-256 is in `artifacts/splits.sha256` and every script checks it at start-up and aborts if the file changed. Never run `python -m cv_project.data prepare` again. The test split is only read by the separate `--evaluate-test` commands; it is never used for training, tuning, early stopping or thresholds.

## Run order

Every training command logs each epoch to the console and to a `.log` file next to its `.json` metrics (which also hold training time and inference time). Run them one at a time (they share one GPU); everything also runs on CPU, only slowly.

```powershell
.\.venv\Scripts\python.exe -m cv_project.data fingerprint
.\.venv\Scripts\python.exe -m cv_project.data_summary
```

1. Parent classifier, then its test numbers

```powershell
.\.venv\Scripts\python.exe -m cv_project.train
.\.venv\Scripts\python.exe -m cv_project.train --evaluate-test
```

2. Segmentation (SegFormer-B2)

```powershell
.\.venv\Scripts\python.exe -m cv_project.segmentation
.\.venv\Scripts\python.exe -m cv_project.segmentation --evaluate-test
```

3. Bird detector (use `--model yolov8n.pt` if `yolov8s.pt` does not fit in memory)

```powershell
.\.venv\Scripts\python.exe -m cv_project.detection_train
.\.venv\Scripts\python.exe -m cv_project.detection_train --evaluate-test
```

4. Bird species, variants A (`detected`, needs the detector) and B (`segmented`, needs the segmenter)

```powershell
.\.venv\Scripts\python.exe -m cv_project.few_shot --variant detected --sanity   # few-minute check first: loss must drop below the margin (writes to artifacts\sanity_check)
.\.venv\Scripts\python.exe -m cv_project.few_shot --variant detected                    # REQUIRED, from scratch (default --init scratch)
.\.venv\Scripts\python.exe -m cv_project.few_shot --variant segmented
.\.venv\Scripts\python.exe -m cv_project.few_shot --variant detected --evaluate-test
.\.venv\Scripts\python.exe -m cv_project.few_shot --variant segmented --evaluate-test
# EXTRA experiment (ImageNet-pretrained + fine-tuned; existing files are protected, --force would overwrite them):
.\.venv\Scripts\python.exe -m cv_project.few_shot --variant detected --init finetuned --evaluate-test
.\.venv\Scripts\python.exe -m cv_project.few_shot --variant segmented --init finetuned --evaluate-test
.\.venv\Scripts\python.exe report\compare_bird_models.py                                # scratch vs fine-tuned comparison table (JSON + markdown)
```

5. Cat/dog breeds, variants A (`original`) and B (`segmented`, needs the segmenter)

```powershell
.\.venv\Scripts\python.exe -m cv_project.breed --variant original
.\.venv\Scripts\python.exe -m cv_project.breed --variant segmented
.\.venv\Scripts\python.exe -m cv_project.breed --variant original --evaluate-test
.\.venv\Scripts\python.exe -m cv_project.breed --variant segmented --evaluate-test
```

6. Table of all results and training times

```powershell
.\.venv\Scripts\python.exe -m cv_project.summary
```

7. Try the whole system

```powershell
.\.venv\Scripts\python.exe -m cv_project.test_pipeline --input .\some_images
.\.venv\Scripts\python.exe -m cv_project.test_individual --folder .\unseen_case
.\.venv\Scripts\python.exe app.py
```

Each training script has its hyperparameters in a `CONFIG` block at the top. `--epochs`, `--limit` (tiny smoke test) and similar flags are listed by `--help`.

## What the test scripts do

- `test_pipeline` (`--input` is a folder, not searched recursively, or a single image): per image `a.txt` (line 1 parent class; line 2 `detected: <species>, segmented: <species>` for birds or `original: <breed>, segmented: <breed>` for cats/dogs, or a clear message when no bird / no mask pixels are found), `a_detection.png` (birds) and `a_segmentation.png`. The files are written **next to each source image** (`C:\x\a.jpg` gives `C:\x\a.txt`); `--output <folder>` writes them there instead. Pictures the script wrote (names ending in `_detection` or `_segmentation`) are never used as input, so a second run only processes the originals; originals are never modified, and an existing `a.txt` is replaced (the log says so). If an image's folder is not writable, the files go to `--output` or else to `.\pipeline_output` and the log says where. Models load once; a failing image gets an error note in its `a.txt` and the run continues. A per-stage timing summary is printed at the end.
- `test_individual`: the folder holds `anchor.<ext>` plus candidate images named after their category (`Atlantic_Puffin.jpg`). Stage 1 gives the anchor's parent class, then the embedding models (bird A/B, or breed A/B) rank the candidates by cosine similarity. The best candidate is the answer, or `no match` below the threshold. `result.txt` and `rankings.txt` are written into the `--folder` itself, next to the anchor (or into `--output` if given; if the folder is not writable, into `.\individual_output`).

Example folder for `test_individual` (`--threshold 0.6` overrides the calibrated value):

```
unseen_case\anchor.jpg   unseen_case\Atlantic_Puffin.jpg   unseen_case\Common_Tern.jpg   unseen_case\Razorbill.jpg
```

The selector at the top of the GUI chooses the bird few-shot model for the **Few-shot**, **Pipeline test** and **Individual test** tabs: *From scratch (required)* is the default, *Pretrained + fine-tuned (extra experiment)* is the extra one. Each of those tabs names the checkpoint file, its initialisation and architecture; switching reloads only the two bird recognisers in the background (segmenter, detector and classifier stay loaded) and the Individual test uses the calibrated threshold stored in the chosen checkpoint. The command-line scripts ignore the selector and always load the scratch models.

Both scripts are also tabs of the GUI (**Pipeline test** and **Individual test**). They call the same functions (`run_one` / `open_session` + `compare`) on a background thread and save the same files. In the Individual tab the threshold boxes (one per variant) start at the calibrated values; editing them overrides only for that run.

### Thresholds for `test_individual`

The thresholds are calibrated during training (not hard-coded), stored in each checkpoint and in its metrics JSON, and `--threshold` only overrides them. For birds the threshold is calibrated on same-species versus different-species pairs of NOVEL validation species, so it reflects unseen categories. For cats and dogs it is calibrated on validation pairs of the breeds the model was trained on, so it is optimistic for truly unseen breeds. Treat the cat/dog `no match` decision with that in mind.

## Inputs of each stage

All pixel handling lives in `cv_project/preprocessing.py`, shared by training and inference (tested in `tests/test_preprocessing.py`). Images are EXIF-rotated and converted to RGB. The classifier uses resize + center crop; segmentation uses a letterbox; the detector gets the full image; the few-shot and breed models pad to a square with black and never center-crop. Class imbalance is handled with a weighted sampler (counts before and after are in the metrics JSON). `artifacts/data_summary.json` and `artifacts/data_preparation_samples.png` document the dataset, exclusions and EXIF handling.

## Expected artifacts (in `artifacts/`)

| Stage | Files |
| --- | --- |
| Splits | `splits.json`, `splits.sha256`, `data_summary.json`, `data_preparation_samples.png` |
| 1 Classifier | `convnext_tiny.pt`, `validation.json`, `validation.log`, `validation_examples.png`, `validation_test.json` |
| 2 Segmentation | `segformer_b2.pt`, `segmentation_validation_b2.json/.log`, `segmentation_examples_b2.png`, `segmentation_validation_b2_test.json` |
| 3 Detector | `yolo_bird.pt`, `yolo_bird_validation.json/.log`, `yolo_bird_results.csv/.png`, `yolo_bird_examples.png`, `yolo_bird_validation_test.json` |
| 4 Birds (required, from scratch) | `fewshot_subclass_split.json`, `bird_fewshot_scratch_{detected,segmented}.pt/.json/.log`, `..._test.json`, `..._curves.png`, `..._examples.png` |
| 4 Birds (extra, fine-tuned) | `bird_fewshot_{detected,segmented}.pt/.json/.log`, `..._test.json` |
| 5 Breeds | `breed_{original,segmented}.pt/.json/.log`, `breed_*_examples.png`, `breed_*_test.json` |

The `*.pt` files are not tracked by git. Caches (`artifacts/fewshot_cache/`, `artifacts/breed_cache/`, `artifacts/yolo_data/`) are rebuilt automatically by the commands that need them and can be deleted at any time; `artifacts/yolo_runs/` is the raw ultralytics output of the detector run (the report files are copied to `artifacts/`). `.work/yolo/` holds ultralytics' settings and the downloaded `yolov8s.pt`. The GUI and the test scripts read models from `artifacts/` only.

### Bird few-shot from scratch: recipe and what failed first

The first from-scratch attempt (ConvNeXt-Tiny, batch-hard triplet loss, margin 0.3, lr 5e-4, 224 px, fp16 embeddings) **collapsed**: the triplet loss sat at exactly the margin with 100% violating triplets from epoch 2, every cosine similarity was 1.0, the calibrated threshold was 0.99999 and novel 5-way accuracy stayed near chance (22-40%). The files are kept as evidence in `artifacts/failed_runs/convnext_batchhard_triplet/`. Batch-hard mining without a pretrained network is known to collapse to a single point (all distances 0 gives loss = margin).

The current required recipe (`SCRATCH_CONFIG` in `cv_project/few_shot.py`) is still fully random-initialised, no pretrained weights:

| | required scratch models | extra fine-tuned models |
|---|---|---|
| backbone | ResNet-18 (BatchNorm), random init, 256-d L2-normalised head | ConvNeXt-Tiny, ImageNet-pretrained, fine-tuned |
| input | 160 px, strong augmentation (wide crops, rotation, colour jitter, random erasing) | 224 px, mild augmentation |
| loss | batch-all triplet (margin 0.2) + cosine-softmax classification over the 156 base species (head dropped at inference), losses in float32 | batch-hard triplet (margin 0.3) |
| batch / schedule | 16 species x 4 images, AdamW lr 5e-4, 3 warm-up epochs, grad clip 5, 40 epochs | 8 x 4, lr 1e-4 / 1e-3, 1 warm-up epoch, 25 epochs |
| same in both | species split (156 base / 39 novel), 5-way episodes, 1000 final episodes, supports from the train split, epoch chosen by validation novel 5-way 5-shot, same threshold calibration, same test protocol | |

Safeguards: every epoch logs the mean pairwise cosine and the embedding standard deviation; training aborts (exit code 2, nothing saved) if the loss equals the margin with 100% violating triplets, or the mean pairwise cosine is >= 0.99, for 3 consecutive epochs after warm-up. A calibrated threshold >= 0.999 prints a warning at training, test evaluation and checkpoint loading. `--sanity` trains on 20 base species and checks that the loss falls clearly below the margin, the violating fraction falls, the embedding is not collapsed and novel 1-shot is clearly above chance.

## Licences

SegFormer-B2 weights come from NVIDIA (`nvidia/segformer-b2-finetuned-ade-512-512`, non-commercial research use, see `licenses/LICENSE-SegFormer.txt`). ConvNeXt-Tiny weights come from TorchVision (ImageNet-1K, see `licenses/LICENSE-TorchVision.txt`), YOLOv8 from Ultralytics (AGPL-3.0).

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_preprocessing tests.test_detection tests.test_few_shot tests.test_breed tests.test_pipeline tests.test_individual
```
