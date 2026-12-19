| input | initialisation | epochs | training | validation 1-shot / 5-shot | test 1-shot / 5-shot | test all-species top-1 |
|---|---|---|---|---|---|---|
| detected | scratch | 40 (best 35) | 14.2 min | 72.9% / 85.3% | 70.2% / 83.1% | 32.4% |
| detected | finetuned | 25 (best 16) | 43.4 min | 93.0% / 97.1% | 91.2% / 95.7% | 77.5% |
| segmented | scratch | 40 (best 31) | 7.7 min | 78.5% / 89.2% | 75.9% / 86.9% | 44.1% |
| segmented | finetuned | 25 (best 4) | 42.0 min | 92.5% / 97.1% | 90.3% / 94.9% | 71.5% |

What is the same for every row: the species split (artifacts/fewshot_subclass_split.json: 156 base / 39 novel species), the prepared inputs (detector crop or segmented bird), 5-way episodes with 5 queries per class, 1000 final episodes with the same seeds, supports from the train split, the checkpoint rule (best validation novel 5-way 5-shot over 200 episodes) and the threshold method.

What is DIFFERENT between the required scratch models and the extra fine-tuned models (all of it, not only the initialisation):

| | scratch (required) | fine-tuned (extra) |
|---|---|---|
| initialisation | random, no pretrained weights | ImageNet-1K pretrained ConvNeXt-Tiny, fine-tuned |
| architecture | ResNet-18 (BatchNorm) + 256-d head | ConvNeXt-Tiny (LayerNorm) + 256-d head |
| input size | 160 px | 224 px |
| augmentation | strong: wide crops, rotation, colour jitter, random erasing | mild: crop, flip, colour jitter |
| loss | batch-all triplet (margin 0.2) + cosine-softmax classification over the 156 base species | batch-hard triplet (margin 0.3) only |
| batch (species x images) | 16 x 4 | 8 x 4 |
| epochs / warm-up | 40 / 3 | 25 / 1 |
| learning rate / clipping | 5e-4 for all weights, gradient clip 5 | 1e-4 backbone, 1e-3 head, no clipping |

**Consequence:** the accuracy gap between the two groups cannot be attributed to initialisation alone; architecture, input size, losses, mining, schedule and augmentation all differ. No ablation that changes only the initialisation was run. Each row is one training run with one seed.
