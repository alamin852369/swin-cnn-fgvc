# SwinCNN: Patch-wise CNN Guidance for Swin Transformer in Fine-Grained Bird Classification

Course project on fine-grained visual classification (FGVC) using the CUB-200-2011 dataset.
The model combines a pretrained Swin Transformer with a small patch-wise CNN branch. The CNN
branch produces a spatial class-evidence map that is added to the Swin feature map before
the final classifier.

## Method overview

```
                 ┌──────────────────────────────┐
 Image 384x384 ─►│ Swin-L (ImageNet-22k → 1k)   │──► F_swin (1536 x 12 x 12)
        │        └──────────────────────────────┘          │
        │        ┌──────────────────────────────┐          │
        └───────►│ Patch CNN (32x32, stride 32) │──► M_cnn (200 x 12 x 12)
                 └──────────────────────────────┘          │
                                                           ▼
           GAP on M_cnn ──► CNN logits (auxiliary head)
           Top-50 class maps ──► channel mean ──► tanh ──► A (12 x 12)
                                                           │
                   F_swin + A (broadcast over channels) ◄──┘
                                   │
               3x3 conv, stride 2 ─► GAP ─► Linear ─► 200 classes
```

**Swin branch.** `swin_large_patch4_window12_384` from timm, pretrained on ImageNet-22k and fine-tuned on
ImageNet-1k. The classification head is removed, so the last stage gives a 12 x 12 x 1536 feature map.

**Patch CNN branch.** A single 32 x 32 convolution with stride 32 splits the image into a 12 x 12 grid of
non-overlapping patches and maps each patch to 200 channels (one per class). A ReLU and a 1 x 1 convolution
follow. Global average pooling over this map gives the logits of an auxiliary class prediction (the softmax
is applied inside the cross-entropy loss).

**Fusion.** For each image, the 50 class channels with the highest CNN confidence are selected and averaged
into one 12 x 12 map, which is passed through tanh. This map is added to every channel of the Swin feature
map. A 3 x 3 convolution with stride 2, global average pooling and a linear layer give the final prediction.

**Loss.** Three terms. During training each batch loss is divided by the number of accumulation steps (4),
so the accumulated gradient is the mean over the group.

```
L = CE(main prediction, y) + CE(CNN prediction, y) + MSE(A_cnn, A_swin)
```

`A_swin` is the channel mean of the Swin feature map passed through tanh. The MSE term pulls the CNN
spatial map toward where the Swin features are active. Neither map is detached, so this term also sends
gradient into the Swin branch.

## Repository structure

```
.
├── models/
│   ├── cnn.py          # patch-wise CNN branch
│   ├── swin.py         # Swin-L backbone wrapper (timm)
│   └── swin_cnn.py     # full SwinCNN model and fusion
├── datasets/
│   └── cub.py          # CUB-200-2011 loader with official train/test split
├── train.py            # training script
├── evaluate.py         # test-set evaluation of a saved checkpoint
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

Download CUB-200-2011 and place it like this.

```
<data-root>/
└── CUB_200_2011/
    ├── images/
    ├── images.txt
    ├── image_class_labels.txt
    └── train_test_split.txt
```

The Swin-L pretrained weights are downloaded automatically by timm on the first run.

## Training

```bash
python train.py --data-root /path/to/data --output-dir runs/swin_cnn
```

| Setting | Value |
|---|---|
| Input size | resize to 510 x 510, crop 384 x 384 |
| Augmentation | random crop, horizontal flip, Gaussian blur (p=0.1), sharpness (p=0.1) |
| Optimizer | SGD, momentum 0.9, weight decay 1e-8 |
| Learning rate | 5e-4, linear warmup for 5 epochs, then cosine decay to 0, updated every optimizer step |
| Batch size | 8, with 4 accumulation steps (effective batch 32) |
| Epochs | 100 |

The script writes `training_log.csv` (loss and accuracy of both heads for every epoch) and saves
`best_model.pth` whenever the main-head test accuracy improves.

## Evaluation

```bash
python evaluate.py --data-root /path/to/data --checkpoint runs/swin_cnn/best_model.pth
```

## Results

Top-1 accuracy (%) on the test split, as reported in the final project presentation. `train.py` keeps the
checkpoint with the best test accuracy.

> These runs used the training script as of commit `69eb7d0`. Its gradient accumulation, learning-rate
> schedule and auxiliary CNN loss were fixed afterward, so a run of the current `train.py` will not give
> exactly these numbers. This repository contains only the CUB-200-2011 pipeline with the Swin-L backbone.
> The code for the other three datasets, the ViT backbone and the ablation variants is not included.

| Dataset | Classes | Train | Test | Best previous result (method) | SwinCNN |
|---|---|---|---|---|---|
| CUB-200-2011 | 200 | 5,994 | 5,794 | 91.8 (CAP, IELT, MP-FGVC) | **92.3** |
| Stanford Dogs | 120 | 12,000 | 8,580 | 91.8 (IELT) | **93.2** |
| NA-Birds | 555 | 23,929 | 24,633 | 91.5 (FFVT) | **91.8** |
| Oxford Flowers-102 | 102 | 1,020 | 6,149 | 99.6 (IELT) | **99.6** |

<details>
<summary>Full comparison with previous methods</summary>

| Method | Year | CUB-200-2011 | Stanford Dogs | NA-Birds | Oxford Flowers-102 |
|---|---|---|---|---|---|
| CIN | 2020 | 88.1 | 87.6 | – | |
| MRDMN | 2021 | 88.8 | – | 89.1 | |
| FDL | 2020 | 89.1 | – | 84.9 | |
| PMG | 2020 | 89.6 | – | – | |
| FBSD | 2021 | 89.8 | 88.1 | – | |
| MSHQP | 2022 | 89.0 | 90.4 | – | |
| GHRD | 2021 | – | – | 88.0 | |
| API-Net | 2020 | 90.0 | 90.3 | 88.1 | |
| PRIS | 2022 | 90.0 | 90.7 | 88.4 | |
| CAL | 2021 | 90.6 | 88.7 | – | |
| CCFR | 2021 | 91.1 | – | – | |
| FFVT | 2021 | 91.6 | – | 91.5 | |
| TransFG | 2022 | 91.7 | 90.6 | 90.8 | |
| MC-Loss | 2020 | – | – | – | 97.7 |
| Grafit | 2021 | – | – | – | 99.1 |
| CvT | 2021 | – | – | – | 99.5 |
| CAP | 2021 | 91.8 | – | 91.0 | – |
| IELT | 2023 | 91.8 | 91.8 | 90.8 | 99.6 |
| TransIFC | 2023 | 91.0 | – | 90.9 | |
| GDSMP | 2023 | 89.9 | – | 89.0 | |
| MP-FGVC | 2024 | 91.8 | 91.0 | 91.0 | |
| FAL-ViT | 2025 | 91.7 | 91.1 | 91.1 | |
| **SwinCNN (ours)** | – | **92.3** | **93.2** | **91.8** | **99.6** |

</details>

### Ablation on CUB-200-2011

| Backbone | Patch-wise module | Fusion: addition | Fusion: conv layer | Accuracy (%) |
|---|:-:|:-:|:-:|---|
| Swin | ✗ | ✗ | ✗ | 91.90 |
| Swin | ✓ | ✓ | ✗ | 91.60 |
| Swin | ✓ | ✓ | ✓ | **92.30** (+0.40) |
| ViT | ✗ | ✗ | ✗ | 90.30 |
| ViT | ✓ | ✓ | ✗ | 90.15 |
| ViT | ✓ | ✓ | ✓ | **91.00** (+0.70) |

Adding the patch-wise map without the fusion convolution lowers accuracy slightly on both backbones. The gain
comes from the full fusion block.

### Per-category results on CUB-200-2011

Baseline compared with SwinCNN on seven generic bird categories. "Images" is the number of test images in the
category. The average row is the unweighted mean over the seven categories.

| Category | Images | Precision (baseline) | Precision (SwinCNN) | Recall (baseline) | Recall (SwinCNN) | F1 (baseline) | F1 (SwinCNN) |
|---|---|---|---|---|---|---|---|
| Flycatcher | 207 | 88.08 | 89.55 | 82.13 | 86.96 | 85.00 | 88.24 |
| Gull | 229 | 74.57 | 76.19 | 75.55 | 76.86 | 75.05 | 76.52 |
| Sparrow | 615 | 90.89 | 91.49 | 90.89 | 90.89 | 90.89 | 91.19 |
| Tern | 209 | 80.38 | 78.57 | 80.38 | 78.95 | 80.38 | 78.76 |
| Vireo | 199 | 93.94 | 94.44 | 93.47 | 93.97 | 93.70 | 94.21 |
| Warbler | 740 | 94.09 | 94.08 | 94.73 | 94.46 | 94.41 | 94.27 |
| Wren | 210 | 93.66 | 94.23 | 91.43 | 93.33 | 92.53 | 93.78 |
| **Average** | 344 | 87.94 | **88.36** | 86.94 | **87.92** | 87.42 | **88.14** |

## Acknowledgements

The Swin Transformer backbone and pretrained weights come from
[timm](https://github.com/huggingface/pytorch-image-models). Dataset is
[CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) (Wah et al., 2011).
