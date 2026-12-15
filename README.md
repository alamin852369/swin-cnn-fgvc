# SwinCNN: Patch-wise CNN Guidance for Swin Transformer

Course project on fine-grained visual classification (FGVC), Department of Computer Engineering, Chosun University.
The model combines a pretrained Swin Transformer with a small patch-wise CNN branch. The CNN branch produces a
spatial class-evidence map that is added to the Swin feature map before the final classifier. The method is
evaluated on CUB-200-2011, NA-Birds, Stanford Dogs and Oxford Flowers-102.

<p align="center"><img src="figures/fine_grained_examples.jpg" width="520" alt="Examples of fine-grained bird images"></p>
<p align="center"><em>Fine-grained classes differ in small details (Brewer vs. Rusty Blackbird, Song vs. Savannah
Sparrow), while images of one class can look very different (Black-footed Albatross).</em></p>

## Team

| Member | Contribution |
|---|---|
| Md Al Amin | Proposed the localized receptive field-wise learning idea, designed the patch-wise feature representation module and fusion block, and implemented the main model |
| Gichuhi Patience Wangui | Ran experiments on the four fine-grained datasets, carried out the ablation study with ViT and Swin backbones, and compared results with previous methods |
| Laura Akinyi | Generated the Grad-CAM visualizations, analyzed per-category performance on CUB-200-2011, and prepared the slides and GitHub repository |

## Method overview

![SwinCNN architecture](figures/architecture.jpg)
*Proposed architecture with patch-wise feature learning and fusion-based integration. L<sub>C</sub>: classification
loss, L<sub>P</sub>: patch representation loss, L<sub>A</sub>: alignment loss.*

The figure is the conceptual view from the presentation. The code follows the diagram below: the auxiliary head pools
the raw class maps, and tanh is applied to the averaged top-50 map that goes into the fusion block.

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

**Backbone.** `swin_large_patch4_window12_384` from timm, pretrained on ImageNet-22k and fine-tuned on ImageNet-1k.
The classification head is removed, so the last stage gives a 12 x 12 x 1536 feature map. For the ablation study,
Swin-B (`--backbone swin_b`, 12 x 12 x 1024) and ViT-B/16 (`--backbone vit_b`, 24 x 24 x 768 patch tokens) can
replace it.

**Patch CNN branch.** A single convolution whose kernel size and stride equal the backbone stride (32 for Swin, 16
for ViT-B/16) splits the image into the same grid as the backbone feature map and maps each patch to one channel per
class. A ReLU and a 1 x 1 convolution follow. Global average pooling over this map gives the logits of an auxiliary
class prediction (the softmax is applied inside the cross-entropy loss).

**Fusion.** For each image, the 50 class channels with the highest CNN confidence are selected and averaged into one
map, which is passed through tanh. This map is added to every channel of the backbone feature map. A 3 x 3
convolution with stride 2, global average pooling and a linear layer give the final prediction.

**Loss.** Three terms. During training each batch loss is divided by the number of accumulation steps (4), so the
accumulated gradient is the mean over the group.

```
L = L_C + L_P + L_A
L_C = CE(main prediction, y)
L_P = CE(CNN prediction, y)
L_A = MSE(A_cnn, A_swin)
```

`A_swin` is the channel mean of the backbone feature map passed through tanh. The alignment term pulls the CNN
spatial map toward where the backbone features are active. Neither map is detached, so this term also sends gradient
into the backbone.

## Repository structure

```
.
├── figures/            # figures from the final presentation
├── models/
│   ├── __init__.py     # build_model and load_checkpoint
│   ├── cnn.py          # patch-wise CNN branch
│   ├── swin.py         # Swin-L / Swin-B backbone wrapper (timm)
│   ├── vit.py          # ViT-B/16 backbone wrapper (timm), for the ablation
│   └── swin_cnn.py     # full SwinCNN model, fusion and ablation switches
├── datasets/
│   ├── common.py       # transforms and the shared image-list dataset
│   ├── cub.py          # CUB-200-2011
│   ├── nabirds.py      # NA-Birds
│   ├── dogs.py         # Stanford Dogs
│   └── flowers.py      # Oxford Flowers-102 (via torchvision)
├── train.py            # training script
├── evaluate.py         # test accuracy and per-category report
├── visualize.py        # patch-wise feature maps and Grad-CAM
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/alamin852369/swin-cnn-fgvc.git
cd swin-cnn-fgvc
pip install -r requirements.txt
```

Place the datasets under one data root. Only the datasets you train on are needed.

```
<data-root>/
├── CUB_200_2011/           # CUB-200-2011
│   ├── images/
│   ├── images.txt
│   ├── classes.txt
│   ├── image_class_labels.txt
│   └── train_test_split.txt
├── nabirds/                # NA-Birds, same file layout as CUB-200-2011
│   ├── images/
│   ├── images.txt
│   ├── classes.txt
│   ├── image_class_labels.txt
│   └── train_test_split.txt
├── StanfordDogs/           # Stanford Dogs: Images/ from images.tar, the .mat files from lists.tar
│   ├── Images/
│   ├── train_list.mat
│   └── test_list.mat
└── flowers-102/            # Oxford Flowers-102, downloaded by torchvision on first use
```

| `--dataset` | Dataset | Classes | Train | Test |
|---|---|---|---|---|
| `cub` | CUB-200-2011 | 200 | 5,994 | 5,794 |
| `nabirds` | NA-Birds | 555 | 23,929 | 24,633 |
| `dogs` | Stanford Dogs | 120 | 12,000 | 8,580 |
| `flowers` | Oxford Flowers-102 | 102 | 1,020 | 6,149 |

All splits are the official ones. For Oxford Flowers-102 the training set is the official training split only; the
validation split is not used.

The pretrained backbone weights are downloaded automatically by timm on the first run.

## Training

```bash
python train.py --data-root /path/to/data --dataset cub --output-dir runs/cub_swin_cnn
```

Each experiment in the results maps to a set of flags:

| Result | Flags |
|---|---|
| Table 2: SwinCNN on each dataset | `--dataset cub`, `nabirds`, `dogs` or `flowers` |
| Table 5: Swin backbone only | `--no-patch-module --no-fusion-conv` |
| Table 5: + patch-wise module and addition | `--no-fusion-conv` |
| Table 5: full SwinCNN | no extra flags |
| Table 4: the same three rows with ViT | add `--backbone vit_b` |
| Table 3: per-category comparison | train the Swin-only baseline and SwinCNN on CUB, then run `evaluate.py --per-category` on both |
| Figs. 5 and 6 | `visualize.py`, see [Visualization](#visualization) |

The script writes `training_log.csv` (loss and accuracy of both heads for every epoch) and saves `best_model.pth`
whenever the main-head test accuracy improves. The checkpoint stores the dataset and model settings, so the
evaluation and visualization scripts rebuild the same model.

## Evaluation

```bash
python evaluate.py --data-root /path/to/data --checkpoint runs/cub_swin_cnn/best_model.pth
```

Add `--per-category` to print precision, recall and F1 per generic bird category on CUB-200-2011 (Table 3). Classes
are grouped by the last word of their name (for example `Acadian_Flycatcher` belongs to Flycatcher). Within a
category, precision is the number of correct predictions divided by the number of test images predicted as any class
of the category, and recall is the number of correct predictions divided by the number of test images of the
category. Use `--groups` to choose other categories.

Checkpoints saved by the original code carry no settings and are read as CUB-200-2011 with Swin-L and the full model.

## Visualization

`visualize.py` draws the patch-wise feature map (averaged top-50 class map, strongest cell in red) and Grad-CAM of
the predicted class on the backbone feature map.

```bash
# Fig. 5: input, patch-wise feature map and Grad-CAM of one model
python visualize.py --checkpoints runs/cub_swin_cnn/best_model.pth \
    --images img1.jpg img2.jpg img3.jpg --output fig5.png

# Fig. 6: Grad-CAM of the baseline and of SwinCNN on the same images
python visualize.py --checkpoints runs/cub_swin_only/best_model.pth runs/cub_swin_cnn/best_model.pth \
    --names Baseline Proposed --no-patch-maps --images img1.jpg img2.jpg img3.jpg --output fig6.png
```

## Results

Top-1 accuracy (%) on the test split, as reported in the final project presentation. `train.py` keeps the
checkpoint with the best test accuracy.

> These numbers were obtained before the training fixes in this repository (gradient accumulation, learning-rate
> schedule and auxiliary CNN loss), so retraining with the current `train.py` will not give exactly the same
> numbers. The original repository held only the CUB-200-2011 pipeline with Swin-L. The loaders for the other
> three datasets, the ViT backbone, the ablation switches and the visualization script were added afterward to
> cover every experiment in the presentation. The presentation does not say which ViT was used for Table 4; this
> code uses ViT-B/16 at 384 x 384 (`vit_base_patch16_384.augreg_in21k_ft_in1k`).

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

### Visual interpretability

![Patch-wise feature maps and Grad-CAM](figures/patch_maps_gradcam.jpg)
*Input images, patch-wise feature maps and Grad-CAM on CUB-200-2011. The red boxes mark the cells where the
patch-wise feature representation module responds most strongly.*

![Grad-CAM comparison on four datasets](figures/gradcam_comparison.jpg)
*Grad-CAM of the baseline (labeled Swin-B in the figure) and of SwinCNN on CUB-200-2011, NA-Birds, Stanford Dogs and
Oxford Flowers-102.*

## Conclusion and future work

- Localized receptive field-wise learning through a patch-wise CNN guides the Swin Transformer toward
  discriminative local regions.
- Fusing the patch-wise map into the backbone features with addition and a convolution improves CUB-200-2011
  accuracy by 0.40 points with Swin and 0.70 points with ViT over the backbone alone.
- SwinCNN reaches the best accuracy among the compared methods on CUB-200-2011, Stanford Dogs and NA-Birds, and
  matches the best previous result on Oxford Flowers-102.

Future work:

1. Deploy and optimize the lightweight receptive field-wise CNN for real-time inference on resource-constrained
   devices.
2. Improve localized feature capture with better patch selection and adaptive feature fusion.

## Acknowledgements

The Swin Transformer and ViT backbones and pretrained weights come from
[timm](https://github.com/huggingface/pytorch-image-models). Datasets:
[CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) (Wah et al., 2011),
[NA-Birds](https://dl.allaboutbirds.org/nabirds) (Van Horn et al., 2015),
[Stanford Dogs](http://vision.stanford.edu/aditya86/ImageNetDogs/) (Khosla et al., 2011) and
[Oxford Flowers-102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) (Nilsback and Zisserman, 2008).
Grad-CAM: Selvaraju et al., 2017.
