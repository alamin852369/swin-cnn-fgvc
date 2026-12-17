# SwinCNN: Patch-wise CNN Guidance for Swin Transformer

Course project on fine-grained visual classification (FGVC), Department of Computer Engineering, Chosun University.
The model combines a pretrained Swin Transformer with a small patch-wise CNN branch. The CNN branch produces a
spatial class-evidence map that is added to the Swin feature map before the final classifier. The method is
evaluated on CUB-200-2011, NA-Birds, Stanford Dogs and Oxford Flowers-102.

> **2026 improvements** (leakage-free model selection, Hugging Face datasets, new fusion modes, a full metrics suite
> and reproducible multi-seed experiments) are in the `TEST-3-SWIN` branch. What changed and why:
> [2026_improvements/](2026_improvements/README.md).

<p align="center"><img src="figures/fine_grained_examples.jpg" width="520" alt="Examples of fine-grained bird images"></p>
<p align="center"><em>Fine-grained classes differ in small details (Brewer vs. Rusty Blackbird, Song vs. Savannah
Sparrow), while images of one class can look very different (Black-footed Albatross).</em></p>

## Team

| Member | Contribution |
|---|---|
| Md Al Amin | Proposed the localized receptive field-wise learning idea, designed the patch-wise feature representation module and fusion block, and implemented the main model |
| Gichuhi Patience Wangui | Ran experiments on the four fine-grained datasets, carried out the ablation study with ViT and Swin backbones, and compared results with previous methods |
| Laura Akinyi | Generated the Grad-CAM visualizations, analyzed per-category performance on CUB-200-2011, and prepared the slides and GitHub repository |

## SwinCNN in plain words

**The task.** Fine-grained classification means telling apart classes that look almost the same. SwinCNN was tested
on four collections of photos:

<table>
<tr>
<td align="center"><img src="figures/dataset_examples/cub.jpg" height="150" alt="A bird from CUB-200-2011"><br><b>CUB-200-2011</b><br>200 bird species</td>
<td align="center"><img src="figures/dataset_examples/nabirds.jpg" height="150" alt="A bird of prey from NA-Birds"><br><b>NA-Birds</b><br>555 classes of North American birds</td>
<td align="center"><img src="figures/dataset_examples/dogs.jpg" height="150" alt="A dog from Stanford Dogs"><br><b>Stanford Dogs</b><br>120 dog breeds</td>
<td align="center"><img src="figures/dataset_examples/flowers.jpg" height="150" alt="Flowers from Oxford Flowers-102"><br><b>Oxford Flowers-102</b><br>102 kinds of flowers</td>
</tr>
</table>

Within one collection the differences can be tiny: a Song Sparrow and a Savannah Sparrow differ in a few streaks and
colours, while two photos of the same species can look very different.

**How SwinCNN looks at a photo.** It combines two views, the way a birdwatcher checks both the overall shape of a bird
and its small field marks:

<p align="center"><img src="simulation/how_it_works.svg" width="900" alt="Animated walk-through in seven steps: look-alike birds, dogs and flowers; a bird photo; the photo cut into a 12 by 12 grid; the clue map of the patch-wise CNN; the Swin Transformer reading the whole photo; both views combined; the Grad-CAM heat map of the decision"></p>

1. **Cut the photo into squares.** The photo is resized to 384 × 384 pixels and cut into a 12 × 12 grid of 144
   squares.
2. **Score every square.** A small CNN looks at each square on its own and scores how much it looks like each class
   (each bird species, dog breed or kind of flower). This gives a map of where the clues are.
3. **See the whole picture.** At the same time, a Swin Transformer, a large network pretrained on millions of images,
   reads all squares together and describes each one in the context of the whole photo.
4. **Combine both views.** The clue maps of the most likely classes are averaged into one ‘where to look’ map, which
   is added to the Swin description, so the squares with clues count for more.
5. **Decide.** A last layer gives one score per class; the highest score is the answer.

During training, three checks (losses) measure how wrong the model is and drive the learning: one for the final
answer, one for the small CNN's own guess, and one that keeps the CNN's ‘where to look’ map in line with where the Swin
Transformer's features are strong.

**Where does it look?** Grad-CAM heat maps show which parts of a photo a decision relied on (red: the most). In these
examples from the presentation, the heat maps of SwinCNN (rows *Proposed*) fall more on the bird, the dog or the
flower, while those of the baseline often spread to the background:

![Grad-CAM of the baseline and of SwinCNN on birds, dogs and flowers](figures/gradcam_comparison.jpg)

**Try it yourself.** The [interactive simulator](simulation/) runs in a browser: pick a bird, a dog or a flower and
step through the model, with a plain-language explanation and the exact tensor shapes at every step. Clone the
repository and open `simulation/index.html`, or run `python simulation/server.py`; with a trained checkpoint it shows
the model's real predictions, maps and Grad-CAM. Equations, more screenshots and what the simulation approximates:
[simulation/README.md](simulation/README.md).

<table>
<tr>
<td><img src="simulation/screenshots/02_where_to_look_dog.png" alt="Simulator, step 5: the where-to-look map on a dog"></td>
<td><img src="simulation/screenshots/04_head_conv_coverage_bird.png" alt="Simulator, step 9: cells read by the head convolution"></td>
</tr>
<tr>
<td align="center"><em>Step 5: the ‘where to look’ map on a dog (simulated values)</em></td>
<td align="center"><em>Step 9: cells read by the head convolution; hatched cells are never read</em></td>
</tr>
</table>

## Method overview

![SwinCNN architecture](figures/architecture.jpg)
*Proposed architecture with patch-wise feature learning and fusion-based integration. L<sub>C</sub>: classification
loss, L<sub>P</sub>: patch representation loss, L<sub>A</sub>: alignment loss.*

The figure is the conceptual view from the presentation. The code follows the diagram below: the auxiliary head pools
the raw class maps, and tanh is applied to the averaged top-50 map that goes into the fusion block.

**How it works, step by step.** The animation follows one image through the model: the two branches, the
'where to look' map A, the fusion, the head and the three losses, with the tensor shapes of the code at every step.

<p align="center"><img src="simulation/model_flow.svg" width="900" alt="Animated diagram in eight steps: the input image; Swin-L gives the feature map F (1536 x 12 x 12); the patch-wise CNN gives one 12 x 12 map per class, M (200 x 12 x 12); the auxiliary head averages each map into z_cnn with loss L_P; the top-50 maps are averaged and passed through tanh into A (12 x 12); A is added to every channel of F; a 3 x 3 convolution with stride 2, pooling and a linear layer give the 200 class scores z with loss L_C; the alignment loss L_A compares A with tanh of the channel mean of F"></p>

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

## Contributions

What the work contributes, where each part is in the code, and what the reported results do and do not show.

**Method**

1. **Localized receptive field-wise learning.** The local branch is one convolution whose kernel size and stride
   equal the backbone stride, followed by a ReLU and a 1 x 1 convolution ([models/cnn.py](models/cnn.py)). Every
   32 x 32 patch is scored for every class from its own pixels only, on the same 12 x 12 grid as the Swin feature
   map. The pooled scores are a classifier of their own, trained with their own cross-entropy term. The branch adds
   0.65M parameters, 0.3% of the 217.4M model.
2. **Patch-wise guidance of the Swin features.** For each image, the 50 class maps the local branch is most confident
   about are averaged into one map A, passed through tanh and added to every channel of the Swin map F
   (`forward` in [models/swin_cnn.py](models/swin_cnn.py)). A 3 x 3
   convolution, pooling and a linear layer then classify. All three are linear, so A enters the prediction as an
   added term that depends on where the local evidence lies, not as a reweighting of F.
3. **Local-global alignment loss.** `L = CE(main) + CE(local) + MSE(A, tanh(channel mean of F))`
   (`compute_loss` in [train.py](train.py)). The alignment target is not detached, so this term also pulls the
   global map toward the local one. Together with the auxiliary loss, it is how the local branch shapes the Swin
   features during training.
4. **Visual interpretability.** A is a 12 x 12 map of class evidence that can be shown directly next to Grad-CAM
   (Fig. 5, `visualize.py`).

**Evidence and its limits** (numbers from the presentation)

- Adding A with the fusion convolution gives +0.40 points on CUB-200-2011 with Swin and +0.70 with ViT over the
  backbone alone (Tables 4 and 5). Adding A without the convolution gives -0.30 and -0.15.
- SwinCNN is reported best among the compared methods on CUB-200-2011 (+0.5 points), Stanford Dogs (+1.4) and
  NA-Birds (+0.3), and equal to the best on Oxford Flowers-102 (99.6).
- These numbers come from the original code, which chose the epoch on the test split, and the presentation gives
  one number per setting, with no spread over seeds. The margins on CUB-200-2011 and NA-Birds are under two
  standard errors of one test accuracy (0.35 and 0.17 points); on Stanford Dogs the margin is about five (0.27).
- The fusion convolution has 21.2M parameters, about 32 times the patch-wise branch. The ablation has no row with
  the convolution but without the patch-wise branch, so the +0.40 cannot yet be split between the two. The
  `ablation` suite of `scripts/run_experiments.py` in the `TEST-3-SWIN` branch includes that row (`swin_l_conv`).

**This repository**

Tools to test these claims further, in the `TEST-3-SWIN` branch; details in
[2026_improvements/](2026_improvements/README.md).

1. **Leakage-free protocol.** Selection on a validation split, one test evaluation, and the protocol written into
   every result.
2. **Fixes to the original training code.** Gradient accumulation, the learning-rate schedule and a double softmax
   (pull request #2). The fusion convolution never read the last row and column of the 12 x 12 map (23 of 144
   patches); padding 1 is now the default, and `--head-conv-padding 0` keeps the original layer. Original
   checkpoints load and give identical outputs.
3. **Other ways to combine the branches.** Concatenation, gated cross-attention and confidence routing, where the
   global branch answers alone when it is confident; plus the missing ablation row.
4. **Evaluation.** Top-1 with confidence intervals, calibration, per-class and per-category results, robustness to
   corruptions and to masking the object or the background, how much of Grad-CAM and of A falls inside the
   annotated box, paired tests between models (McNemar), and mean ± std over seeds.
5. **Data and reproducibility.** Six datasets from the Hugging Face Hub with recorded split hashes, exact
   resumption of interrupted runs, and 53 tests.

## Repository structure

```
.
├── figures/            # figures from the final presentation and charts of its reported results
├── models/
│   ├── __init__.py     # build_model and load_checkpoint
│   ├── cnn.py          # patch-wise CNN branch
│   ├── swin.py         # Swin-L / Swin-B backbone wrapper (timm)
│   ├── vit.py          # ViT-B/16 backbone wrapper (timm), for the ablation
│   └── swin_cnn.py     # full SwinCNN model, fusion and ablation switches
├── datasets/
│   ├── common.py       # transforms and the shared image-list dataset
│   ├── cub.py          # CUB-200-2011 (Kaggle / official archive, or the Hugging Face copy)
│   ├── nabirds.py      # NA-Birds
│   ├── dogs.py         # Stanford Dogs
│   └── flowers.py      # Oxford Flowers-102 (via torchvision)
├── simulation/         # interactive simulator (index.html), its server and the animations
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

| Setting | Value |
|---|---|
| Input size | resize to 510 x 510, crop 384 x 384 |
| Augmentation | random crop, horizontal flip, Gaussian blur (p=0.1), sharpness (p=0.1) |
| Optimizer | SGD, momentum 0.9, weight decay 1e-8 |
| Learning rate | 5e-4, linear warmup for 5 epochs, then cosine decay to 0, updated every optimizer step |
| Batch size | 8, with 4 accumulation steps (effective batch 32) |
| Epochs | 100 |
| Seed | 0 (`--seed`) |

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

![Reported test accuracy of SwinCNN and the best previous method](figures/RESULTS%20AND%20ARCHITECTURE/reported_accuracy.png)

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

![Reported ablation on CUB-200-2011](figures/RESULTS%20AND%20ARCHITECTURE/reported_ablation.png)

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

![Reported F1 per bird category](figures/RESULTS%20AND%20ARCHITECTURE/reported_per_category.png)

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

1. Make the lightweight receptive field-wise CNN fast enough for real-time inference in deployed systems.
2. Improve localized feature capture with better patch selection and adaptive feature fusion.

## Acknowledgements

The Swin Transformer and ViT backbones and pretrained weights come from
[timm](https://github.com/huggingface/pytorch-image-models). Datasets:
[CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) (Wah et al., 2011),
[NA-Birds](https://dl.allaboutbirds.org/nabirds) (Van Horn et al., 2015),
[Stanford Dogs](http://vision.stanford.edu/aditya86/ImageNetDogs/) (Khosla et al., 2011) and
[Oxford Flowers-102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) (Nilsback and Zisserman, 2008).
Grad-CAM: Selvaraju et al., 2017.
