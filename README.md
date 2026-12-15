# SwinCNN: Patch-wise CNN Guidance for Swin Transformer

Course project on fine-grained visual classification (FGVC), Department of Computer Engineering, Chosun University.
The model combines a pretrained Swin Transformer with a small patch-wise CNN branch. The CNN branch produces a
spatial class-evidence map that is added to the Swin feature map before the final classifier. The method is
evaluated on CUB-200-2011, NA-Birds, Stanford Dogs and Oxford Flowers-102; the framework also covers Stanford Cars
and FGVC-Aircraft.

> **2026 improvements:** leakage-free model selection, Hugging Face datasets, new fusion modes, a full metrics
> suite and reproducible multi-seed experiments. What changed and why: [2026_improvements/](2026_improvements/README.md).

<p align="center"><img src="figures/presentation/fine_grained_examples.jpg" width="520" alt="Examples of fine-grained bird images"></p>
<p align="center"><em>Fine-grained classes differ in small details (Brewer vs. Rusty Blackbird, Song vs. Savannah
Sparrow), while images of one class can look very different (Black-footed Albatross).</em></p>

## Team

| Member | Contribution |
|---|---|
| Md Al Amin | Proposed the localized receptive field-wise learning idea, designed the patch-wise feature representation module and fusion block, and implemented the main model |
| Gichuhi Patience Wangui | Ran experiments on the four fine-grained datasets, carried out the ablation study with ViT and Swin backbones, and compared results with previous methods |
| Laura Akinyi | Generated the Grad-CAM visualizations, analyzed per-category performance on CUB-200-2011, and prepared the slides and GitHub repository |

## Method overview

![SwinCNN architecture](figures/presentation/architecture.jpg)
*Proposed architecture with patch-wise feature learning and fusion-based integration. L<sub>C</sub>: classification
loss, L<sub>P</sub>: patch representation loss, L<sub>A</sub>: alignment loss.*

The figure is the conceptual view from the presentation. The code follows the diagram below: the auxiliary head pools
the raw class maps, and tanh is applied to the averaged top-50 map that goes into the fusion block.

```
                 ┌──────────────────────────────┐
 Image 384x384 ─►│ Swin-L (ImageNet-22k → 1k)   │──► F (1536 x 12 x 12)        global branch
        │        └──────────────────────────────┘          │
        │        ┌──────────────────────────────┐          │
        └───────►│ Patch CNN (32x32, stride 32) │──► M (200 x 12 x 12)          local branch
                 └──────────────────────────────┘          │
                                                           ▼
           GAP on M ──► local logits (auxiliary head)
           Top-50 class maps ──► channel mean ──► tanh ──► A (12 x 12)
                                                           │
                        F + A (broadcast over channels) ◄──┘                 fusion
                                   │
               3x3 conv, stride 2 ─► GAP ─► Linear ─► 200 classes            head
```

**Global branch.** `swin_large_patch4_window12_384` from timm, pretrained on ImageNet-22k and fine-tuned on
ImageNet-1k; its last stage gives a 12 x 12 x 1536 feature map. Swin-B (`--backbone swin_b`), ViT-B/16 (`vit_b`,
24 x 24 x 768 patch tokens), ResNet-50 (`resnet50`) or any timm model (`timm:<name>`) can replace it.

**Local branch.** A single convolution whose kernel size and stride equal the backbone stride splits the image into
the same grid as the backbone feature map and maps each patch to one channel per class. A ReLU and a 1 x 1
convolution follow. Global average pooling of this map gives the logits of an auxiliary classifier.

**Fusion.** For each image, the 50 class channels with the highest local confidence are averaged into one map, which
is passed through tanh. This map is added to every channel of the global feature map. A 3 x 3 convolution with
stride 2, global average pooling and a linear layer give the prediction. The original convolution had no padding,
so it never read the last row and column of the 12 x 12 map (23 of 144 patches); the default is now padding 1
(`--head-conv-padding 0` restores the original layer, and original checkpoints load with it).

**Loss.**

```
L = CE(main, y) + w_aux · CE(local, y) + w_align · MSE(A, tanh(channel mean of F))
```

with `w_aux = w_align = 1` by default (`--aux-weight`, `--align-weight`). The alignment target is not detached, so the
term also moves the global branch; `--detach-align-target` makes it train the local branch only.

## Repository structure

The code is arranged by function. The four scripts at the top level only parse options and call the packages.

```
.
├── train.py             # train one model; selects the epoch on validation, tests once
├── evaluate.py          # metrics, robustness, grounding and inference time of a checkpoint
├── compare.py           # paired comparison of two or more models on the same test images
├── plot_results.py      # result figures of a run  ->  figures/results/
├── visualize.py         # Grad-CAM / patch-map figures for chosen image files
│
├── fgvc_data/           # DATA: Hugging Face Hub datasets, splits, transforms, perturbations
│   ├── hub.py           #   dataset registry (Hub ids, columns, boxes) and the image dataset
│   ├── splits.py        #   leakage-free train / validation / test partitions, training subsets
│   ├── transforms.py    #   resize-crop pipeline, box geometry of the evaluation view
│   ├── robustness.py    #   ImageNet-C style corruptions and box masking (evaluation only)
│   └── cache.py         #   backbone feature cache for frozen-backbone studies
├── models/              # NETWORKS
│   ├── backbones.py     #   global branch: Swin-L/B, ViT-B/16, ResNet-50, any timm model
│   ├── cnn.py           #   local branch: patch-wise CNN
│   ├── fusion.py        #   additive, concatenation and cross-attention fusion
│   ├── hybrid.py        #   FGVCModel: every mode, confidence routing, parameter counts
│   └── checkpoint.py    #   loading, including checkpoints of the original code
├── training/            # LEARNING: loss, optimizer groups and schedule, epoch loop, checkpoints
├── evaluation/          # SCORING: inference runner, accuracy / calibration metrics, tables (md, tex, csv)
├── analysis/            # INTERPRETATION: hooks and Grad-CAM, grounding, complementarity tests, figures
├── utils/               # SHARED: tensor placement and precision, seeding, run records
├── scripts/
│   ├── run_experiments.py   # suites x datasets x seeds, mean ± std summary tables
│   ├── plot_reported_results.py  # charts of the presentation's reported results
│   └── plot_examples.py     # dataset images with boxes, and the robustness test conditions
├── tests/               # unit and end-to-end tests on a tiny generated dataset
├── 2026_improvements/   # what changed in the 2026 upgrade, why, how it was checked, old -> new commands
├── datasets/            # STORAGE: downloaded datasets and feature caches (not tracked, see datasets/README.md)
├── figures/
│   ├── presentation/    #   figures of the final presentation and charts of its reported results
│   └── results/         #   figures produced by plot_results.py, plot_examples.py and visualize.py
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/alamin852369/swin-cnn-fgvc.git
cd swin-cnn-fgvc
pip install -r requirements.txt
```

Datasets come from the Hugging Face Hub with their official splits and are downloaded on first use; the prepared
tables are kept in `datasets/` (`--data-dir` points elsewhere). Pretrained backbone weights are downloaded by timm.

| `--dataset` | Benchmark | Hub repository | Classes | Train | Val | Test | Boxes |
|---|---|---|---:|---:|---:|---:|:-:|
| `cub` | CUB-200-2011 | `bentrevett/caltech-ucsd-birds-200-2011` | 200 | 5,994 | – | 5,794 | ✓ |
| `nabirds` | NABirds | `zguo0525/nabirds-dataset` | 555 | 23,929 | – | 24,633 | |
| `dogs` | Stanford Dogs | `RMASD/stanford-dogs` | 120 | 12,000 | – | 8,580 | |
| `flowers` | Oxford Flowers-102 | `dpdl-benchmark/oxford_flowers102` | 102 | 1,020 | 1,020 | 6,149 | |
| `cars` | Stanford Cars | `tanganke/stanford_cars` | 196 | 8,144 | – | 8,041 | |
| `aircraft` | FGVC-Aircraft (variant) | `dpdl-benchmark/fgvc_aircraft` | 100 | 3,334 | 3,333 | 3,333 | ✓ |

Stanford Cars also ships seven corrupted copies of its test split (contrast, Gaussian and impulse noise, JPEG, motion
blur, pixelate, spatter), scored with `evaluate.py --extra-splits`.

## Training

```bash
python train.py --dataset cub --mode swin_cnn --seed 0
```

| `--mode` | Model |
|---|---|
| `swin_cnn` | SwinCNN: additive fusion of the top-k local map (default) |
| `swin_only` | global branch alone (with `--backbone resnet50`: a convolutional baseline) |
| `cnn_only` | local patch-wise CNN alone |
| `concat_fusion` | 1 x 1 conv over the global map and all local class maps, initialized as the global model |
| `cross_attention_fusion` | every global position attends over the local class-map tokens; tanh-gated residual starting at 0 |
| `confidence_routing` | a global-only head answers when confident; images whose normalized predictive entropy exceeds `--route-threshold` go through the local branch and the fusion head |

Ablation rows of the presentation:

| Result | Flags |
|---|---|
| Table 5: Swin only | `--mode swin_only --no-head-conv` |
| Table 5: + patch-wise module and addition | `--mode swin_cnn --no-head-conv` |
| Table 5: + conv (no patch module) | `--mode swin_only` |
| Table 5: full SwinCNN | `--mode swin_cnn` |
| Table 4: the same rows with ViT | add `--backbone vit_b` |

**Model selection without test leakage.** The epoch to keep is chosen on a validation set that is disjoint from the
test set: the official validation split where one exists (Flowers-102, FGVC-Aircraft), otherwise a class-stratified
10% of the training split (`--val-fraction`, `--split-seed`). `--val-fraction 0` keeps the final epoch. The test
split is scored once, after training, with the kept weights.

**Optimization.** SGD with momentum 0.9, learning rate 5e-4 with 5 warmup epochs and cosine decay per optimizer
step, batch 8 with 4 accumulation steps, 100 epochs. Biases and normalization parameters get no weight decay;
`--backbone-lr-mult` sets a separate backbone learning rate; `--precision bf16` enables mixed precision.

**Study protocols.** `--frozen-backbone` keeps the backbone at its pretrained weights; adding `--cache-features`
computes its feature maps once (evaluation view, no augmentation) and trains the remaining layers on them.
`--train-fraction` trains on a class-stratified subset (learning curves). The protocol of every run, including these
choices, is written to its record and shown in every table and figure, so results of different protocols are never
mixed up.

**Outputs** (`runs/<dataset>/<mode>/seed<k>/`):

| File | Content |
|---|---|
| `config.json` | arguments, model config, protocol, split sizes and hashes, parameter counts, code commit, library versions |
| `history.csv`, `history.jsonl` | per epoch: training loss terms and accuracy, validation top-1 / NLL / ECE of every head, learning rate |
| `steps.csv` | per optimizer step: learning rate, training loss and top-1 (the training curves) |
| `best.pth`, `last.pth` | selected weights; full state (optimizer, schedule, random streams, history) for `--resume auto` |
| `test/` | `metrics.json`, `predictions.npz`, `per_class.csv`, `confusion.csv`, `confusion.png` |
| `test_metrics.json` | test metrics of the selected weights with the protocol, read by the summary tables |

A resumed run reproduces the uninterrupted run exactly (tested in `tests/test_pipeline.py`).

## Evaluation

```bash
python evaluate.py --checkpoint runs/cub/swin_cnn/seed0/best.pth
python evaluate.py --checkpoint runs/cub/swin_cnn/seed0/best.pth --perturb-all --severity 3 --grounding
```

| Metric | |
|---|---|
| Top-1 (± binomial SE, 95% Wilson interval), top-5, mean per-class accuracy | per head: main, local (auxiliary), base and refined (routing) |
| NLL, ECE (15 bins), Brier score, mean confidence | calibration |
| Normalized predictive entropy of correct vs. wrong predictions | uncertainty |
| Per-class accuracy, confusion matrix | `per_class.csv`, `confusion.csv/.png` |
| Precision / recall / F1 per generic category | CUB-200-2011 groups of Table 3 by default, `--groups` for others |
| Parameters per component, inference time per image (batch 1) | `--latency-images` |
| Branch invocation rates, accuracy vs. routing threshold | confidence routing |
| Robustness | `--perturb gaussian_noise:3 jpeg:5 ...`, `--perturb-all`, `--extra-splits` |
| Grounding | `--grounding`: share of Grad-CAM and patch-map mass inside the annotated box, pointing game, chance level |

`--split val` scores the run's own validation split; `--max-images N` scores a class-stratified subset of about N
images (recorded in the metrics and figure footnotes). Checkpoints written by the original code (`best_model.pth`)
load directly; they are converted on the fly.

## Comparing models

```bash
python compare.py runs/cub/swin_only/seed0/test/predictions.npz runs/cub/swin_cnn/seed0/test/predictions.npz \
    --names swin_only swin_cnn --output results/cub_seed0
python compare.py runs/cub/swin_cnn/seed0/test/predictions.npz:logits \
    runs/cub/swin_cnn/seed0/test/predictions.npz:local_logits --names fused local
```

For every pair: accuracy difference, disagreement, images only one model gets right, oracle accuracy,
complementarity (oracle − best single model), Yule's Q and the exact McNemar test.

## Experiment suites

```bash
python scripts/run_experiments.py --suite baselines fusion ablation --datasets cub aircraft --seeds 0 1 2
python scripts/run_experiments.py --suite fusion --datasets cub --dry-run          # print the commands
python scripts/run_experiments.py --suite fusion --datasets cub --aggregate-only   # tables only
```

Suites: `baselines` (swin_only, cnn_only, swin_cnn), `fusion` (all fusion modes and routing), `ablation`
(Tables 4 and 5 and other backbones), `frozen` (fusion modes on a frozen, cached backbone). Finished runs are
skipped and interrupted ones resume. `runs/summary_<suite>.md/.tex/.csv` report mean ± std over seeds with the
protocol of the runs, and paired comparisons (Δ, complementarity, McNemar) with the suite's reference model on the
same images and seeds. Arguments after `--` go to every `train.py` call.

## Figures

```bash
python plot_results.py --run runs/cub/swin_cnn/seed0 --gallery 6
```

writes `figures/results/<dataset>_<mode>_seed<k>/`: training curves (per optimizer step, with a moving average,
and validation points per epoch), reliability diagram, per-class accuracy, confusion matrix, robustness (after
`evaluate.py --perturb...`), routing curve (routing runs) and a gallery of test images with the annotated box, the
local patch map A and Grad-CAM, true and predicted class. Each figure's footnote states the dataset, split, number of
images and the run protocol.

`scripts/plot_examples.py` shows the data itself: test images with their annotated boxes, and one image under every
robustness condition that `evaluate.py --perturb-all` scores (six corruptions and the two box masks).

```bash
python scripts/plot_examples.py --dataset cub --samples 8 --severity 3   # -> figures/results/cub_examples/
```

![CUB-200-2011 test images with annotated boxes](figures/results/cub_examples/samples.png)

![Robustness test conditions on one CUB-200-2011 test image](figures/results/cub_examples/perturbations.png)

`visualize.py` draws the presentation-style figures for chosen image files:

```bash
# Fig. 5: input, patch-wise feature map and Grad-CAM of one model
python visualize.py --checkpoints runs/cub/swin_cnn/seed0/best.pth --images a.jpg b.jpg c.jpg \
    --output figures/results/fig5.png
# Fig. 6: Grad-CAM of the baseline and of SwinCNN on the same images
python visualize.py --checkpoints runs/cub/swin_only/seed0/best.pth runs/cub/swin_cnn/seed0/best.pth \
    --names Baseline Proposed --no-patch-maps --images a.jpg b.jpg c.jpg --output figures/results/fig6.png
```

## Tests

```bash
python -m pytest tests
```

The tests build a small dataset with the CUB-200-2011 columns and check splits, perturbations, every model mode,
the fusion properties stated above, conversion of original checkpoints, metrics, exact resumption, the cached-feature
protocol, evaluation and comparison end to end.

## Results reported in the presentation

Top-1 accuracy (%) on the test split, as reported in the final project presentation.

> These numbers come from the original training code. It selected the best epoch on the test split, so they are
> optimistic by the amount of that selection; the current `train.py` selects on a validation split and scores the
> test split once. The original code also differed in gradient accumulation, learning-rate schedule and the
> auxiliary loss, so retraining will not give exactly the same numbers. The presentation does not say which ViT was
> used for Table 4; this code uses ViT-B/16 at 384 x 384 (`vit_base_patch16_384.augreg_in21k_ft_in1k`). With
> 5,794 test images, one standard error of a CUB-200-2011 accuracy near 92% is about 0.35 points.

| Dataset | Classes | Train | Test | Best previous result (method) | SwinCNN |
|---|---|---|---|---|---|
| CUB-200-2011 | 200 | 5,994 | 5,794 | 91.8 (CAP, IELT, MP-FGVC) | **92.3** |
| Stanford Dogs | 120 | 12,000 | 8,580 | 91.8 (IELT) | **93.2** |
| NA-Birds | 555 | 23,929 | 24,633 | 91.5 (FFVT) | **91.8** |
| Oxford Flowers-102 | 102 | 1,020 | 6,149 | 99.6 (IELT) | **99.6** |

![Reported test accuracy of SwinCNN and the best previous method](figures/presentation/reported_accuracy.png)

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

![Reported ablation on CUB-200-2011](figures/presentation/reported_ablation.png)

Adding the patch-wise map without the fusion convolution lowers accuracy slightly on both backbones. The gain
comes from the full fusion block. The differences are of the order of one standard error, so multi-seed runs
(`scripts/run_experiments.py --suite ablation`) are needed to tell them apart.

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

![Reported F1 per bird category](figures/presentation/reported_per_category.png)

### Visual interpretability

![Patch-wise feature maps and Grad-CAM](figures/presentation/patch_maps_gradcam.jpg)
*Input images, patch-wise feature maps and Grad-CAM on CUB-200-2011. The red boxes mark the cells where the
patch-wise feature representation module responds most strongly.*

![Grad-CAM comparison on four datasets](figures/presentation/gradcam_comparison.jpg)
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
2. Improve localized feature capture with better patch selection and adaptive feature fusion (the concatenation,
   cross-attention and confidence-routing modes are first steps).

## Acknowledgements

Backbones and pretrained weights: [timm](https://github.com/huggingface/pytorch-image-models). Dataset hosting:
[Hugging Face Hub](https://huggingface.co/datasets) (repositories listed above). Datasets:
CUB-200-2011 (Wah et al., 2011), NABirds (Van Horn et al., 2015), Stanford Dogs (Khosla et al., 2011),
Oxford Flowers-102 (Nilsback and Zisserman, 2008), Stanford Cars (Krause et al., 2013), FGVC-Aircraft
(Maji et al., 2013). Grad-CAM: Selvaraju et al., 2017. Corruptions: Hendrycks and Dietterich, 2019.
