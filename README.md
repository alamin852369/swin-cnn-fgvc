# SwinCNN: Patch-wise CNN Guidance for Swin Transformer

Course project on fine-grained visual classification (FGVC), Department of Computer Engineering, Chosun University.
The model combines a pretrained Swin Transformer with a small patch-wise CNN branch. The CNN branch produces a
spatial class-evidence map that is added to the Swin feature map before the final classifier. The method is
evaluated on CUB-200-2011, NA-Birds, Stanford Dogs and Oxford Flowers-102; the framework also covers Stanford Cars
and FGVC-Aircraft.

> **2026 improvements:** leakage-free model selection, Hugging Face datasets, new fusion modes, a full metrics
> suite and reproducible multi-seed experiments. What changed and why: [2026_improvements/](2026_improvements/README.md).

<p align="center"><img src="figures/RESULTS%20AND%20ARCHITECTURE/fine_grained_examples.jpg" width="520" alt="Examples of fine-grained bird images"></p>
<p align="center"><em>Fine-grained classes differ in small details (Brewer vs. Rusty Blackbird, Song vs. Savannah
Sparrow), while images of one class can look very different (Black-footed Albatross).</em></p>

## Team

| Member | Contribution |
|---|---|
| Md Al Amin | Proposed the localized receptive field-wise learning idea, designed the patch-wise feature representation module and fusion block, and implemented the main model |
| Gichuhi Patience Wangui | Ran experiments on the four fine-grained datasets, carried out the ablation study with ViT and Swin backbones, and compared results with previous methods |
| Laura Akinyi | Generated the Grad-CAM visualizations, analyzed per-category performance on CUB-200-2011, and prepared the slides and GitHub repository |

## Method overview

![SwinCNN architecture](figures/RESULTS%20AND%20ARCHITECTURE/architecture.jpg)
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
   (`local` and `fuse` in [models/hybrid.py](models/hybrid.py), [models/fusion.py](models/fusion.py)). A 3 x 3
   convolution, pooling and a linear layer then classify. All three are linear, so A enters the prediction as an
   added term that depends on where the local evidence lies, not as a reweighting of F.
3. **Local-global alignment loss.** `L = CE(main) + CE(local) + MSE(A, tanh(channel mean of F))`
   ([training/losses.py](training/losses.py)). The alignment target is not detached, so this term also pulls the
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
  [What the test sets can resolve](#what-the-test-sets-can-resolve) gives the power of each comparison.
- The fusion convolution has 21.2M parameters, about 32 times the patch-wise branch. The ablation has no row with
  the convolution but without the patch-wise branch, so the +0.40 cannot yet be split between the two. The
  `ablation` suite of `scripts/run_experiments.py` includes that row (`swin_l_conv`).

**This repository**

Tools to test these claims further; details in [2026_improvements/](2026_improvements/README.md).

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
   resumption of interrupted runs, and 63 tests.

## Repository structure

The code is arranged by function. The four scripts at the top level only parse options and call the packages.

```
.
├── train.py             # train one model; selects the epoch on validation, tests once
├── evaluate.py          # metrics, robustness, grounding and inference time of a checkpoint
├── compare.py           # paired comparison of two or more models on the same test images
├── plot_results.py      # result figures of a run  ->  figures/results/
├── visualize.py         # Grad-CAM / patch-map figures for chosen image files
├── verify.py            # checks that a run's reported results follow from its files, data and weights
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
│   ├── export_record.py     # copy a finished run into records/ with SHA-256 manifest, for verify.py
│   ├── power_analysis.py    # power of the paired test for the reported differences, seeds needed
│   ├── plot_reported_results.py  # charts of the presentation's reported results
│   └── plot_examples.py     # dataset images with boxes, and the robustness test conditions
├── records/             # run records (everything but weights) with MANIFEST.json, checked by verify.py
├── tests/               # unit and end-to-end tests on a tiny generated dataset
├── 2026_improvements/   # what changed in the 2026 upgrade, why, how it was checked, old -> new commands
├── datasets/            # STORAGE: downloaded datasets and feature caches (not tracked, see datasets/README.md)
├── figures/
│   ├── RESULTS AND ARCHITECTURE/  # figures of the final presentation and charts of its reported results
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
| `cub` | [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) | [`bentrevett/caltech-ucsd-birds-200-2011`](https://huggingface.co/datasets/bentrevett/caltech-ucsd-birds-200-2011) | 200 | 5,994 | – | 5,794 | ✓ |
| `nabirds` | [NABirds](https://dl.allaboutbirds.org/nabirds) | [`zguo0525/nabirds-dataset`](https://huggingface.co/datasets/zguo0525/nabirds-dataset) | 555 | 23,929 | – | 24,633 | |
| `dogs` | [Stanford Dogs](http://vision.stanford.edu/aditya86/ImageNetDogs/) | [`RMASD/stanford-dogs`](https://huggingface.co/datasets/RMASD/stanford-dogs) | 120 | 12,000 | – | 8,580 | |
| `flowers` | [Oxford Flowers-102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) | [`dpdl-benchmark/oxford_flowers102`](https://huggingface.co/datasets/dpdl-benchmark/oxford_flowers102) | 102 | 1,020 | 1,020 | 6,149 | |
| `cars` | Stanford Cars | [`tanganke/stanford_cars`](https://huggingface.co/datasets/tanganke/stanford_cars) | 196 | 8,144 | – | 8,041 | |
| `aircraft` | [FGVC-Aircraft (variant)](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/) | [`dpdl-benchmark/fgvc_aircraft`](https://huggingface.co/datasets/dpdl-benchmark/fgvc_aircraft) | 100 | 3,334 | 3,333 | 3,333 | ✓ |

Sources: CUB-200-2011 (Wah et al., 2011), NABirds (Van Horn et al., 2015), Stanford Dogs (Khosla et al., 2011),
Oxford Flowers-102 (Nilsback and Zisserman, 2008), Stanford Cars (Krause et al., 2013; its original page is no
longer online) and FGVC-Aircraft (Maji et al., 2013). Benchmark names link to the official pages, repositories to
the Hugging Face copies the code downloads.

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
| Not in Table 5: + conv, without the patch-wise module | `--mode swin_only` |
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
local patch map A and Grad-CAM, true and predicted class (`gallery_<k>.png` per five images, `gallery_all.png` with
all of them). Class names are printed as English names (Black-footed Albatross, Brewer's Blackbird), restored from
the dataset's identifiers by `analysis/labels.py`. Each figure's footnote states the dataset, split, number of
images and the run protocol.

`scripts/plot_examples.py` shows the data itself: the gallery's test images as stored (`inputs.png`) and as the model
sees them with their annotated boxes (`samples.png`), and one image under every
robustness condition that `evaluate.py --perturb-all` scores (six corruptions and the two box masks).

```bash
python scripts/plot_examples.py --dataset cub --samples 20 --severity 3   # -> figures/results/cub_examples/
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

## Verifying results

Anyone with the repository can check a finished run without trusting the numbers written in this README.

```bash
python scripts/export_record.py runs/cub/swin_cnn/seed0 --redact-local   # copy the run record into records/
python verify.py records/cub/swin_cnn/seed0                       # files, code, protocol, logs, metrics
python verify.py records/cub/swin_cnn/seed0 --data-dir datasets   # also splits and test set, from the dataset
python verify.py records/cub/swin_cnn/seed0 --data-dir datasets --checkpoint best.pth --recompute 200
```

A record (`records/<dataset>/<mode>/seed<k>/`) holds every file the run wrote except its weights, plus
`MANIFEST.json`: the SHA-256 of every file, of the weights and of the code the run executed. `verify.py` reports
PASS, FAIL, WARN, NOTE or SKIP for each check and exits with an error if any check fails:

| Check | What is re-derived |
|---|---|
| files | every file matches `MANIFEST.json`, so nothing was edited after the record was made |
| code | the code files here are the ones recorded with the run, and none changed after it started; for a run started from a clean checkout, the content is compared with the run's commit, so a file rewritten unchanged is not a change |
| protocol | one test evaluation; the epoch was chosen on validation data; the test record matches the configuration |
| selection | the tested epoch is the best validation epoch in the history |
| training | every optimizer step is logged, learning rates follow the schedule, and the step log averages to the history |
| splits | class names and training / validation images re-derived from the dataset match the record; no overlap |
| test set | there are predictions for every test image, in order, with the dataset's labels |
| metrics | every reported metric is recomputed from the saved predictions with code independent of `evaluation/` |
| tables | confusion matrix, per-class and per-category tables agree with each other and with the reported top-1 |
| weights | the checkpoint is the run's `best.pth` (SHA-256), and running it again reproduces the saved predictions |

Predictions, metrics and tables could be rewritten so that they agree with each other; running the weights again
catches that, and the weights' hash ties them to the run. `tests/test_verify.py` edits a record in each of these
ways and checks that `verify.py` fails. The saved logits are float16, so the tolerances follow from that rounding,
and images whose prediction the rounding could change are counted and reported, not ignored.

`--redact-local` publishes local details in a neutral form: absolute folder paths (shown as `<local data folder>`
and `<local run folder>`) and library build tags (`2.0.0+abc` becomes `2.0.0`). It also leaves the per-epoch timing
field out of the history files, as it is not a result, and `MANIFEST.json` gives dates as days. Each changed field
and the SHA-256 of the file as the run wrote it are listed in `MANIFEST.json`, and `verify.py` reports them as a
NOTE. It fails the record if a listed change touches anything else. `--refresh` publishes an existing record again
under these rules, after checking that every file of the run is still the one first exported; the code and weights
sections keep their first values.

## Measured results (this repository)

### CUB-200-2011, SwinCNN, one epoch (seed 0)

One training run of the full model under the leakage-free protocol, with the original fusion layer
(`--head-conv-padding 0`). It is a single epoch, so the learning rate was still in its 5-epoch warm-up when training
stopped (1.0e-4 at the end, 20% of the 5e-4 peak). These numbers show that the pipeline runs end to end and that its
results can be checked. They do not measure the method and cannot be compared with the 100-epoch numbers reported in
the presentation (next section).

| Setting | Value |
|---|---|
| Data | CUB-200-2011 from the Hugging Face Hub (`bentrevett/caltech-ucsd-birds-200-2011`), 200 classes |
| Training / validation / test images | 5,394 / 600 (class-stratified 10% of the training split, split seed 0) / 5,794 |
| Model | Swin-L + patch-wise branch, additive fusion, fusion convolution with padding 0; 217.4M parameters, all trained |
| Optimization | SGD, momentum 0.9, weight decay 1e-8, effective batch 32, 169 optimizer steps (1 epoch) |
| Selection and test | epoch chosen on the validation split; test split scored once |
| Record | [records/cub/swin_cnn/seed0/](records/cub/swin_cnn/seed0/); every argument of the run is in its `config.json` |

Test split, all 5,794 images ([test_metrics.json](records/cub/swin_cnn/seed0/test_metrics.json)):

| Metric | Main head | Local branch alone | Chance |
|---|---|---|---|
| Top-1 | **4.04%** ± 0.26 (SE), 95% CI 3.56–4.58 (234 images) | 0.52% ± 0.09, 95% CI 0.36–0.74 (30 images) | 0.50% |
| Top-5 | 15.95% | 2.69% | 2.50% |
| Mean per-class top-1 | 4.15% | 0.52% | 0.50% |
| NLL | 5.178 | 5.303 | 5.298 (ln 200) |
| ECE | 3.31% | 0.29% | – |
| Mean confidence | 0.73% | 0.81% | 0.50% |

Validation top-1 of the selected (and only) epoch: 3.50% (21 of 600 images).

- After one epoch the main head is about eight times above chance and its NLL is below the chance level. The local
  branch alone is still at chance: its interval contains 0.5%.
- The model is underconfident: mean confidence 0.73% against an accuracy of 4.04%, which is the ECE of 3.31%.
- Predictions are concentrated on a few classes. 148 of the 200 classes are predicted at least once, the five most
  predicted classes receive 34.9% of all predictions (Barn Swallow alone 9.6%), and 150 classes have no correct
  prediction. The best classes are Barn Swallow (86.7%), Blue Jay (73.3%) and Tree Swallow (46.7%), 30 test images
  each.

Per category, main head (the seven categories of Table 3):

| Category | Images | Precision | Recall | F1 |
|---|---|---|---|---|
| Flycatcher | 207 | 3.48 | 3.86 | 3.66 |
| Gull | 229 | 11.48 | 10.48 | 10.96 |
| Sparrow | 615 | 1.58 | 0.98 | 1.21 |
| Tern | 209 | 1.69 | 0.48 | 0.75 |
| Vireo | 199 | 1.16 | 3.52 | 1.75 |
| Warbler | 740 | 3.10 | 4.46 | 3.65 |
| Wren | 210 | 1.50 | 2.86 | 1.97 |

**Verification.** `python verify.py records/cub/swin_cnn/seed0 --data-dir <data> --checkpoint best.pth --recompute 200`,
run after the record was made and before the box correction below:

| Check | Result |
|---|---|
| files | PASS: all 10 files match `MANIFEST.json`. NOTE: 6 disclosed changes (two folder paths, two library build tags, the timing field of the two history files), no result field |
| code | PASS: the 25 code files are those of commit 514b3c3, the commit the run recorded. NOTE: they were rewritten after the run started, by a branch switch, with unchanged content (compared with git) |
| protocol | PASS: epoch chosen on validation data; one test evaluation |
| selection | PASS: the tested epoch is the best validation epoch |
| training | PASS: 169 optimizer steps logged; learning rates follow the schedule; the step log averages to the history |
| splits | PASS: 5,394 training and 600 validation images re-derived from the dataset; no overlap |
| test set | PASS: predictions for all 5,794 test images, in order, with the dataset's labels |
| metrics | PASS: 11 metrics of the main head and 13 of the local branch recomputed from the saved predictions |
| tables | PASS: the 200 x 200 confusion matrix equals, cell by cell, the matrix rebuilt from the predictions, with the 34 images whose predicted class float16 storage cannot resolve recomputed from the weights |
| weights | PASS: `best.pth` matches its SHA-256; re-running it on 200 test images gives the saved outputs, 100% bit-identical in float16 |

**Changes made after this run, disclosed.**

1. *Verification of the tables.* The first run of `verify.py` on this record reported one FAIL: the predicted-class
   counts of the confusion matrix differed from the saved float16 predictions by 20, and the check allowed 4. The
   allowance was wrong. It counted the images whose correctness float16 rounding could change (2), not those whose
   predicted class it could change (34, of which 14 are exact float16 ties; after one epoch the 200 outputs of an
   image span a median of only 0.74). The check now uses the right set, and with the weights it recomputes those
   images at full precision and requires the confusion matrix to match exactly, which it does. A test covers both
   cases (`tests/test_verify.py`).
2. *Box format.* CUB-200-2011 on the Hub stores each box as `[x_min, y_min, x_max, y_max]`; the code read it as
   `[x, y, width, height]`. Read that way, 4,808 of 5,994 training and 4,709 of 5,794 test boxes extend past their
   photo; read as corners, 14 and 16 do, by 1 to 5 pixels except two (26 and 32). The format was corrected after the
   run (`fgvc_data/hub.py`, `fgvc_data/transforms.py`). Boxes enter no training step and no reported metric, only
   figures, the masking conditions and the grounding scores, so the results above are unchanged. `verify.py` now
   reports these two files as differing from the run's code (WARN), as it should; `git diff 514b3c3 -- fgvc_data`
   shows the change. The figures below use the corrected boxes.
3. *Reliability figure.* Its ECE compared each bin's accuracy with the bin centre instead of the mean confidence in
   the bin, and showed 0.69% for this run. It now uses the same function as the reported metric. The figure is drawn
   from the saved float16 outputs and shows 3.29%; `test_metrics.json`, computed before storage, has 3.31%. The
   difference is one image whose two largest outputs are equal in float16.

In the training figure the accuracy axis starts at 0 and ends at 5%, so that values of a few percent stay legible;
the dashed line is chance level (1/200 = 0.5%). Training accuracy is a moving average over 11 optimizer steps on
augmented images; validation accuracy is measured once, at the end of the epoch. In the per-class figure, 150 of the
200 classes are at 0%, so the left panel lists the 15 best classes rather than 15 arbitrary members of that tie.

![Training progress](figures/results/cub_swin_cnn_seed0/training_curves.png)

![Reliability diagram](figures/results/cub_swin_cnn_seed0/reliability.png)
![Per-class accuracy](figures/results/cub_swin_cnn_seed0/per_class.png)

The 20 input images, at evenly spaced positions of the test split (chosen by position, not by outcome):

![20 CUB-200-2011 test images](figures/results/cub_examples/inputs.png)

For each of them, the patch-wise map A (red square: its strongest cell) and Grad-CAM of the predicted class on the
model input, with the annotated box in green. One of the 20 is classified correctly (Tree Swallow, #3964) and three
have the true class in the top 5. In most images the strongest Grad-CAM response lies on the bird. In three it forms
a regular grid (#3049, #3964, #5488), and in one it peaks on a flower outside the box (#2744). A shows no consistent
relation to the bird, as expected from a local branch at chance level.

![All 20 test images: input, patch-wise map A and Grad-CAM](figures/results/cub_swin_cnn_seed0/gallery_all.png)

The same in four parts of five images: [1-5](figures/results/cub_swin_cnn_seed0/gallery_1.png),
[6-10](figures/results/cub_swin_cnn_seed0/gallery_2.png), [11-15](figures/results/cub_swin_cnn_seed0/gallery_3.png),
[16-20](figures/results/cub_swin_cnn_seed0/gallery_4.png). The model's view of the 20 images with their boxes:
[samples.png](figures/results/cub_examples/samples.png).

To reproduce the figures: `python plot_results.py --run runs/cub/swin_cnn/seed0 --gallery 20` and
`python scripts/plot_examples.py --no-boxes`.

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

![Reported F1 per bird category](figures/RESULTS%20AND%20ARCHITECTURE/reported_per_category.png)

### What the test sets can resolve

Two models scored on the same test images are compared with a paired test (McNemar, `compare.py`). Its power
depends on the number of test images, the accuracy difference and the discordance ψ, the share of test images that
exactly one of the two models classifies correctly. The presentation does not report ψ. Between two fine-tuned
models near 90% accuracy it is typically a few percent, so the table shows a range. `python scripts/power_analysis.py`
reproduces both tables (normal approximation of Connor, 1987; two-sided α = 0.05).

| Comparison | Test images | Difference (points) | Power, ψ = 2% | Power, ψ = 4% | Power, ψ = 6% | Detectable at 80% power, ψ = 4% |
|---|---|---|---|---|---|---|
| CUB-200-2011: SwinCNN vs. best previous | 5,794 | +0.5 | 77% | 48% | 34% | 0.74 |
| CUB-200-2011 ablation (Swin): full vs. backbone only | 5,794 | +0.4 | 58% | 33% | 24% | 0.74 |
| CUB-200-2011 ablation (ViT): full vs. backbone only | 5,794 | +0.7 | 96% | 76% | 59% | 0.74 |
| Stanford Dogs: SwinCNN vs. best previous | 8,580 | +1.4 | 100% | 100% | 100% | 0.60 |
| NA-Birds: SwinCNN vs. best previous | 24,633 | +0.3 | 91% | 65% | 48% | 0.36 |
| Oxford Flowers-102: SwinCNN vs. best previous | 6,149 | +0.0 | – | – | – | 0.71 |

At ψ = 4%, the CUB-200-2011 test set resolves differences of about 0.74 points with 80% power. The margins over
the best previous method (+0.5) and in the Swin ablation (+0.4) are smaller: if they are real, one paired comparison
detects them less than half of the time. The Stanford Dogs margin (+1.4) is detected at every ψ shown, the ViT
ablation (+0.7) with 59–96% power, and the NA-Birds margin (+0.3), on a test set four times larger, with 48–91%.
The epoch selection on the test split in the original code adds an upward bias to each reported accuracy that this
analysis does not remove.

These numbers count the test images as the only source of variation. Training seeds add their own. The number of
seeds per model needed to detect a difference with 80% power, for a seed-to-seed standard deviation σ of test
accuracy (at least 2, so that σ itself can be estimated):

| Difference (points) | σ = 0.1 | σ = 0.2 | σ = 0.3 |
|---|---|---|---|
| 0.3 | 2 | 7 | 16 |
| 0.4 | 2 | 4 | 9 |
| 0.5 | 2 | 3 | 6 |
| 0.7 | 2 | 2 | 3 |
| 1.4 | 2 | 2 | 2 |

σ has not been measured for this model. The `ablation` suite with four seeds
(`python scripts/run_experiments.py --suite ablation --datasets cub --seeds 0 1 2 3`) estimates it and reports each
comparison as mean ± std over seeds, with paired McNemar tests on the same images.

### Visual interpretability

![Patch-wise feature maps and Grad-CAM](figures/RESULTS%20AND%20ARCHITECTURE/patch_maps_gradcam.jpg)
*Input images, patch-wise feature maps and Grad-CAM on CUB-200-2011. The red boxes mark the cells where the
patch-wise feature representation module responds most strongly.*

![Grad-CAM comparison on four datasets](figures/RESULTS%20AND%20ARCHITECTURE/gradcam_comparison.jpg)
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
