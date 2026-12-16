# 2026 improvements

December 2026 upgrade of the SwinCNN code: from a single training pipeline to a framework for controlled
fine-grained classification experiments. This page records what was wrong, what changed, how it was checked, and
how to move from the old commands. The model itself (Swin-L + patch-wise CNN + additive fusion) is unchanged and
remains the default.

**Contents:** [1. Problems fixed](#1-problems-found-and-fixed) · [2. New capabilities](#2-new-capabilities) ·
[3. Verification](#3-verification) · [4. Old → new commands](#4-old--new-commands) ·
[5. Old → new files](#5-old--new-files) · [6. Still open](#6-still-open)

## 1. Problems found and fixed

### Evaluation protocol and model

| # | Problem in the previous code | Effect | Fix | Where |
|---|---|---|---|---|
| 1 | The best epoch was chosen by **test** accuracy | Reported accuracy is optimistically biased (model selection on the test set) | Selection on a validation set disjoint from the test set: the official split (Flowers-102, FGVC-Aircraft) or a class-stratified 10% of the training split; the test split is scored once, after training | `fgvc_data/splits.py`, `train.py` |
| 2 | Fusion conv (3 x 3, stride 2) had **no padding** | On the 12 x 12 map it never reads the last row and column: 23 of 144 patches are ignored (ViT: 47 of 576) | Padding 1 by default; `--head-conv-padding 0` reproduces the original layer, which old checkpoints use | `models/hybrid.py` |
| 3 | The patch map enters the head **linearly** | Additive fusion adds a term that does not depend on the backbone features (checked numerically) | Documented; three alternative fusion schemes added to test richer interactions (section 2) | `models/fusion.py` |
| 4 | One optimizer group; weight decay also on biases and normalization layers | Standard practice not followed; no separate backbone learning rate | Parameter groups: no decay on biases, norms, position tables; `--backbone-lr-mult` | `training/optim.py` |
| 5 | Seeding covered only the global generators | Data order and worker augmentation not reproducible; no resumption; a tiny last batch every epoch | Full seeding, per-epoch reseeded loader generator, `drop_last`, exact `--resume auto` | `utils/repro.py`, `utils/runtime.py`, `train.py` |
| 6 | Alignment loss always pulls the backbone map toward the CNN map | Its effect on the backbone could not be isolated | `--detach-align-target` makes it train the local branch only | `training/losses.py` |
| 7 | The Swin head was removed by assigning `nn.Identity()` to `model.head` | Depends on timm internals; each backbone needed its own wrapper | `timm.create_model(num_classes=0, global_pool="")` + `forward_features`, one wrapper for all layouts (Swin channels-last, ViT tokens, CNN maps) | `models/backbones.py` |
| 8 | A local package named `datasets` hid the Hugging Face `datasets` library; data needed manual downloads and fixed folder layouts | Hub datasets unusable; error-prone setup | Data code moved to `fgvc_data/`, all datasets loaded from the Hugging Face Hub with official splits; `datasets/` is now a plain storage folder | `fgvc_data/hub.py`, `datasets/README.md` |

### Corrected during this upgrade

Found while producing and checking the first measured result (main README, "Measured results"):

| # | Problem | Effect | Fix | Where |
|---|---|---|---|---|
| 9 | CUB-200-2011 boxes read as `[x, y, width, height]`; the Hub stores `[x_min, y_min, x_max, y_max]` | 4,808 of 5,994 training and 4,709 of 5,794 test boxes extended past the photo: wrong boxes in figures, masking conditions and grounding scores. No effect on training or any accuracy | Format `xyxy` for CUB; read as corners, 14 and 16 boxes extend past the photo, by 1 to 5 pixels except two | `fgvc_data/hub.py`, `fgvc_data/transforms.py` |
| 10 | `verify.py` allowed predicted-class differences only for images whose correctness float16 rounding could change | A genuine record failed the tables check (20 against an allowance of 4) | The allowance counts images whose predicted class rounding could change; with the weights, those images are recomputed and the confusion matrix must match exactly | `verify.py` |
| 11 | The reliability figure computed ECE against bin centres | Its ECE differed from the reported one (0.69% against 3.31% for the first run) | It uses the reported metric's function | `analysis/figures.py` |
| 12 | The per-class figure always listed the 15 lowest classes, and the training figure fixed its accuracy axis at 0–100% | With 150 classes tied at 0%, the "hardest 15" were the first 15 by class index; curves of a few percent lay flat on the axis | When more classes than shown tie at the lowest value, the panel lists the best classes and states the tie; the accuracy axis starts at 0 and fits the data below 50%, with chance level marked | `analysis/figures.py` |

### Earlier training bugs (already fixed before this upgrade)

The original commit that produced the presentation's numbers also had these; they were corrected in pull request
#2, before this upgrade, and are listed for completeness:

- gradients were zeroed after every batch, so with 4 accumulation steps only one batch in four contributed;
- the learning-rate schedule was built per batch but indexed per optimizer step, stretching the 5-epoch warmup to
  about 20 epochs and leaving the rate near 90% of its peak at the last epoch;
- the auxiliary head applied softmax before the cross-entropy loss (softmax twice).

## 2. New capabilities

| Area | What is new |
|---|---|
| **Data** (`fgvc_data/`) | Six benchmarks from the Hub: CUB-200-2011, NABirds, Stanford Dogs, Oxford Flowers-102, **Stanford Cars**, **FGVC-Aircraft**. Box annotations (CUB, Aircraft) mapped into the evaluation view. Corruptions (6 types, severity 1-5, deterministic per image), box masking (object only / background only), the corrupted test splits of Stanford Cars. Class-stratified training subsets. Backbone feature cache. |
| **Models** (`models/`) | Modes `swin_cnn`, `swin_only`, `cnn_only`, `concat_fusion`, `cross_attention_fusion`, `confidence_routing`. Backbones Swin-L/B, ViT-B/16, ResNet-50, any timm model. One forward returning every head (main, local, base, refined, routing decisions). |
| **Training** (`training/`, `train.py`) | Leakage-free selection, protocol record (fine-tuning / frozen / cached, selection rule, subset, epochs, seed, precision), `config.json` with split hashes, parameter counts and code commit, per-epoch history (CSV and JSONL), per-step log (`steps.csv`), `best.pth` / `last.pth`, exact resume, mixed precision. |
| **Evaluation** (`evaluation/`, `evaluate.py`) | Top-1 with SE and Wilson interval, top-5, mean per-class accuracy, NLL, ECE, Brier, entropy of correct vs. wrong predictions, per-class accuracy, confusion matrix, per-category F1, parameters per component, inference time per image, branch invocation rates, accuracy vs. routing threshold, robustness tables, subset scoring. |
| **Analysis** (`analysis/`, `compare.py`) | Forward-hook recorder, batched Grad-CAM (also for frozen backbones), grounding (share of Grad-CAM and patch-map mass inside the box, pointing game, chance level), paired comparison (disagreement, oracle, complementarity, Yule's Q, exact McNemar test). |
| **Experiments** (`scripts/run_experiments.py`) | Suites `baselines`, `fusion`, `ablation`, `frozen` over datasets and seeds; skips finished runs, resumes interrupted ones; mean ± std tables in Markdown, LaTeX and CSV with the protocol column and paired tests against a reference model. |
| **Figures** (`plot_results.py`, `scripts/plot_examples.py`, `scripts/plot_reported_results.py`) | Per-step training curves, reliability diagram, per-class accuracy, confusion matrix, robustness, routing curve, Grad-CAM / patch-map gallery; dataset images with boxes and the robustness test conditions; bar charts of the presentation's reported results. Every footnote states dataset, split, image count and protocol. |
| **Verification** (`verify.py`, `scripts/export_record.py`, `records/`) | A finished run is copied into `records/` with the SHA-256 of every file, of the weights and of the code; `verify.py` re-derives the protocol, model selection, training log, data splits, test set, every reported metric and the tables, and with the weights reproduces the saved predictions. The code is compared by content with the commit the run recorded, so a file rewritten unchanged (by a branch switch, for example) is told apart from an edit. Tests show it catches edited metrics, edited logs and consistently forged predictions. |
| **Statistical power** (`scripts/power_analysis.py`) | Power of the paired McNemar test for every comparison in the presentation, the smallest difference each test set resolves, and the seeds per model needed for a given seed-to-seed spread. Checked against a simulation of paired outcomes (power 0.331 by formula, 0.336 simulated). |
| **Tests** (`tests/`) | 60 unit and end-to-end tests on a generated dataset, including 11 on run records: `verify.py` accepts a genuine record and catches edited metrics, edited logs, forged predictions, a wrong checkpoint, undisclosed changes and code that differs from the run's commit, and confusion matrices settled exactly where float16 storage leaves a prediction open. |

## 3. Verification

| Check | Result |
|---|---|
| Test suite (`python -m pytest tests`) | 60 / 60 passed |
| Checkpoints of the original code (Swin and ViT), loaded through the converter | Identical outputs (max difference 0.0) |
| Run interrupted during epoch 3, then resumed, vs. an uninterrupted run | Identical final weights |
| Additive fusion: `logits(F, A) − logits(F, 0)` for two different `F` | Equal: the patch map adds an `F`-independent term |
| Head conv, padding 0 vs. 1, when only the last row and column change | Output unchanged with 0, changed with 1 |
| Concatenation and cross-attention fusion at initialization | Identical to the global-only model |
| Confidence routing at thresholds above 1 and below 0 | 0% and 100% of images routed |
| Frozen backbone | Receives no gradient; cached and end-to-end features give the same logits |
| Experiment runner, 3 models x 2 seeds | Summary tables with mean ± std and McNemar tests produced |

These checks concern the code. Accuracy of the improved pipeline on the benchmarks requires full training runs
(section 6).

## 4. Old → new commands

| Before | Now |
|---|---|
| `python train.py --data-root /path --dataset cub --output-dir runs/cub_swin_cnn` | `python train.py --dataset cub` (data downloaded from the Hub; output `runs/cub/swin_cnn/seed0`) |
| `--no-patch-module` | `--mode swin_only` |
| `--no-fusion-conv` | `--no-head-conv` |
| `--no-patch-module --no-fusion-conv` | `--mode swin_only --no-head-conv` |
| `python evaluate.py --data-root /path --checkpoint .../best_model.pth --per-category` | `python evaluate.py --checkpoint runs/cub/swin_cnn/seed0/best.pth` (per-category report included for CUB) |
| `best_model.pth`, `training_log.csv` | `best.pth`, `last.pth`, `history.csv`, `history.jsonl`, `steps.csv`, `test_metrics.json` |
| `python visualize.py ... --output fig5.png` | unchanged; output goes to `figures/results/` by default; `plot_results.py` adds the result figures |

Checkpoints from the previous code (`best_model.pth`) still load in `evaluate.py` and `visualize.py`.

## 5. Old → new files

| Before | Now |
|---|---|
| `datasets/common.py`, `cub.py`, `nabirds.py`, `dogs.py`, `flowers.py` | `fgvc_data/hub.py` (all datasets), `transforms.py`, `splits.py`, `robustness.py`, `cache.py` |
| `models/swin.py`, `models/vit.py` | `models/backbones.py` |
| `models/swin_cnn.py` | `models/hybrid.py` (model and modes), `models/fusion.py`, `models/checkpoint.py` |
| `models/cnn.py` | unchanged (class renamed `PatchCNN`, old name kept as an alias) |
| training code inside `train.py` | `training/` (loss, optimizer and schedule, loop, checkpoints); `train.py` wires it together |
| evaluation code inside `evaluate.py` | `evaluation/` (runner, metrics, tables), `analysis/` (Grad-CAM, grounding, comparisons, figures) |
| `figures/*.jpg` | `figures/RESULTS AND ARCHITECTURE/*.jpg`; new figures in `figures/results/` |
| – | `compare.py`, `plot_results.py`, `verify.py`, `scripts/export_record.py`, `records/`, `scripts/power_analysis.py`, `scripts/run_experiments.py`, `scripts/plot_examples.py`, `scripts/plot_reported_results.py`, `utils/`, `tests/`, `datasets/README.md` |

## 6. Still open

- The presentation's numbers came from the original code with test-set selection. Re-measuring them under the new
  protocol needs the full schedule (100 epochs) on each dataset, ideally with three seeds:
  `python scripts/run_experiments.py --suite baselines ablation --datasets cub nabirds dogs flowers --seeds 0 1 2`.
- The fusion, routing, robustness and grounding studies are implemented and tested but have no benchmark results
  yet.
- The presentation's ablation has no row with the fusion convolution (21.2M parameters) but without the patch-wise
  branch, so its +0.40 cannot be split between the two. The `ablation` suite runs that row (`swin_l_conv`).
- With 5,794 test images, a paired test on CUB-200-2011 resolves about 0.74 points with 80% power (discordance 4%);
  the reported +0.4 and +0.5 are below that. Confirming them needs several seeds per model, from 2 to 9 depending
  on the seed-to-seed spread, which has not been measured (main README, "What the test sets can resolve").
