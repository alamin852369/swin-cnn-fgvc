# SwinCNN simulator

An interactive, step-by-step view of SwinCNN for two audiences. Readers new to the topic follow a plain-language
explanation of each step on a photo of a bird, a dog or a flower. Readers who know the method see the tensor
shapes, the equation and the line of code behind each step, and can switch backbones, datasets and ablations.

The page runs in two modes:

| Mode | What runs | Needs |
|---|---|---|
| **Simulation** (default) | Every operation of `models/swin_cnn.py` from the class maps onward, on stand-in class maps and backbone features computed from the photo (see [what is exact and what is approximated](#what-is-exact-and-what-is-approximated)) | A browser. Open `index.html` directly. |
| **Trained model** | The real checkpoint: predictions, patch-wise maps, backbone features, alignment loss and Grad-CAM | `python simulation/server.py --checkpoint ...` and PyTorch |

The page states its mode on every screen: a banner, a badge in the header, and a *simulated values* or
*trained model* tag on each step.

## Screenshots

| | |
|---|---|
| ![Patch-wise CNN step on a Song Sparrow](screenshots/01_patch_cnn_song_sparrow.png) | ![Where-to-look map on a dog](screenshots/02_where_to_look_dog.png) |
| **Step 3, patch-wise CNN** (Song Sparrow, CUB-200-2011). One map per class; the six highest-scoring maps on the right, the selected one on the photo. | **Step 5, top-k average and tanh** (Stanford Dogs). The 50 highest-scoring class maps averaged into A<sub>cnn</sub>; cell opacity follows magnitude. |
| ![Alignment loss on flowers, dark theme](screenshots/03_alignment_loss_flowers_dark.png) | ![Head convolution coverage](screenshots/04_head_conv_coverage_bird.png) |
| **Step 7, alignment loss** (Oxford Flowers-102, dark theme). Squared difference between A<sub>cnn</sub> and A<sub>swin</sub> per cell, and L<sub>A</sub> for this photo. | **Step 9, head convolution** (CUB-200-2011). Read count of each cell under the 3 × 3, stride-2 convolution; with padding 0 the last row and column (23 of 144 cells) are never read. |

<p align="center"><img src="screenshots/05_reported_results.png" width="560" alt="Reported results tab"></p>
<p align="center"><em>Reported results tab: accuracy against the best previous result on each dataset, the ablation on
CUB-200-2011 and F1 per bird category, each with a table view.</em></p>

All screenshots are in simulation mode: the maps in steps 3, 5 and 7 are stand-ins, not outputs of the trained model.

## Run it

```bash
# 1. Simulation only: open the file in a browser (no server, no Python)
simulation/index.html

# 2. Simulation, served (same page, at http://127.0.0.1:8765/)
python simulation/server.py

# 3. Trained model: real predictions, maps and Grad-CAM
python simulation/server.py --checkpoint runs/cub_swin_cnn/best_model.pth --data-root /path/to/data
```

`--data-root` is used only to read class names. For CUB-200-2011 it is either the folder that holds `CUB_200_2011`
(Kaggle or the official archive) or a Hugging Face cache folder with `bentrevett/caltech-ucsd-birds-200-2011`, which
`datasets/cub.py` reads, or downloads into it on first use. Any checkpoint written by `train.py` works, including those of the
original code; the dataset, backbone and ablation settings are read from the checkpoint and lock the page's
configuration. The server binds to `127.0.0.1` and serves only `simulation/` and `figures/`.

**Controls.** Choose a sample photo (one per dataset, and six look-alike CUB-200-2011 birds) or drop your own; step
with the buttons, the arrow keys or *Play*; hover over the photo for the value of a cell. The configuration panel
selects the dataset (number of classes), the backbone (Swin-L, Swin-B, ViT-B/16), the ablations of Tables 4 and 5
(patch-wise module, fusion convolution), the padding of the head convolution and *k*.

**URL parameters** open a given state, which is how the screenshots were made:
`index.html?sample=dogs&step=5&theme=dark`. Parameters: `sample` (`cub`, `nabirds`, `dogs`, `flowers`, `brewer`,
`rusty`, `song`, `savannah`, `albatross`, `albatross-flight`), `step` (1–10), `tab` (`pipeline`, `results`,
`figures`), `theme` (`light`, `dark`), `dataset`, `backbone` (`swin_l`, `swin_b`, `vit_b`), `k`, `pad` (`0`, `1`),
`patch=0`, `conv=0`, `values=1`, `hover=row,col`, `out=row,col`, `connect=0`.

## Model definition

Notation: input $x \in \mathbb{R}^{3 \times 384 \times 384}$, $K$ classes, backbone $f_\theta$ with $C$ channels on a
$G \times G$ grid ($C = 1536$, $G = 12$ for Swin-L), patch size $P = 384 / G$, and $k = 50$.

$$F = f_\theta(x) \in \mathbb{R}^{C \times G \times G}$$

$$M = W_2 * \mathrm{ReLU}\left(W_1 \ast_{P} x + b_1\right) + b_2 \in \mathbb{R}^{K \times G \times G}$$

where $\ast_P$ is a convolution with a $P \times P$ kernel and stride $P$ (one output cell per non-overlapping patch)
and $W_2$ is a $1 \times 1$ convolution.

$$z^{\mathrm{cnn}}_c = \frac{1}{G^2} \sum_{i,j} M_{c,i,j}, \qquad
S = \operatorname{top}_k\!\left(z^{\mathrm{cnn}}\right), \qquad
A^{\mathrm{cnn}}_{i,j} = \tanh\!\Big(\frac{1}{k} \sum_{c \in S} M_{c,i,j}\Big), \qquad
A^{\mathrm{swin}}_{i,j} = \tanh\!\Big(\frac{1}{C} \sum_{c=1}^{C} F_{c,i,j}\Big)$$

$$\tilde F_{c,i,j} = F_{c,i,j} + A^{\mathrm{cnn}}_{i,j}, \qquad
H = \mathrm{Conv}_{3 \times 3,\ \mathrm{stride}\ 2,\ \mathrm{pad}\ 0}(\tilde F) \in \mathbb{R}^{C \times O \times O},
\quad O = \left\lfloor \tfrac{G - 3}{2} \right\rfloor + 1, \qquad
z = W_{\mathrm{fc}}\, \mathrm{GAP}(H) + b_{\mathrm{fc}}$$

$$\mathcal{L} = \underbrace{\mathrm{CE}(z, y)}_{L_C} + \underbrace{\mathrm{CE}(z^{\mathrm{cnn}}, y)}_{L_P}
+ \underbrace{\frac{1}{G^2} \sum_{i,j} \left(A^{\mathrm{cnn}}_{i,j} - A^{\mathrm{swin}}_{i,j}\right)^2}_{L_A}$$

With padding 0 the windows start at rows and columns $0, 2, \dots, 2(O-1)$, so the convolution reads indices up to
$2(O-1)+2$. For even $G$ this leaves row and column $G-1$ unread: $2G - 1$ cells, 23 of 144 for Swin and 47 of 576 for
ViT-B/16 ($G = 24$). Grad-CAM, used in step 10 and by `visualize.py`, weights the backbone channels by their pooled
gradients for the predicted class $\hat y$:

$$\alpha_c = \frac{1}{G^2} \sum_{i,j} \frac{\partial z_{\hat y}}{\partial F_{c,i,j}}, \qquad
\mathrm{CAM}_{i,j} = \mathrm{ReLU}\Big(\sum_c \alpha_c F_{c,i,j}\Big)$$

### Steps of the simulator

| # | Step | Quantity | Code |
|---|---|---|---|
| 1 | Input and preprocessing | resize to 510 × 510, crop 384 × 384 | `datasets/common.py`, `build_transform` |
| 2 | Patch grid | $G \times G$ patches of $P \times P$ pixels | `models/cnn.py`, `conv1` |
| 3 | Patch-wise CNN | $M$ | `models/cnn.py` |
| 4 | Auxiliary head | $z^{\mathrm{cnn}}$, $L_P$ | `models/swin_cnn.py`, `forward`; `train.py`, `compute_loss` |
| 5 | Top-k average and tanh | $S$, $A^{\mathrm{cnn}}$ | `models/swin_cnn.py`, `forward` |
| 6 | Backbone feature map | $F$, $A^{\mathrm{swin}}$ | `models/swin.py`, `models/vit.py` |
| 7 | Alignment loss | $L_A$ | `train.py`, `compute_loss` |
| 8 | Fusion by addition | $\tilde F$ | `models/swin_cnn.py`, `forward` |
| 9 | Head convolution | $H$, read count per cell | `models/swin_cnn.py`, `out_conv` |
| 10 | Classifier | $z$, $L_C$, Grad-CAM | `models/swin_cnn.py`, `classifier`; `visualize.py`, `grad_cam` |

## What is exact and what is approximated

**Exact in both modes:** the preprocessing geometry, the grid and patch sizes for each backbone, every tensor shape,
the top-k selection, the averaging and tanh, the alignment loss, the channel mean of the fusion, and the read count of
every cell under the head convolution for padding 0 and 1. These are computed by the page itself from the definitions
above.

**Approximated in simulation mode:** the class maps $M$ and the backbone channel mean, which need trained weights. The
page replaces them with stand-ins computed from the photo, with a fixed random seed (20261217):

- a per-patch saliency $s_p \in [0, 1]$: the min-max normalized mix $0.55\,\hat c_p + 0.30\,\hat e_p + 0.15\,g_p$ of
  the colour distance of patch $p$ to the mean colour of the border patches ($c$), its mean absolute luminance
  gradient ($e$) and a Gaussian centre prior ($g$), where hats denote min-max normalization;
- class maps $\hat M_{c,p} = 0.8\,a_c\,\bar s_p + b_c + 2\,g_c \langle \mu_p - \bar\mu, u_c \rangle + 0.35\,\varepsilon_{c,p}$,
  with $\bar s$ the z-scored saliency, $\mu_p$ the mean colour of patch $p$, random class parameters
  $a_c \sim U(0.4, 1)$, $b_c \sim N(0, 0.3^2)$, $g_c \sim U(0, 0.8)$, a random unit colour direction $u_c$ and
  $\varepsilon \sim N(0, 1)$;
- a backbone channel mean $0.8\,\mathrm{box}_{3 \times 3}(\bar s)_p - 0.1 + 0.15\,\varepsilon'_p$, a smoothed saliency.

The stand-ins make the mechanics visible (for example, averaging more class maps lowers the noise of $A^{\mathrm{cnn}}$
roughly as $1/\sqrt{k}$) but carry no learned information. For this reason the simulation never shows class names
or a prediction: step 4 ranks anonymous classes and step 10 asks for the trained model.

**Trained-model mode** replaces $M$ (for the five top classes of the auxiliary head), $A^{\mathrm{cnn}}$,
the channel mean of $F$, $L_A$, the predictions and Grad-CAM with the checkpoint's outputs for the photo. Its
$A^{\mathrm{swin}}$ is $\tanh$ of the returned channel mean, which equals the model's own value.

## Files

| File | Purpose |
|---|---|
| `index.html` | The simulator: one self-contained page, no external libraries or network access |
| `samples.js` | Sample photos embedded as data URLs, so the page can read their pixels when opened from disk (generated) |
| `how_it_works.svg` | Animated plain-language walk-through for the main README (generated) |
| `model_flow.svg` | Animated diagram of one forward pass and the three losses, with the tensor shapes of the code, for the main README (generated) |
| `build_model_flow.py` | Regenerates `model_flow.svg`: `python simulation/build_model_flow.py` |
| `build_assets.js` | Regenerates `samples.js` and `how_it_works.svg` from `figures/`: `node simulation/build_assets.js` |
| `server.py` | Serves the page and, with `--checkpoint`, runs the trained model (`/api/info`, `/api/predict`; see its docstring) |
| `screenshots/` | The screenshots above |

The screenshots were taken with headless Microsoft Edge (Chrome works the same way) through the URL parameters, for
example:

```bash
msedge --headless=new --hide-scrollbars --window-size=1500,1215 --virtual-time-budget=10000 \
  --screenshot=02_where_to_look_dog.png "file:///.../simulation/index.html?sample=dogs&step=5&connect=0"
```

Sources of the images: Fig. 3 (look-alike birds), Fig. 5 (patch-wise map and Grad-CAM of the trained model) and Fig. 7
(one photo per dataset) of the final project presentation. The reported results are those of the presentation; they
were obtained with the original training code, which selected the checkpoint by its test accuracy.
