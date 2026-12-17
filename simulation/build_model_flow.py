"""Write simulation/model_flow.svg: an animated diagram of one SwinCNN forward pass and its three losses.

    python simulation/build_model_flow.py

The shapes are those of models/swin_cnn.py and models/cnn.py for Swin-L on CUB-200-2011. The maps inside
the diagram are drawn for illustration, and the page says so. Needs Pillow for the embedded photo.
"""

import base64
import io
import math
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "simulation" / "model_flow.svg"

W, H = 960, 690
STEP_S = 3.5
STEPS = 8
CYCLE = STEP_S * STEPS

BLUE, BLUE_BG = "#2370cd", "#e8f1fc"
ORANGE, ORANGE_BG = "#c4600c", "#fdf0e3"
PURPLE, PURPLE_BG = "#6b4fbb", "#f1ecfb"
RING = "#e8a317"
ARROW = "#9aa3ad"

# photo: one CUB-200-2011 example, square crop, small JPEG
img = Image.open(REPO / "figures" / "dataset_examples" / "cub.jpg").convert("RGB")
side = min(img.size)
left, top = (img.width - side) // 2, (img.height - side) // 2
img = img.crop((left, top, left + side, top + side)).resize((240, 240), Image.LANCZOS)
buf = io.BytesIO()
img.save(buf, "JPEG", quality=85, optimize=True)
photo = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def sub(main, low, rest=""):
    """Text with a subscript, e.g. L_C."""
    return f'{main}<tspan dy="4" font-size="0.72em">{low}</tspan><tspan dy="-4">{rest}</tspan>'


def box(x, y, w, h, fill, stroke, lines, cls=""):
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>']
    cx = x + w / 2
    n = len(lines)
    first = y + h / 2 - (n - 1) * 9.5 + 5
    for i, (text, kind) in enumerate(lines):
        out.append(f'<text x="{cx:g}" y="{first + i * 19:g}" class="{kind}" text-anchor="middle">{text}</text>')
    return "\n".join(out)


def stack(x, y, color, bg, cells):
    """Three offset squares (a tensor with many channels); the front one shows a 12 x 12 grid."""
    s, out = 52, []
    for k in range(2):
        out.append(f'<rect x="{x + 8 * k}" y="{y + 8 * k}" width="{s}" height="{s}" rx="3" fill="{bg}" stroke="{color}" stroke-width="1"/>')
    fx, fy = x + 16, y + 16
    out.append(f'<rect x="{fx}" y="{fy}" width="{s}" height="{s}" rx="3" fill="#ffffff" stroke="{color}" stroke-width="1.2"/>')
    c = s / 12
    for i in range(12):
        for j in range(12):
            v = cells(i, j)
            if v > 0.04:
                out.append(f'<rect x="{fx + j * c:.2f}" y="{fy + i * c:.2f}" width="{c:.2f}" height="{c:.2f}" fill="{color}" fill-opacity="{v:.2f}"/>')
    return "\n".join(out)


def blob(i, j, ci=5.5, cj=6.0, sx=2.6, sy=3.2):
    return math.exp(-((i - ci) ** 2) / (2 * sx * sx) - ((j - cj) ** 2) / (2 * sy * sy))


def noise(i, j, seed):
    return (math.sin(i * 12.9898 + j * 78.233 + seed * 3.7) * 43758.5453) % 1.0


def a_map(i, j):
    return min(1.0, 0.85 * blob(i, j) + 0.12 * noise(i, j, 1))


def f_map(i, j):
    return 0.15 + 0.45 * blob(i, j, 5.0, 6.0, 3.5, 4.0) + 0.15 * noise(i, j, 2)


def m_map(i, j):
    return 0.1 + 0.6 * blob(i, j, 6.5, 5.0, 2.0, 2.5) + 0.25 * noise(i, j, 3)


arrows = {  # step -> list of (path, dashed)
    2: [("M92 236 V144 H184", False), ("M350 144 H372", False)],
    3: [("M92 356 V448 H184", False), ("M350 448 H372", False)],
    4: [("M420 482 V548 H474", False), ("M650 548 H670", False)],
    5: [("M450 448 H474", False), ("M650 448 H676", False)],
    6: [("M450 144 H690", False), ("M712 418 V168", False)],
    7: [("M730 144 H746", False), ("M840 176 V188", False)],
    8: [("M420 178 V242 H474", False), ("M565 270 V312", True), ("M650 333 H690 V412", True)],
}

rings = {  # step -> highlight rectangles (x, y, w, h)
    1: [(22, 226, 140, 182)],
    2: [(182, 104, 176, 80), (368, 80, 104, 108)],
    3: [(182, 402, 176, 92), (368, 386, 104, 108)],
    4: [(472, 512, 186, 72), (668, 525, 180, 46)],
    5: [(472, 408, 186, 80), (674, 410, 76, 100)],
    6: [(684, 116, 56, 56)],
    7: [(744, 104, 192, 80), (762, 186, 156, 68)],
    8: [(472, 206, 186, 72), (472, 310, 186, 46), (752, 280, 176, 36)],
}

captions = {
    1: ("Input", "The photo is resized to 510 × 510 and cropped to 384 × 384: a random crop in training, the centre crop at",
        "test time. Both branches read the same 3 × 384 × 384 image."),
    2: ("Global branch", "Swin-L, pretrained on ImageNet-22k, reads the whole photo and describes each of 12 × 12 regions with",
        "1,536 numbers: the feature map F, of size 1536 × 12 × 12."),
    3: ("Local branch", "The patch-wise CNN scores each 32 × 32 square on its own: a 32 × 32 convolution with stride 32, a ReLU and a",
        "1 × 1 convolution give one 12 × 12 map per class, M, of size 200 × 12 × 12 for CUB-200-2011."),
    4: ("Auxiliary head", "Averaging each class map over the grid gives 200 scores, " + sub("z", "cnn") + ": the local branch's own guess. It is",
        "trained with its own loss, " + sub("L", "P", " = CE(") + sub("z", "cnn", ", y).")),
    5: ("Where to look", "The 50 classes with the highest " + sub("z", "cnn") + " are kept; their maps are averaged and passed through tanh.",
        "The result, A (12 × 12), is large where the patches carry evidence for the likely classes."),
    6: ("Fusion", "A is added to every one of the 1,536 channels of F, so the regions with local evidence count for more.",
        "F + A keeps the size 1536 × 12 × 12."),
    7: ("Prediction", "A 3 × 3 convolution with stride 2 (1536 × 5 × 5), global average pooling and a linear layer give 200 class",
        "scores, z. The highest score is the answer; in training, " + sub("L", "C", " = CE(z, y).")),
    8: ("Alignment and total loss", sub("A", "swin", " is tanh of the channel mean of F. ") + sub("L", "A", " = MSE(A, ") + sub("A", "swin", ")")
        + " keeps the two maps in line.",
        "Training minimises L = " + sub("L", "C", " + ") + sub("L", "P", " + ") + sub("L", "A") + "; at test time only z is used."),
}


def delay(step):
    """Negative delay so that step k (1-based) is shown during [(k-1) d, k d) of each cycle."""
    return -((CYCLE - (step - 1) * STEP_S) % CYCLE)


parts = [f'''<?xml version="1.0" encoding="UTF-8"?>
<!-- Generated by simulation/build_model_flow.py. Edit that script and run it again instead of editing this file. -->
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">
<title id="title">Inside SwinCNN: one forward pass, step by step</title>
<desc id="desc">{" ".join(f"Step {k}, {captions[k][0]}." for k in captions)} The two branches, global (Swin-L) and local
(patch-wise CNN), are combined by adding the where-to-look map A to the Swin features F before the head.</desc>
<style>
text {{ font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; fill: #191919; }}
.h {{ font-size: 24px; font-weight: 700; }}
.sub {{ font-size: 14px; fill: #666666; }}
.b {{ font-size: 14px; font-weight: 700; }}
.s {{ font-size: 12px; fill: #444444; }}
.lbl {{ font-size: 13px; font-weight: 600; fill: #333333; }}
.lane-g {{ font-size: 11px; font-weight: 700; letter-spacing: 0.06em; fill: {BLUE}; }}
.lane-l {{ font-size: 11px; font-weight: 700; letter-spacing: 0.06em; fill: {ORANGE}; }}
.op {{ font-size: 26px; font-weight: 700; fill: #444444; }}
.stepno {{ font-size: 13px; font-weight: 700; letter-spacing: 0.06em; fill: {BLUE}; }}
.cap {{ font-size: 15px; fill: #333333; }}
.arrow {{ fill: none; stroke: {ARROW}; stroke-width: 2; }}
.arrow.dash {{ stroke-dasharray: 5 4; }}
.flow {{ fill: none; stroke: {RING}; stroke-width: 3; stroke-dasharray: 8 6; opacity: 0;
        animation: march 0.8s linear infinite, show {CYCLE:g}s infinite; }}
.ring {{ fill: none; stroke: {RING}; stroke-width: 3.5; opacity: 0; animation: show {CYCLE:g}s infinite; }}
.caption {{ opacity: 0; animation: show {CYCLE:g}s infinite; }}
@keyframes show {{ 0% {{ opacity: 0; }} 1.5% {{ opacity: 1; }} 11.5% {{ opacity: 1; }} 12.5% {{ opacity: 0; }} 100% {{ opacity: 0; }} }}
@keyframes march {{ from {{ stroke-dashoffset: 14; }} to {{ stroke-dashoffset: 0; }} }}
''']
for k in range(1, STEPS + 1):
    parts.append(f".ring.k{k}, .caption.k{k} {{ animation-delay: {delay(k):g}s; }} "
                 f".flow.k{k} {{ animation-delay: 0s, {delay(k):g}s; }}\n")
parts.append('''@media (prefers-reduced-motion: reduce) {
  .ring, .flow, .caption { animation: none; }
  .caption.k1 { opacity: 1; }
}
</style>
<defs>
<marker id="tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
<path d="M0 0 L10 5 L0 10 z" fill="#9aa3ad"/></marker>
<clipPath id="photo-clip"><rect x="32" y="236" width="120" height="120" rx="6"/></clipPath>
</defs>
''')
parts.append(f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="16" fill="#ffffff" stroke="#e7e7e7"/>')
parts.append('<text x="32" y="44" class="h">Inside SwinCNN: one forward pass, step by step</text>')
parts.append('<text x="32" y="70" class="sub">Swin-L on CUB-200-2011: 384 × 384 input, 200 classes, k = 50. '
             'Shapes are exact; the maps are drawn for illustration.</text>')

# arrows (static)
for step, paths in arrows.items():
    for d, dashed in paths:
        parts.append(f'<path d="{d}" class="arrow{" dash" if dashed else ""}" marker-end="url(#tip)"/>')

# input photo with the 12 x 12 patch grid
parts.append(f'<image x="32" y="236" width="120" height="120" href="{photo}" clip-path="url(#photo-clip)" preserveAspectRatio="xMidYMid slice"/>')
grid = " ".join(f"M{32 + 10 * t} 236 V356 M32 {236 + 10 * t} H152" for t in range(1, 12))
parts.append(f'<path d="{grid}" stroke="#ffffff" stroke-opacity="0.55" stroke-width="0.8" fill="none"/>')
parts.append('<rect x="32" y="236" width="120" height="120" rx="6" fill="none" stroke="#cfd4da"/>')
parts.append('<text x="92" y="380" class="b" text-anchor="middle">Image</text>')
parts.append('<text x="92" y="398" class="s" text-anchor="middle">3 × 384 × 384</text>')

# global branch
parts.append(f'<text x="190" y="102" class="lane-g">GLOBAL BRANCH</text>')
parts.append(box(190, 112, 160, 64, BLUE_BG, BLUE, [("Swin-L backbone", "b"), ("reads the whole photo", "s")]))
parts.append(stack(378, 110, BLUE, BLUE_BG, f_map))
parts.append('<text x="420" y="98" class="lbl" text-anchor="middle">F · 1536 × 12 × 12</text>')
parts.append(box(480, 214, 170, 56, PURPLE_BG, PURPLE, [(sub("A", "swin"), "b"), ("tanh(channel mean of F)", "s")]))

# local branch
parts.append(f'<text x="190" y="400" class="lane-l">LOCAL BRANCH</text>')
parts.append(box(190, 410, 160, 76, ORANGE_BG, ORANGE,
                 [("Patch-wise CNN", "b"), ("conv 32×32, stride 32", "s"), ("ReLU · conv 1×1", "s")]))
parts.append(stack(378, 414, ORANGE, ORANGE_BG, m_map))
parts.append('<text x="420" y="404" class="lbl" text-anchor="middle">M · 200 × 12 × 12</text>')
parts.append(box(480, 416, 170, 64, ORANGE_BG, ORANGE, [("Top-50 class maps", "b"), ("mean, then tanh", "s")]))
parts.append(box(480, 520, 170, 56, ORANGE_BG, ORANGE, [("Auxiliary head", "b"), ("mean of each map → " + sub("z", "cnn"), "s")]))

# A map
cells = []
for i in range(12):
    for j in range(12):
        v = a_map(i, j)
        if v > 0.04:
            cells.append(f'<rect x="{682 + 5 * j}" y="{418 + 5 * i}" width="5" height="5" fill="{ORANGE}" fill-opacity="{v:.2f}"/>')
parts.append('<rect x="682" y="418" width="60" height="60" fill="#ffffff" stroke="#c4600c" stroke-width="1.2"/>')
parts.extend(cells)
parts.append('<text x="712" y="500" class="lbl" text-anchor="middle">A · 12 × 12</text>')

# fusion, head, output
parts.append('<circle cx="712" cy="144" r="18" fill="#ffffff" stroke="#444444" stroke-width="1.8"/>')
parts.append('<text x="712" y="153" class="op" text-anchor="middle">+</text>')
parts.append('<text x="702" y="192" class="s" text-anchor="end">F + A</text>')
parts.append(box(752, 112, 176, 64, BLUE_BG, BLUE, [("Head", "b"), ("3×3 conv s2 · GAP · Linear", "s")]))
parts.append('<text x="840" y="206" class="lbl" text-anchor="middle">z · 200 class scores</text>')

# losses
def badge(x, y, w, text):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="30" rx="15" fill="{PURPLE_BG}" stroke="{PURPLE}" stroke-width="1.2"/>'
            f'<text x="{x + w / 2:g}" y="{y + 20}" class="lbl" text-anchor="middle">{text}</text>')

parts.append(badge(770, 218, 140, sub("L", "C", " = CE(z, y)")))
parts.append(badge(676, 533, 164, sub("L", "P", " = CE(") + sub("z", "cnn", ", y)")))
parts.append(badge(480, 318, 170, sub("L", "A", " = MSE(A, ") + sub("A", "swin", ")")))
parts.append(f'<text x="840" y="303" class="b" text-anchor="middle">L = {sub("L", "C", " + ")}{sub("L", "P", " + ")}{sub("L", "A")}</text>')

# animated layers: flowing arrows, highlight rings, captions
for step, paths in arrows.items():
    for d, _ in paths:
        parts.append(f'<path d="{d}" class="flow k{step}"/>')
for step, rects in rings.items():
    for x, y, w, h in rects:
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" class="ring k{step}"/>')

parts.append('<path d="M32 598 H928" stroke="#e7e7e7" stroke-width="1"/>')
for step, (title, line1, line2) in captions.items():
    parts.append(f'<g class="caption k{step}">'
                 f'<text x="32" y="626" class="stepno">STEP {step} OF {STEPS} · {title.upper()}</text>'
                 f'<text x="32" y="651" class="cap">{line1}</text>'
                 f'<text x="32" y="674" class="cap">{line2}</text></g>')
parts.append("</svg>\n")

OUT.write_text("\n".join(parts), encoding="utf-8")
print(OUT, OUT.stat().st_size, "bytes")
