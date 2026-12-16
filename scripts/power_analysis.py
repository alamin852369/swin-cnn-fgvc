"""What the benchmark test sets can resolve: statistical power for the reported comparisons.

Two models scored on the same test images are compared with a paired test (McNemar). Its power
depends on the number of test images n, the accuracy difference d and the discordance psi, the
share of images that exactly one of the two models gets right (Connor, 1987, normal approximation):

    power = Phi( (|d| sqrt(n) - z_{1-a/2} sqrt(psi)) / sqrt(psi - d^2) )

psi is not reported in the presentation; between two fine-tuned models of about 90% accuracy it
is typically a few percent, so a range is shown (compare.py measures it once two runs exist).

A difference between training seeds adds its own variation. For a seed-to-seed standard
deviation sigma of test accuracy, the number of seeds per model needed to detect d with a
two-sample comparison of means is

    k = 2 sigma^2 (z_{1-a/2} + z_{1-b})^2 / d^2      (normal approximation, rounded up, at least 2
                                                       so that sigma itself can be estimated)

    python scripts/power_analysis.py                       # tables in Markdown
    python scripts/power_analysis.py --output power.md
"""

import argparse
import math
from pathlib import Path

from scipy.stats import norm

ALPHA, POWER = 0.05, 0.80
PSI = (0.02, 0.04, 0.06)
SIGMA = (0.1, 0.2, 0.3)  # seed-to-seed SD of test accuracy, points

# Comparisons reported in the presentation: (name, test images, difference in points)
REPORTED = [
    ("CUB-200-2011: SwinCNN vs. best previous", 5794, 0.5),
    ("CUB-200-2011 ablation (Swin): full vs. backbone only", 5794, 0.4),
    ("CUB-200-2011 ablation (ViT): full vs. backbone only", 5794, 0.7),
    ("Stanford Dogs: SwinCNN vs. best previous", 8580, 1.4),
    ("NA-Birds: SwinCNN vs. best previous", 24633, 0.3),
    ("Oxford Flowers-102: SwinCNN vs. best previous", 6149, 0.0),
]


def paired_power(n, d, psi, alpha=ALPHA):
    """Power of the two-sided McNemar test (normal approximation); d and psi as fractions."""
    if d == 0 or psi <= d * d:
        return float("nan") if d == 0 else 1.0
    z = norm.ppf(1 - alpha / 2)
    return float(norm.cdf((abs(d) * math.sqrt(n) - z * math.sqrt(psi)) / math.sqrt(psi - d * d)))


def detectable(n, psi, alpha=ALPHA, power=POWER):
    """Smallest difference (fraction) the paired test detects with the given power."""
    lo, hi = 1e-6, math.sqrt(psi) - 1e-9
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if paired_power(n, mid, psi, alpha) < power else (lo, mid)
    return hi


def seeds_needed(d, sigma, alpha=ALPHA, power=POWER):
    """Seeds per model to detect a difference d (points) with seed SD sigma (points)."""
    return max(2, math.ceil(2 * sigma ** 2 * (norm.ppf(1 - alpha / 2) + norm.ppf(power)) ** 2 / d ** 2))


def tables():
    head = "| Comparison | Test images | Difference (points) | " + " | ".join(
        f"Power, psi = {p:.0%}" for p in PSI) + f" | Detectable at {POWER:.0%} power, psi = {PSI[1]:.0%} |"
    lines = [head, "|---|---|---|" + "---|" * (len(PSI) + 1)]
    for name, n, d in REPORTED:
        powers = " | ".join("–" if d == 0 else f"{paired_power(n, d / 100, p):.0%}" for p in PSI)
        lines.append(f"| {name} | {n:,} | {d:+.1f} | {powers} | {100 * detectable(n, PSI[1]):.2f} |")
    seeds = ["| Difference (points) | " + " | ".join(f"sigma = {s:.1f}" for s in SIGMA) + " |",
             "|---|" + "---|" * len(SIGMA)]
    for d in sorted({d for _, _, d in REPORTED if d > 0}):
        seeds.append(f"| {d:.1f} | " + " | ".join(str(seeds_needed(d, s)) for s in SIGMA) + " |")
    return "\n".join(lines), "\n".join(seeds)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", help="Also write the tables to this Markdown file")
    args = ap.parse_args(argv)
    paired, seeds = tables()
    text = (f"Paired test (McNemar), two-sided alpha = {ALPHA}:\n\n{paired}\n\n"
            f"Seeds per model to detect a difference with {POWER:.0%} power (two-sided alpha = {ALPHA}), for "
            f"seed-to-seed SD sigma of test accuracy in points (at least 2 seeds, to estimate sigma):\n\n{seeds}\n")
    print(text)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
