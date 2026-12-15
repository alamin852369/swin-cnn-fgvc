"""Result tables as Markdown, LaTeX (booktabs) and CSV."""

import csv
import math
from pathlib import Path


def mean_std(values):
    """(mean, sample std) of a list; std is 0 for a single value."""
    values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not values:
        return float("nan"), float("nan")
    m = sum(values) / len(values)
    if len(values) < 2:
        return m, 0.0
    return m, math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def fmt_mean_std(values, digits=2):
    m, s = mean_std(values)
    if math.isnan(m):
        return "–"
    if len([v for v in values if v is not None]) < 2:
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def _cell(v, digits=2):
    if v is None:
        return "–"
    if isinstance(v, float):
        return "–" if math.isnan(v) else f"{v:.{digits}f}"
    return str(v)


def to_markdown(rows, columns, digits=2):
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(_cell(row.get(c), digits) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def _latex_escape(text):
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("±", r"$\pm$"), ("–", "--")):
        text = text.replace(a, b)
    return text


def to_latex(rows, columns, caption="", label="", digits=2):
    spec = "l" * 1 + "r" * (len(columns) - 1)
    out = [r"\begin{table}[t]", r"\centering", r"\small", rf"\begin{{tabular}}{{{spec}}}", r"\toprule",
           " & ".join(_latex_escape(c) for c in columns) + r" \\", r"\midrule"]
    for row in rows:
        out.append(" & ".join(_latex_escape(_cell(row.get(c), digits)) for c in columns) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    if caption:
        out.append(rf"\caption{{{_latex_escape(caption)}}}")
    if label:
        out.append(rf"\label{{{label}}}")
    out.append(r"\end{table}")
    return "\n".join(out) + "\n"


def write_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # signature lets spreadsheet apps detect UTF-8
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c) for c in columns})


def write_tables(stem, rows, columns, caption="", label="", digits=2):
    """Write stem.md, stem.tex and stem.csv."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".md").write_text(to_markdown(rows, columns, digits), encoding="utf-8")
    stem.with_suffix(".tex").write_text(to_latex(rows, columns, caption, label, digits), encoding="utf-8")
    write_csv(stem.with_suffix(".csv"), rows, columns)
