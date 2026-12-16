"""Check that a run's reported results follow from its own files, its data and its weights.

A run record (made from a finished run by scripts/export_record.py) holds the run's configuration,
training logs, saved test predictions and reported metrics, and MANIFEST.json with the SHA-256 of
every file, of the weights and of the code the run executed. This script re-derives what can be
re-derived and reports PASS, FAIL, WARN, NOTE or SKIP for each check:

  files       every file matches MANIFEST.json: nothing was edited after the record was made
  code        the code files here are the ones recorded with the run, and none of them changed after
              the run started; for a run started from a clean checkout, their content is compared
              with the run's commit (with git), so a file rewritten unchanged is not a change
  protocol    one test evaluation; the epoch was chosen on validation data, not on the test split; the
              test record agrees with the run configuration
  selection   the tested epoch is the best validation epoch in the training history
  training    the step log has every optimizer step, its learning rates follow the schedule, and its
              losses and accuracies average to the per-epoch history
  splits      class names and train / validation images re-derived from the dataset match the recorded
              hashes, and validation and training images do not overlap               (needs the data)
  test set    the predictions cover the whole test split, in order, with its labels   (needs the data)
  metrics     every reported test metric recomputed from the saved predictions, with code independent
              of evaluation/metrics.py
  tables      the per-class, confusion and per-category tables agree with each other and with the
              reported accuracy
  weights     the checkpoint matches its hash in MANIFEST.json and, run again, reproduces the saved
              predictions                                       (needs --checkpoint; --recompute N|all)

    python verify.py records/cub/swin_cnn/seed0
    python verify.py records/cub/swin_cnn/seed0 --data-dir datasets
    python verify.py records/cub/swin_cnn/seed0 --data-dir datasets --checkpoint best.pth --recompute 200

The saved logits are float16. Values recomputed from them can differ from the reported ones (computed
in float32) by that rounding, so every tolerance below is derived from it, and images whose
prediction the rounding could change are counted and allowed for, never ignored. Exit status 1 if
any check fails.
"""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Code a training run executes (train.py and the packages it imports); hashed into MANIFEST.json
CODE_PATHS = ("train.py", "fgvc_data", "models", "training", "evaluation", "utils")
WEIGHTS = ("best.pth", "last.pth")
TIMING_FIELDS = ("seconds",)            # per-epoch timing in the history files, not a result
ECE_BINS = 15
HEAD_NAMES = {"logits": "main", "local_logits": "local (auxiliary)", "base_logits": "base (global only)",
              "refined_logits": "refined (fusion)"}
Z95 = 1.96


# ---------------------------------------------------------------- shared with scripts/export_record.py

def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def code_files(root=ROOT):
    """{relative path: Path} of every code file a training run executes."""
    files = {}
    for name in CODE_PATHS:
        p = root / name
        paths = [p] if p.is_file() else sorted(q for q in p.rglob("*.py") if "__pycache__" not in q.parts)
        files.update({q.relative_to(root).as_posix(): q for q in paths})
    return files


def differs_from_commit(commit, root=ROOT):
    """Code files whose content is not their content at `commit`, as sorted relative paths.

    Compares git object ids, so a file rewritten with the same content (by a branch switch, for
    example) or with other line endings is not a change; a file added or removed since the commit is.
    None when git or the commit is not available.
    """
    if not commit:
        return None
    files = code_files(root)

    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True).stdout.decode("utf-8")

    try:
        listing = git("ls-tree", "-r", "-z", commit, "--", *CODE_PATHS)
        ids = git("hash-object", "--", *files).split() if files else []
    except (OSError, subprocess.CalledProcessError):
        return None
    at_commit = {}
    for entry in filter(None, listing.split("\0")):
        meta, path = entry.split("\t", 1)
        if path.endswith(".py"):
            at_commit[path] = meta.split()[2]
    changed = {rel for rel, oid in zip(files, ids) if at_commit.get(rel) != oid}
    return sorted(changed | (set(at_commit) - set(files)))


def record_files(folder):
    """Files of a run record (weights excluded), as sorted relative paths."""
    folder = Path(folder)
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                  if p.is_file() and p.suffix != ".pth" and p.name != "MANIFEST.json")


# ---------------------------------------------------------------- independent metric code

def short_hash(values):
    """The run record's fingerprint: SHA-256 over str(value) + NUL, first 16 hex digits."""
    h = hashlib.sha256()
    for v in values:
        h.update(str(v).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()[:16]


def log_softmax(x):
    z = x - x.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def rounding_margin(stored):
    """Per image, the largest amount float16 storage can change the gap between two of its logits."""
    top = np.abs(stored).max(axis=1).astype(np.float16)
    return np.spacing(top).astype(np.float64)


def ambiguous_argmax(stored):
    """Per image, whether float16 storage could have changed which class has the largest logit.

    Every stored logit is within half a float16 step of the computed one, so a class whose stored
    logit is within `rounding_margin` of the stored maximum could have been the computed maximum.
    """
    x = stored.astype(np.float64)
    margin = rounding_margin(stored)[:, None]
    return (x >= x.max(axis=1, keepdims=True) - margin).sum(axis=1) > 1


def topk_bounds(x, labels, k, margin):
    """(surely in top-k, possibly in top-k) per image, given logits known to within `margin`."""
    xl = x[np.arange(len(x)), labels][:, None]
    surely_above = (x > xl + margin[:, None]).sum(axis=1)
    possibly_above = (x >= xl - margin[:, None]).sum(axis=1) - 1  # the label itself is not above itself
    return possibly_above < k, surely_above < k


def generic_category(class_name):
    """'037.Acadian_Flycatcher' -> 'flycatcher'."""
    words = class_name.split(".", 1)[-1].replace("_", " ").replace("-", " ").split()
    return words[-1].lower() if words else ""


# ---------------------------------------------------------------- report

class Report:
    def __init__(self):
        self.rows = []

    def add(self, check, status, detail):
        self.rows.append((check, status, detail))

    @property
    def failed(self):
        return any(s == "FAIL" for _, s, _ in self.rows)

    def text(self):
        return "\n".join(f"{c:<10} {s:<5} {d}" for c, s, d in self.rows)

    def markdown(self):
        lines = ["| Check | Result | Detail |", "|---|---|---|"]
        lines += [f"| {c} | {s} | {d.replace('|', '/')} |" for c, s, d in self.rows]
        return "\n".join(lines)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_record(folder):
    folder = Path(folder)
    rec = {"dir": folder, "config": read_json(folder / "config.json"),
           "test": read_json(folder / "test_metrics.json"), "metrics": read_json(folder / "test" / "metrics.json"),
           "history": [json.loads(line) for line in (folder / "history.jsonl").read_text(encoding="utf-8").splitlines()
                       if line.strip()]}
    with np.load(folder / "test" / "predictions.npz") as z:
        rec["pred"] = {k: z[k] for k in z.files}
    steps = folder / "steps.csv"
    rec["steps"] = read_csv(steps) if steps.exists() else None
    manifest = folder / "MANIFEST.json"
    rec["manifest"] = read_json(manifest) if manifest.exists() else None
    return rec


# ---------------------------------------------------------------- checks

def check_files(rec, report):
    man = rec["manifest"]
    if man is None:
        report.add("files", "WARN", "no MANIFEST.json: whether files were edited after the run cannot be checked")
        return
    bad = [p for p, e in man["files"].items()
           if not (rec["dir"] / p).exists() or sha256_file(rec["dir"] / p) != e["sha256"]]
    extra = [p for p in record_files(rec["dir"]) if p not in man["files"]]
    if bad:
        report.add("files", "FAIL", f"changed or missing since the record was made: {', '.join(bad)}")
    else:
        report.add("files", "PASS", f"all {len(man['files'])} files match their SHA-256 in MANIFEST.json")
    if extra:
        report.add("files", "WARN", f"files not in MANIFEST.json: {', '.join(extra)}")
    redactions = man.get("redactions") or {}
    allowed = [c for rel, r in redactions.items() for c in r["changes"] if allowed_redaction(rel, c)]
    total = sum(len(r["changes"]) for r in redactions.values())
    if len(allowed) != total:
        report.add("files", "FAIL", "MANIFEST.json lists changes to fields other than local paths, library build "
                                    "tags and the timing field of the history files")
    elif redactions:
        report.add("files", "NOTE", "published with disclosed changes to local details and timing only, no result "
                                    "field: " + "; ".join(
            f"{rel}: {', '.join(c['field'] + ' (' + c['change'] + ')' for c in r['changes'])}; SHA-256 as written "
            f"by the run {r['original_sha256'][:12]}..." for rel, r in redactions.items()))


def allowed_redaction(rel, change):
    """A disclosed change export_record.py --redact-local may make: a local path, a library build tag, or the
    timing field of a history file. Any other change, to a result field above all, is refused."""
    field = change["field"].split(": ")[-1]
    if change["change"] == "local path":
        return True
    if change["change"] == "build tag removed":
        return field.startswith("software.")
    if change["change"] == "timing removed":
        return Path(rel).stem == "history" and field.removeprefix("column ") in TIMING_FIELDS
    return False


def check_code(rec, report):
    man, run_code = rec["manifest"], rec["config"].get("code", {})
    origin = f"run code: commit {str(run_code.get('commit', '?'))[:7]}"
    if run_code.get("local_changes"):
        origin += " plus uncommitted changes"
    if man is None or "code" not in man:
        report.add("code", "SKIP", f"{origin}; no code hashes recorded")
        return
    recorded = man["code"]["files"]
    current = {p: sha256_file(f) for p, f in code_files().items()}
    changed = sorted(p for p in recorded if current.get(p) != recorded[p])
    new = sorted(set(current) - set(recorded))
    late = man["code"].get("modified_after_run_start", [])
    warnings = []

    # A run started from a clean checkout executed exactly the files of its commit, so content is
    # compared with that commit; the modification times alone cannot tell an edit from a rewrite.
    commit = run_code.get("commit")
    differs, source = None, ""
    if commit and run_code.get("local_changes") is False:
        differs, source = differs_from_commit(commit), "checked here with git"
        if differs is None:
            differs, source = man["code"].get("differs_from_run_commit"), "as recorded when the record was made"
    if differs is not None:
        if differs:
            warnings.append(f"{origin}; code files here that differ from it ({source}): {', '.join(differs)}")
        same = [p for p in late if p not in differs]
        late = [p for p in late if p in differs]
        if same:
            report.add("code", "NOTE", f"{len(same)} code files have a modification time after the run started "
                                       f"but the content of commit {commit[:7]} ({source}), the code the run executed")
    if late:
        warnings.append(f"{origin}; changed after the run started: {', '.join(late)}")
    if changed or new:
        warnings.append(f"the code here differs from the code recorded with the run: "
                        f"changed {', '.join(changed) or '-'}; new {', '.join(new) or '-'}")
    for w in warnings:
        report.add("code", "WARN", w)
    if not warnings:
        same_as = f", identical to commit {commit[:7]} ({source})" if differs == [] else ""
        report.add("code", "PASS", f"{origin}; the {len(recorded)} code files here are the ones recorded with the "
                                   f"run{same_as}, and none changed after it started")


def check_protocol(rec, report):
    cfg, test = rec["config"], rec["test"]
    p = cfg["protocol"]
    problems = []
    if p.get("test_evaluations") != 1:
        problems.append(f"test evaluations: {p.get('test_evaluations')}")
    if "test" in p["selection"].lower():
        problems.append("the epoch was chosen on the test split")
    if test.get("protocol") != p:
        problems.append("the test record's protocol differs from the run configuration")
    if test.get("selection") != p["selection"]:
        problems.append("the test record's selection differs from the run configuration")
    if test.get("split") != cfg["data"]["test_split"]:
        problems.append(f"tested split '{test.get('split')}' is not the test split '{cfg['data']['test_split']}'")
    if test.get("metrics") != rec["metrics"]:
        problems.append("test_metrics.json and test/metrics.json disagree")
    detail = (f"{p['training']}; selection: {p['selection']}; {p['epochs']} epoch(s); training images: "
              f"{p['train_fraction']:.0%} of the training split; seed {p['seed']}; effective batch "
              f"{p['effective_batch']}; one test evaluation")
    report.add("protocol", "FAIL" if problems else "PASS", "; ".join(problems) if problems else detail)
    if p["train_fraction"] < 1:
        report.add("protocol", "WARN", f"trained on a {p['train_fraction']:g} subset of the training split")


def check_selection(rec, report):
    hist, test, epochs = rec["history"], rec["test"], rec["config"]["args"]["epochs"]
    if len(hist) != epochs:
        report.add("selection", "FAIL", f"the history has {len(hist)} of {epochs} epochs")
        return
    if "val_top1" in hist[0]:
        best, best_val = None, -math.inf
        for row in hist:  # first epoch with the highest validation accuracy, as train.py keeps it
            if row["val_top1"] > best_val:
                best, best_val = row["epoch"], row["val_top1"]
        rule = f"best validation epoch (validation top-1 {best_val:.2f}%)"
    else:
        best, rule = hist[-1]["epoch"], "final epoch"
    if test["epoch"] == best:
        report.add("selection", "PASS", f"tested epoch {test['epoch']} of {epochs} = {rule}")
    else:
        report.add("selection", "FAIL", f"tested epoch {test['epoch']}, but the {rule} is {best}")


def group_sizes(train_size, batch_size, accum_steps):
    """Images in each optimizer step of one epoch, as train.py's loader forms them."""
    drop_last = train_size > batch_size
    n_batches = train_size // batch_size if drop_last else math.ceil(train_size / batch_size)
    sizes = [batch_size] * n_batches
    if not drop_last and train_size % batch_size:
        sizes[-1] = train_size % batch_size
    return [sum(sizes[i:i + accum_steps]) for i in range(0, n_batches, accum_steps)]


def check_training(rec, report):
    steps, hist, cfg = rec["steps"], rec["history"], rec["config"]
    if steps is None:
        report.add("training", "SKIP", "no steps.csv in the record")
        return
    a, per_epoch = cfg["args"], cfg["steps_per_epoch"]
    problems = []
    numbers = [int(r["step"]) for r in steps]
    if numbers != list(range(1, len(hist) * per_epoch + 1)):
        problems.append(f"steps logged {len(numbers)}, expected 1..{len(hist) * per_epoch} in order")
    if any(int(r["epoch"]) != (int(r["step"]) - 1) // per_epoch + 1 for r in steps):
        problems.append("epoch numbers do not match step numbers")

    # Learning rate of the original train.py: linear warmup, then cosine decay to 0
    total, warm = a["epochs"] * per_epoch, int(round(a["warmup_epochs"] * per_epoch))

    def lr(s):
        if s < warm:
            return a["lr"] * (s + 1) / warm
        return a["lr"] * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm))))

    worst_lr = max(abs(float(r["lr"]) - lr(int(r["step"]) - 1)) / max(lr(int(r["step"]) - 1), 1e-30) for r in steps)
    if worst_lr > 1e-5:  # the log keeps 6 significant digits
        problems.append(f"learning rates differ from the schedule (relative {worst_lr:.1e})")

    sizes = group_sizes(cfg["data"]["train_size"], a["batch_size"], a["accum_steps"])
    if len(sizes) != per_epoch:
        problems.append(f"{len(sizes)} optimizer steps per epoch from the batch settings, {per_epoch} recorded")
    else:
        for row in hist:
            rows = [r for r in steps if int(r["epoch"]) == row["epoch"]]
            if len(rows) != per_epoch:
                continue
            loss = sum(float(r["loss"]) * n for r, n in zip(rows, sizes)) / sum(sizes)
            top1 = sum(float(r["top1"]) * n for r, n in zip(rows, sizes)) / sum(sizes)
            if abs(loss - row["train_loss"]) > 2e-5 or abs(top1 - row["train_top1"]) > 0.006:  # log rounding
                problems.append(f"epoch {row['epoch']}: step log averages to loss {loss:.5f} / top-1 {top1:.2f}%, "
                                f"history has {row['train_loss']:.5f} / {row['train_top1']:.2f}%")
    if problems:
        report.add("training", "FAIL", "; ".join(problems))
    else:
        report.add("training", "PASS", f"{len(steps)} optimizer steps logged, learning rates follow the schedule, "
                                       "step losses and accuracies average to the history")


def load_data(rec, args):
    from fgvc_data import DATA_DIR, DATASETS

    a = rec["config"]["args"]
    spec = DATASETS[a["dataset"]]
    source = args.data_source or a.get("data_source")
    if source and source.startswith("<local"):  # published with the local folder withheld: use the Hub copy
        source = None
    data_dir = Path(args.data_dir) if args.data_dir else (Path(a["data_dir"]) if Path(a["data_dir"]).exists()
                                                           else DATA_DIR)
    return spec, source, str(data_dir / "hub"), a.get("data_revision")


def check_splits(rec, args, report):
    from fgvc_data.splits import plan_splits

    a, recorded = rec["config"]["args"], rec["config"]["data"]
    spec, source, cache, revision = load_data(rec, args)
    plan = plan_splits(spec, source, cache, revision, a["val_fraction"], a["split_seed"], a["train_fraction"])
    keys = ("num_classes", "class_names_hash", "train_size", "val_size", "train_indices_hash", "val_indices_hash")
    differ = [k for k in keys if plan.record[k] != recorded[k]]
    if short_hash(plan.class_names) != recorded["class_names_hash"]:
        differ.append("class names")
    overlap = (len(np.intersect1d(plan.train_indices, plan.val_indices))
               if plan.val_data is plan.train_data else 0)
    if differ or overlap:
        report.add("splits", "FAIL", f"re-derived from the dataset, these differ: {', '.join(differ) or '-'}; "
                                     f"images in both training and validation: {overlap}")
    else:
        report.add("splits", "PASS", f"{source or spec.hub_id}: {recorded['num_classes']} classes, "
                                     f"{recorded['train_size']} training and {recorded['val_size']} validation "
                                     "images re-derived from the dataset match the record; no overlap")
    return spec, source, cache, revision


def check_test_set(rec, data, report):
    from fgvc_data.hub import load_split, read_labels

    spec, source, cache, revision = data
    test = load_split(spec, rec["config"]["data"]["test_split"], source, cache, revision)
    labels = read_labels(test, spec)
    pred = rec["pred"]
    if np.array_equal(pred["indices"], np.arange(len(test))) and np.array_equal(pred["labels"], labels):
        report.add("test set", "PASS", f"predictions for all {len(test)} images of the '{spec.test_split}' split, "
                                       "in order, with the dataset's labels")
    else:
        report.add("test set", "FAIL", f"predictions ({len(pred['labels'])} images) do not match the "
                                       f"'{spec.test_split}' split ({len(test)} images) and its labels")
    return test


def check_metrics(rec, report):
    """Recompute every reported metric from the saved float16 logits; returns ambiguity per head."""
    pred, reported = rec["pred"], rec["metrics"]["heads"]
    labels = pred["labels"].astype(np.int64)
    if not np.array_equal(pred["indices"], np.arange(len(labels))):
        report.add("metrics", "FAIL", "the saved predictions do not cover image positions 0..N-1 in order")
    ambiguity = {}
    for head, m in reported.items():
        if head not in pred:
            report.add("metrics", "FAIL", f"head '{head}': no saved logits")
            continue
        stored = pred[head]
        x = stored.astype(np.float64)
        n, k = x.shape
        margin = rounding_margin(stored)
        logp = log_softmax(x)
        p = np.exp(logp)
        sure1, maybe1 = topk_bounds(x, labels, 1, margin)
        sure5, maybe5 = topk_bounds(x, labels, min(5, k), margin)
        amb1 = maybe1 & ~sure1
        ambiguity[head] = amb1
        count1 = round(m["top1"] * n / 100)
        conf = p.max(axis=1)
        counts = np.bincount(labels, minlength=k)
        present = counts > 0
        checks = []

        def close(name, value, target, tol):
            checks.append((name, abs(value - target) <= tol + 1e-9, value, target, tol))

        checks.append(("n", m["n"] == n, n, m["n"], 0))
        checks.append(("top-1 count", int(sure1.sum()) <= count1 <= int(maybe1.sum()) and
                       abs(count1 * 100 / n - m["top1"]) < 1e-9, count1, (int(sure1.sum()), int(maybe1.sum())), 0))
        count5 = round(m["top5"] * n / 100)
        checks.append(("top-5 count", int(sure5.sum()) <= count5 <= int(maybe5.sum()), count5,
                       (int(sure5.sum()), int(maybe5.sum())), 0))
        acc = count1 / n
        close("top-1 SE", 100 * math.sqrt(acc * (1 - acc) / n), m["top1_se"], 0)
        centre = (acc + Z95 ** 2 / (2 * n)) / (1 + Z95 ** 2 / n)
        half = Z95 * math.sqrt(acc * (1 - acc) / n + Z95 ** 2 / (4 * n * n)) / (1 + Z95 ** 2 / n)
        close("top-1 95% interval low", 100 * (centre - half), m["top1_ci95"][0], 0)
        close("top-1 95% interval high", 100 * (centre + half), m["top1_ci95"][1], 0)
        close("NLL", float(-logp[np.arange(n), labels].mean()), m["nll"], float(margin.mean()))
        close("Brier", float(((p - np.eye(k)[labels]) ** 2).sum(axis=1).mean()), m["brier"], 4 * float(margin.mean()))
        close("mean confidence", 100 * float(conf.mean()), m["mean_confidence"], 100 * float((conf * margin).mean()))
        # Balanced accuracy: an image whose prediction rounding could flip moves its class by 100 / images
        correct = x.argmax(axis=1) == labels
        per_class = 100 * np.bincount(labels[correct], minlength=k)[present] / counts[present]
        close("balanced top-1", float(per_class.mean()), m["balanced_top1"],
              float((100 / counts[labels[amb1]]).sum() / present.sum()))
        # ECE: an image changes it by at most 1/N when its correctness flips and 2/N when it changes bin
        edges = np.linspace(0, 1, ECE_BINS + 1)
        near_edge = (np.abs(conf[:, None] - edges[None, :]) <= conf[:, None] * margin[:, None] * 2).any(axis=1)
        ece = 0.0
        for lo, hi in zip(edges[:-1], edges[1:]):
            b = (conf > lo) & (conf <= hi)
            if b.any():
                ece += b.mean() * abs(correct[b].mean() - conf[b].mean())
        close("ECE", 100 * ece, m["ece"],
              100 * ((amb1.sum() + 2 * near_edge.sum()) / n + float((conf * margin).mean()) * 2))
        if not amb1.any():
            entropy = -(p * logp).sum(axis=1) / math.log(k)
            tol = 4 * float(margin.max()) / math.log(k)
            for name, sel in (("entropy_correct", correct), ("entropy_error", ~correct)):
                if m.get(name) is not None and sel.any():
                    close(name.replace("_", " of ").replace("of correct", "of correct predictions")
                          .replace("of error", "of errors"), float(entropy[sel].mean()), m[name], tol)
        bad = [c for c in checks if not c[1]]
        name = HEAD_NAMES.get(head, head)
        if bad:
            report.add("metrics", "FAIL", f"head '{name}': " + "; ".join(
                f"{c[0]} recomputed {c[2]}, reported {c[3]}" for c in bad))
        else:
            report.add("metrics", "PASS",
                       f"head '{name}': {len(checks)} reported values recomputed from the saved predictions "
                       f"(top-1 {m['top1']:.2f}% = {count1}/{n} images; {int(amb1.sum())} images whose prediction "
                       "float16 rounding could change)")
    return ambiguity


def check_tables(rec, report, runner=None):
    """Tables against the saved predictions; with `runner` (the run's verified weights), exactly."""
    folder, metrics, pred = rec["dir"] / "test", rec["metrics"], rec["pred"]
    labels = pred["labels"].astype(np.int64)
    n = len(labels)
    cm = np.loadtxt(folder / "confusion.csv", delimiter=",", dtype=np.int64, ndmin=2)
    k = cm.shape[0]
    problems = []
    if not np.array_equal(cm.sum(axis=1), np.bincount(labels, minlength=k)):
        problems.append("confusion matrix rows do not match the test labels")
    top1 = metrics["heads"]["logits"]["top1"]
    if abs(100 * np.trace(cm) / n - top1) > 1e-9:
        problems.append(f"confusion matrix gives top-1 {100 * np.trace(cm) / n:.4f}%, reported {top1:.4f}%")

    # The predicted class of an image is known from its float16 logits unless two classes are within
    # rounding of each other; those images are run again from the weights, at full precision.
    stored = pred["logits"]
    predicted = stored.astype(np.float64).argmax(axis=1)
    unsure = np.flatnonzero(ambiguous_argmax(stored))
    resolved = runner is not None
    if resolved and len(unsure):
        out = runner(pred["indices"][unsure], desc="resolve")
        new = out["heads"]["logits"].astype(np.float64)
        margin = rounding_margin(stored[unsure])[:, None]
        if not np.array_equal(out["indices"], pred["indices"][unsure]):
            problems.append("recomputed image positions differ")
        elif (np.abs(new - stored[unsure].astype(np.float64)) > margin + 1e-4 * np.maximum(1, np.abs(new))).any():
            problems.append("recomputed logits of the images float16 cannot resolve differ from the saved ones")
        else:
            predicted[unsure] = new.argmax(axis=1)
    if resolved:
        rebuilt = np.zeros_like(cm)
        np.add.at(rebuilt, (labels, predicted), 1)
        moved = int(np.abs(rebuilt - cm).sum()) // 2
        if moved:
            problems.append(f"the confusion matrix differs from the predictions in {moved} images, with the {len(unsure)} "
                            "images float16 cannot resolve recomputed from the weights")
    else:
        moved = int(np.abs(np.bincount(predicted, minlength=k) - cm.sum(axis=0)).sum())
        if moved > 2 * len(unsure):
            problems.append(f"predicted-class counts differ from the saved predictions by {moved} (float16 rounding "
                            f"allows {2 * len(unsure)}: {len(unsure)} images whose predicted class it could change)")
    rows = read_csv(folder / "per_class.csv")
    names = [r["name"] for r in rows]
    if short_hash(names) != rec["config"]["data"]["class_names_hash"]:
        problems.append("class names in per_class.csv do not match the recorded class names")
    for i, r in enumerate(rows):
        imgs = int(cm[i].sum())
        if int(r["images"]) != imgs or (imgs and abs(float(r["top1"]) - 100 * cm[i, i] / imgs) > 0.005 + 1e-9):
            problems.append(f"per_class.csv row {i} disagrees with the confusion matrix")
            break
    for row in metrics.get("per_category", []):
        ids = [i for i, name in enumerate(names) if generic_category(name) == row["category"].lower()]
        hit, n_true, n_pred = int(cm[ids, ids].sum()), int(cm[ids].sum()), int(cm[:, ids].sum())
        prec = 100 * hit / n_pred if n_pred else 0.0
        rec_ = 100 * hit / n_true if n_true else 0.0
        f1 = 2 * prec * rec_ / (prec + rec_) if prec + rec_ else 0.0
        if (len(ids), n_true) != (row["classes"], row["images"]) or max(
                abs(prec - row["precision"]), abs(rec_ - row["recall"]), abs(f1 - row["f1"])) > 1e-9:
            problems.append(f"per-category scores of '{row['category']}' disagree with the confusion matrix")
    if problems:
        report.add("tables", "FAIL", "; ".join(problems))
    else:
        cats = len(metrics.get("per_category", []))
        how = (f"equals, cell by cell, the matrix built from the saved predictions ({len(unsure)} images whose predicted "
               "class float16 cannot resolve recomputed from the weights)" if resolved else
               f"matches the saved predictions within float16 rounding ({len(unsure)} images whose predicted class it "
               "could change; add --checkpoint and --recompute to resolve them)")
        report.add("tables", "PASS", f"confusion matrix ({k} x {k}) {how}; per-class table and {cats} per-category rows "
                                     "agree with it and with the reported top-1")


class CheckpointRunner:
    """The checkpoint, loaded once, run on chosen test images as the run's evaluation ran them."""

    def __init__(self, rec, args, test_data):
        from models import load_checkpoint
        from utils.runtime import default_placement

        self.args, self.run_args = args, rec["config"]["args"]
        self.spec, self.test = test_data
        self.placement = default_placement()
        self.model, self.config, self.ckpt = load_checkpoint(Path(args.checkpoint), self.placement)

    def __call__(self, positions, desc="recompute"):
        from evaluation.runner import collect_outputs
        from fgvc_data.hub import HubImageDataset
        from utils.runtime import make_loader

        a = self.run_args
        dataset = HubImageDataset(self.test, self.spec, np.asarray(positions), train=False, img_size=a["img_size"],
                                  crop_size=a["crop_size"])
        loader = make_loader(dataset, self.args.batch_size, shuffle=False, workers=0)
        return collect_outputs(self.model, loader, self.placement, a["precision"], desc=desc)


def expected_weights(rec):
    return ((rec["manifest"] or {}).get("weights", {}).get("best.pth", {}).get("sha256"))


def check_weights(rec, args, digest, runner, report):
    ckpt = Path(args.checkpoint)
    expected = expected_weights(rec)
    if expected is None:
        report.add("weights", "WARN", "no hash of best.pth in MANIFEST.json: the checkpoint cannot be matched to the run")
    elif digest == expected:
        report.add("weights", "PASS", f"{ckpt.name} matches the SHA-256 of the run's best.pth")
    else:
        report.add("weights", "FAIL", f"{ckpt.name} is not the run's best.pth (SHA-256 differs)")
    if not args.recompute:
        return
    if rec["config"]["args"].get("cache_features"):
        report.add("weights", "SKIP", "cached-feature runs are re-scored with evaluate.py, not here")
        return
    if runner is None:
        report.add("weights", "SKIP", "recomputing predictions needs the data (--data-dir or --data-source)")
        return
    n = len(runner.test)
    positions = (np.arange(n) if args.recompute == "all"
                 else np.unique(np.linspace(0, n - 1, min(int(args.recompute), n)).round().astype(np.int64)))
    same_model = all(runner.config.get(key) == rec["config"]["model"].get(key)
                     for key in ("mode", "backbone", "top_k", "head_conv", "head_conv_padding"))
    out = runner(positions, desc="recompute")
    problems = [] if same_model else ["the checkpoint's model configuration differs from the run's"]
    if runner.ckpt.get("epoch") != rec["test"]["epoch"]:
        problems.append(f"checkpoint epoch {runner.ckpt.get('epoch')}, tested epoch {rec['test']['epoch']}")
    if not np.array_equal(out["indices"], positions):
        problems.append("recomputed image positions differ")
    exact = []
    for head, new in out["heads"].items():
        stored = rec["pred"][head][positions]
        margin = rounding_margin(stored)[:, None]
        diff = np.abs(new.astype(np.float64) - stored.astype(np.float64))
        if (diff > margin + 1e-4 * np.maximum(1, np.abs(new))).any():
            problems.append(f"head '{head}': recomputed logits differ from the saved ones by up to {diff.max():.4g}")
        exact.append(float((new.astype(np.float16) == stored).mean()))
    if problems:
        report.add("weights", "FAIL", "; ".join(problems))
    else:
        report.add("weights", "PASS", f"running the checkpoint again on {len(positions)} test images reproduces the "
                                      f"saved logits of every head to float16 rounding "
                                      f"({100 * min(exact):.1f}% bit-identical in float16)")


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("record", help="Run record folder (records/<dataset>/<mode>/seed<k>) or a run folder")
    ap.add_argument("--data-dir", help="Folder with the dataset cache (hub/); enables the data checks")
    ap.add_argument("--data-source", help="Dataset folder or Hub id, if not the one the run used")
    ap.add_argument("--checkpoint", help="best.pth of the run, to check its hash")
    ap.add_argument("--recompute", help="With --checkpoint: re-run N evenly spaced test images, or 'all'")
    ap.add_argument("--batch-size", type=int, default=4, help="Batch size for --recompute")
    ap.add_argument("--report", help="Also write the results as a Markdown table to this file")
    args = ap.parse_args(argv)

    rec = load_record(args.record)
    cfg, m = rec["config"], rec["metrics"]["heads"]["logits"]
    print(f"Verifying {args.record}")
    print(f"{cfg['args']['dataset']} | {cfg['args']['mode']} | {cfg['args']['backbone']} | {cfg['protocol']['tag']} | "
          f"reported test top-1 {m['top1']:.2f}% on {m['n']} images\n")

    report = Report()
    check_files(rec, report)
    check_code(rec, report)
    check_protocol(rec, report)
    check_selection(rec, report)
    check_training(rec, report)
    test_data = None
    if args.data_dir or args.data_source:
        data = check_splits(rec, args, report)
        test_data = (data[0], check_test_set(rec, data, report))
    else:
        report.add("splits", "SKIP", "needs the data: add --data-dir (or --data-source)")
        report.add("test set", "SKIP", "needs the data: add --data-dir (or --data-source)")
    check_metrics(rec, report)
    digest = sha256_file(args.checkpoint) if args.checkpoint else None
    runner = None
    if args.checkpoint and args.recompute and test_data is not None and not cfg["args"].get("cache_features"):
        runner = CheckpointRunner(rec, args, test_data)
    # only the run's own weights may settle what float16 storage leaves open
    check_tables(rec, report, runner if digest is not None and digest == expected_weights(rec) else None)
    if args.checkpoint:
        check_weights(rec, args, digest, runner, report)
    else:
        report.add("weights", "SKIP", "needs the run's best.pth: add --checkpoint (and --recompute N)")

    print(report.text())
    fails = sum(s == "FAIL" for _, s, _ in report.rows)
    print(f"\n{'FAILED: ' + str(fails) + ' check(s) failed' if fails else 'All checks that ran passed'} "
          f"({sum(s == 'SKIP' for _, s, _ in report.rows)} skipped, {sum(s == 'WARN' for _, s, _ in report.rows)} warnings)")
    if args.report:
        Path(args.report).write_text(report.markdown() + "\n", encoding="utf-8")
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
