"""Copy a finished run's record into the repository, with MANIFEST.json, so that it can be verified.

    python scripts/export_record.py runs/cub/swin_cnn/seed0       # -> records/cub/swin_cnn/seed0/
    python verify.py records/cub/swin_cnn/seed0 --data-dir datasets

Every file of the run is copied unchanged except the weights (best.pth, last.pth), which are too large
for the repository; they are hashed instead, so a copy shared later can be matched to the run.
MANIFEST.json holds:
  files     SHA-256 and size of every copied file
  weights   SHA-256 and size of best.pth and last.pth
  code      SHA-256 of every code file a training run executes, the commit recorded by the run,
            the code files whose modification time is later than the start of the run and, for a run
            started from a clean checkout, the code files whose content differs from its commit
  redactions  with --redact-local only: every field changed in the published copy and the SHA-256
            of the file as the run wrote it
The dates of the run's start and of the export are given as days.

--redact-local publishes local details in a neutral form: absolute folder paths of this computer
become <local data folder>, <local run folder> or <local dataset folder>, library versions lose
their build tag (2.0.0+abc -> 2.0.0), and the per-epoch timing field of the history files is left
out, as it is not a result. No other field can change; verify.py fails a record whose redactions
touch anything else.

An existing record is never overwritten, except with --refresh: it publishes the record's files again
from the run under the current rules, after checking that each file of the run is still the one first
exported. The code and weights sections of MANIFEST.json are kept as first written.
"""

import argparse
import csv
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.repro import git_revision, read_json, write_json  # noqa: E402
from verify import (TIMING_FIELDS, WEIGHTS, code_files, differs_from_commit, record_files,  # noqa: E402
                    sha256_file)

REQUIRED = ("config.json", "history.jsonl", "test_metrics.json", "test/metrics.json", "test/predictions.npz",
            "test/confusion.csv", "test/per_class.csv")


def local_prefixes(args):
    """(absolute local path, placeholder), most specific first."""
    pairs = [(args.get("output_dir"), "<local run folder>"), (args.get("data_dir"), "<local data folder>"),
             (args.get("data_source"), "<local dataset folder>")]
    return [(str(p).replace("\\", "/").rstrip("/"), name) for p, name in pairs
            if p and os.path.isabs(str(p))]


def redact(obj, prefixes, where=""):
    """Copy of a JSON value with local paths replaced and library build tags removed; (copy, changes)."""
    changes = []

    def walk(o, path):
        if isinstance(o, dict):
            return {k: walk(v, f"{path}.{k}" if path else k) for k, v in o.items()}
        if isinstance(o, list):
            return [walk(v, f"{path}[{i}]") for i, v in enumerate(o)]
        if isinstance(o, str):
            norm = o.replace("\\", "/")
            for prefix, name in prefixes:
                if norm == prefix or norm.startswith(prefix + "/"):
                    changes.append({"field": path, "change": "local path", "replacement": name})
                    return name + norm[len(prefix):]
            if path.startswith("software.") and "+" in o:
                changes.append({"field": path, "change": "build tag removed"})
                return o.split("+", 1)[0]
        return o

    return walk(obj, where), changes


def redact_file(path, prefixes):
    """Rewrite a .json / .jsonl file, or the history .csv, in place; returns its changes (empty: file untouched)."""
    history = path.stem == "history"
    if path.suffix == ".csv":
        return drop_timing_columns(path) if history else []
    if path.suffix not in (".json", ".jsonl"):
        return []
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        lines, changes = [], []
        for i, line in enumerate(text.splitlines()):
            if not line.strip():
                continue
            new, ch = redact(json.loads(line), prefixes)
            if history:
                for key in TIMING_FIELDS:
                    if key in new:
                        del new[key]
                        ch.append({"field": key, "change": "timing removed"})
            lines.append(json.dumps(new))
            changes += [{**c, "field": f"line {i + 1}: {c['field']}"} for c in ch]
        if changes:
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return changes
    new, changes = redact(json.loads(text), prefixes)
    if changes:
        write_json(path, new)
    return changes


def drop_timing_columns(path):
    """Remove the timing columns of a history .csv; every other cell is kept as written."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    drop = [i for i, name in enumerate(rows[0]) if name in TIMING_FIELDS] if rows else []
    if not drop:
        return []
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([v for i, v in enumerate(row) if i not in drop] for row in rows)
    return [{"field": f"column {rows[0][i]}", "change": "timing removed"} for i in drop]


def publish(run, dest, rels, prefixes, redact_local):
    """Copy files of the run to the record, redacted if asked; (files, redactions) for MANIFEST.json."""
    files, redactions = {}, {}
    for rel in rels:
        src, out = run / rel, dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)
        digest = sha256_file(src)
        if sha256_file(out) != digest:
            raise SystemExit(f"copy of {rel} differs from the original")
        if redact_local:
            changes = redact_file(out, prefixes)
            if changes:
                redactions[rel] = {"original_sha256": digest, "changes": changes}
        files[rel] = {"sha256": sha256_file(out), "bytes": out.stat().st_size}
    return files, redactions


def refresh(run, dest, prefixes, redact_local):
    """Publish an existing record's files again from the run; returns the redactions."""
    manifest = read_json(dest / "MANIFEST.json")
    first = manifest.get("redactions") or {}
    for rel, entry in manifest["files"].items():
        expected = first[rel]["original_sha256"] if rel in first else entry["sha256"]
        if not (run / rel).exists() or sha256_file(run / rel) != expected:
            raise SystemExit(f"{run / rel} is not the file first exported to {dest}; nothing was changed")
    files, redactions = publish(run, dest, list(manifest["files"]), prefixes, redact_local)
    manifest.update(files=files, redactions=redactions, created=manifest["created"][:10],
                    republished=day(datetime.now(timezone.utc).timestamp()))
    manifest["run"]["started"] = manifest["run"]["started"][:10]
    write_json(dest / "MANIFEST.json", manifest)
    return redactions


def report_redactions(redactions):
    for rel, r in redactions.items():
        print(f"Published {rel} with {len(r['changes'])} disclosed change(s): "
              + ", ".join(f"{c['field']} ({c['change']})" for c in r["changes"]))


def day(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).date().isoformat()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="Folder of a finished run (with test_metrics.json)")
    ap.add_argument("--to", help="Record folder (default: records/<dataset>/<mode>/seed<k>)")
    ap.add_argument("--redact-local", action="store_true",
                    help="Publish local folder paths, library build tags and the timing field in a neutral form "
                         "(disclosed)")
    ap.add_argument("--refresh", action="store_true",
                    help="Publish an existing record again from the run, keeping its code and weights sections")
    args = ap.parse_args(argv)

    run = Path(args.run)
    missing = [f for f in REQUIRED if not (run / f).exists()]
    if missing:
        raise SystemExit(f"{run} is not a finished run; missing: {', '.join(missing)}")
    config = read_json(run / "config.json")
    a = config["args"]
    dest = Path(args.to) if args.to else ROOT / "records" / a["dataset"] / a["mode"] / f"seed{a['seed']}"
    prefixes = local_prefixes(a)
    if args.refresh:
        if not (dest / "MANIFEST.json").exists():
            raise SystemExit(f"{dest} holds no record to refresh")
        report_redactions(refresh(run, dest, prefixes, args.redact_local))
        print(f"Record {dest} published again; code and weights sections unchanged")
        return
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"{dest} already holds a record; it is never overwritten (see --refresh)")

    files, redactions = publish(run, dest, record_files(run), prefixes, args.redact_local)
    weights = {w: {"sha256": sha256_file(run / w), "bytes": (run / w).stat().st_size}
               for w in WEIGHTS if (run / w).exists()}

    # config.json is written when a run starts (or resumes); code changed after that did not run
    started = (run / "config.json").stat().st_mtime
    code = code_files()
    run_code = config.get("code") or {}
    clean = bool(run_code.get("commit")) and run_code.get("local_changes") is False
    differs = differs_from_commit(run_code["commit"]) if clean else None
    manifest = {
        "created": day(datetime.now(timezone.utc).timestamp()),
        "run": {"dataset": a["dataset"], "mode": a["mode"], "seed": a["seed"], "started": day(started),
                "protocol": config["protocol"]["tag"]},
        "files": files,
        "weights": weights,
        "redactions": redactions,
        "code": {"files": {rel: sha256_file(path) for rel, path in code.items()},
                 "modified_after_run_start": sorted(rel for rel, path in code.items() if path.stat().st_mtime > started),
                 "differs_from_run_commit": differs,
                 "run_commit": config.get("code"), "export_commit": git_revision()},
    }
    write_json(dest / "MANIFEST.json", manifest)
    late = manifest["code"]["modified_after_run_start"]
    print(f"Record written to {dest}: {len(files)} files, weights hashed: {', '.join(weights) or 'none'}")
    print(f"Code files with a modification time after the run started: {len(late)}")
    if differs is None:
        print("Content compared with the run's commit: not possible (no git, or the run had local changes)")
    else:
        print(f"Code files whose content differs from the run's commit {run_code['commit'][:7]}: "
              f"{', '.join(differs) if differs else 'none'}")
    report_redactions(redactions)


if __name__ == "__main__":
    main()
