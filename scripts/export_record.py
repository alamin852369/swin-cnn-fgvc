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

--redact-local publishes local details in a neutral form: absolute folder paths of this computer
become <local data folder>, <local run folder> or <local dataset folder>, and library versions
lose their build tag (2.0.0+abc -> 2.0.0). No other field can change; verify.py fails a record whose
redactions touch anything else. An existing record is never overwritten.
"""

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.repro import git_revision, read_json, write_json  # noqa: E402
from verify import WEIGHTS, code_files, differs_from_commit, record_files, sha256_file  # noqa: E402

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
    """Rewrite a .json / .jsonl file in place; returns its changes (empty: file untouched)."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        lines, changes = [], []
        for i, line in enumerate(text.splitlines()):
            if not line.strip():
                continue
            new, ch = redact(json.loads(line), prefixes)
            lines.append(json.dumps(new))
            changes += [{**c, "field": f"line {i + 1}: {c['field']}"} for c in ch]
        if changes:
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return changes
    new, changes = redact(json.loads(text), prefixes)
    if changes:
        write_json(path, new)
    return changes


def iso(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat(timespec="seconds")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="Folder of a finished run (with test_metrics.json)")
    ap.add_argument("--to", help="Record folder (default: records/<dataset>/<mode>/seed<k>)")
    ap.add_argument("--redact-local", action="store_true",
                    help="Publish local folder paths and library build tags in a neutral form (disclosed)")
    args = ap.parse_args(argv)

    run = Path(args.run)
    missing = [f for f in REQUIRED if not (run / f).exists()]
    if missing:
        raise SystemExit(f"{run} is not a finished run; missing: {', '.join(missing)}")
    config = read_json(run / "config.json")
    a = config["args"]
    dest = Path(args.to) if args.to else ROOT / "records" / a["dataset"] / a["mode"] / f"seed{a['seed']}"
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"{dest} already holds a record; it is never overwritten")

    files, redactions = {}, {}
    prefixes = local_prefixes(a)
    for rel in record_files(run):
        src, out = run / rel, dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)
        digest = sha256_file(src)
        if sha256_file(out) != digest:
            raise SystemExit(f"copy of {rel} differs from the original")
        if args.redact_local and out.suffix in (".json", ".jsonl"):
            changes = redact_file(out, prefixes)
            if changes:
                redactions[rel] = {"original_sha256": digest, "changes": changes}
        files[rel] = {"sha256": sha256_file(out), "bytes": out.stat().st_size}
    weights = {w: {"sha256": sha256_file(run / w), "bytes": (run / w).stat().st_size}
               for w in WEIGHTS if (run / w).exists()}

    # config.json is written when a run starts (or resumes); code changed after that did not run
    started = (run / "config.json").stat().st_mtime
    code = code_files()
    run_code = config.get("code") or {}
    clean = bool(run_code.get("commit")) and run_code.get("local_changes") is False
    differs = differs_from_commit(run_code["commit"]) if clean else None
    manifest = {
        "created": iso(datetime.now(timezone.utc).timestamp()),
        "run": {"dataset": a["dataset"], "mode": a["mode"], "seed": a["seed"], "started": iso(started),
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
    for rel, r in redactions.items():
        print(f"Published {rel} with {len(r['changes'])} disclosed change(s): "
              + ", ".join(f"{c['field']} ({c['change']})" for c in r["changes"]))


if __name__ == "__main__":
    main()
