"""verify.py accepts a genuine run record and catches edited results, logs and predictions."""

import json
import shutil
import subprocess

import numpy as np
import pytest
from conftest import FAST

import train
import verify
from evaluation.metrics import classification_metrics, confusion_matrix
from scripts import export_record


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory, tiny_cub):
    out = tmp_path_factory.mktemp("run") / "swin_cnn"
    train.main(["--dataset", "cub", "--data-source", tiny_cub, "--output-dir", str(out), "--epochs", "2",
                "--val-fraction", "0.34", *FAST])
    return out


@pytest.fixture
def record(tmp_path, finished_run):
    dest = tmp_path / "record"
    export_record.main([str(finished_run), "--to", str(dest)])
    return dest


def verify_record(record, tiny_cub, *extra):
    report = tmp = record.parent / "report.md"
    code = verify.main([str(record), "--data-source", tiny_cub, "--report", str(tmp), *extra])
    rows = [line.split(" | ") for line in report.read_text(encoding="utf-8").splitlines()[2:]]
    return code, {(r[0].strip("| "), r[1]) for r in rows}


def statuses(rows, check):
    return {status for name, status in rows if name == check}


def reseal(record):
    """Update MANIFEST.json after an edit, as someone hiding the edit would."""
    manifest = json.loads((record / "MANIFEST.json").read_text(encoding="utf-8"))
    for rel in manifest["files"]:
        manifest["files"][rel]["sha256"] = verify.sha256_file(record / rel)
    (record / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_genuine_record_passes_every_check(record, finished_run, tiny_cub):
    code, rows = verify_record(record, tiny_cub, "--checkpoint", str(finished_run / "best.pth"), "--recompute", "all")
    assert code == 0
    for check in ("files", "code", "protocol", "selection", "training", "splits", "test set", "metrics", "tables",
                  "weights"):
        assert statuses(rows, check) == {"PASS"}, (check, rows)
    assert not (record / "best.pth").exists() and not (record / "last.pth").exists()


def test_record_is_never_overwritten(record, finished_run):
    with pytest.raises(SystemExit):
        export_record.main([str(finished_run), "--to", str(record)])


def test_edited_metric_is_caught_even_with_a_resealed_manifest(record, tiny_cub):
    for name in ("test/metrics.json", "test_metrics.json"):
        data = json.loads((record / name).read_text(encoding="utf-8"))
        heads = data["metrics"]["heads"] if name == "test_metrics.json" else data["heads"]
        heads["logits"]["top1"] += 25.0
        (record / name).write_text(json.dumps(data), encoding="utf-8")
    code, rows = verify_record(record, tiny_cub)
    assert code == 1 and "FAIL" in statuses(rows, "files")
    reseal(record)
    code, rows = verify_record(record, tiny_cub)
    assert code == 1 and statuses(rows, "files") == {"PASS"}
    assert "FAIL" in statuses(rows, "metrics") and "FAIL" in statuses(rows, "tables")


def test_edited_training_log_is_caught(record, tiny_cub):
    lines = (record / "steps.csv").read_text(encoding="utf-8").splitlines()
    cells = lines[1].split(",")
    cells[3] = f"{float(cells[3]) * 0.5:.5f}"  # halve the first step's loss
    lines[1] = ",".join(cells)
    (record / "steps.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    reseal(record)
    code, rows = verify_record(record, tiny_cub)
    assert code == 1 and statuses(rows, "training") == {"FAIL"}


def test_consistently_forged_predictions_are_caught_by_the_weights(record, finished_run, tiny_cub):
    # Make every prediction correct and rewrite every derived file to match
    path = record / "test" / "predictions.npz"
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    labels = arrays["labels"]
    for head in ("logits", "local_logits"):
        forged = np.zeros_like(arrays[head], dtype=np.float32)
        forged[np.arange(len(labels)), labels] = 8.0
        arrays[head] = forged.astype(np.float16)
    np.savez_compressed(path, **arrays)
    metrics = json.loads((record / "test" / "metrics.json").read_text(encoding="utf-8"))
    for head in ("logits", "local_logits"):
        metrics["heads"][head] = classification_metrics(arrays[head].astype(np.float32), labels)
    metrics.pop("per_category", None)
    (record / "test" / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    test = json.loads((record / "test_metrics.json").read_text(encoding="utf-8"))
    test["metrics"] = metrics
    (record / "test_metrics.json").write_text(json.dumps(test), encoding="utf-8")
    k = arrays["logits"].shape[1]
    np.savetxt(record / "test" / "confusion.csv", confusion_matrix(labels, labels, k), fmt="%d", delimiter=",")
    rows = (record / "test" / "per_class.csv").read_text(encoding="utf-8").splitlines()
    rows = [rows[0]] + [",".join(r.split(",")[:3] + ["100.00"]) for r in rows[1:]]
    (record / "test" / "per_class.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    reseal(record)

    code, rows = verify_record(record, tiny_cub)  # without the weights, the forgery is self-consistent
    assert statuses(rows, "metrics") == {"PASS"} and statuses(rows, "tables") == {"PASS"}
    code, rows = verify_record(record, tiny_cub, "--checkpoint", str(finished_run / "best.pth"), "--recompute", "all")
    assert code == 1 and "FAIL" in statuses(rows, "weights")


def test_unknown_checkpoint_is_caught(record, finished_run, tiny_cub, tmp_path):
    other = tmp_path / "other.pth"
    shutil.copy(finished_run / "last.pth", other)
    code, rows = verify_record(record, tiny_cub, "--checkpoint", str(other))
    assert code == 1 and "FAIL" in statuses(rows, "weights")


def test_redacted_record_discloses_local_details_and_still_verifies(tmp_path, finished_run, tiny_cub):
    dest = tmp_path / "redacted"
    export_record.main([str(finished_run), "--to", str(dest), "--redact-local"])
    text = (dest / "config.json").read_text(encoding="utf-8")
    assert str(finished_run).replace("\\", "/") not in text.replace("\\\\", "/")
    assert not [v for v in json.loads(text).get("software", {}).values() if "+" in str(v)]
    manifest = json.loads((dest / "MANIFEST.json").read_text(encoding="utf-8"))
    changed = {c["field"] for c in manifest["redactions"]["config.json"]["changes"]}
    assert {"args.output_dir", "args.data_source"} <= changed
    assert manifest["redactions"]["config.json"]["original_sha256"] == verify.sha256_file(finished_run / "config.json")
    # the per-epoch timing is left out of both history files, and disclosed; dates carry no time of day
    for line in (dest / "history.jsonl").read_text(encoding="utf-8").splitlines():
        assert "seconds" not in json.loads(line)
    assert "seconds" not in (dest / "history.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert {c["change"] for c in manifest["redactions"]["history.csv"]["changes"]} == {"timing removed"}
    assert len(manifest["created"]) == len(manifest["run"]["started"]) == 10
    code, rows = verify_record(dest, tiny_cub, "--checkpoint", str(finished_run / "best.pth"), "--recompute", "4")
    assert code == 0 and ("files", "NOTE") in rows
    for check in ("protocol", "selection", "training", "splits", "test set", "metrics", "tables", "weights"):
        assert statuses(rows, check) == {"PASS"}, (check, rows)


def test_refresh_republishes_a_record_and_keeps_its_code_section(tmp_path, finished_run, tiny_cub):
    run, dest = tmp_path / "run", tmp_path / "record"
    shutil.copytree(finished_run, run)          # the run is edited below; the shared one stays intact
    export_record.main([str(run), "--to", str(dest)])
    before = json.loads((dest / "MANIFEST.json").read_text(encoding="utf-8"))
    export_record.main([str(run), "--to", str(dest), "--redact-local", "--refresh"])
    after = json.loads((dest / "MANIFEST.json").read_text(encoding="utf-8"))
    assert after["code"] == before["code"] and after["weights"] == before["weights"]
    assert "history.jsonl" in after["redactions"] and "republished" in after
    code, rows = verify_record(dest, tiny_cub)
    assert code == 0 and ("files", "NOTE") in rows
    # a run file that is no longer the one exported stops the refresh before anything is written
    (run / "history.csv").write_text("edited\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        export_record.main([str(run), "--to", str(dest), "--redact-local", "--refresh"])
    assert json.loads((dest / "MANIFEST.json").read_text(encoding="utf-8")) == after


@pytest.mark.parametrize("rel, change", [("test/metrics.json", {"field": "heads.logits.top1", "change": "rounded"}),
                                         ("test/metrics.json", {"field": "seconds", "change": "timing removed"}),
                                         ("history.jsonl", {"field": "line 1: val_top1", "change": "timing removed"})])
def test_redaction_of_a_result_field_is_caught(record, tiny_cub, rel, change):
    manifest = json.loads((record / "MANIFEST.json").read_text(encoding="utf-8"))
    manifest["redactions"] = {rel: {"original_sha256": "0" * 64, "changes": [change]}}
    (record / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    code, rows = verify_record(record, tiny_cub)
    assert code == 1 and "FAIL" in statuses(rows, "files")


def test_float16_ties_are_resolved_from_the_weights(record):
    rec = verify.load_record(record)
    stored = rec["pred"]["logits"]
    assert not verify.ambiguous_argmax(stored).any()  # the tiny run's predicted classes are all clear
    i = 0
    best, runner_up = np.argsort(stored[i].astype(np.float64))[::-1][:2]
    logits = stored.copy()
    logits[i, [best, runner_up]] = stored[i, best]  # a float16 tie: the stored argmax may now move
    rec["pred"]["logits"] = logits
    row = {int(p): r for r, p in enumerate(rec["pred"]["indices"])}

    def weights_preferring(cls):  # stands in for running the checkpoint at full precision
        def run(positions, desc=""):
            rows = [row[int(p)] for p in positions]
            new = logits[rows].astype(np.float32)
            new[rows.index(i), cls] += np.float32(verify.rounding_margin(logits[[i]])[0] / 4)
            return {"indices": np.asarray(positions), "heads": {"logits": new}}
        return run

    def tables(runner):
        report = verify.Report()
        verify.check_tables(rec, report, runner)
        return {status for _, status, _ in report.rows}

    assert verify.ambiguous_argmax(logits)[i] and verify.ambiguous_argmax(logits).sum() == 1
    assert tables(None) == {"PASS"}  # within the float16 allowance
    assert tables(weights_preferring(best)) == {"PASS"}  # the weights confirm the class in the matrix
    assert tables(weights_preferring(runner_up)) == {"FAIL"}  # the weights contradict it


def test_code_content_is_compared_with_the_run_commit(tmp_path):
    def git(*args):
        return subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
                              cwd=tmp_path, capture_output=True, text=True, check=True).stdout.strip()

    (tmp_path / "models").mkdir()
    (tmp_path / "train.py").write_bytes(b"print('train')\n")
    (tmp_path / "models" / "net.py").write_bytes(b"x = 1\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "run")
    commit = git("rev-parse", "HEAD")
    assert verify.differs_from_commit(commit, tmp_path) == []
    (tmp_path / "train.py").write_bytes(b"print('train')\n")  # rewritten with the same content
    assert verify.differs_from_commit(commit, tmp_path) == []
    (tmp_path / "models" / "net.py").write_bytes(b"x = 2\n")
    (tmp_path / "models" / "extra.py").write_bytes(b"")
    assert verify.differs_from_commit(commit, tmp_path) == ["models/extra.py", "models/net.py"]
    (tmp_path / "train.py").unlink()
    assert verify.differs_from_commit(commit, tmp_path) == ["models/extra.py", "models/net.py", "train.py"]
    assert verify.differs_from_commit("0" * 40, tmp_path) is None


def test_rewritten_code_is_a_note_and_edited_code_a_warning(record, monkeypatch):
    rec = verify.load_record(record)
    rec["config"]["code"] = {"commit": "a" * 40, "local_changes": False}
    rec["manifest"]["code"]["modified_after_run_start"] = ["train.py"]

    def check(differs):
        monkeypatch.setattr(verify, "differs_from_commit", lambda commit, root=verify.ROOT: differs)
        report = verify.Report()
        verify.check_code(rec, report)
        return {status for _, status, _ in report.rows}

    assert check([]) == {"PASS", "NOTE"}  # newer file times, content of the run commit
    assert check(["train.py"]) == {"WARN"}  # content differs from the run commit
