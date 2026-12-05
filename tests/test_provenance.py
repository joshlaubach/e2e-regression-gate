"""Tests for run records (e2egate.provenance) and the scripts that write them."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from e2egate import provenance
from e2egate.data import synthetic
from e2egate.models import qwen_zeroshot as qz
from e2egate.models import schema

REPO = Path(__file__).resolve().parents[1]


def _file(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii")
    return path


def _predicted(tmp_path: Path, name: str, **settings) -> Path:
    """A fake prediction file with its record."""
    index = _file(tmp_path / "index.parquet", "index")
    out = _file(tmp_path / name, name)
    provenance.write_record(out, step="predict", inputs={"cache_index": index}, settings=settings)
    return out


def _scored(tmp_path: Path, name: str, predictions: Path) -> Path:
    out = _file(tmp_path / f"scored-{name}", name)
    provenance.write_record(out, step="score", inputs={"predictions": predictions}, settings={})
    return out


def test_record_holds_versions_hashes_and_the_upstream_record_but_no_paths(tmp_path):
    predictions = _predicted(tmp_path, "p.parquet", hf_revision="abc")
    scores = _scored(tmp_path, "p.parquet", predictions)

    record = provenance.read_record(scores)

    assert record["output"]["sha256"] == provenance.sha256_file(scores)
    assert record["environment"]["packages"]["numpy"]
    upstream = record["inputs"]["predictions"]["run"]
    assert upstream["settings"] == {"hf_revision": "abc"}
    assert upstream["inputs"]["cache_index"]["run"] is None
    assert str(tmp_path) not in json.dumps(record)
    assert str(tmp_path).replace("\\", "/") not in json.dumps(record)


def test_read_record_returns_none_when_there_is_no_record(tmp_path):
    assert provenance.read_record(_file(tmp_path / "p.parquet", "x")) is None


def test_read_record_rejects_a_file_changed_after_it_was_recorded(tmp_path):
    predictions = _predicted(tmp_path, "p.parquet")
    predictions.write_text("changed", encoding="ascii")

    with pytest.raises(provenance.StaleRecordError, match="p.parquet"):
        provenance.read_record(predictions)


def test_comparable_runs_pass_silently(tmp_path):
    a = _scored(tmp_path, "a", _predicted(tmp_path, "a.parquet", hf_revision="abc", quantization=None))
    b = _scored(tmp_path, "b", _predicted(tmp_path, "b.parquet", hf_revision="abc", quantization="nf4"))

    assert provenance.check_comparable(a, b) == []


def test_a_different_model_revision_is_a_mismatch(tmp_path):
    a = _scored(tmp_path, "a", _predicted(tmp_path, "a.parquet", hf_revision="abc"))
    b = _scored(tmp_path, "b", _predicted(tmp_path, "b.parquet", hf_revision="def"))

    with pytest.raises(provenance.ProvenanceMismatch, match="hf_revision"):
        provenance.check_comparable(a, b)


def test_a_different_library_version_is_a_mismatch(tmp_path):
    a = _scored(tmp_path, "a", _predicted(tmp_path, "a.parquet"))
    predictions = _predicted(tmp_path, "b.parquet")
    sidecar = provenance.record_path(predictions)
    record = json.loads(sidecar.read_text(encoding="ascii"))
    record["environment"]["packages"]["transformers"] = "0.0.1"
    sidecar.write_text(json.dumps(record), encoding="ascii")
    b = _scored(tmp_path, "b", predictions)

    with pytest.raises(provenance.ProvenanceMismatch, match="transformers"):
        provenance.check_comparable(a, b)


def test_a_missing_record_is_reported_not_assumed(tmp_path):
    a = _scored(tmp_path, "a", _predicted(tmp_path, "a.parquet"))
    b = _file(tmp_path / "unrecorded.parquet", "x")

    warnings = provenance.check_comparable(a, b)

    assert len(warnings) == 1
    assert "treatment" in warnings[0]


def test_model_loading_is_pinned_without_changing_the_published_config_hashes():
    config = qz.champion_config()

    assert config.hf_revision == "66285546d2b821cf421d4f5eb2576359d3770cd3"
    assert "hf_revision" not in config.config_dict()
    assert schema.model_config_hash(config.config_dict()).startswith("31cabe87c9f0")
    assert schema.model_config_hash(qz.candidate_int4_config().config_dict()).startswith("4e72c503e738")


def test_predict_score_gate_leave_a_chain_of_records(tmp_path):
    synthetic.generate_synthetic_cache_total(tmp_path / "cache", total_n=22, seed=0)
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}

    def run(script: str, *args: str) -> str:
        done = subprocess.run(
            [sys.executable, str(REPO / "scripts" / script), *args],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stderr
        return done.stdout

    run("run_predictions.py", "--model", "kinematic", "--cache-dir", "cache", "--out-dir", "pred")
    run("score_predictions.py", "--model", "kinematic", "--cache-dir", "cache", "--predictions-dir", "pred",
        "--out-dir", "scores")  # fmt: skip
    run("run_gate.py", "--control", "kinematic", "--treatment", "kinematic", "--scores-dir", "scores",
        "--cache-dir", "cache", "--config", str(REPO / "configs" / "gate.yaml"), "--out", "gate.csv")  # fmt: skip

    record = provenance.read_record(tmp_path / "gate.csv")
    assert record["step"] == "gate"
    scored = record["inputs"]["control_scores"]["run"]
    assert scored["step"] == "score"
    assert scored["inputs"]["predictions"]["run"]["step"] == "predict"


@pytest.mark.parametrize("report", ["parse_failures.md", "keep_first_five_results.md"])
def test_committed_reports_match_their_run_records(report):
    record = provenance.read_record(REPO / "docs" / report)

    published = json.loads((REPO / "docs" / "published_run.json").read_text(encoding="ascii"))
    champion = published["predictions"]["qwen_zs_bf16"]["sha256"]
    assert record["inputs"]["champion_predictions"]["sha256"] == champion
    assert published["model"]["hf_revision"] == qz.HF_REVISION
