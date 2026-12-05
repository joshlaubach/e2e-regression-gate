"""Run records: what produced a result file.

Every pipeline step writes ``<output>.run.json`` beside its output: the step, the
code commit, library versions, settings, the sha256 of the output and of each
input, and each input's own record, so one file traces a result back to the
predictions. Records hold no paths and no dataset content, only hashes.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

SCHEMA_VERSION = 1
TRACKED_PACKAGES = (
    "torch",
    "torchvision",
    "transformers",
    "tokenizers",
    "accelerate",
    "bitsandbytes",
    "qwen-vl-utils",
    "pillow",
    "numpy",
    "pandas",
    "scipy",
    "pyarrow",
)
_REPO_ROOT = Path(__file__).resolve().parents[2]


class StaleRecordError(ValueError):
    """The file no longer matches the record beside it."""


class ProvenanceMismatch(ValueError):
    """Two runs that are about to be compared were not produced alike."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def environment() -> dict:
    """Python, library versions and, if torch is already loaded, the GPU."""
    env = {
        "python": platform.python_version(),
        "system": platform.system(),
        "packages": {name: _version(name) for name in TRACKED_PACKAGES},
    }
    torch = sys.modules.get("torch")  # never import it just to describe it
    if torch is not None and torch.cuda.is_available():
        env["gpu"] = {"name": torch.cuda.get_device_name(0), "cuda": torch.version.cuda}
    return env


def _git(root: Path, *args: str) -> str | None:
    try:
        done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def code_version(root: Path = _REPO_ROOT) -> dict:
    """Commit of the checkout this module runs from; None values outside a git checkout."""
    commit = _git(root, "rev-parse", "HEAD")
    changes = _git(root, "status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "uncommitted_changes": None if changes is None else bool(changes)}


def record_path(output: Path) -> Path:
    output = Path(output)
    return output.with_name(output.name + ".run.json")


def read_record(output: Path) -> dict | None:
    """The record of ``output``, or None if it has none.

    Raises StaleRecordError if the file was changed after it was recorded.
    """
    sidecar = record_path(output)
    if not sidecar.is_file():
        return None
    record = json.loads(sidecar.read_text(encoding="ascii"))
    if record["output"]["sha256"] != sha256_file(output):
        raise StaleRecordError(f"{Path(output).name} does not match {sidecar.name}; rerun the step that wrote it")
    return record


def write_record(output: Path, *, step: str, inputs: Mapping[str, Path], settings: Mapping) -> Path:
    """Write ``output``'s record and return its path. ``inputs`` maps a label to a file."""
    record = {
        "schema_version": SCHEMA_VERSION,
        "step": step,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code": code_version(),
        "environment": environment(),
        "settings": dict(settings),
        "inputs": {
            label: {"file": Path(p).name, "sha256": sha256_file(p), "run": read_record(p)}
            for label, p in inputs.items()
        },
        "output": {"file": Path(output).name, "sha256": sha256_file(output)},
    }
    sidecar = record_path(output)
    sidecar.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="ascii", newline="\n")
    return sidecar


def _find_step(record: dict | None, step: str) -> dict | None:
    if record is None:
        return None
    if record["step"] == step:
        return record
    for item in record["inputs"].values():
        found = _find_step(item["run"], step)
        if found is not None:
            return found
    return None


def _conditions(prediction_run: dict) -> dict:
    """What must be equal for two prediction runs to differ only in the model setting."""
    env = prediction_run["environment"]
    cache = prediction_run["inputs"].get("cache_index", {})
    found = {f"package {name}": version for name, version in env["packages"].items()}
    found["python"] = env["python"]
    found["cache index"] = cache.get("sha256")
    found["hf_revision"] = prediction_run["settings"].get("hf_revision")
    return found


def check_comparable(control_scores: Path, treatment_scores: Path) -> list[str]:
    """Check that two scored runs came from predictions made under the same conditions.

    Returns one warning per side with no prediction record (nothing is assumed about
    it). Raises ProvenanceMismatch if both are recorded and differ, and
    StaleRecordError if a score file changed after it was recorded.
    """
    runs, warnings = {}, []
    for side, path in (("control", control_scores), ("treatment", treatment_scores)):
        runs[side] = _find_step(read_record(path), "predict")
        if runs[side] is None:
            warnings.append(f"{side}: no record of how its predictions were made; comparability not checked")
    if warnings:
        return warnings
    control, treatment = _conditions(runs["control"]), _conditions(runs["treatment"])
    differences = [
        f"{key}: {control.get(key)} vs {treatment.get(key)}"
        for key in sorted(control.keys() | treatment.keys())
        # A model with no Hugging Face weights (the kinematic floor) has no revision.
        if control.get(key) != treatment.get(key)
        and not (key == "hf_revision" and None in (control[key], treatment[key]))
    ]
    if differences:
        raise ProvenanceMismatch("runs were not produced alike: " + "; ".join(differences))
    return []
