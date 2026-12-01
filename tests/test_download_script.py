"""Tests for scripts/download_data.sh and the Makefile `data` target.

The download script streams ~93 shards over hours. Real failures motivated
these tests (audit findings, 2026-12-01): a second copy of the script was
accidentally started while the first was still running, with nothing to stop
them racing on data/manifest.json and data/raw_tmp; and the Makefile `data`
target re-ran distill_cache.py on raw shards the script had already deleted.
The security review added: shard names must never be able to inject code
into the manifest helper, and a lock must only ever be released by its owner.

The script is POSIX bash (WSL2/Linux per PLAN.md D2), so the functional
tests are skipped on native Windows. The Makefile test is static and runs
everywhere. No gcloud, network, TensorFlow or Waymo data is touched: the
script is sourced for its functions only (see its `main` guard).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "download_data.sh"
MAKEFILE = REPO_ROOT / "Makefile"

# The restricted PATH the sandboxed bash runs with; the python3 skip check
# below resolves against this same PATH so skip and failure cannot disagree.
_SANDBOX_PATH = "/usr/local/bin:/usr/bin:/bin"

needs_posix_bash = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="download_data.sh is POSIX bash; run under WSL2/Linux",
)
needs_sandbox_python = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("python3", path=_SANDBOX_PATH) is None,
    reason="manifest helpers need python3 on the sandbox PATH",
)

# A pid file left by a lock owner that is certainly gone: start a process,
# reap it, and use its (now free) pid. Safer than a hard-coded large number,
# which can exist on a host with a high pid_max.
_MAKE_DEAD_PID = "sleep 0 & dead=$!; wait $dead"
# A live process that is not the test's own bash, standing in for a second
# running copy of the script.
_START_LIVE_HOLDER = "sleep 30 & holder=$!"


def _run_bash(body: str, tmp_path: Path) -> subprocess.CompletedProcess:
    """Source the script (functions only) in a sandbox working directory
    and run `body`."""
    program = f'set -euo pipefail\nsource "{SCRIPT}"\n{body}\n'
    return subprocess.run(
        ["bash", "-c", program],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        env={
            "PATH": _SANDBOX_PATH,
            "MANIFEST_PATH": str(tmp_path / "data" / "manifest.json"),
            "LOCK_DIR": str(tmp_path / "data" / ".download.lock"),
            "LOCK_GRACE_TRIES": "2",  # keep the pid-less-lock test fast
        },
    )


def _makefile_recipe(target: str) -> str:
    text = MAKEFILE.read_text(encoding="utf-8")
    match = re.search(rf"^{target}:\n((?:\t.*\n|\n(?=\t))*)", text, flags=re.MULTILINE)
    assert match, f"no `{target}:` target in Makefile"
    return match.group(1)


def test_makefile_data_target_does_not_redistill_deleted_raw_shards():
    """download_data.sh distills each batch itself and then deletes the raw
    shards, so a second distill over data/raw_tmp matches nothing and its
    --tag-map path (the script writes the tag map into the cache dir) does
    not exist."""
    recipe = _makefile_recipe("data")
    assert "download_data.sh" in recipe
    assert "distill_cache.py" not in recipe
    assert "raw_tmp" not in recipe


@needs_posix_bash
def test_script_can_be_sourced_without_running_main(tmp_path):
    result = _run_bash('echo "sourced-ok"', tmp_path)
    assert result.returncode == 0, result.stderr
    assert "sourced-ok" in result.stdout
    assert "ERROR" not in result.stderr  # main (and its prerequisite checks) did not run


# --- single-instance lock ----------------------------------------------------


@needs_posix_bash
def test_second_instance_is_refused_while_a_live_process_holds_the_lock(tmp_path):
    """A real second process (not the test shell's own pid) owns the lock."""
    result = _run_bash(
        f"{_START_LIVE_HOLDER}\n"
        'mkdir -p data/.download.lock; echo "$holder" > data/.download.lock/pid\n'
        "( acquire_lock ) && echo SECOND_ACQUIRED || echo SECOND_REFUSED\n"
        'kill "$holder"',
        tmp_path,
    )
    assert "SECOND_REFUSED" in result.stdout, result.stdout + result.stderr
    assert "SECOND_ACQUIRED" not in result.stdout
    assert "already running" in result.stderr


@needs_posix_bash
def test_same_process_cannot_acquire_the_lock_twice(tmp_path):
    result = _run_bash(
        "acquire_lock\n( acquire_lock ) && echo SECOND_ACQUIRED || echo SECOND_REFUSED",
        tmp_path,
    )
    assert "SECOND_REFUSED" in result.stdout, result.stdout + result.stderr


@needs_posix_bash
def test_lock_is_released_on_exit(tmp_path):
    first = _run_bash("acquire_lock", tmp_path)
    assert first.returncode == 0, first.stderr
    assert not (tmp_path / "data" / ".download.lock").exists()
    second = _run_bash("acquire_lock", tmp_path)
    assert second.returncode == 0, second.stderr


@needs_posix_bash
def test_stale_lock_from_a_dead_process_is_taken_over(tmp_path):
    result = _run_bash(
        f"{_MAKE_DEAD_PID}\n"
        'mkdir -p data/.download.lock; echo "$dead" > data/.download.lock/pid\n'
        "acquire_lock\necho ACQUIRED",
        tmp_path,
    )
    assert "ACQUIRED" in result.stdout, result.stdout + result.stderr
    assert "stale" in result.stderr.lower()
    assert not list((tmp_path / "data").glob(".download.lock.stale.*"))  # cleaned up


@needs_posix_bash
def test_lock_dir_without_a_pid_is_treated_as_stale_only_after_the_grace_period(tmp_path):
    """A lock directory with no pid file is either mid-creation by a live
    run (wait for the pid) or a crash leftover (take over after the grace
    period). With no process behind it, the grace period expires."""
    result = _run_bash("mkdir -p data/.download.lock\nacquire_lock\necho ACQUIRED", tmp_path)
    assert "ACQUIRED" in result.stdout, result.stdout + result.stderr
    assert "stale" in result.stderr.lower()


@needs_posix_bash
def test_release_lock_never_removes_a_lock_owned_by_another_process(tmp_path):
    result = _run_bash(
        f"{_START_LIVE_HOLDER}\n"
        'mkdir -p data/.download.lock; echo "$holder" > data/.download.lock/pid\n'
        "release_lock\n"
        "test -d data/.download.lock && echo LOCK_STILL_THERE\n"
        'kill "$holder"',
        tmp_path,
    )
    assert "LOCK_STILL_THERE" in result.stdout, result.stdout + result.stderr


# --- manifest ----------------------------------------------------------------


@needs_posix_bash
@needs_sandbox_python
def test_manifest_updates_are_atomic_idempotent_and_leave_no_temp_files(tmp_path):
    result = _run_bash(
        "manifest_mark_processed shard_a\n"
        "manifest_mark_processed shard_b\n"
        "manifest_mark_processed shard_a",
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    manifest = json.loads((tmp_path / "data" / "manifest.json").read_text())
    assert manifest["processed_shards"] == ["shard_a", "shard_b"]
    leftovers = [p.name for p in (tmp_path / "data").iterdir() if p.name != "manifest.json"]
    assert leftovers == []


@needs_posix_bash
@needs_sandbox_python
def test_shard_names_with_quotes_are_stored_verbatim_not_executed(tmp_path):
    """Shard names come from `gsutil ls` of a bucket. A quote in one must
    neither break the manifest helper nor run as Python."""
    hostile = "val_x'; import os; os.system('touch PWNED'); y='\"z"
    # The value travels through the environment, not the program text, so
    # the test itself cannot be the source of any quoting accident.
    program = (
        f'set -euo pipefail\nsource "{SCRIPT}"\n'
        'manifest_mark_processed "$HOSTILE"\nmanifest_processed_shards\n'
    )
    result = subprocess.run(
        ["bash", "-c", program],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        env={
            "PATH": _SANDBOX_PATH,
            "MANIFEST_PATH": str(tmp_path / "data" / "manifest.json"),
            "HOSTILE": hostile,
        },
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [hostile]
    manifest = json.loads((tmp_path / "data" / "manifest.json").read_text())
    assert manifest["processed_shards"] == [hostile]
    assert not (tmp_path / "PWNED").exists()
