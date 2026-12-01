#!/usr/bin/env bash
# download_data.sh: streamed WOD-E2E val-split ingest (PLAN.md Section 4,
# item 1; decision D1: stream-and-distill, <=60GB peak disk).
#
# Runs in WSL2 Ubuntu per PLAN.md decision D2; this is bash, not
# PowerShell, and needs gcloud/gsutil, so it is NOT runnable on native
# Windows. WSL2 and Waymo registration were completed 2026-07-05 (see
# the confirmed-bucket note below); a fresh clone still needs both
# redone by whoever runs the real-data path. This script is designed to
# stop loudly and instructively at the prerequisite checks below rather
# than fail with a confusing stack trace if either is missing.
#
# Prerequisites (see PLAN.md Section 4 preamble):
#   1. Register at waymo.com/open (Google account), accept the license.
#   2. Inside WSL2 Ubuntu: install the Google Cloud SDK
#      (https://cloud.google.com/sdk/docs/install#linux), then run
#      `gcloud auth login`.
#   3. Export WOD_E2E_GCS_BUCKET to the real bucket path shown at
#      https://waymo.com/open/data/e2e after registration. This
#      script deliberately never hardcodes or guesses a bucket URL.
#   4. `uv pip install -e '.[data]' --python env-data/bin/python` inside
#      WSL2 (PLAN.md decision D6), and run this script with that
#      python3 on PATH (e.g. after activating env-data).
#
# Usage:
#   export WOD_E2E_GCS_BUCKET=gs://<real-bucket-path-from-waymo.com>
#   ./scripts/download_data.sh
#
# Confirmed 2026-07-05 (post-registration bucket browse): the real
# bucket for this data is gs://waymo_open_dataset_end_to_end_camera_v_1_0_0,
# val shards are named val_<digits>.tfrecord-NNNNN-of-00093 (93 total),
# and the bucket also ships val_sequence_name_to_scenario_cluster.json:
# this is the answer to PLAN.md D10/R10 (the scenario-cluster tag
# delivery mechanism that no public source documented). Still not
# hardcoded as the WOD_E2E_GCS_BUCKET default below, on purpose: confirm
# it is the same bucket your own registration grants you access to
# before relying on it.
#
# Env vars:
#   WOD_E2E_GCS_BUCKET      required, no default (see check_bucket_env)
#   WOD_E2E_VAL_GLOB        glob (relative to the bucket) matching
#                           val-split shard files. Defaults to the
#                           confirmed real pattern above.
#   WOD_E2E_TAG_MAP_OBJECT  bucket-relative path to the tag-map JSON;
#                           defaults to val_sequence_name_to_scenario_cluster.json
#                           (confirmed 2026-07-05). Downloaded once into
#                           CACHE_DIR and wired to --tag-map automatically;
#                           set WOD_E2E_TAG_MAP instead to skip this and
#                           point at a local file yourself.
#   WOD_E2E_TAG_MAP         optional local path to an already-downloaded
#                           tag-map JSON, forwarded to distill_cache.py
#                           --tag-map. If unset, WOD_E2E_TAG_MAP_OBJECT
#                           is fetched automatically instead.
#   BATCH_GB                batch size cap in GB, default 20 (decision D1)
#   CACHE_DIR                default data/cache
#   RAW_TMP_DIR              default data/raw_tmp (deleted per batch on success)
#   MANIFEST_PATH            default data/manifest.json (resumability)
#   LOCK_DIR                 default data/.download.lock (single-instance lock;
#                            a second run exits with an error while one is live)

set -euo pipefail

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BATCH_GB="${BATCH_GB:-20}"
CACHE_DIR="${CACHE_DIR:-data/cache}"
RAW_TMP_DIR="${RAW_TMP_DIR:-data/raw_tmp}"
MANIFEST_PATH="${MANIFEST_PATH:-data/manifest.json}"
LOCK_DIR="${LOCK_DIR:-data/.download.lock}"

# CONFIRMED 2026-07-05 by browsing the real bucket post-registration
# (gs://waymo_open_dataset_end_to_end_camera_v_1_0_0): the real val-split
# shard naming is "val_<digits>.tfrecord-NNNNN-of-00093" (93 shards seen),
# not the tutorial-derived guess this used to be ("validation.tfrecord*").
# The <digits> segment looks like a dataset-build timestamp and is
# wildcarded here rather than hardcoded, in case it changes on a future
# Waymo re-upload. Override via WOD_E2E_VAL_GLOB if the real layout
# differs for you.
WOD_E2E_VAL_GLOB="${WOD_E2E_VAL_GLOB:-val_*.tfrecord-*-of-*}"

# CONFIRMED 2026-07-05: the same bucket also ships
# val_sequence_name_to_scenario_cluster.json: this is the answer to the
# scenario-cluster-tag delivery gap (PLAN.md D10/R10). It is NOT matched
# by WOD_E2E_VAL_GLOB (deliberately; it is not a shard) and must be
# downloaded separately, once, and passed to distill_cache.py via
# --tag-map. See PLAN.md D10 and src/e2egate/data/protos/README.md.
WOD_E2E_TAG_MAP_OBJECT="${WOD_E2E_TAG_MAP_OBJECT:-val_sequence_name_to_scenario_cluster.json}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DISTILL_PY="${SCRIPT_DIR}/distill_cache.py"

# ---------------------------------------------------------------------------
# Prerequisite checks: fail loudly, with instructions, rather than
# proceeding on a guess about the environment or the bucket.
# ---------------------------------------------------------------------------

check_gcloud() {
  if ! command -v gcloud >/dev/null 2>&1; then
    echo "ERROR: gcloud is not installed or not on PATH." >&2
    echo "  This script must run inside WSL2 Ubuntu with the Google Cloud" >&2
    echo "  SDK installed (PLAN.md decision D2). See:" >&2
    echo "  https://cloud.google.com/sdk/docs/install#linux" >&2
    exit 1
  fi
  if ! command -v gsutil >/dev/null 2>&1; then
    echo "ERROR: gsutil is not installed or not on PATH (normally bundled" >&2
    echo "  with the Google Cloud SDK). Install/repair the SDK:" >&2
    echo "  https://cloud.google.com/sdk/docs/install#linux" >&2
    exit 1
  fi
}

check_gcloud_auth() {
  local active
  active="$(gcloud auth list --filter=status:ACTIVE --format='value(account)' 2>/dev/null || true)"
  if [[ -z "${active}" ]]; then
    echo "ERROR: no active gcloud auth account found." >&2
    echo "  Run: gcloud auth login" >&2
    echo "  (You must first register at https://waymo.com/open with a" >&2
    echo "  Google account and accept the Waymo Dataset License Agreement" >&2
    echo "  for Non-Commercial Use; see PLAN.md Section 1 and Section 4.)" >&2
    exit 1
  fi
  echo "gcloud auth OK: ${active}"
}

check_bucket_env() {
  if [[ -z "${WOD_E2E_GCS_BUCKET:-}" ]]; then
    echo "ERROR: WOD_E2E_GCS_BUCKET is not set." >&2
    echo "" >&2
    echo "  This script deliberately does not hardcode or guess a GCS" >&2
    echo "  bucket path. The real path is shown at" >&2
    echo "  https://waymo.com/open/data/e2e after you register (Google" >&2
    echo "  account) and accept the license." >&2
    echo "  # TODO(verify-after-registration): once you have the real" >&2
    echo "  # bucket path from the page above, export it and re-run:" >&2
    echo "  export WOD_E2E_GCS_BUCKET=gs://<the-real-bucket-path>" >&2
    echo "  ./scripts/download_data.sh" >&2
    exit 1
  fi
  echo "WOD_E2E_GCS_BUCKET: ${WOD_E2E_GCS_BUCKET}"
}

check_python_deps() {
  if ! python3 -c "import e2egate" >/dev/null 2>&1; then
    echo "ERROR: the 'e2egate' package is not importable from 'python3'." >&2
    echo "  Make sure you have activated env-data (PLAN.md decision D6)" >&2
    echo "  and installed the project into it:" >&2
    echo "    uv venv env-data --python 3.10" >&2
    echo "    uv pip install -e '.[data]' --python env-data/bin/python" >&2
    echo "  then run this script with env-data's python3 on PATH." >&2
    exit 1
  fi
}

# ---------------------------------------------------------------------------
# Manifest (resumability): data/manifest.json = {"processed_shards": [...]}
# ---------------------------------------------------------------------------

manifest_processed_shards() {
  # Prints one shard basename per line already recorded as processed.
  # Paths and names go to Python as argv, never pasted into its source: a
  # shard name or MANIFEST_PATH containing a quote must not break the snippet
  # or inject code (security review, 2026-12-01).
  if [[ -f "${MANIFEST_PATH}" ]]; then
    python3 - "${MANIFEST_PATH}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    manifest = json.load(f)
for shard in manifest.get("processed_shards", []):
    print(shard)
PY
  fi
}

manifest_mark_processed() {
  local shard_name="$1"
  # Write to a private temp file in the same directory and os.replace it
  # into place: a kill mid-write leaves the old manifest intact instead of
  # a truncated one that the next run's json.load would crash on, and
  # mkstemp avoids following a pre-planted symlink at a predictable name.
  python3 - "${MANIFEST_PATH}" "${shard_name}" <<'PY'
import json
import os
import sys
import tempfile
from pathlib import Path

path = Path(sys.argv[1])
shard_name = sys.argv[2]
path.parent.mkdir(parents=True, exist_ok=True)
if path.is_file():
    manifest = json.loads(path.read_text(encoding="utf-8"))
else:
    manifest = {"processed_shards": []}
if shard_name not in manifest["processed_shards"]:
    manifest["processed_shards"].append(shard_name)
fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
try:
    with os.fdopen(fd, "w", encoding="utf-8") as tmp:
        tmp.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(tmp_name, path)
except BaseException:
    if os.path.exists(tmp_name):
        os.unlink(tmp_name)
    raise
PY
}

# ---------------------------------------------------------------------------
# Single-instance lock. Two copies of this script racing on the manifest and
# on RAW_TMP_DIR (one rm -f'ing shards the other is distilling) is what the
# 2026-12-01 audit caught after a duplicate was started by accident. mkdir is
# the atomic primitive (flock is not available everywhere this runs); the
# owner's pid is recorded so a lock left by a crashed run is detected as stale.
#
# Hardening from the 2026-12-01 reviews:
#   - a lock directory with no pid file yet is a lock mid-creation, not a
#     stale one: wait up to LOCK_GRACE_TRIES x 0.1 s for the pid to appear;
#   - a stale lock is taken over with an atomic `mv`, never `rm -rf`, and if
#     the mv grabbed a lock that a faster racer had just re-created (its pid
#     differs from the stale one we judged), it is put back and we refuse;
#   - release_lock only removes a lock this process owns, so a refused or
#     losing run can never delete the winner's lock.
# A microsecond window between the stale check and the mv remains; it needs
# two runs started within microseconds of each other on a crashed lock.
# ---------------------------------------------------------------------------

LOCK_GRACE_TRIES="${LOCK_GRACE_TRIES:-20}"

release_lock() {
  local owner
  owner="$(cat "${LOCK_DIR}/pid" 2>/dev/null || true)"
  if [[ "${owner}" == "$$" ]]; then
    rm -f "${LOCK_DIR}/pid"
    rmdir "${LOCK_DIR}" 2>/dev/null || true
  fi
}

acquire_lock() {
  mkdir -p "$(dirname "${LOCK_DIR}")"
  if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
    local owner="" tries=0
    while [[ -z "${owner}" && ${tries} -lt ${LOCK_GRACE_TRIES} ]]; do
      owner="$(cat "${LOCK_DIR}/pid" 2>/dev/null || true)"
      [[ -n "${owner}" ]] || { sleep 0.1; tries=$((tries + 1)); }
    done
    if [[ -n "${owner}" ]] && kill -0 "${owner}" 2>/dev/null; then
      echo "ERROR: another download_data.sh is already running (pid ${owner})." >&2
      echo "  Two runs would race on ${MANIFEST_PATH} and ${RAW_TMP_DIR}." >&2
      echo "  If you are sure it is not running, remove the lock directory: ${LOCK_DIR}" >&2
      exit 1
    fi
    echo "Taking over stale lock (previous owner pid ${owner:-unknown} is not running)." >&2
    local stale_copy="${LOCK_DIR}.stale.$$"
    if ! mv "${LOCK_DIR}" "${stale_copy}" 2>/dev/null; then
      echo "ERROR: lost the race for the lock at ${LOCK_DIR}; another run took it first." >&2
      exit 1
    fi
    local moved_owner
    moved_owner="$(cat "${stale_copy}/pid" 2>/dev/null || true)"
    if [[ "${moved_owner}" != "${owner}" ]]; then
      mv "${stale_copy}" "${LOCK_DIR}" 2>/dev/null || true
      echo "ERROR: lost the race for the lock at ${LOCK_DIR}; another run took it first." >&2
      exit 1
    fi
    rm -rf "${stale_copy}"
    if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
      echo "ERROR: could not take the lock at ${LOCK_DIR}; another run took it first." >&2
      exit 1
    fi
  fi
  echo "$$" > "${LOCK_DIR}/pid"
  trap release_lock EXIT
}

# ---------------------------------------------------------------------------
# Listing
# ---------------------------------------------------------------------------

list_val_shards() {
  # One "size_bytes<TAB>gs://path" line per shard. This glob and
  # gsutil ls -l's column layout were confirmed against the real bucket
  # 2026-07-05 (PLAN.md D1/R10): val shards are named
  # val_<digits>.tfrecord-NNNNN-of-00093 (93 total).
  gsutil ls -l "${WOD_E2E_GCS_BUCKET%/}/${WOD_E2E_VAL_GLOB}" \
    | grep -v '^TOTAL:' \
    | awk '{print $1"\t"$NF}'
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

main() {
  check_gcloud
  check_gcloud_auth
  check_bucket_env
  check_python_deps
  acquire_lock

  mkdir -p "${RAW_TMP_DIR}" "${CACHE_DIR}"

  # One-time tag-map fetch (PLAN.md D10/R10): if the caller has not
  # already pointed WOD_E2E_TAG_MAP at a local file, download the
  # confirmed real tag-map object from the bucket once and use that.
  # Tiny (JSON, not a shard), so no batching/cleanup needed for it.
  if [[ -z "${WOD_E2E_TAG_MAP:-}" ]]; then
    local tag_map_local_path="${CACHE_DIR}/${WOD_E2E_TAG_MAP_OBJECT}"
    if [[ ! -f "${tag_map_local_path}" ]]; then
      echo "Downloading tag map: ${WOD_E2E_TAG_MAP_OBJECT}"
      gsutil cp "${WOD_E2E_GCS_BUCKET%/}/${WOD_E2E_TAG_MAP_OBJECT}" "${tag_map_local_path}"
    else
      echo "Tag map already present: ${tag_map_local_path}"
    fi
    WOD_E2E_TAG_MAP="${tag_map_local_path}"
  fi

  local batch_cap_bytes=$((BATCH_GB * 1024 * 1024 * 1024))
  echo "Batch cap: ${BATCH_GB} GB (${batch_cap_bytes} bytes)"

  local already_done
  already_done="$(manifest_processed_shards)"

  echo "Listing val-split shards under ${WOD_E2E_GCS_BUCKET}..."
  local all_shards
  all_shards="$(list_val_shards)"
  if [[ -z "${all_shards}" ]]; then
    echo "ERROR: no shards found matching ${WOD_E2E_GCS_BUCKET%/}/${WOD_E2E_VAL_GLOB}" >&2
    echo "  This glob matched the real bucket as of 2026-07-05 (PLAN.md" >&2
    echo "  D1/R10); if Waymo's layout has changed since, override with" >&2
    echo "  WOD_E2E_VAL_GLOB and re-run." >&2
    exit 1
  fi

  # Build parallel arrays of pending (not-yet-processed) shards.
  local -a pending_sizes=()
  local -a pending_paths=()
  local size path base
  while IFS=$'\t' read -r size path; do
    [[ -z "${path:-}" ]] && continue
    # `gsutil ls -l` prefixes a directory match with a URL, not a byte
    # count; the size feeds bash arithmetic below, so reject anything that
    # is not a plain integer.
    [[ "${size}" =~ ^[0-9]+$ ]] || continue
    base="$(basename "${path}")"
    if grep -qxF -- "${base}" <<< "${already_done}"; then
      echo "skip (already in manifest): ${base}"
      continue
    fi
    pending_sizes+=("${size}")
    pending_paths+=("${path}")
  done <<< "${all_shards}"

  if [[ "${#pending_paths[@]}" -eq 0 ]]; then
    echo "Nothing to do: all listed shards are already in the manifest."
    exit 0
  fi

  # Compute batch boundaries up front from listed sizes alone (no
  # download needed for this): greedy first-fit accumulation capped at
  # BATCH_GB. batch_start_idx holds the index into pending_paths/
  # pending_sizes where each batch begins, plus a trailing sentinel.
  local -a batch_start_idx=(0)
  local batch_bytes=0
  local i
  for ((i = 0; i < ${#pending_paths[@]}; i++)); do
    size="${pending_sizes[$i]}"
    if [[ ${batch_bytes} -gt 0 && $((batch_bytes + size)) -gt ${batch_cap_bytes} ]]; then
      batch_start_idx+=("${i}")
      batch_bytes=0
    fi
    batch_bytes=$((batch_bytes + size))
  done
  batch_start_idx+=("${#pending_paths[@]}")

  local n_batches=$((${#batch_start_idx[@]} - 1))
  echo "Planned ${n_batches} batch(es) from ${#pending_paths[@]} pending shard(s)."

  local -a tag_map_args=()
  if [[ -n "${WOD_E2E_TAG_MAP:-}" ]]; then
    tag_map_args=(--tag-map "${WOD_E2E_TAG_MAP}")
  fi

  local b start end gcs_path
  for ((b = 0; b < n_batches; b++)); do
    start="${batch_start_idx[$b]}"
    end="${batch_start_idx[$((b + 1))]}"
    echo "--- Batch $((b + 1))/${n_batches}: shards [${start}, ${end}) ---"

    local -a local_paths=()
    local -a shard_basenames=()
    for ((i = start; i < end; i++)); do
      gcs_path="${pending_paths[$i]}"
      base="$(basename "${gcs_path}")"
      echo "downloading ${gcs_path}"
      gsutil -m cp "${gcs_path}" "${RAW_TMP_DIR}/${base}"
      local_paths+=("${RAW_TMP_DIR}/${base}")
      shard_basenames+=("${base}")
    done

    python3 "${DISTILL_PY}" --shards "${local_paths[@]}" \
      --cache-dir "${CACHE_DIR}" \
      "${tag_map_args[@]}"

    # set -e above means we only reach here if distillation succeeded
    # for the whole batch; only now do we delete the raws and record
    # the manifest (this is what makes re-runs resumable/idempotent).
    for base in "${shard_basenames[@]}"; do
      manifest_mark_processed "${base}"
    done
    rm -f "${local_paths[@]}"
  done

  echo "Done. Manifest: ${MANIFEST_PATH}"
}

# Run main only when executed, not when sourced (tests/test_download_script.py
# sources this file to exercise the lock and manifest helpers in isolation).
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  main "$@"
fi
