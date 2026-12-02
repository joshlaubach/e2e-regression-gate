"""Opening the cache (real or synthetic) and reading per-scenario arrays.

Coordinate frame for every array here: the ego frame at the decision time t = 0
(x forward, y left, origin at the rear axle), positions in metres, times in
seconds relative to t = 0 (history <= 0, future > 0), sampled at 4 Hz.
"""

from __future__ import annotations

import json
import logging
import os
import random
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from e2egate.audit.config import AuditConfig
from e2egate.data import cache, synthetic

log = logging.getLogger(__name__)

_RATERS_PER_SCENARIO = 3
_SYNTHETIC_FRAME_SHAPE = (72, 128)  # height, width of the replacement JPEGs
_SYNTHETIC_BASE_RANGE = (30, 210)  # grey level
_SYNTHETIC_NOISE_STD = 18
_SYNTHETIC_GRADIENT = 20


@dataclass(frozen=True)
class AuditSession:
    """Which cache the audit is looking at.

    Attributes:
        repo_root: repository root; relative config paths resolve against it.
        cache_root: directory holding index.parquet and scenarios/.
        real: True for the real cache, False for the synthetic stand-in.
        index: one row per scenario (index.parquet columns).
        raw_dir: where unsuppressed tables go (None on synthetic runs).
        scratch: temporary directory for this run.
    """

    repo_root: Path
    cache_root: Path
    real: bool
    index: pd.DataFrame
    raw_dir: Path | None
    scratch: Path


@dataclass(frozen=True)
class ScenarioArrays:
    """Per-scenario arrays, padded with NaN to the longest scenario.

    Attributes:
        ids: scenario ids, in index order.
        routing: routing command per scenario.
        ego: [n, steps, 5] (t s, x m, y m, heading rad, speed m/s) ego history, t <= 0.
        gt: [n, steps, 3] (t s, x m, y m) logged future, t > 0.
        rat: [n, 3, steps, 2] (x m, y m) rater trajectories (their length varies).
        rat_len: [n, 3] number of points in each rater trajectory.
        rat_t_last: [n, 3] time (s) of each rater trajectory's last point.
        score: [n, 3] rater scores (0-10).
        n_rater: [n] rater trajectories present per scenario.
        load_seconds: wall time to read all the JSON files.
    """

    ids: list[str]
    routing: list[str]
    ego: np.ndarray
    gt: np.ndarray
    rat: np.ndarray
    rat_len: np.ndarray
    rat_t_last: np.ndarray
    score: np.ndarray
    n_rater: np.ndarray
    load_seconds: float

    @property
    def n(self) -> int:
        return len(self.ids)

    @property
    def n_future_steps(self) -> int:
        return self.gt.shape[1]


@dataclass(frozen=True)
class Inventory:
    """Files in the cache's scenarios/ folder.

    Attributes:
        table: file count and size (MB, one decimal) per extension.
        n_files: total files.
        total_mb: total size in MB (unrounded).
    """

    table: pd.DataFrame
    n_files: int
    total_mb: float


def seed_everything(seed: int) -> None:
    """Seed the global python and numpy generators.

    The audit itself uses explicit ``numpy.random.default_rng(seed)`` generators;
    this only pins any stray global use (e.g. in a library).
    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - global state pinned on purpose


def _synthetic_frame(rng: np.random.Generator) -> Image.Image:
    base = rng.uniform(*_SYNTHETIC_BASE_RANGE)
    h, w = _SYNTHETIC_FRAME_SHAPE
    pixels = np.clip(
        base + rng.normal(0, _SYNTHETIC_NOISE_STD, (h, w)) + np.linspace(-_SYNTHETIC_GRADIENT, _SYNTHETIC_GRADIENT, w),
        0,
        255,
    )
    return Image.fromarray(pixels.astype(np.uint8)).convert("RGB")  # 2-D uint8 is greyscale


def _build_synthetic_cache(cache_root: Path, cfg: AuditConfig) -> pd.DataFrame:
    """Seeded synthetic cache with the real bucket sizes and decodable JPEG frames.

    The generator writes random bytes as frames; they are replaced with small
    JPEGs of varied brightness so the image statistics have something to measure.
    """
    index = synthetic.generate_synthetic_cache(
        cache_root, seed=cfg.seed, counts=cfg.synthetic_counts, cameras=cfg.cameras
    )
    rng = np.random.default_rng(cfg.seed)
    for scenario_id in index["scenario_id"]:
        for frame_file in sorted(cache.frames_dir(cache_root, scenario_id).iterdir(), key=lambda p: p.name):
            _synthetic_frame(rng).save(frame_file, "JPEG")
    return index


def open_session(cfg: AuditConfig, repo_root: Path, environ: Mapping[str, str] | None = None) -> AuditSession:
    """Open the real cache if present, otherwise build the synthetic stand-in.

    Environment: ``E2E_CACHE_DIR`` overrides the cache location;
    ``E2E_EDA_FORCE_SYNTHETIC=1`` forces the synthetic stand-in.
    """
    env = os.environ if environ is None else environ
    cache_root = Path(env.get("E2E_CACHE_DIR", repo_root / cfg.paths.cache_dir))
    force_synthetic = env.get("E2E_EDA_FORCE_SYNTHETIC") == "1"
    real = (not force_synthetic) and cache.index_path(cache_root).is_file()
    scratch = Path(tempfile.mkdtemp(prefix="e2egate_audit_"))
    if real:
        index = cache.read_index(cache_root)
        raw_dir: Path | None = repo_root / cfg.paths.raw_dir
        log.info("opened the real cache with %d scenarios", len(index))
    else:
        cache_root = scratch / "cache"
        index = _build_synthetic_cache(cache_root, cfg)
        raw_dir = None
        log.info("no real cache found (or forced): using %d synthetic scenarios", len(index))
    return AuditSession(repo_root, cache_root, real, index, raw_dir, scratch)


def _pad(rows: list[list[list[float]]], width: int) -> np.ndarray:
    """Stack variable-length [steps, width] lists into [n, max_steps, width], NaN-padded."""
    longest = max(len(r) for r in rows)
    out = np.full((len(rows), longest, width), np.nan)
    for i, r in enumerate(rows):
        out[i, : len(r)] = np.asarray(r, dtype=float).reshape(len(r), width)
    return out


def load_arrays(cache_root: Path, index: pd.DataFrame) -> ScenarioArrays:
    """Read every scenario's ego history, logged future and rater trajectories (JSON only)."""
    ids = list(index["scenario_id"])
    if not ids:
        raise ValueError("the index has no scenarios, so there is nothing to load")
    ego_rows, gt_rows, rat_rows, rat_scores, rat_t_last, routing = [], [], [], [], [], []
    started = time.perf_counter()
    for position, scenario_id in enumerate(ids):
        ego = json.loads(cache.ego_path(cache_root, scenario_id).read_text(encoding="utf-8"))
        labels = json.loads(cache.labels_path(cache_root, scenario_id).read_text(encoding="utf-8"))
        if not ego["history"] or not labels["gt_trajectory"]["waypoints"]:
            raise ValueError(f"scenario at position {position} has an empty ego history or logged future")
        routing.append(ego["routing_command"])
        ego_rows.append([[s["t_offset_s"], s["x"], s["y"], s["heading_rad"], s["speed_mps"]] for s in ego["history"]])
        gt_rows.append([[w["t_offset_s"], w["x"], w["y"]] for w in labels["gt_trajectory"]["waypoints"]])
        rat_rows.append([[[w["x"], w["y"]] for w in r["waypoints"]] for r in labels["rater_trajectories"]])
        rat_scores.append([r["score"] for r in labels["rater_trajectories"]])
        # A rater path with no waypoints is a missing rater: length 0, no end time.
        rat_t_last.append(
            [r["waypoints"][-1]["t_offset_s"] if r["waypoints"] else np.nan for r in labels["rater_trajectories"]]
        )
    load_seconds = time.perf_counter() - started

    n = len(ids)
    longest_rater = max((len(r) for rr in rat_rows for r in rr), default=0)
    if longest_rater == 0:
        raise ValueError("no scenario has a rater trajectory with any waypoints")
    gt = _pad(gt_rows, 3)
    # Rater paths need not match the future's length: on the real data most run one step
    # past it and some stop early, so pad to the longest and keep each one's length.
    rat = np.full((n, _RATERS_PER_SCENARIO, longest_rater, 2), np.nan)
    rat_len = np.zeros((n, _RATERS_PER_SCENARIO), dtype=int)
    last_t = np.full((n, _RATERS_PER_SCENARIO), np.nan)
    score = np.full((n, _RATERS_PER_SCENARIO), np.nan)
    for i, (paths, scores) in enumerate(zip(rat_rows, rat_scores, strict=True)):
        for j, (path, s) in enumerate(zip(paths[:_RATERS_PER_SCENARIO], scores[:_RATERS_PER_SCENARIO], strict=True)):
            rat[i, j, : len(path)] = np.asarray(path, dtype=float).reshape(len(path), 2)
            score[i, j] = s
            rat_len[i, j] = len(path)
            last_t[i, j] = rat_t_last[i][j]
    return ScenarioArrays(
        ids=ids,
        routing=routing,
        ego=_pad(ego_rows, 5),
        gt=gt,
        rat=rat,
        rat_len=rat_len,
        rat_t_last=last_t,
        score=score,
        n_rater=np.array([len(r) for r in rat_rows]),
        load_seconds=load_seconds,
    )


def full_read_milliseconds(cache_root: Path, ids: list[str], sample_size: int) -> float:
    """Mean time (ms) to read one whole scenario (JSON and all camera JPEGs)."""
    sample = ids[:sample_size]
    if not sample:
        raise ValueError("no scenarios to time (empty id list or sample size 0)")
    started = time.perf_counter()
    for scenario_id in sample:
        cache.read_scenario(cache_root, scenario_id)
    return (time.perf_counter() - started) / len(sample) * 1e3


def scenario_meta(index: pd.DataFrame, arrays: ScenarioArrays, real: bool) -> pd.DataFrame:
    """Per-scenario table indexed by scenario_id, with routing command and recording sequence.

    Real ids end in ``-<frame index>``; the part before it is the recording sequence.
    Synthetic ids are their own sequence.
    """
    sequence = [s.rsplit("-", 1)[0] for s in arrays.ids] if real else list(arrays.ids)
    return index.set_index("scenario_id").assign(routing=arrays.routing, sequence=sequence)


def inventory(cache_root: Path) -> Inventory:
    """File count and size per extension under scenarios/."""
    files = [p for p in (cache_root / "scenarios").rglob("*") if p.is_file()]
    by_ext = pd.Series([p.suffix for p in files]).value_counts()
    size_mb = {e: sum(p.stat().st_size for p in files if p.suffix == e) / 1e6 for e in by_ext.index}
    table = pd.DataFrame({"files": by_ext, "size_MB": pd.Series(size_mb).round(1)})
    table.index.name = "extension"
    return Inventory(table=table, n_files=len(files), total_mb=sum(size_mb.values()))


def camera_names(cache_root: Path) -> list[str]:
    """Sorted camera names found in the cache's frame file names."""
    return sorted({cache.parse_frame_filename(p.name)[0] for p in (cache_root / "scenarios").glob("*/frames/*")})


def frames_per_scenario(cache_root: Path, ids: list[str]) -> np.ndarray:
    """Number of JPEG frames stored for each scenario."""
    return np.array([len(list(cache.frames_dir(cache_root, s).glob("*.jpg"))) for s in ids])
