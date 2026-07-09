"""Deterministic (seeded) synthetic WOD-E2E scenario generator.

Produces valid eval-cache entries -- plausible ego histories (varied
speeds including stationary), all 11 taxonomy clusters represented with
configurable counts, 3 rater trajectories with integer-ish [0, 10]
scores, and tiny random bytes standing in for JPEGs -- WITHOUT any real
Waymo data. Every scenario this module writes is marked
cache_version="synthetic-v1" so downstream consumers (datacard.py's
banner, any human reading meta.json) can never mistake it for real data.

This feeds the test suite today and `make demo` later (PLAN.md D7,
Section 4). It intentionally only ever emits a t=0 (decision-instant)
frame per camera, matching exactly what scripts/distill_cache.py's
real-data path can confirm-extract from a real E2EDFrame record (see
src/e2egate/data/protos/README.md); it does not fabricate a "past
trail" of frames that the real proto does not demonstrably support.

The kinematic rollout used to build ego histories and the future ground
truth trajectory is a simple constant-speed / constant-yaw-rate model
with small per-step noise. It is designed to be *plausible* (smooth,
varied, internally consistent) for exercising the pipeline, not to be a
physically faithful driving simulator -- that fidelity bar belongs to
real data, not to test fixtures.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence, Union

import numpy as np
import pandas as pd

from . import cache
from . import index as index_mod
from . import taxonomy

SYNTHETIC_CACHE_VERSION = "synthetic-v1"

# Matches the tutorial's front-3 camera order (FRONT_LEFT, FRONT,
# FRONT_RIGHT) and PLAN.md Section 4.2's "front-3 camera JPEGs".
DEFAULT_CAMERAS: tuple[str, ...] = ("FRONT_LEFT", "FRONT", "FRONT_RIGHT")

ROUTING_COMMANDS: tuple[str, ...] = ("GO_STRAIGHT", "GO_LEFT", "GO_RIGHT")

# 4s history at 4Hz, open-closed convention: t in (-4s, 0], step 0.25s.
_PAST_STEP_S = 0.25
_PAST_STEPS = 16
# 5s future at 4Hz, open-closed convention: t in (0, 5s], step 0.25s.
_FUTURE_STEP_S = 0.25
_FUTURE_STEPS = 20

_N_RATER_TRAJS = 3
_STATIONARY_PROB = 0.15
_MIN_SPEED_MPS = 0.5
_MAX_SPEED_MPS = 20.0
_SPEED_NOISE_STD = 0.3
_YAW_RATE_STD = 0.15  # rad/s
_RATER_NOISE_STD = 0.3  # meters, applied to gt waypoints to make rater variants

DEFAULT_COUNT_PER_CLUSTER = 5


def _slug(cluster: str) -> str:
    return cluster.lower().replace(" ", "-")


def _rollout_past(
    rng: np.random.Generator, speed0: float, yaw_rate: float, stationary: bool
) -> list[cache.EgoStep]:
    """16 steps, earliest-first, ending exactly at (x=0, y=0, heading=0,
    speed=speed0) at t=0 -- the ego-frame-at-t0 convention (see cache.py
    EgoStep doc and PLAN.md risk R4 on coordinate-frame semantics).

    The anchor step (t=0) stores speed0 exactly (no noise), matching the
    "current speed" reference also used to seed the future rollout and
    reported as index.parquet's ego_speed_mps. Each earlier step draws
    exactly one noise sample, used consistently for both the kinematic
    position update and the stored speed_mps (a single rng.normal() call
    per step, not two, so the two never silently disagree).
    """
    pos = [0.0, 0.0]
    heading = 0.0
    steps_desc: list[cache.EgoStep] = [
        cache.EgoStep(t_offset_s=0.0, x=0.0, y=0.0, heading_rad=0.0, speed_mps=speed0)
    ]
    for k in range(1, _PAST_STEPS):
        t = -_PAST_STEP_S * k
        heading -= yaw_rate * _PAST_STEP_S
        speed = 0.0 if stationary else max(
            0.0, speed0 + rng.normal(0.0, _SPEED_NOISE_STD)
        )
        vx = speed * math.cos(heading)
        vy = speed * math.sin(heading)
        pos = [pos[0] - vx * _PAST_STEP_S, pos[1] - vy * _PAST_STEP_S]
        steps_desc.append(
            cache.EgoStep(
                t_offset_s=round(t, 2),
                x=pos[0],
                y=pos[1],
                heading_rad=heading,
                speed_mps=speed,
            )
        )
    return list(reversed(steps_desc))


def _rollout_future(
    rng: np.random.Generator, speed0: float, yaw_rate: float, stationary: bool
) -> list[cache.Waypoint]:
    """20 steps, from t=0.25 to t=5.0, continuing forward from the
    (x=0, y=0, heading=0) decision-instant state."""
    pos = [0.0, 0.0]
    heading = 0.0
    waypoints: list[cache.Waypoint] = []
    for k in range(1, _FUTURE_STEPS + 1):
        t = _FUTURE_STEP_S * k
        heading += yaw_rate * _FUTURE_STEP_S
        speed = 0.0 if stationary else max(0.0, speed0 + rng.normal(0.0, _SPEED_NOISE_STD))
        vx = speed * math.cos(heading)
        vy = speed * math.sin(heading)
        pos = [pos[0] + vx * _FUTURE_STEP_S, pos[1] + vy * _FUTURE_STEP_S]
        waypoints.append(cache.Waypoint(t_offset_s=round(t, 2), x=pos[0], y=pos[1], z=0.0))
    return waypoints


def _make_rater_trajectories(
    rng: np.random.Generator, gt_waypoints: Sequence[cache.Waypoint]
) -> tuple[cache.RaterTrajectory, ...]:
    trajs = []
    for _ in range(_N_RATER_TRAJS):
        score = float(rng.integers(0, 11))  # integer-ish, in [0, 10]
        wps = tuple(
            cache.Waypoint(
                t_offset_s=w.t_offset_s,
                x=w.x + rng.normal(0.0, _RATER_NOISE_STD),
                y=w.y + rng.normal(0.0, _RATER_NOISE_STD),
                z=w.z,
            )
            for w in gt_waypoints
        )
        trajs.append(cache.RaterTrajectory(score=score, waypoints=wps))
    return tuple(trajs)


def _make_frames(
    rng: np.random.Generator, cameras: Sequence[str]
) -> tuple[cache.FrameRef, ...]:
    frames = []
    for camera in cameras:
        n_bytes = int(rng.integers(64, 256))
        data = rng.integers(0, 256, size=n_bytes, dtype=np.uint8).tobytes()
        frames.append(cache.FrameRef(camera=camera, offset_s=0.0, data=data))
    return tuple(frames)


def _generate_one_scenario(
    rng: np.random.Generator,
    cluster: str,
    idx: int,
    cameras: Sequence[str],
    source_shard: str,
) -> cache.ScenarioRecord:
    scenario_id = f"synthetic-{_slug(cluster)}-{idx:04d}"
    routing_command = str(rng.choice(ROUTING_COMMANDS))
    stationary = rng.random() < _STATIONARY_PROB
    speed0 = 0.0 if stationary else float(rng.uniform(_MIN_SPEED_MPS, _MAX_SPEED_MPS))
    yaw_rate = 0.0 if stationary else float(rng.normal(0.0, _YAW_RATE_STD))

    past_steps = _rollout_past(rng, speed0, yaw_rate, stationary)
    future_waypoints = _rollout_future(rng, speed0, yaw_rate, stationary)
    rater_trajectories = _make_rater_trajectories(rng, future_waypoints)
    frames = _make_frames(rng, cameras)

    return cache.ScenarioRecord(
        scenario_id=scenario_id,
        cluster=cluster,
        source_shard=source_shard,
        cache_version=SYNTHETIC_CACHE_VERSION,
        ego=cache.EgoHistory(routing_command=routing_command, steps=tuple(past_steps)),
        gt_trajectory=cache.GroundTruthTrajectory(waypoints=tuple(future_waypoints)),
        rater_trajectories=rater_trajectories,
        frames=frames,
    )


def counts_for_total(total_n: int) -> dict[str, int]:
    """Divide `total_n` scenarios as evenly as possible across the 11
    canonical clusters; any remainder goes to the first few clusters in
    canonical order. Used by `distill_cache.py --synthetic N`."""
    if total_n < 0:
        raise ValueError(f"total_n must be >= 0, got {total_n}")
    n_clusters = len(taxonomy.CLUSTERS)
    base, remainder = divmod(total_n, n_clusters)
    return {
        c: base + (1 if i < remainder else 0) for i, c in enumerate(taxonomy.CLUSTERS)
    }


def generate_synthetic_cache(
    cache_root: Path,
    *,
    seed: int = 0,
    counts: Union[int, Mapping[str, int]] = DEFAULT_COUNT_PER_CLUSTER,
    default_count: int = DEFAULT_COUNT_PER_CLUSTER,
    cameras: Sequence[str] = DEFAULT_CAMERAS,
    source_shard: str = "synthetic-shard-000",
) -> pd.DataFrame:
    """Deterministically generate a synthetic eval cache covering all 11
    WOD-E2E clusters, and write it (scenarios + index.parquet) under
    cache_root. Returns the index DataFrame.

    `counts`: either a flat per-cluster scenario count (int, applied to
    every canonical cluster), or a mapping from cluster name to count
    (clusters omitted from the mapping fall back to `default_count`).
    Same `seed` plus same `counts`/`cameras`/`source_shard` always
    produces byte-identical output (generation order is fixed: canonical
    cluster order, then index 0..count-1, consuming one shared RNG
    stream). NO real Waymo data is used or required.
    """
    if isinstance(counts, int):
        resolved_counts = {c: counts for c in taxonomy.CLUSTERS}
    else:
        for c in counts:
            if c not in taxonomy.CLUSTER_SET:
                raise ValueError(
                    f"Not a canonical cluster: {c!r}; expected one of "
                    f"{list(taxonomy.CLUSTERS)!r}"
                )
        resolved_counts = {
            c: counts.get(c, default_count) for c in taxonomy.CLUSTERS
        }

    rng = np.random.default_rng(seed)
    cache_root = Path(cache_root)
    for cluster in taxonomy.CLUSTERS:
        for i in range(resolved_counts[cluster]):
            record = _generate_one_scenario(rng, cluster, i, cameras, source_shard)
            cache.write_scenario(cache_root, record)

    df = index_mod.build_index(cache_root)
    cache.write_index(cache_root, df)
    return df


def generate_synthetic_cache_total(
    cache_root: Path,
    total_n: int,
    *,
    seed: int = 0,
    cameras: Sequence[str] = DEFAULT_CAMERAS,
    source_shard: str = "synthetic-shard-000",
) -> pd.DataFrame:
    """Convenience wrapper: generate `total_n` synthetic scenarios total,
    spread as evenly as possible across all 11 clusters. This is what
    `scripts/distill_cache.py --synthetic N` calls."""
    counts = counts_for_total(total_n)
    return generate_synthetic_cache(
        cache_root,
        seed=seed,
        counts=counts,
        cameras=cameras,
        source_shard=source_shard,
    )
