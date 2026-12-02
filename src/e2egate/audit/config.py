"""Audit configuration: typed access to configs/audit.yaml.

Unknown or missing keys raise, so a typo in the YAML fails loudly instead of
silently falling back to a default.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PathsConfig:
    """Repository-relative locations."""

    cache_dir: str
    raw_dir: str
    findings_doc: str


@dataclass(frozen=True)
class IntegrityConfig:
    """Thresholds for the integrity checks (units in the field names)."""

    expected_dt_s: float
    dt_tolerance_s: float
    time_zero_tolerance_s: float
    past_horizon_tolerance_s: float
    origin_tolerance_m: float
    max_speed_mps: float
    max_accel_mps2: float
    teleport_speed_mps: float
    heading_tolerance_rad: float
    min_rater_trajectories: int
    score_min: float
    score_max: float
    unit_check_min_speed_mps: float


@dataclass(frozen=True)
class ImagesConfig:
    """Image decoding and statistics settings (grey levels are 0-255)."""

    reduce_factor: int
    saturated_level: int
    dark_level: int
    low_detail_note: float


@dataclass(frozen=True)
class MotionConfig:
    """Finite-difference motion settings."""

    lateral_min_speed_mps: float


@dataclass(frozen=True)
class ManeuverConfig:
    """Rules for naming the observed manoeuvre from the logged future."""

    heading_window_steps: int
    stopped_speed_mps: float
    stopped_path_m: float
    moving_speed_mps: float
    end_stopped_speed_mps: float
    pull_away_speed_mps: float
    turn_deg: float
    straight_deg: float
    lateral_shift_m: float
    min_path_m: float
    wide_lateral_m: float


@dataclass(frozen=True)
class TagsConfig:
    """Thresholds for the scenario-tag proxies."""

    dark_brightness: float
    glare_fraction: float
    low_detail: float
    stationary_speed_mps: float
    stationary_note_speed_mps: float
    fast_speed_mps: float
    hard_braking_mps2: float
    common_types: int


@dataclass(frozen=True)
class MiningConfig:
    """Outlier and near-duplicate settings in the z-scored feature space."""

    knn_neighbors: int
    outlier_percentile: float
    near_duplicate_distance: float


@dataclass(frozen=True)
class ResamplingConfig:
    """Bootstrap and intraclass-correlation settings."""

    bootstrap_resamples: int
    ci_percentiles: tuple[float, float]
    icc_min_group_size: int


@dataclass(frozen=True)
class ExamplesConfig:
    """How many anonymous example scenarios to draw."""

    n_random: int


@dataclass(frozen=True)
class PlotsConfig:
    """Figure style."""

    blue: str
    orange: str
    gray: str
    grid: str
    dpi: int
    bins_summary: int
    bins_motion: int
    pca_alpha: float
    pca_markers: str


@dataclass(frozen=True)
class AuditConfig:
    """Everything the data audit reads from configs/audit.yaml."""

    seed: int
    paths: PathsConfig
    cameras: tuple[str, ...]
    synthetic_counts: dict[str, int]
    timing_sample_size: int
    integrity: IntegrityConfig
    images: ImagesConfig
    motion: MotionConfig
    maneuver: ManeuverConfig
    tags: TagsConfig
    mining: MiningConfig
    resampling: ResamplingConfig
    examples: ExamplesConfig
    plots: PlotsConfig


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    if key not in raw:
        raise ValueError(f"audit config is missing section {key!r}")
    return raw[key]


def load_audit_config(path: Path | str) -> AuditConfig:
    """Read and validate configs/audit.yaml.

    Raises:
        FileNotFoundError: the file does not exist.
        ValueError: a section is missing.
        TypeError: a section has a missing or unexpected key.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    resampling = dict(_section(raw, "resampling"))
    resampling["ci_percentiles"] = tuple(float(p) for p in resampling["ci_percentiles"])
    return AuditConfig(
        seed=int(raw["seed"]),
        paths=PathsConfig(**_section(raw, "paths")),
        cameras=tuple(raw["cameras"]),
        synthetic_counts={str(k): int(v) for k, v in _section(raw, "synthetic_counts").items()},
        timing_sample_size=int(raw["timing_sample_size"]),
        integrity=IntegrityConfig(**_section(raw, "integrity")),
        images=ImagesConfig(**_section(raw, "images")),
        motion=MotionConfig(**_section(raw, "motion")),
        maneuver=ManeuverConfig(**_section(raw, "maneuver")),
        tags=TagsConfig(**_section(raw, "tags")),
        mining=MiningConfig(**_section(raw, "mining")),
        resampling=ResamplingConfig(**resampling),
        examples=ExamplesConfig(**_section(raw, "examples")),
        plots=PlotsConfig(**_section(raw, "plots")),
    )
