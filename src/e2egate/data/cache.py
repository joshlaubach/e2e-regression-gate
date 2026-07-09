"""Eval-cache write/read API.

This module is the frozen Phase-1 layout contract (PLAN.md Section 3,
Section 4.2) that the model-agent and eval-stats-agent build on top of.
Implement exactly; changes after freeze require an ADR in
docs/decisions/ (PLAN.md Section 8).

On-disk layout, rooted at some cache directory (typically data/cache/):

    <cache_root>/index.parquet
    <cache_root>/scenarios/<scenario_id>/frames/<camera>__t<offset_s>.jpg
    <cache_root>/scenarios/<scenario_id>/ego.json
    <cache_root>/scenarios/<scenario_id>/labels.json
    <cache_root>/scenarios/<scenario_id>/meta.json

Frame bytes are opaque: this module never decodes an image, only ever
reads/writes raw bytes. See taxonomy.py for the cluster vocabulary and
index.py for building/validating index.parquet from a cache directory.

index.parquet columns (order is part of the contract):
    scenario_id      str    unique scenario identifier
    cluster          str    one of taxonomy.CLUSTERS
    ego_speed_mps    float  ego speed at the decision timestamp (t=0)
    routing_command  str    e.g. "GO_STRAIGHT", "GO_LEFT", "GO_RIGHT"
    has_rater_labels bool   True iff >=1 valid rater trajectory present
    n_rater_trajs    int    number of valid rater trajectories (0-3)
    source_shard     str    provenance: originating shard file/name
    cache_version    str    e.g. "synthetic-v1"
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Layout contract constants
# ---------------------------------------------------------------------------

INDEX_COLUMNS: tuple[str, ...] = (
    "scenario_id",
    "cluster",
    "ego_speed_mps",
    "routing_command",
    "has_rater_labels",
    "n_rater_trajs",
    "source_shard",
    "cache_version",
)

# Pandas dtypes used when constructing an index DataFrame from scratch.
# Kept loose (not enforced on read) since parquet round-trips these
# faithfully; used by index.build_index to produce a consistent frame.
INDEX_DTYPES: dict[str, str] = {
    "scenario_id": "object",
    "cluster": "object",
    "ego_speed_mps": "float64",
    "routing_command": "object",
    "has_rater_labels": "bool",
    "n_rater_trajs": "int64",
    "source_shard": "object",
    "cache_version": "object",
}

_SCENARIOS_DIRNAME = "scenarios"
_INDEX_FILENAME = "index.parquet"
_FRAMES_DIRNAME = "frames"
_EGO_FILENAME = "ego.json"
_LABELS_FILENAME = "labels.json"
_META_FILENAME = "meta.json"

_FRAME_NAME_RE = re.compile(
    r"^(?P<camera>[A-Za-z0-9_]+)__t(?P<offset>-?\d+\.\d{2})\.jpg$"
)


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def index_path(cache_root: Path) -> Path:
    return Path(cache_root) / _INDEX_FILENAME


def scenarios_root(cache_root: Path) -> Path:
    return Path(cache_root) / _SCENARIOS_DIRNAME


def scenario_dir(cache_root: Path, scenario_id: str) -> Path:
    return scenarios_root(cache_root) / scenario_id


def frames_dir(cache_root: Path, scenario_id: str) -> Path:
    return scenario_dir(cache_root, scenario_id) / _FRAMES_DIRNAME


def ego_path(cache_root: Path, scenario_id: str) -> Path:
    return scenario_dir(cache_root, scenario_id) / _EGO_FILENAME


def labels_path(cache_root: Path, scenario_id: str) -> Path:
    return scenario_dir(cache_root, scenario_id) / _LABELS_FILENAME


def meta_path(cache_root: Path, scenario_id: str) -> Path:
    return scenario_dir(cache_root, scenario_id) / _META_FILENAME


def frame_filename(camera: str, offset_s: float) -> str:
    """The canonical frame filename for a given camera and time offset.

    Example: frame_filename("FRONT", 0.0) == "FRONT__t0.00.jpg"
    """
    if not re.fullmatch(r"[A-Za-z0-9_]+", camera):
        raise ValueError(
            f"camera name must be alphanumeric or underscore, got {camera!r}"
        )
    return f"{camera}__t{offset_s:.2f}.jpg"


def parse_frame_filename(filename: str) -> tuple[str, float]:
    """Inverse of frame_filename; raises ValueError naming the bad filename."""
    m = _FRAME_NAME_RE.match(filename)
    if not m:
        raise ValueError(
            f"does not match the frame filename contract "
            f"'<camera>__t<offset_s>.jpg': {filename!r}"
        )
    return m.group("camera"), float(m.group("offset"))


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameRef:
    """One opaque camera frame at one time offset (seconds, relative to
    the scenario's decision timestamp t=0)."""

    camera: str
    offset_s: float
    data: bytes


@dataclass(frozen=True)
class EgoStep:
    """One step of ego history, in the ego frame at t=0 (see
    src/e2egate/data/protos/README.md for the coordinate-frame
    provenance and the open R4 caveat)."""

    t_offset_s: float
    x: float
    y: float
    heading_rad: float
    speed_mps: float


@dataclass(frozen=True)
class EgoHistory:
    routing_command: str
    steps: tuple[EgoStep, ...]

    @property
    def speed_at_t0_mps(self) -> float:
        """Speed at the decision timestamp: the last history step (t=0
        is, by construction, always the final element -- see
        distill_cache.py / synthetic.py, both of which order steps
        earliest-first)."""
        if not self.steps:
            raise ValueError("EgoHistory has no steps; cannot read speed at t=0")
        return self.steps[-1].speed_mps


@dataclass(frozen=True)
class Waypoint:
    t_offset_s: float
    x: float
    y: float
    z: float = 0.0


@dataclass(frozen=True)
class GroundTruthTrajectory:
    waypoints: tuple[Waypoint, ...]


@dataclass(frozen=True)
class RaterTrajectory:
    score: float
    waypoints: tuple[Waypoint, ...]


@dataclass(frozen=True)
class ScenarioRecord:
    scenario_id: str
    cluster: str
    source_shard: str
    cache_version: str
    ego: EgoHistory
    gt_trajectory: GroundTruthTrajectory
    rater_trajectories: tuple[RaterTrajectory, ...]
    frames: tuple[FrameRef, ...] = field(default_factory=tuple)

    @property
    def has_rater_labels(self) -> bool:
        return len(self.rater_trajectories) > 0

    @property
    def n_rater_trajs(self) -> int:
        return len(self.rater_trajectories)

    def index_row(self) -> dict:
        """This scenario's contribution to index.parquet."""
        return {
            "scenario_id": self.scenario_id,
            "cluster": self.cluster,
            "ego_speed_mps": self.ego.speed_at_t0_mps,
            "routing_command": self.ego.routing_command,
            "has_rater_labels": self.has_rater_labels,
            "n_rater_trajs": self.n_rater_trajs,
            "source_shard": self.source_shard,
            "cache_version": self.cache_version,
        }


# ---------------------------------------------------------------------------
# Write / read: one scenario
# ---------------------------------------------------------------------------


def write_scenario(cache_root: Path, record: ScenarioRecord) -> None:
    """Write one scenario's frames + ego.json + labels.json + meta.json.

    Overwrites any existing directory content for this scenario_id.
    Frame bytes are written as-is (opaque; never decoded/re-encoded).
    """
    cache_root = Path(cache_root)
    sdir = scenario_dir(cache_root, record.scenario_id)
    fdir = frames_dir(cache_root, record.scenario_id)
    fdir.mkdir(parents=True, exist_ok=True)

    for frame in record.frames:
        path = fdir / frame_filename(frame.camera, frame.offset_s)
        path.write_bytes(frame.data)

    ego_doc = {
        "scenario_id": record.scenario_id,
        "routing_command": record.ego.routing_command,
        "history": [asdict(step) for step in record.ego.steps],
    }
    ego_path(cache_root, record.scenario_id).write_text(
        json.dumps(ego_doc, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )

    labels_doc = {
        "scenario_id": record.scenario_id,
        "gt_trajectory": {
            "waypoints": [asdict(w) for w in record.gt_trajectory.waypoints]
        },
        "rater_trajectories": [
            {
                "score": rt.score,
                "waypoints": [asdict(w) for w in rt.waypoints],
            }
            for rt in record.rater_trajectories
        ],
    }
    labels_path(cache_root, record.scenario_id).write_text(
        json.dumps(labels_doc, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )

    meta_doc = {
        "scenario_id": record.scenario_id,
        "cluster": record.cluster,
        "source_shard": record.source_shard,
        "cache_version": record.cache_version,
    }
    meta_path(cache_root, record.scenario_id).write_text(
        json.dumps(meta_doc, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )


def read_scenario(cache_root: Path, scenario_id: str) -> ScenarioRecord:
    """Read one scenario back into a ScenarioRecord.

    Raises FileNotFoundError (naming the scenario and the missing path)
    if the scenario directory or any required file is absent.
    """
    cache_root = Path(cache_root)
    sdir = scenario_dir(cache_root, scenario_id)
    if not sdir.is_dir():
        raise FileNotFoundError(
            f"scenario={scenario_id} field=scenario_dir: no such directory: {sdir}"
        )

    def _read_json(path: Path, field_name: str) -> dict:
        if not path.is_file():
            raise FileNotFoundError(
                f"scenario={scenario_id} field={field_name}: missing file: {path}"
            )
        return json.loads(path.read_text(encoding="utf-8"))

    meta_doc = _read_json(meta_path(cache_root, scenario_id), _META_FILENAME)
    ego_doc = _read_json(ego_path(cache_root, scenario_id), _EGO_FILENAME)
    labels_doc = _read_json(labels_path(cache_root, scenario_id), _LABELS_FILENAME)

    ego = EgoHistory(
        routing_command=ego_doc["routing_command"],
        steps=tuple(
            EgoStep(
                t_offset_s=s["t_offset_s"],
                x=s["x"],
                y=s["y"],
                heading_rad=s["heading_rad"],
                speed_mps=s["speed_mps"],
            )
            for s in ego_doc["history"]
        ),
    )

    gt_trajectory = GroundTruthTrajectory(
        waypoints=tuple(
            Waypoint(t_offset_s=w["t_offset_s"], x=w["x"], y=w["y"], z=w.get("z", 0.0))
            for w in labels_doc["gt_trajectory"]["waypoints"]
        )
    )
    rater_trajectories = tuple(
        RaterTrajectory(
            score=rt["score"],
            waypoints=tuple(
                Waypoint(
                    t_offset_s=w["t_offset_s"], x=w["x"], y=w["y"], z=w.get("z", 0.0)
                )
                for w in rt["waypoints"]
            ),
        )
        for rt in labels_doc["rater_trajectories"]
    )

    fdir = frames_dir(cache_root, scenario_id)
    frames = []
    if fdir.is_dir():
        for path in sorted(fdir.iterdir()):
            if not path.is_file():
                continue
            camera, offset_s = parse_frame_filename(path.name)
            frames.append(
                FrameRef(camera=camera, offset_s=offset_s, data=path.read_bytes())
            )

    return ScenarioRecord(
        scenario_id=meta_doc["scenario_id"],
        cluster=meta_doc["cluster"],
        source_shard=meta_doc["source_shard"],
        cache_version=meta_doc["cache_version"],
        ego=ego,
        gt_trajectory=gt_trajectory,
        rater_trajectories=rater_trajectories,
        frames=tuple(frames),
    )


def list_scenario_ids(cache_root: Path) -> list[str]:
    """All scenario_ids present under <cache_root>/scenarios/, sorted."""
    root = scenarios_root(Path(cache_root))
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir())


# ---------------------------------------------------------------------------
# Write / read: index.parquet
# ---------------------------------------------------------------------------


def write_index(cache_root: Path, df: pd.DataFrame) -> None:
    """Persist an index DataFrame to <cache_root>/index.parquet.

    Thin IO wrapper: does not validate; see index.py for schema
    validation. Column order is normalized to INDEX_COLUMNS when all are
    present, so files on disk are always in contract order.
    """
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    out = df
    if all(c in df.columns for c in INDEX_COLUMNS):
        extra = [c for c in df.columns if c not in INDEX_COLUMNS]
        out = df[list(INDEX_COLUMNS) + extra]
    out.to_parquet(index_path(cache_root), index=False)


def read_index(cache_root: Path) -> pd.DataFrame:
    """Read <cache_root>/index.parquet.

    Raises FileNotFoundError naming the expected path if absent.
    """
    path = index_path(cache_root)
    if not path.is_file():
        raise FileNotFoundError(f"field=index.parquet: missing file: {path}")
    return pd.read_parquet(path)
