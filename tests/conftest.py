"""Shared fixtures for the data-audit tests (src/e2egate/audit/)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")  # no windows; set before pyplot is imported anywhere

from e2egate.audit import kinematics, loading  # noqa: E402
from e2egate.audit.config import AuditConfig, load_audit_config  # noqa: E402
from e2egate.data import taxonomy  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SMALL_COUNTS = {c: (0 if c == "Spotlight" else 4) for c in taxonomy.CLUSTERS}  # 40 scenarios
EGO_STEPS, FUTURE_STEPS, DT_S = 16, 20, 0.25


@pytest.fixture(scope="session")
def audit_cfg() -> AuditConfig:
    return load_audit_config(REPO_ROOT / "configs" / "audit.yaml")


@pytest.fixture(scope="session")
def small_cfg(audit_cfg) -> AuditConfig:
    return dataclasses.replace(audit_cfg, synthetic_counts=SMALL_COUNTS)


@pytest.fixture(scope="session")
def audit_session(small_cfg):
    """A forced-synthetic session with 40 scenarios (8 cameras each)."""
    return loading.open_session(small_cfg, REPO_ROOT, environ={"E2E_EDA_FORCE_SYNTHETIC": "1"})


@pytest.fixture(scope="session")
def audit_arrays(audit_session):
    return loading.load_arrays(audit_session.cache_root, audit_session.index)


def _track(position_of_t, speed_at_zero: float, speed_fn=None):
    """Ego history (t <= 0) and future (t > 0) for one hand-built scenario.

    ``position_of_t(t)`` returns (x, y) in metres; the history reports ``speed_at_zero`` m/s.
    """
    t_ego = np.arange(-(EGO_STEPS - 1), 1) * DT_S
    t_gt = np.arange(1, FUTURE_STEPS + 1) * DT_S
    ego = np.array([[t, *position_of_t(t), 0.0, speed_at_zero] for t in t_ego])
    gt = np.array([[t, *position_of_t(t)] for t in t_gt])
    return ego, gt


def _scenario_paths():
    """name -> (ego, gt): six scenarios whose manoeuvre is known by construction."""
    cruise = lambda t: (10.0 * t, 0.0)  # noqa: E731 - straight at 10 m/s
    stopped = lambda t: (0.0, 0.0)  # noqa: E731
    left = lambda t: (10.0 * min(t, 0.0), 10.0 * max(t, 0.0))  # noqa: E731 - turns 90 degrees left at t = 0
    brake = lambda t: (10.0 * t if t <= 0 else 10.0 * min(t, 2.0) - 2.5 * min(t, 2.0) ** 2, 0.0)  # noqa: E731 - 5 m/s^2 to a stop in 2 s
    pull = lambda t: (2.0 * max(t, 0.0), 0.0)  # noqa: E731 - from rest to 2 m/s
    shift = lambda t: (10.0 * t, 3.0 * min(max(t, 0.0) / 2.0, 1.0))  # noqa: E731 - 3 m sideways within 2 s
    return {
        "cruise": (_track(cruise, 10.0), "straight / steady"),
        "stopped": (_track(stopped, 0.0), "stays stopped"),
        "left": (_track(left, 10.0), "turns left"),
        "brake": (_track(brake, 10.0), "slows to a stop"),
        "pull": (_track(pull, 0.0), "pulls away"),
        "shift": (_track(shift, 10.0), "lateral shift (lane change?)"),
    }


@pytest.fixture(scope="session")
def hand_expected_maneuvers() -> list[str]:
    return [label for _, label in _scenario_paths().values()]


@pytest.fixture
def hand_arrays() -> loading.ScenarioArrays:
    """Six hand-built scenarios; the raters follow the logged future exactly."""
    tracks = [t for t, _ in _scenario_paths().values()]
    ego = np.stack([e for e, _ in tracks])
    gt = np.stack([g for _, g in tracks])
    n = len(tracks)
    rat = np.repeat(gt[:, None, :, 1:3], 3, axis=1)
    return loading.ScenarioArrays(
        ids=[f"hand-{i:04d}" for i in range(n)],
        routing=["GO_STRAIGHT"] * n,
        ego=ego,
        gt=gt,
        rat=rat,
        rat_len=np.full((n, 3), FUTURE_STEPS),
        rat_t_last=np.full((n, 3), FUTURE_STEPS * DT_S),
        score=np.tile([6.0, 8.0, 9.0], (n, 1)),
        n_rater=np.full(n, 3),
        load_seconds=0.0,
    )


@pytest.fixture
def hand_motion(hand_arrays, audit_cfg) -> kinematics.Motion:
    return kinematics.compute_motion(hand_arrays, audit_cfg.motion, audit_cfg.maneuver.heading_window_steps)


@pytest.fixture
def hand_index(hand_arrays) -> pd.DataFrame:
    clusters = ["Intersection", "Cyclists", "Cyclists", "Pedestrians", "Pedestrians", "Others"]
    return pd.DataFrame({"scenario_id": hand_arrays.ids, "cluster": clusters})
