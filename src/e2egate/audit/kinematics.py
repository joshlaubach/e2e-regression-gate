"""Motion derived from the logged ego history and future.

Frame: ego frame at t = 0 (x forward, y left, origin at the rear axle), metres
and seconds, 4 Hz. Speeds, accelerations and jerks are finite differences of
position at 4 Hz, which amplify position noise; treat their tails as upper bounds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from e2egate.audit.config import ManeuverConfig, MotionConfig
from e2egate.audit.loading import ScenarioArrays

MANEUVER_LABELS: tuple[str, ...] = (
    "stays stopped",
    "pulls away",
    "slows to a stop",
    "turns left",
    "turns right",
    "lateral shift (lane change?)",
)
STEADY_LABEL = "straight / steady"
UNKNOWN_LABEL = "unknown (missing data)"


@dataclass(frozen=True)
class Motion:
    """Position-derived motion for every scenario (history followed by future).

    Attributes:
        n_ego_steps: number of history points (the future starts at index n_ego_steps).
        dt_ego_s: [n, h-1] time steps inside the history.
        dt_future_s: [n, f] time steps from the last history point through the future.
        path_m: [n, h+f, 2] full (x, y) path.
        dt_s: [n, h+f-1] time step between consecutive path points.
        step_m: [n, h+f-1] distance covered per step.
        v_implied: [n, h+f-1] speed from positions, m/s.
        a_implied: [n, h+f-2] acceleration, m/s^2.
        jerk_implied: [n, h+f-3] jerk, m/s^3.
        yaw_rate: [n, h+f-2] heading change rate, rad/s.
        a_lateral: [n, h+f-2] lateral acceleration, m/s^2 (0 below the minimum speed).
        v_reported: [n, h] speed reported in the ego history, m/s.
        end_heading_rad: [n] direction of travel over the last ``heading_window_steps`` of the
            future, radians in [-pi, pi] (0 = straight ahead, positive = left).
    """

    n_ego_steps: int
    dt_ego_s: np.ndarray
    dt_future_s: np.ndarray
    path_m: np.ndarray
    dt_s: np.ndarray
    step_m: np.ndarray
    v_implied: np.ndarray
    a_implied: np.ndarray
    jerk_implied: np.ndarray
    yaw_rate: np.ndarray
    a_lateral: np.ndarray
    v_reported: np.ndarray
    end_heading_rad: np.ndarray

    @property
    def speed0_mps(self) -> np.ndarray:
        """Reported speed at the decision time t = 0, m/s."""
        return self.v_reported[:, -1]

    @property
    def path_length_m(self) -> np.ndarray:
        """Distance travelled over the future, m."""
        return np.nansum(self.step_m[:, self.n_ego_steps - 1 :], axis=1)

    # Step k runs from path point k to k+1, so the first future step is k = n_ego_steps - 1
    # (t = 0 to the first future point). Acceleration and lateral acceleration at index k
    # use steps k and k+1, jerk uses steps k to k+2. The entries before k = n_ego_steps - 1
    # include a history step (the change across t = 0), so the "future" slices start there.
    @property
    def v_future(self) -> np.ndarray:
        """Implied speed over each future step (f entries)."""
        return self.v_implied[:, self.n_ego_steps - 1 :]

    @property
    def a_future(self) -> np.ndarray:
        """Acceleration between consecutive future steps (f - 1 entries)."""
        return self.a_implied[:, self.n_ego_steps - 1 :]

    @property
    def jerk_future(self) -> np.ndarray:
        """Jerk across three consecutive future steps (f - 2 entries)."""
        return self.jerk_implied[:, self.n_ego_steps - 1 :]

    @property
    def a_lateral_future(self) -> np.ndarray:
        """Lateral acceleration between consecutive future steps (f - 1 entries)."""
        return self.a_lateral[:, self.n_ego_steps - 1 :]

    @property
    def v_end(self) -> np.ndarray:
        """Implied speed over the last step of the future, m/s."""
        return self.v_implied[:, -1]


def compute_motion(arrays: ScenarioArrays, motion_cfg: MotionConfig, heading_window_steps: int) -> Motion:
    """Derive speed, acceleration, jerk, yaw rate and lateral acceleration from positions."""
    ego, gt = arrays.ego, arrays.gt
    path = np.concatenate([ego[:, :, 1:3], gt[:, :, 1:3]], axis=1)
    times = np.concatenate([ego[:, :, 0], gt[:, :, 0]], axis=1)
    dt = np.diff(times, axis=1)
    step = np.linalg.norm(np.diff(path, axis=1), axis=2)
    v = step / dt
    a = np.diff(v, axis=1) / dt[:, 1:]
    jerk = np.diff(a, axis=1) / dt[:, 2:]
    heading = np.arctan2(np.diff(path[:, :, 1], axis=1), np.diff(path[:, :, 0], axis=1))
    yaw = np.angle(np.exp(1j * np.diff(heading, axis=1))) / dt[:, 1:]  # wraps a heading change into [-pi, pi]
    a_lat = np.where(v[:, 1:] > motion_cfg.lateral_min_speed_mps, v[:, 1:] * yaw, 0.0)
    w = heading_window_steps
    end_heading = np.arctan2(gt[:, -1, 2] - gt[:, -w - 1, 2], gt[:, -1, 1] - gt[:, -w - 1, 1])
    return Motion(
        n_ego_steps=ego.shape[1],
        dt_ego_s=np.diff(ego[:, :, 0], axis=1),
        dt_future_s=np.diff(np.concatenate([ego[:, -1:, 0], gt[:, :, 0]], axis=1), axis=1),
        path_m=path,
        dt_s=dt,
        step_m=step,
        v_implied=v,
        a_implied=a,
        jerk_implied=jerk,
        yaw_rate=yaw,
        a_lateral=a_lat,
        v_reported=ego[:, :, 4],
        end_heading_rad=end_heading,
    )


def classify_maneuvers(arrays: ScenarioArrays, motion: Motion, cfg: ManeuverConfig) -> np.ndarray:
    """Name the manoeuvre each scenario shows, from the first matching rule.

    The heading is read from the last second of the future, and paths shorter than
    ``min_path_m`` are never called turns or lateral shifts (heading from a few
    centimetres of movement is noise). A scenario whose speed, end speed, heading or end
    position is missing is labelled ``UNKNOWN_LABEL``, never "straight / steady".
    """
    speed0, path_len, v_end = motion.speed0_mps, motion.path_length_m, motion.v_end
    end_heading = motion.end_heading_rad
    turn = np.deg2rad(cfg.turn_deg)
    long_enough = path_len > cfg.min_path_m
    missing = np.isnan(speed0) | np.isnan(v_end) | np.isnan(end_heading) | np.isnan(arrays.gt[:, -1, 2])
    conditions = [
        missing,
        (speed0 < cfg.stopped_speed_mps) & (path_len < cfg.stopped_path_m),
        (speed0 < cfg.stopped_speed_mps) & (v_end >= cfg.pull_away_speed_mps),
        (speed0 >= cfg.moving_speed_mps) & (v_end < cfg.end_stopped_speed_mps),
        (end_heading > turn) & long_enough,
        (end_heading < -turn) & long_enough,
        (np.abs(arrays.gt[:, -1, 2]) > cfg.lateral_shift_m)
        & (np.abs(end_heading) < np.deg2rad(cfg.straight_deg))
        & long_enough,
    ]
    return np.select(conditions, [UNKNOWN_LABEL, *MANEUVER_LABELS], STEADY_LABEL)
