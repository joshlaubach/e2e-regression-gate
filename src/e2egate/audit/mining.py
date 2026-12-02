"""Pattern mining: a small feature vector per scenario, PCA, outliers, near-duplicates.

No pretrained model is used. Features are z-scored; PCA is an SVD of the z-scored matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from e2egate.audit.config import MiningConfig
from e2egate.audit.kinematics import Motion
from e2egate.audit.loading import ScenarioArrays

FEATURE_NAMES: tuple[str, ...] = (
    "speed",
    "path length",
    "end x",
    "end y",
    "end heading",
    "peak |a|",
    "brightness",
    "contrast",
    "log detail",
)


@dataclass(frozen=True)
class FeatureSpace:
    """PCA and neighbour structure of the scenario features.

    Attributes:
        z: [n, d] z-scored features.
        pc: [n, d] principal-component scores.
        components: [d, d] principal axes (rows).
        explained_variance_ratio: [d] share of variance per component.
        outlier: [n] True for the scenarios farthest from their k-th nearest neighbour.
        near_duplicate_pairs: scenario pairs closer than the near-duplicate distance.
    """

    z: np.ndarray
    pc: np.ndarray
    components: np.ndarray
    explained_variance_ratio: np.ndarray
    outlier: np.ndarray
    near_duplicate_pairs: int


def scenario_features(arrays: ScenarioArrays, motion: Motion, front: pd.DataFrame) -> np.ndarray:
    """[n, 9] feature matrix (see FEATURE_NAMES); front-camera stats are NaN if a frame is missing."""
    positions = range(arrays.n)
    return np.column_stack(
        [
            motion.speed0_mps,
            motion.path_length_m,
            arrays.gt[:, -1, 1],
            arrays.gt[:, -1, 2],
            motion.end_heading_rad,
            np.nanmax(np.abs(motion.a_future), axis=1),
            front["bright"].reindex(positions).to_numpy(),
            front["contrast"].reindex(positions).to_numpy(),
            np.log1p(front["detail"].reindex(positions).to_numpy()),
        ]
    )


def build_feature_space(features: np.ndarray, cfg: MiningConfig) -> FeatureSpace:
    """Z-score, run PCA, flag k-NN outliers and count near-duplicate pairs."""
    spread = np.nanstd(features, 0)
    z = np.nan_to_num((features - np.nanmean(features, 0)) / np.where(spread == 0, 1, spread))
    _, singular, components = np.linalg.svd(z, full_matrices=False)
    if not 1 <= cfg.knn_neighbors < len(z):
        raise ValueError(
            f"knn_neighbors must be between 1 and {len(z) - 1} for {len(z)} scenarios, got {cfg.knn_neighbors}"
        )
    distance = cdist(z, z)
    np.fill_diagonal(distance, np.inf)
    knn = np.sort(distance, axis=1)[:, cfg.knn_neighbors - 1]
    return FeatureSpace(
        z=z,
        pc=z @ components.T,
        components=components,
        explained_variance_ratio=singular**2 / np.sum(singular**2),
        outlier=knn > np.percentile(knn, cfg.outlier_percentile),
        near_duplicate_pairs=int(np.sum(np.triu(distance < cfg.near_duplicate_distance))),
    )


def leading_features(space: FeatureSpace, names: tuple[str, ...] = FEATURE_NAMES) -> pd.Series:
    """Absolute loading of each feature on PC1, largest first."""
    return pd.Series(np.abs(space.components[0]), index=list(names)).sort_values(ascending=False)
