"""Figures for the data audit.

Every title goes through ``tag`` so a synthetic run is labelled on every figure.
Every function returns its ``Figure`` without showing or closing it: the caller
decides (the notebook calls ``plt.show()``). Frame-drawing functions (``frame_grid``, ``surround_view``) show camera images and
must only be called from notebook cells tagged ``frames`` (their outputs are
stripped before commit; see scripts/strip_frame_outputs.py).

Axes: x forward and y left in metres in the ego frame at t = 0; the birds-eye views
flip y so that left is on the left of the page.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from PIL import Image

from e2egate.audit import images
from e2egate.audit.config import PlotsConfig
from e2egate.audit.loading import ScenarioArrays
from e2egate.audit.mining import FeatureSpace
from e2egate.data import taxonomy

TagFn = Callable[[str], str]
Pick = tuple[str, int]  # (why it was picked, scenario position)

FRAME_GRID_SIZE = (15, 5.6)
EXAMPLE_LETTERS = "ABCDEFGH"


def apply_style(cfg: PlotsConfig) -> None:
    """Set the matplotlib defaults used by every audit figure."""
    mpl.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": cfg.grid,
            "axes.axisbelow": True,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "figure.dpi": cfg.dpi,
            "legend.frameon": False,
        }
    )


def frame_grid(
    picks: Sequence[Pick],
    camera: str,
    cache_root: Path,
    ids: list[str],
    clusters: pd.Series,
    speed0_mps: np.ndarray,
    tag: TagFn,
) -> Figure:
    """LOCAL ONLY: one camera's frame for each picked scenario (2 x 4 grid)."""
    fig, axes = plt.subplots(2, 4, figsize=FRAME_GRID_SIZE)
    for ax, (why, i) in zip(axes.ravel(), picks, strict=True):  # one pick per panel
        with Image.open(images.frame_path(cache_root, ids[i], camera)) as frame:
            ax.imshow(frame)
        ax.set_title(f"{why}\n{clusters.iloc[i]}, {speed0_mps[i]:.1f} m/s", fontsize=9)
        ax.axis("off")
    fig.suptitle(tag(f"4.1 {camera} camera, 4 random and 4 extreme scenarios"), x=0.01, ha="left", fontweight="bold")
    plt.tight_layout()
    return fig


def surround_view(position: int, cameras: Sequence[str], cache_root: Path, ids: list[str], tag: TagFn) -> Figure:
    """LOCAL ONLY: all cameras of one scenario (2 x 4 grid)."""
    fig, axes = plt.subplots(2, 4, figsize=FRAME_GRID_SIZE)
    for ax, camera in zip(axes.ravel(), cameras, strict=True):  # one camera per panel
        with Image.open(images.frame_path(cache_root, ids[position], camera)) as frame:
            ax.imshow(frame)
        ax.set_title(camera, fontsize=9)
        ax.axis("off")
    fig.suptitle(tag("4.1 all cameras, one random scenario"), x=0.01, ha="left", fontweight="bold")
    plt.tight_layout()
    return fig


def birds_eye(arrays: ScenarioArrays, picks: Sequence[Pick], n_examples: int, tag: TagFn, cfg: PlotsConfig) -> Figure:
    """Left: the logged future of every scenario. Right: anonymous examples A, B, ..."""
    ego, gt, rat = arrays.ego, arrays.gt, arrays.rat
    fig, (all_ax, example_ax) = plt.subplots(1, 2, figsize=(13, 5.2))
    for i in range(arrays.n):
        all_ax.plot(-gt[i, :, 2], gt[i, :, 1], color=cfg.blue, alpha=0.06, lw=1)
    all_ax.set_xlabel("left  <-  y (m)  ->  right")
    all_ax.set_ylabel("x forward (m)")
    all_ax.set_title(tag("Next 5 s of driving, all scenarios (axes not to scale)"))
    for k, (_, i) in enumerate(picks[:n_examples]):
        example_ax.plot(-ego[i, :, 2], ego[i, :, 1], color=cfg.gray, lw=1.5)
        example_ax.plot(-gt[i, :, 2], gt[i, :, 1], color=cfg.blue, lw=2)
        for j in range(rat.shape[1]):
            example_ax.plot(-rat[i, j, :, 1], rat[i, j, :, 0], color=cfg.orange, lw=1, alpha=0.7)
        example_ax.text(-gt[i, -1, 2], gt[i, -1, 1], EXAMPLE_LETTERS[k], fontsize=11, fontweight="bold")
    example_ax.set_xlabel("left  <-  y (m)  ->  right")
    example_ax.set_ylabel("x forward (m)")
    example_ax.set_title(tag("Examples A-D: history gray, future blue, raters orange"))
    plt.tight_layout()
    return fig


def brightness_by_camera(brightness: pd.DataFrame, front_camera: str, tag: TagFn, cfg: PlotsConfig) -> Figure:
    """Box plot of mean brightness per camera, and a histogram for the front camera."""
    fig, (box_ax, hist_ax) = plt.subplots(1, 2, figsize=(13, 4.2))
    box_ax.boxplot(
        [brightness[c].dropna() for c in brightness.columns], tick_labels=list(brightness.columns), showfliers=False
    )
    box_ax.set_ylabel("mean grey level")
    box_ax.tick_params(axis="x", rotation=40)
    box_ax.set_title(tag("Brightness by camera"))
    hist_ax.hist(brightness[front_camera].dropna(), bins=cfg.bins_summary, color=cfg.blue)
    hist_ax.set_xlabel(f"{front_camera} mean grey level")
    hist_ax.set_ylabel("scenarios")
    hist_ax.set_title(tag(f"{front_camera} brightness: is there a night mode?"))
    plt.tight_layout()
    return fig


def histogram_row(
    panels: Sequence[tuple[np.ndarray, str, str]], bins: int, tag: TagFn, cfg: PlotsConfig, log_y: bool = False
) -> Figure:
    """One row of histograms; each panel is (values, title, x label). NaN values are dropped."""
    fig, axes = plt.subplots(1, len(panels), figsize=(16, 3.6))
    for ax, (values, title, xlabel) in zip(axes, panels, strict=True):
        ax.hist(values[~np.isnan(values)], bins=bins, color=cfg.blue)
        ax.set_title(tag(title), fontsize=10)
        ax.set_xlabel(xlabel)
        if log_y:
            ax.set_yscale("log")
    plt.tight_layout()
    return fig


def pca_scatter(space: FeatureSpace, clusters: pd.Series, tag: TagFn, cfg: PlotsConfig) -> Figure:
    """PC1 vs PC2 coloured by scenario type, and the explained variance per component.

    Outliers are deliberately not marked: per-type outlier counts are suppressed.
    """
    fig, (scatter_ax, bar_ax) = plt.subplots(1, 2, figsize=(13, 4.8))
    colors = plt.get_cmap("tab20")
    present = [c for c in taxonomy.CLUSTERS if (clusters == c).any()]
    for k, name in enumerate(present):
        in_type = (clusters == name).to_numpy()
        scatter_ax.scatter(
            space.pc[in_type, 0],
            space.pc[in_type, 1],
            s=14,
            color=colors((2 * k) % 20),
            label=name,
            alpha=cfg.pca_alpha,
            marker=cfg.pca_markers[k % 10],
        )
    ratio = space.explained_variance_ratio
    scatter_ax.set_xlabel(f"PC1 ({ratio[0]:.0%})")
    scatter_ax.set_ylabel(f"PC2 ({ratio[1]:.0%})")
    scatter_ax.set_title(tag("PCA of the scenario features"))
    scatter_ax.legend(fontsize=7, ncol=2)
    bar_ax.bar(range(1, len(ratio) + 1), ratio, color=cfg.blue)
    bar_ax.set_xlabel("component")
    bar_ax.set_ylabel("share of variance")
    bar_ax.set_title(tag("Explained variance"))
    plt.tight_layout()
    return fig


def interval_plot(table: pd.DataFrame, tag: TagFn, cfg: PlotsConfig) -> Figure:
    """Mean speed per scenario type with its bootstrap interval (rows sorted by the caller)."""
    mean = table["mean speed (m/s)"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.errorbar(
        mean, range(len(table)), xerr=[mean - table["ci_low"], table["ci_high"] - mean], fmt="o", color=cfg.blue
    )
    ax.set_yticks(range(len(table)))
    ax.set_yticklabels(table.index)
    ax.set_xlabel("mean speed at t = 0 (m/s)")
    ax.set_title(tag("Speed by scenario type, 95% interval over whole sequences"))
    plt.tight_layout()
    return fig
