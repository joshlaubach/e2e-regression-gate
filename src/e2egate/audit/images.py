"""Camera-frame statistics.

Grey levels are 0-255. "Detail" is the variance of the Laplacian (low = blurry or
featureless); "glare" is the share of pixels at or above the saturated level.
These are cheap proxies, not photometric measurements.
"""

from __future__ import annotations

import hashlib
import io
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from e2egate.audit.config import ImagesConfig
from e2egate.data import cache

log = logging.getLogger(__name__)

TABLE_COLUMNS = ["i", "cam", "w", "h", "bright", "contrast", "detail", "glare", "dark"]


@dataclass(frozen=True)
class ImageProfile:
    """Per-image statistics for the whole cache.

    Attributes:
        table: one row per decoded image (scenario position ``i``, camera, size in pixels,
            mean brightness, contrast = grey-level std, Laplacian variance, glare share,
            share of black pixels).
        unreadable: images that could not be decoded.
        duplicate_groups: groups of two or more different scenarios with byte-identical images
            (identical frames from two cameras of one scenario do not count).
    """

    table: pd.DataFrame
    unreadable: int
    duplicate_groups: int


def frame_path(cache_root: Path, scenario_id: str, camera: str) -> Path:
    """Path of one scenario's frame for ``camera``."""
    folder = cache.frames_dir(cache_root, scenario_id)
    for path in sorted(folder.glob("*.jpg"), key=lambda p: p.name):
        if cache.parse_frame_filename(path.name)[0] == camera:
            return path
    raise FileNotFoundError(f"no {camera} frame for the scenario in {folder.name!r}")


def load_gray(source: Path | bytes, reduce_factor: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Decode an image to grey levels.

    With ``reduce_factor`` > 1 the JPEG is decoded at about 1/reduce_factor size
    (PIL ``draft`` in mode L); with 1 it is decoded in full and converted to L.
    The two paths give slightly different grey levels, so callers must keep using
    the same factor for numbers they compare.

    Returns:
        (grey-level array as float, (width, height) of the original image in pixels).
    """
    image = Image.open(io.BytesIO(source) if isinstance(source, bytes) else source)
    width, height = image.size
    if reduce_factor > 1:
        image.draft("L", (max(width // reduce_factor, 1), max(height // reduce_factor, 1)))
    return np.asarray(image.convert("L"), dtype=float), (width, height)


def laplacian_variance(gray: np.ndarray) -> float:
    """Variance of the 4-neighbour Laplacian over the interior of a grey image."""
    c = gray[1:-1, 1:-1]
    lap = 4 * c - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:]
    return float(lap.var())


def profile_images(cache_root: Path, ids: list[str], cfg: ImagesConfig) -> ImageProfile:
    """Decode every frame at reduced size and collect per-image statistics."""
    rows, unreadable, hashes = [], 0, {}
    for i, scenario_id in enumerate(ids):
        for path in cache.frames_dir(cache_root, scenario_id).glob("*.jpg"):
            camera = cache.parse_frame_filename(path.name)[0]
            raw = path.read_bytes()
            try:
                gray, (width, height) = load_gray(raw, cfg.reduce_factor)
            except (OSError, ValueError):
                unreadable += 1
                log.debug("could not decode a %s frame", camera, exc_info=True)
                continue
            hashes.setdefault(hashlib.md5(raw, usedforsecurity=False).hexdigest(), []).append(i)
            rows.append(
                (
                    i,
                    camera,
                    width,
                    height,
                    gray.mean(),
                    gray.std(),
                    laplacian_variance(gray),
                    (gray >= cfg.saturated_level).mean(),
                    (gray <= cfg.dark_level).mean(),
                )
            )
    if unreadable:
        log.warning("%d image(s) could not be decoded and were skipped", unreadable)
    return ImageProfile(
        table=pd.DataFrame(rows, columns=TABLE_COLUMNS),
        unreadable=unreadable,
        duplicate_groups=sum(len(set(v)) > 1 for v in hashes.values()),
    )


def full_resolution_levels(
    cache_root: Path, ids: list[str], camera: str, cfg: ImagesConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Mean brightness and saturated-pixel share of one camera, decoded at full size.

    Used only to pick example scenarios; the audit's statistics use the reduced decode.
    """
    brightness, saturated = [], []
    for scenario_id in ids:
        gray = load_gray(frame_path(cache_root, scenario_id, camera), 1)[0]
        brightness.append(gray.mean())
        saturated.append((gray >= cfg.saturated_level).mean())
    return np.array(brightness), np.array(saturated)


def camera_table(table: pd.DataFrame) -> pd.DataFrame:
    """Per-camera summary: count, brightness, contrast, detail, glare and image size."""
    stat = (
        table.groupby("cam")
        .agg(
            n=("i", "size"),
            brightness_mean=("bright", "mean"),
            brightness_min=("bright", "min"),
            brightness_max=("bright", "max"),
            contrast_mean=("contrast", "mean"),
            detail_median=("detail", "median"),
            glare_pct_mean=("glare", lambda s: 100 * s.mean()),
        )
        .round(2)
    )
    size = table.groupby("cam")[["w", "h"]].agg(
        lambda s: str(int(s.min())) if s.min() == s.max() else f"{int(s.min())}-{int(s.max())}"
    )
    stat["width"], stat["height"] = size["w"], size["h"]
    return stat


def low_detail_counts(table: pd.DataFrame, threshold: float) -> pd.Series:
    """Per camera, how many images have Laplacian variance below ``threshold``."""
    return (table["detail"] < threshold).groupby(table["cam"]).sum()


def brightness_by_scenario(table: pd.DataFrame) -> pd.DataFrame:
    """Scenario-by-camera table of mean brightness."""
    return table.pivot(index="i", columns="cam", values="bright")
