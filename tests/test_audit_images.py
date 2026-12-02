"""Camera-frame statistics (src/e2egate/audit/images.py)."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from e2egate.audit import images
from e2egate.data import cache


def _jpeg(level: int, size=(64, 48), noise: float = 0.0, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    pixels = np.clip(level + rng.normal(0, noise, (size[1], size[0])), 0, 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels, "L").convert("RGB").save(buffer, "JPEG", quality=95)
    return buffer.getvalue()


def _write_frame(root, scenario_id, camera, data):
    folder = cache.frames_dir(root, scenario_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / cache.frame_filename(camera, 0.0)).write_bytes(data)


def test_laplacian_variance_is_zero_for_a_flat_image_and_positive_for_noise():
    assert images.laplacian_variance(np.full((20, 20), 100.0)) == 0.0
    noisy = np.random.default_rng(0).normal(100, 20, (20, 20))
    assert images.laplacian_variance(noisy) > 100


def test_load_gray_reports_the_original_size_and_reduces_when_asked():
    data = _jpeg(120, size=(64, 48))
    full, size_full = images.load_gray(data, 1)
    reduced, size_reduced = images.load_gray(data, 4)
    assert size_full == size_reduced == (64, 48)
    assert full.shape == (48, 64)
    assert reduced.shape[0] < full.shape[0]
    assert reduced.mean() == pytest.approx(120, abs=3)


def test_profile_counts_unreadable_and_duplicate_frames(tmp_path, audit_cfg):
    same = _jpeg(100, noise=10, seed=1)
    _write_frame(tmp_path, "s0", "FRONT", same)
    _write_frame(tmp_path, "s1", "FRONT", same)  # byte-identical to s0
    _write_frame(tmp_path, "s0", "REAR", _jpeg(200, noise=10, seed=2))
    _write_frame(tmp_path, "s1", "REAR", b"this is not a jpeg")
    profile = images.profile_images(tmp_path, ["s0", "s1"], audit_cfg.images)
    assert profile.unreadable == 1
    assert profile.duplicate_groups == 1
    assert len(profile.table) == 3
    front = profile.table[profile.table["cam"] == "FRONT"]
    assert front["bright"].between(90, 110).all()
    assert (profile.table["w"] == 64).all()


def test_saturated_and_dark_shares(tmp_path, audit_cfg):
    _write_frame(tmp_path, "bright", "FRONT", _jpeg(255))
    _write_frame(tmp_path, "dark", "FRONT", _jpeg(0))
    table = images.profile_images(tmp_path, ["bright", "dark"], audit_cfg.images).table
    assert table.loc[0, "glare"] > 0.9 and table.loc[0, "dark"] == 0
    assert table.loc[1, "dark"] > 0.9 and table.loc[1, "glare"] == 0


def test_full_resolution_levels_and_frame_path(tmp_path, audit_cfg):
    _write_frame(tmp_path, "a", "FRONT", _jpeg(40))
    _write_frame(tmp_path, "b", "FRONT", _jpeg(220))
    brightness, saturated = images.full_resolution_levels(tmp_path, ["a", "b"], "FRONT", audit_cfg.images)
    assert brightness[0] < brightness[1]
    assert saturated.shape == (2,)
    assert images.frame_path(tmp_path, "a", "FRONT").name.startswith("FRONT")


def test_camera_table_summarises_size_and_counts():
    table = pd.DataFrame(
        {
            "i": [0, 1, 0],
            "cam": ["F", "F", "R"],
            "w": [10, 10, 10],
            "h": [8, 8, 6],
            "bright": [100.0, 110.0, 50.0],
            "contrast": [1.0, 1.0, 1.0],
            "detail": [5.0, 15.0, 1.0],
            "glare": [0.0, 0.2, 0.0],
            "dark": [0.0, 0.0, 0.0],
        }
    )
    stat = images.camera_table(table)
    assert stat.loc["F", "n"] == 2 and stat.loc["F", "brightness_mean"] == 105.0
    assert stat.loc["F", "glare_pct_mean"] == 10.0
    assert stat.loc["F", "height"] == "8" and stat.loc["R", "height"] == "6"
    assert images.low_detail_counts(table, 10.0).to_dict() == {"F": 1, "R": 1}
    pivot = images.brightness_by_scenario(table)
    assert pivot.loc[0, "R"] == 50.0 and np.isnan(pivot.loc[1, "R"])
