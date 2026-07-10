"""Tests for scripts/distill_cache.py's tag-map handling: the confirmed
real schema of val_sequence_name_to_scenario_cluster.json (PLAN.md D10),
found by actually downloading and opening the file on 2026-07-05.

scripts/ is a standalone-script directory, not an installed package, so
distill_cache.py is loaded directly from its file path rather than
imported by dotted name.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "distill_cache.py"
_spec = importlib.util.spec_from_file_location("distill_cache", _SCRIPT_PATH)
distill_cache = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("distill_cache", distill_cache)
_spec.loader.exec_module(distill_cache)


def test_lookup_raw_cluster_tag_confirmed_real_schema():
    # scenario_id is the FULL context.name (with its "-NNN" suffix);
    # tag_map is keyed by the bare sequence_name (no suffix). Confirmed
    # 2026-07-05 by opening the real file: entries are one level more
    # nested than originally assumed. The real shape is {sequence_name:
    # {"scenario_cluster": raw_tag}}, not a flat {sequence_name: raw_tag}
    # map.
    tag_map = {"scn-0001": {"scenario_cluster": "Interections"}}
    assert distill_cache._lookup_raw_cluster_tag(tag_map, "scn-0001-058") == "Interections"


def test_lookup_raw_cluster_tag_two_frames_same_sequence_both_resolve():
    # Mirrors the real bff795a5...cccb0175 case (confirmed 2026-07-05):
    # one sequence with two independently-rated frames. Both full
    # scenario_ids must resolve to the same cluster.
    tag_map = {"scn-0001": {"scenario_cluster": "Pedestrian"}}
    assert distill_cache._lookup_raw_cluster_tag(tag_map, "scn-0001-149") == "Pedestrian"
    assert distill_cache._lookup_raw_cluster_tag(tag_map, "scn-0001-203") == "Pedestrian"


def test_lookup_raw_cluster_tag_missing_scenario_raises():
    with pytest.raises(NotImplementedError):
        distill_cache._lookup_raw_cluster_tag(
            {"scn-0001": {"scenario_cluster": "X"}}, "scn-9999-058"
        )


def test_lookup_raw_cluster_tag_none_tag_map_raises():
    with pytest.raises(NotImplementedError):
        distill_cache._lookup_raw_cluster_tag(None, "scn-0001-058")


def test_lookup_raw_cluster_tag_malformed_entry_raises():
    # Flat-string entry (the originally-assumed, now-wrong schema) must
    # raise loudly, not silently misparse.
    with pytest.raises(NotImplementedError):
        distill_cache._lookup_raw_cluster_tag({"scn-0001": "Interections"}, "scn-0001-058")


def test_lookup_raw_cluster_tag_end_to_end_with_taxonomy_normalization():
    from e2egate.data import taxonomy

    tag_map = {"scn-0001": {"scenario_cluster": "Interections"}}
    raw = distill_cache._lookup_raw_cluster_tag(tag_map, "scn-0001-058")
    assert taxonomy.normalize_cluster_tag(raw) == "Intersection"


# ---------------------------------------------------------------------------
# sequence_name derivation and the rated-vs-unrated-frame split
#
# Confirmed 2026-07-05 by a FULL 93-shard scan (an earlier 3-shard
# sample suggested a clean one-rated-frame-per-sequence pattern that
# turned out to be incomplete): of 479 tag_map sequences, 477 have
# exactly one rated frame, one (bff795a5...cccb0175) genuinely has two
# independently-rated frames (different ego state and future
# trajectory, both real scenarios), and one (f154a9a5...9bbfa1a41) has
# an explicit -1.0 sentinel score on every candidate frame. Waymo
# deliberately never rated it, a documented exclusion (PLAN.md D12),
# not a bug. scenario_id is therefore the full context.name (frame-
# unique), never the bare sequence_name, so the two-rated-frame case is
# handled correctly without dropping either real scenario.
# ---------------------------------------------------------------------------


def test_sequence_name_from_context_strips_frame_suffix():
    assert (
        distill_cache._sequence_name_from_context("11d68b183960928432c0ab7af24ac86d-058")
        == "11d68b183960928432c0ab7af24ac86d"
    )


def test_sequence_name_from_context_no_suffix_is_unchanged():
    # Defensive: if a context.name ever has no "-NNN" suffix, rsplit with
    # maxsplit=1 just returns the whole string, not an error.
    assert distill_cache._sequence_name_from_context("no-suffix-here") == "no-suffix"


class _FakePreferenceTrajectory:
    def __init__(self, score):
        self._score = score

    def HasField(self, name):
        assert name == "preference_score"
        return self._score is not None

    @property
    def preference_score(self):
        return self._score if self._score is not None else 0.0


class _FakeFrame:
    def __init__(self, scores):
        self.preference_trajectories = [_FakePreferenceTrajectory(s) for s in scores]


def test_frame_has_valid_rater_trajectory_true_when_any_valid():
    frame = _FakeFrame([8.0, 6.5, 9.0])
    assert distill_cache._frame_has_valid_rater_trajectory(frame) is True


def test_frame_has_valid_rater_trajectory_false_when_all_absent():
    frame = _FakeFrame([None, None, None])
    assert distill_cache._frame_has_valid_rater_trajectory(frame) is False


def test_frame_has_valid_rater_trajectory_false_when_all_negative_sentinel():
    frame = _FakeFrame([-1.0, -1.0, -1.0])
    assert distill_cache._frame_has_valid_rater_trajectory(frame) is False


def test_frame_has_valid_rater_trajectory_no_trajectories_at_all():
    frame = _FakeFrame([])
    assert distill_cache._frame_has_valid_rater_trajectory(frame) is False
