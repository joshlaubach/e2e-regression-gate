"""Tests for src/e2egate/data/taxonomy.py: the 11-cluster vocabulary and
tag normalization (PLAN.md Section 4.3)."""

from __future__ import annotations

import pytest

from e2egate.data import taxonomy


def test_clusters_list_has_exactly_11_entries():
    assert len(taxonomy.CLUSTERS) == 11
    assert len(taxonomy.CLUSTER_SET) == 11


@pytest.mark.parametrize("canonical", taxonomy.CLUSTERS)
def test_normalize_cluster_tag_is_identity_on_canonical_names(canonical):
    assert taxonomy.normalize_cluster_tag(canonical) == canonical


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("construction", "Construction"),
        ("CONSTRUCTION", "Construction"),
        ("  construction  ", "Construction"),
        ("pedestrian", "Pedestrians"),
        ("pedestrians", "Pedestrians"),
        ("cyclist", "Cyclists"),
        ("multi-lane-maneuvers", "Multi-Lane Maneuvers"),
        ("multi_lane_maneuver", "Multi-Lane Maneuvers"),
        ("cut_in", "Cut-ins"),
        ("cutins", "Cut-ins"),
        ("fod", "Foreign Object Debris"),
        ("special vehicle", "Special Vehicles"),
        ("other", "Others"),
        # Real raw tags observed 2026-07-05 in the actual val-split
        # tag-map (val_sequence_name_to_scenario_cluster.json), including
        # Waymo's own typo for Intersection (see taxonomy.py docstring).
        ("Interections", "Intersection"),
        ("Pedestrian", "Pedestrians"),
        ("Cyclist", "Cyclists"),
        ("Cut_ins", "Cut-ins"),
        ("Foreign Object Debris", "Foreign Object Debris"),
        ("Special Vehicles", "Special Vehicles"),
        ("Multi-Lane Maneuvers", "Multi-Lane Maneuvers"),
        ("Single-Lane Maneuvers", "Single-Lane Maneuvers"),
        ("Others", "Others"),
        ("Construction", "Construction"),
    ],
)
def test_normalize_cluster_tag_aliases(raw, expected):
    assert taxonomy.normalize_cluster_tag(raw) == expected


@pytest.mark.parametrize("bad", ["", "   ", None, 123, "not-a-real-cluster"])
def test_normalize_cluster_tag_rejects_unknown_or_invalid(bad):
    with pytest.raises(taxonomy.UnknownClusterTagError):
        taxonomy.normalize_cluster_tag(bad)


def test_is_canonical():
    assert taxonomy.is_canonical("Construction")
    assert not taxonomy.is_canonical("construction")
    assert not taxonomy.is_canonical("not-a-cluster")


def test_bucket_counts_zero_fills_unobserved_buckets():
    counts = taxonomy.bucket_counts(["Construction", "Construction", "Cyclists"])
    assert counts["Construction"] == 2
    assert counts["Cyclists"] == 1
    assert counts["Pedestrians"] == 0
    assert set(counts.keys()) == taxonomy.CLUSTER_SET


def test_bucket_counts_rejects_non_canonical_input():
    with pytest.raises(taxonomy.UnknownClusterTagError):
        taxonomy.bucket_counts(["construction"])


def test_bucket_counts_from_raw_normalizes_then_counts():
    counts = taxonomy.bucket_counts_from_raw(["fod", "Foreign Object Debris", "cyclist"])
    assert counts["Foreign Object Debris"] == 2
    assert counts["Cyclists"] == 1


def test_format_bucket_report_contains_total_and_all_clusters():
    counts = taxonomy.bucket_counts(["Construction"])
    report = taxonomy.format_bucket_report(counts)
    assert "TOTAL" in report
    for cluster in taxonomy.CLUSTERS:
        assert cluster in report
