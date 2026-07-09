"""The 11 WOD-E2E scenario cluster names: the canonical long-tail bucket
taxonomy, read from the dataset rather than invented (PLAN.md Section 1,
Section 4.3).

Provenance: the 11 names below are confirmed by two independent sources
fetched 2026-07-04: (a) PLAN.md's Phase 0 research citing the WOD-E2E
paper (arXiv 2510.26125) and the dataset page; (b) this codebase's own
inspection of `end_to_end_driving_metrics.proto` in
github.com/waymo-research/waymo-open-dataset (master branch), whose
`E2EDMetrics` message has one score field per cluster:
`construction_score`, `intersection_score`, `pedestrian_score`,
`cyclist_score`, `multi_lane_maneuver_score`, `single_lane_maneuver_score`,
`cut_in_score`, `foreign_object_debris_score`, `special_vehicle_score`,
`spotlight_score`, `others_score`. Those snake_case, singular field-name
stems are used below as normalization aliases alongside the canonical
display names, since they are the one piece of real upstream naming
evidence available without the dataset itself.

RESOLVED 2026-07-05 (PLAN.md D10/R10): the real tag source is
`val_sequence_name_to_scenario_cluster.json`, shipped in the same bucket
as the shards (see src/e2egate/data/protos/README.md for the full
history of that gap). Confirmed by directly opening the real file
(all 479 val scenarios): 10 of the 11 canonical clusters are observed
(Interections 116, Foreign Object Debris 78, Cyclist 71, Pedestrian 52,
Multi-Lane Maneuvers 42, Single-Lane Maneuvers 38, Special Vehicles 25,
Others 22, Cut_ins 20, Construction 15) -- **Spotlight has zero
scenarios in the val split**, not just a small count; the gate will
always report it NO-TEST, permanently, not as a sampling-variance
artifact. "Interections" is a genuine typo in Waymo's own data (missing
the "s" after "inter"), used consistently for all 116 Intersection-bucket
scenarios; the correctly-spelled form never appears. `normalize_cluster_tag`
stays deliberately liberal about formatting (case, separators,
singular/plural) so future re-uploads or the training split have a
good chance of matching too, but it raises loudly on anything it cannot
confidently map, rather than guessing.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping

# The canonical bucket list, in the dataset's own presentation order
# (PLAN.md Section 1). This exact list, this exact order, is the frozen
# Phase-1 contract: index.parquet's `cluster` column and meta.json's
# `cluster` field must always hold one of these strings.
CLUSTERS: tuple[str, ...] = (
    "Construction",
    "Intersection",
    "Pedestrians",
    "Cyclists",
    "Multi-Lane Maneuvers",
    "Single-Lane Maneuvers",
    "Cut-ins",
    "Foreign Object Debris",
    "Special Vehicles",
    "Spotlight",
    "Others",
)

CLUSTER_SET = frozenset(CLUSTERS)


class UnknownClusterTagError(ValueError):
    """Raised when a raw tag string cannot be mapped to a canonical cluster."""


def _fold(raw: str) -> str:
    """Lowercase, and collapse '-'/'_'/whitespace runs to single spaces."""
    s = raw.strip().lower()
    s = s.replace("-", " ").replace("_", " ")
    return " ".join(s.split())


def _build_alias_table() -> dict[str, str]:
    table: dict[str, str] = {}
    for canonical in CLUSTERS:
        table[_fold(canonical)] = canonical

    # Aliases sourced from end_to_end_driving_metrics.proto field-name
    # stems (see module docstring), plus common singular/plural and
    # separator variants of the canonical display names.
    extra: dict[str, str] = {
        "construction": "Construction",
        "intersection": "Intersection",
        # "Interections" (missing the "s" after "inter") is not our typo --
        # it is the actual, consistent spelling in the real val-split
        # tag-map (val_sequence_name_to_scenario_cluster.json), confirmed
        # 2026-07-05: all 116 Intersection-bucket scenarios use this
        # spelling, and the correctly-spelled form never appears at all.
        "interections": "Intersection",
        "pedestrian": "Pedestrians",
        "pedestrians": "Pedestrians",
        "cyclist": "Cyclists",
        "cyclists": "Cyclists",
        "multi lane maneuver": "Multi-Lane Maneuvers",
        "multi lane maneuvers": "Multi-Lane Maneuvers",
        "multi lane maneuvering": "Multi-Lane Maneuvers",
        "single lane maneuver": "Single-Lane Maneuvers",
        "single lane maneuvers": "Single-Lane Maneuvers",
        "cut in": "Cut-ins",
        "cut ins": "Cut-ins",
        "cutin": "Cut-ins",
        "cutins": "Cut-ins",
        "foreign object debris": "Foreign Object Debris",
        "fod": "Foreign Object Debris",
        "special vehicle": "Special Vehicles",
        "special vehicles": "Special Vehicles",
        "spotlight": "Spotlight",
        "other": "Others",
        "others": "Others",
    }
    for k, v in extra.items():
        table.setdefault(_fold(k), v)
    return table


_ALIAS_TABLE: dict[str, str] = _build_alias_table()


def normalize_cluster_tag(raw: str) -> str:
    """Map a raw tag string onto one of the 11 canonical cluster names.

    Case-insensitive; '-', '_', and whitespace are treated as
    interchangeable separators; a handful of singular/plural and
    abbreviation variants are recognized (see module docstring for their
    provenance). Raises UnknownClusterTagError, naming the offending raw
    string, if nothing matches -- this function never guesses silently.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise UnknownClusterTagError(
            f"Empty or non-string cluster tag: {raw!r}. Must be one of "
            f"{CLUSTERS!r} (or a recognized alias)."
        )
    folded = _fold(raw)
    try:
        return _ALIAS_TABLE[folded]
    except KeyError:
        raise UnknownClusterTagError(
            f"Unknown scenario cluster tag: {raw!r} (normalized: {folded!r}). "
            f"Must map to one of the 11 canonical WOD-E2E clusters: "
            f"{list(CLUSTERS)!r}. If this is a genuine new raw spelling seen "
            f"on real data, add an alias in "
            f"src/e2egate/data/taxonomy.py:_build_alias_table rather than "
            f"special-casing it downstream."
        ) from None


def is_canonical(tag: str) -> bool:
    """True iff `tag` is exactly one of the 11 canonical cluster strings
    (no normalization applied -- use this to validate already-stored
    values, e.g. in index.py's schema checks)."""
    return tag in CLUSTER_SET


def bucket_counts(clusters: Iterable[str]) -> dict[str, int]:
    """Per-bucket counts for already-canonical cluster values.

    Returns all 11 buckets in canonical order, 0 for any bucket with no
    observations. Raises UnknownClusterTagError (naming the bad value) if
    any input is not already an exact canonical cluster name; call
    normalize_cluster_tag first if your input is raw/unnormalized.
    """
    counts: Counter[str] = Counter()
    for c in clusters:
        if not is_canonical(c):
            raise UnknownClusterTagError(
                f"Not a canonical cluster name: {c!r}. Expected one of "
                f"{list(CLUSTERS)!r}. Call normalize_cluster_tag() first if "
                f"this value came from raw/unnormalized source data."
            )
        counts[c] += 1
    return {c: counts.get(c, 0) for c in CLUSTERS}


def bucket_counts_from_raw(raw_tags: Iterable[str]) -> dict[str, int]:
    """Like bucket_counts, but normalizes each raw tag string first."""
    return bucket_counts(normalize_cluster_tag(t) for t in raw_tags)


def format_bucket_report(counts: Mapping[str, int]) -> str:
    """A small human-readable report, e.g. for CLI/log output.

    Not markdown (datacard.py owns markdown rendering); just plain text,
    one bucket per line, widest name first for aligned counts.
    """
    width = max(len(c) for c in CLUSTERS)
    total = sum(counts.get(c, 0) for c in CLUSTERS)
    lines = [f"{c.ljust(width)} : {counts.get(c, 0)}" for c in CLUSTERS]
    lines.append(f"{'TOTAL'.ljust(width)} : {total}")
    return "\n".join(lines)
