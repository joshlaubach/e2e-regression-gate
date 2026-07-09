"""Build and validate index.parquet from a cache directory.

Two distinct operations, deliberately kept separate:

- build_index(cache_root): scans <cache_root>/scenarios/*/, deep-reads
  each scenario (meta.json/ego.json/labels.json) via cache.read_scenario,
  and assembles a fresh index DataFrame. Collects every scenario-level
  read failure it finds (rather than stopping at the first) and raises
  CacheValidationError naming every offending scenario and field.

- validate_index(cache_root, df): validates a *given* index DataFrame
  (e.g. one loaded from an existing index.parquet, possibly stale or
  hand-edited) both structurally (required columns) and against the
  actual scenario directories on disk (missing dirs/files), without
  re-parsing every JSON file. This is the entry point for catching
  drift between index.parquet and the scenarios/ directory, and for the
  schema unit tests (missing column, bad cluster name, negative speed,
  missing scenario dir).

Every validation failure names both the scenario_id and the field, per
PLAN.md Section 4's data-agent charter.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from . import cache as cache_mod
from . import taxonomy

_TABLE = "<table>"  # scenario_id placeholder for whole-table structural issues


@dataclass(frozen=True)
class ValidationIssue:
    scenario_id: str
    field: str
    message: str

    def __str__(self) -> str:
        return f"scenario={self.scenario_id} field={self.field}: {self.message}"


class CacheValidationError(ValueError):
    """Raised when one or more validation issues are found.

    `.issues` holds the full list of ValidationIssue; the exception
    message is all of them, one per line.
    """

    def __init__(self, issues: list[ValidationIssue]):
        self.issues = list(issues)
        super().__init__("\n".join(str(i) for i in self.issues))


def build_index(cache_root: Path) -> pd.DataFrame:
    """Scan <cache_root>/scenarios/*/ and assemble index.parquet's rows.

    Returns a DataFrame with columns in cache.INDEX_COLUMNS order. Raises
    CacheValidationError (naming every offending scenario and field) if
    any scenario directory fails to read cleanly; a cache with zero
    scenarios is not an error (returns an empty, correctly-schemad
    DataFrame).
    """
    cache_root = Path(cache_root)
    scenario_ids = cache_mod.list_scenario_ids(cache_root)

    rows: list[dict] = []
    issues: list[ValidationIssue] = []
    for sid in scenario_ids:
        try:
            record = cache_mod.read_scenario(cache_root, sid)
        except FileNotFoundError as exc:
            issues.append(ValidationIssue(sid, "scenario", str(exc)))
            continue
        except (ValueError, KeyError) as exc:
            issues.append(ValidationIssue(sid, "scenario", f"failed to parse: {exc}"))
            continue
        rows.append(record.index_row())

    if issues:
        raise CacheValidationError(issues)

    df = pd.DataFrame(rows, columns=list(cache_mod.INDEX_COLUMNS))
    df = df.astype(cache_mod.INDEX_DTYPES)
    return df


def validate_index(
    cache_root: Path, df: Optional[pd.DataFrame] = None
) -> list[ValidationIssue]:
    """Validate an index DataFrame; never raises, returns issues found
    (empty list if none).

    Checks performed:
      - required columns present (cache.INDEX_COLUMNS)
      - per row: `cluster` is a canonical taxonomy.CLUSTERS value
      - per row: `ego_speed_mps` is present and >= 0
      - per row: `n_rater_trajs` is in [0, 3] and consistent with
        `has_rater_labels`
      - per row: the scenario's directory (and its 3 required files)
        exist under <cache_root>/scenarios/<scenario_id>/
    """
    cache_root = Path(cache_root)
    if df is None:
        df = cache_mod.read_index(cache_root)

    issues: list[ValidationIssue] = []

    missing_cols = [c for c in cache_mod.INDEX_COLUMNS if c not in df.columns]
    for col in missing_cols:
        issues.append(
            ValidationIssue(_TABLE, col, "required column is missing from index")
        )
    if missing_cols:
        # Row-level checks below assume every column exists; bail out here
        # rather than raising confusing secondary KeyErrors.
        return issues

    for row_dict in df.to_dict("records"):
        sid = row_dict.get("scenario_id", "<unknown>")

        cluster = row_dict.get("cluster")
        if not taxonomy.is_canonical(cluster):
            issues.append(
                ValidationIssue(
                    sid,
                    "cluster",
                    f"not a canonical WOD-E2E cluster: {cluster!r}; expected one "
                    f"of {list(taxonomy.CLUSTERS)!r}",
                )
            )

        speed = row_dict.get("ego_speed_mps")
        if speed is None or pd.isna(speed):
            issues.append(ValidationIssue(sid, "ego_speed_mps", "value is missing/NaN"))
        elif speed < 0:
            issues.append(
                ValidationIssue(sid, "ego_speed_mps", f"must be >= 0, got {speed!r}")
            )

        n_rater = row_dict.get("n_rater_trajs")
        has_labels = row_dict.get("has_rater_labels")
        if n_rater is None or pd.isna(n_rater):
            issues.append(ValidationIssue(sid, "n_rater_trajs", "value is missing/NaN"))
        else:
            if not (0 <= n_rater <= 3):
                issues.append(
                    ValidationIssue(
                        sid,
                        "n_rater_trajs",
                        f"must be between 0 and 3 inclusive, got {n_rater!r}",
                    )
                )
            if bool(has_labels) != (n_rater > 0):
                issues.append(
                    ValidationIssue(
                        sid,
                        "has_rater_labels",
                        f"inconsistent with n_rater_trajs={n_rater!r}: "
                        f"has_rater_labels={has_labels!r}",
                    )
                )

        sdir = cache_mod.scenario_dir(cache_root, sid)
        if not sdir.is_dir():
            issues.append(
                ValidationIssue(sid, "scenario_dir", f"missing directory: {sdir}")
            )
        else:
            for fname, getter in (
                ("meta.json", cache_mod.meta_path),
                ("ego.json", cache_mod.ego_path),
                ("labels.json", cache_mod.labels_path),
            ):
                fpath = getter(cache_root, sid)
                if not fpath.is_file():
                    issues.append(
                        ValidationIssue(sid, fname, f"required file missing: {fpath}")
                    )

    return issues


def validate_index_or_raise(
    cache_root: Path, df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """Like validate_index, but raises CacheValidationError if any issues
    are found; otherwise returns the validated DataFrame (read from disk
    first if df was not supplied)."""
    cache_root = Path(cache_root)
    if df is None:
        df = cache_mod.read_index(cache_root)
    issues = validate_index(cache_root, df)
    if issues:
        raise CacheValidationError(issues)
    return df
