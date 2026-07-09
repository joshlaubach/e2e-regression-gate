"""Scored-results schema and scorer (PLAN.md Section 6.1/6.2, D15): the
cross-phase contract between Phase 2's prediction parquets and Phase 3's
gate statistics. One parquet per model run
(`data/scores/<model_id>.parquet`, gitignored, same convention as
`e2egate.models.schema`'s predictions), one row per scenario, columns in
`SCORED_COLUMNS` order:

    scenario_id                  str    matches the eval cache's scenario_id
    model_id                     str    e.g. "kinematic", "qwen_zs_bf16"
    cluster                      str    one of taxonomy.CLUSTERS (joined from index)
    rfs                          float  the Rater Feedback Score, oracle-computed
    is_fully_within_trust_region object bool, or None for failure rows
    failure_flag                 bool   carried over from the prediction row

Uses the real oracle (rfs_official.score_one), never the from-scratch
rfs.py reimplementation -- rfs.py exists to be cross-checked against the
oracle in tests, not to produce scores anyone acts on.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from e2egate.data import cache as cache_mod
from e2egate.eval import rfs_official
from e2egate.models import schema as pred_schema

SCORED_COLUMNS: tuple[str, ...] = (
    "scenario_id",
    "model_id",
    "cluster",
    "rfs",
    "is_fully_within_trust_region",
    "failure_flag",
)

SCORED_DTYPES: dict[str, str] = {
    "scenario_id": "object",
    "model_id": "object",
    "cluster": "object",
    "rfs": "float64",
    "is_fully_within_trust_region": "object",  # bool or None (failure rows)
    "failure_flag": "bool",
}


def scored_path(scores_root: Path, model_id: str) -> Path:
    return Path(scores_root) / f"{model_id}.parquet"


@dataclass(frozen=True)
class ScoredRow:
    scenario_id: str
    model_id: str
    cluster: str
    rfs: float
    is_fully_within_trust_region: object  # Optional[bool]
    failure_flag: bool

    def to_dict(self) -> dict:
        return {
            "scenario_id": self.scenario_id,
            "model_id": self.model_id,
            "cluster": self.cluster,
            "rfs": self.rfs,
            "is_fully_within_trust_region": self.is_fully_within_trust_region,
            "failure_flag": self.failure_flag,
        }


def rows_to_dataframe(rows: list[ScoredRow]) -> pd.DataFrame:
    df = pd.DataFrame([r.to_dict() for r in rows], columns=list(SCORED_COLUMNS))
    return df.astype({k: v for k, v in SCORED_DTYPES.items() if k != "is_fully_within_trust_region"})


def write_scored(path: Path, rows: list[ScoredRow]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows_to_dataframe(rows).to_parquet(path, index=False)


def read_scored(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"field=scored_parquet: missing file: {path}")
    return pd.read_parquet(path)


def score_predictions(cache_root: Path, predictions_path: Path) -> list[ScoredRow]:
    """Score every row of one model's predictions parquet against the
    real oracle. Every scenario in the predictions file gets exactly one
    scored row (mirrors the never-drop-a-failure contract in
    e2egate.models.schema); the scenario's `cluster` is read from its
    cache record, not re-derived."""
    cache_root = Path(cache_root)
    pred_df = pred_schema.read_predictions(predictions_path)
    pred_rows = pred_schema.dataframe_to_rows(pred_df)

    scored: list[ScoredRow] = []
    for prediction in pred_rows:
        record = cache_mod.read_scenario(cache_root, prediction.scenario_id)
        result = rfs_official.score_one(record, prediction)
        scored.append(
            ScoredRow(
                scenario_id=prediction.scenario_id,
                model_id=prediction.model_id,
                cluster=record.cluster,
                rfs=result.rfs,
                is_fully_within_trust_region=result.is_fully_within_trust_region,
                failure_flag=prediction.failure_flag,
            )
        )
    return scored
