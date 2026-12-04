"""The keep-first-five comparison fixed in docs/keep_first_five_rule.md.

Exploratory: the strict parser and its gate result remain the result of record.
This module builds repaired copies of saved predictions and reports the same gate
call on strict and repaired scores, in aggregate tables that pass the small-cell
rules.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from e2egate.data import disclosure
from e2egate.eval import buckets
from e2egate.gate import decisions
from e2egate.gate.config import GateConfig
from e2egate.models import qwen_zeroshot, schema
from e2egate.results import analysis, decision, parse_failures

NOT_SHOWN = parse_failures.NOT_SHOWN
_DELTAS = (0.10, 0.25, 0.50)


def keep_first_five(predictions: pd.DataFrame) -> tuple[pd.DataFrame, set[str]]:
    """(a copy of ``predictions`` with every six-pair failure repaired, the ids repaired)."""
    rows, recovered = [], set()
    for row in schema.dataframe_to_rows(predictions):
        if row.failure_flag and parse_failures.classify_answer(row.raw_text, True) == parse_failures.FAILED_SIX:
            pairs, _ = qwen_zeroshot.find_pairs(row.raw_text)
            row = replace(row, waypoints=qwen_zeroshot.upsample_to_4hz(pairs[:5]), failure_flag=False)
            recovered.add(row.scenario_id)
        rows.append(row)
    return schema.rows_to_dataframe(rows), recovered


@dataclass(frozen=True)
class Comparison:
    """Scored frames by role ("champion", "candidate"), strict and under the rule."""

    strict: Mapping[str, pd.DataFrame]
    ruled: Mapping[str, pd.DataFrame]
    recovered: Mapping[str, set[str]]
    index: pd.DataFrame
    config: GateConfig

    def gate(self, scored: Mapping[str, pd.DataFrame]) -> decisions.GateResult:
        return decision.run_champion_vs_candidate(scored["champion"], scored["candidate"], self.index, self.config)


def model_table(run: Comparison) -> pd.DataFrame:
    """Parse failures and mean RFS per model, strict and under the rule.

    Raises SuppressionError if a published count, or the difference of two, would be 1 to 4.
    """
    rows = {}
    for role in run.strict:
        before = int(run.strict[role]["failure_flag"].sum())
        after = int(run.ruled[role]["failure_flag"].sum())
        counts = (before, before - after, after)
        if any(0 < c < disclosure.MIN_COUNT for c in counts):
            raise disclosure.SuppressionError(f"{role}: a parse-failure count under {disclosure.MIN_COUNT}")
        rows[role] = {
            "scenarios": len(run.strict[role]),
            "parse failures, strict": disclosure.count_text(before),
            "recovered": disclosure.count_text(before - after),
            "parse failures, rule": disclosure.count_text(after),
            "mean RFS, strict": f"{run.strict[role]['rfs'].mean():.3f}",
            "mean RFS, rule": f"{run.ruled[role]['rfs'].mean():.3f}",
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def recovered_table(run: Comparison) -> pd.DataFrame:
    """How the recovered answers score."""
    rows = {}
    for role, ids in run.recovered.items():
        rfs = run.ruled[role].loc[run.ruled[role]["scenario_id"].isin(ids), "rfs"].to_numpy(dtype=float)
        if len(rfs) < disclosure.MIN_STAT:
            rows[role] = {"n": disclosure.count_text(len(rfs)), "mean RFS": NOT_SHOWN, "at the 4.0 floor": NOT_SHOWN}
            continue
        floor = rfs <= analysis.RFS_FLOOR + analysis.FLOOR_TOLERANCE
        rows[role] = {
            "n": str(len(rfs)),
            "mean RFS": f"{rfs.mean():.3f}",
            "at the 4.0 floor": disclosure.mask_share_text(floor),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def _interval(row: pd.Series) -> str:
    return f"[{row['ci_lo']:+.3f}, {row['ci_hi']:+.3f}]"


def overall_table(run: Comparison) -> pd.DataFrame:
    """Overall difference, verdicts by margin, recommendation and blocking groups."""
    columns = {}
    for name, scored in (("strict", run.strict), ("rule", run.ruled)):
        result = run.gate(scored)
        row = result.table.set_index("group").loc[buckets.OVERALL]
        verdicts = {f"verdict at margin {d:.2f}": row[decisions.sensitivity_col(d)] for d in _DELTAS}
        columns[name] = {
            "difference (candidate - champion)": f"{row['mean_diff']:+.3f}",
            "adjusted interval": _interval(row),
            **verdicts,
            "recommendation": result.ship_recommendation,
            "blocking groups": ", ".join(result.blocking_groups) or "none",
        }
    return pd.DataFrame(columns)


def group_table(run: Comparison) -> pd.DataFrame:
    """Every group's difference, interval and verdict, strict and under the rule."""
    results = {name: run.gate(s).table.set_index("group") for name, s in (("strict", run.strict), ("rule", run.ruled))}
    rows = {}
    for group in buckets.GROUPS:
        cells = {"n": disclosure.count_text(int(results["strict"].loc[group, "n"]))}
        for name, table in results.items():
            row = table.loc[group]
            tested = row["verdict"] != decisions.NO_TEST
            cells[f"{name} difference"] = f"{row['mean_diff']:+.3f}" if tested else NOT_SHOWN
            cells[f"{name} interval"] = _interval(row) if tested else NOT_SHOWN
            cells[f"{name} verdict"] = row["verdict"]
        rows[group] = cells
    return pd.DataFrame.from_dict(rows, orient="index")


def status_lines(run: Comparison, name: str, scored: Mapping[str, pd.DataFrame]) -> list[str]:
    """The both-parsed difference, and the parse-status counts if none is 1 to 4."""
    pair = analysis.paired_frame(scored["champion"], scored["candidate"])
    d = pair.loc[pair["status"] == analysis.STATUS_NAMES[0], "d"].to_numpy(dtype=float)
    lines = []
    if len(d) >= disclosure.MIN_STAT:
        lo, hi = analysis.bootstrap_mean_ci(d)
        lines.append(f"Both models parsed ({name}): difference {np.mean(d):+.3f}, 95% interval [{lo:+.3f}, {hi:+.3f}].")
    counts = pair["status"].value_counts().reindex(list(analysis.STATUS_NAMES), fill_value=0)
    if ((counts > 0) & (counts < disclosure.MIN_COUNT)).any():
        return [*lines, f"Parse-status counts ({name}): not published (a cell is under {disclosure.MIN_COUNT})."]
    t = decisions.failure_transition_summary(scored["champion"], scored["candidate"])
    listed = ", ".join(f"{status} {disclosure.count_text(n)}" for status, n in counts.items())
    return [*lines, f"Parse-status counts ({name}): {listed}; exact sign test p = {t.binom_p:.2g}."]


def render_report(run: Comparison) -> str:
    """The whole comparison as Markdown."""
    md = parse_failures.markdown_table
    parts = [
        "# Keep-first-five comparison",
        "Generated by `scripts/run_keep_first_five.py`; do not edit by hand. Exploratory: the rule in "
        "[`keep_first_five_rule.md`](keep_first_five_rule.md) was chosen after seeing the strict result, "
        "which remains the result of record. Differences are candidate minus champion in RFS points; "
        "intervals are the gate's Bonferroni-adjusted percentile bootstrap.",
        "## Models",
        md(model_table(run), "model"),
        "## Recovered answers",
        md(recovered_table(run), "model"),
        "## Overall",
        md(overall_table(run), "figure"),
        "## Every group",
        md(group_table(run), "group"),
        "## Parse status",
        *status_lines(run, "strict", run.strict),
        *status_lines(run, "rule", run.ruled),
    ]
    return "\n\n".join(parts) + "\n"
