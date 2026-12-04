"""What the language-model answers look like, parsed and unparsed.

Descriptive only: nothing here changes which answers parse or how they are scored.
Inputs are per-model frames with ``raw_text``, ``failure_flag`` and ``speed_mps``
(ego speed at t = 0), plus ``tokens`` and ``model_config_hash`` when available.
Every table returned for publication goes through the small-cell rules.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

import numpy as np
import pandas as pd

from e2egate.data import disclosure
from e2egate.models import qwen_zeroshot

PARSED_DISTINCT = "parsed: points differ"
PARSED_REPEATED = "parsed: one point repeated five times"
FAILED_SIX = "failed: six pairs"
FAILED_OTHER = "failed: any other form"
ANSWER_CLASSES = (PARSED_DISTINCT, PARSED_REPEATED, FAILED_SIX, FAILED_OTHER)
FAILED = "failed to parse"
SPEED_CLASSES = (PARSED_DISTINCT, PARSED_REPEATED, FAILED)  # failure shapes are pooled by speed

MOVING_SPEED_MPS = 3.0
SLOW = f"{MOVING_SPEED_MPS:g} m/s or less"
MOVING = f"over {MOVING_SPEED_MPS:g} m/s"
CONSTANT_SPEED_TOLERANCE = 0.10
NOT_SHOWN = "-"

_SEPARATORS_ONLY = re.compile(r"[\s,.]*")
_FIRST = "median first point / (speed x 1 s)"
_FIFTH = "median fifth point / (speed x 5 s)"
_NEAR = f"fifth point within {CONSTANT_SPEED_TOLERANCE:.0%} of constant speed"


def classify_answer(raw_text: str, failed: bool) -> str:
    """The class (one of ``ANSWER_CLASSES``) of one answer.

    Raises ValueError if ``failed`` disagrees with the current parser: the saved
    predictions and this code would then describe different runs.
    """
    parsed = qwen_zeroshot.parse_waypoint_text(raw_text)
    if bool(failed) != (parsed is None):
        raise ValueError("failure_flag disagrees with parse_waypoint_text; predictions and parser do not match")
    if parsed is not None:
        return PARSED_REPEATED if len(set(parsed)) == 1 else PARSED_DISTINCT
    pairs, rest = qwen_zeroshot.find_pairs(raw_text)
    return FAILED_SIX if len(pairs) == 6 and _SEPARATORS_ONLY.fullmatch(rest) else FAILED_OTHER


def _classes(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(
        [classify_answer(t, f) for t, f in zip(frame["raw_text"], frame["failure_flag"], strict=True)],
        index=frame.index,
    )


def shape_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Answer shapes as publishable counts, plus median generated tokens if ``frame``
    has ``tokens``. A shape whose count is hidden gets no median."""
    classes = _classes(frame)
    counts = classes.value_counts().reindex(list(ANSWER_CLASSES), fill_value=0)
    true = pd.DataFrame({"n": counts.to_numpy()}, index=list(ANSWER_CLASSES))
    true.loc["Total"] = true.sum()
    table = disclosure.suppress_counts(true)
    if "tokens" in frame.columns:
        medians = [
            f"{frame.loc[classes == c, 'tokens'].median():.0f}" if _has_statistics(table.loc[c, "n"]) else NOT_SHOWN
            for c in ANSWER_CLASSES
        ]
        table["median tokens"] = [*medians, f"{frame['tokens'].median():.0f}"]
    return table


def speed_table(frame: pd.DataFrame) -> pd.DataFrame:
    """True counts by ego speed band, failures pooled, with a Total row and column.

    Failure shapes are not split by speed: the rarer shape leaves counts under 5 that
    the totals here and in ``shape_table`` would give away.
    """
    classes = _classes(frame).replace({FAILED_SIX: FAILED, FAILED_OTHER: FAILED})
    band = pd.Series(np.where(frame["speed_mps"] > MOVING_SPEED_MPS, MOVING, SLOW), index=frame.index)
    counts = pd.crosstab(classes, band).reindex(index=list(SPEED_CLASSES), columns=[SLOW, MOVING], fill_value=0)
    counts.index.name, counts.columns.name = None, None
    return disclosure.with_totals(counts)


def _has_statistics(published_n: object) -> bool:
    """Whether a group with this published count may have statistics shown."""
    hidden = published_n in (disclosure.HIDDEN, disclosure.WITHHELD)
    return not hidden and int(published_n) >= disclosure.MIN_STAT


def alignment_table(frame: pd.DataFrame, shown: pd.DataFrame) -> pd.DataFrame:
    """For moving scenarios, how far the first and fifth points lie compared with
    holding the current speed (1.00 = exactly constant speed).

    ``shown`` is the suppressed ``speed_table``. A group gets no statistics if its count
    is hidden there, or if any of its answers has under five pairs (measuring only the
    others would publish a second, different count).
    """
    classes = _classes(frame).replace({FAILED_SIX: FAILED, FAILED_OTHER: FAILED})
    rows = {}
    for answer_class in SPEED_CLASSES:
        label = f"{FAILED} (first five pairs)" if answer_class == FAILED else answer_class
        n = shown.loc[answer_class, MOVING]
        group = frame[(classes == answer_class) & (frame["speed_mps"] > MOVING_SPEED_MPS)]
        points = [qwen_zeroshot.find_pairs(t)[0] for t in group["raw_text"]]
        if not _has_statistics(n) or any(len(p) < 5 for p in points):
            rows[label] = {"n": n, _FIRST: NOT_SHOWN, _FIFTH: NOT_SHOWN, _NEAR: NOT_SHOWN}
            continue
        speed = group["speed_mps"].to_numpy(dtype=float)
        first = np.array([np.hypot(*p[0]) for p in points]) / speed
        fifth = np.array([np.hypot(*p[4]) for p in points]) / (5 * speed)
        rows[label] = {
            "n": n,
            _FIRST: f"{np.median(first):.2f}",
            _FIFTH: f"{np.median(fifth):.2f}",
            _NEAR: disclosure.mask_share_text(np.abs(fifth - 1) <= CONSTANT_SPEED_TOLERANCE),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def markdown_table(table: pd.DataFrame, label: str = "answer") -> str:
    """``table`` as a Markdown table whose first column, the index, is headed ``label``."""
    header = [label, *map(str, table.columns)]
    lines = [header, ["---"] * len(header)]
    lines += [[str(label), *map(str, row)] for label, row in zip(table.index, table.to_numpy(), strict=True)]
    return "\n".join("| " + " | ".join(cells) + " |" for cells in lines)


def _model_section(role: str, frame: pd.DataFrame) -> list[str]:
    shown = disclosure.suppress_counts(speed_table(frame))
    hashes = ", ".join(f"`{h[:12]}`" for h in sorted(frame["model_config_hash"].unique()))
    limit = f" (generation limit {qwen_zeroshot.MAX_NEW_TOKENS} tokens)" if "tokens" in frame.columns else ""
    return [
        f"## {role.capitalize()}",
        f"Model config hash {hashes}.",
        f"### Answer shape{limit}",
        markdown_table(shape_table(frame)),
        "### Answers by ego speed",
        markdown_table(shown),
        f"### Distance predicted, scenarios {MOVING}",
        markdown_table(alignment_table(frame, shown)),
    ]


def render_report(frames: Mapping[str, pd.DataFrame]) -> str:
    """The whole report as Markdown, one section per model role."""
    parts = [
        "# Parse failures: what the unreadable answers look like",
        "Generated by `scripts/classify_failures.py` from saved predictions; do not edit the tables by hand. "
        "The prompt asks for five [x,y] pairs, one per second, and the parser accepts exactly that. "
        'Counts of 1 to 4 show as "<5"; "withheld" cells are hidden so that those cannot be recovered. '
        f'"{NOT_SHOWN}" means no statistic is published for the group.',
    ]
    for role, frame in frames.items():
        parts += _model_section(role, frame)
    return "\n\n".join(parts) + "\n"
