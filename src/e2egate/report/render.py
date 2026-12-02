"""Regression report renderer (PLAN.md Section 7): turns one
`decisions.GateResult` plus its scored input frames into a markdown
report, a self-contained HTML report, and the plots both embed.

This module never recomputes a verdict, CI, p-value, MDE, or ship
recommendation. Every number it prints comes straight from
`GateResult.table` / `.ship_recommendation` / `.blocking_groups` (see
`e2egate.gate.decisions`), plus one extra diagnostic computed the same
way: `decisions.failure_transition_summary`. Its only job is
presentation: formatting, plain-language framing of numbers that are
otherwise easy to misread (MDE, structurally_underpowered, NO-TEST),
and composing `e2egate.report.plots`'s figures into the two output
documents.
"""

from __future__ import annotations

import base64
import html
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from e2egate.gate import decisions
from e2egate.report import plots

# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------


@dataclass
class ReportContext:
    """Everything one write_report() call needs. Bundled rather than
    passed as five loose positional args so render.py and plots.py never
    have to agree on argument order, and so a caller (run_demo.py,
    run_gate.py --report-dir) builds this once from data it already has
    in hand."""

    gate_result: decisions.GateResult
    control_model_id: str
    treatment_model_id: str
    control_df: pd.DataFrame  # scoring.SCORED_COLUMNS
    treatment_df: pd.DataFrame  # scoring.SCORED_COLUMNS
    delta: float
    is_placebo: bool = False
    title: Optional[str] = None
    # True when the scores come from the synthetic demo fixtures, not Waymo
    # data. Adds a title prefix and a banner to both renderings so a demo
    # verdict can never be mistaken for a real result.
    is_synthetic: bool = False

    @property
    def resolved_title(self) -> str:
        if self.title:
            base = self.title
        else:
            kind = "A/A placebo report" if self.is_placebo else "Regression gate report"
            base = (
                f"{kind}: {self.control_model_id} (control) vs "
                f"{self.treatment_model_id} (treatment)"
            )
        return f"SYNTHETIC DATA: {base}" if self.is_synthetic else base

    @property
    def synthetic_notice(self) -> str:
        """The banner text, or "" for a real-data report."""
        if not self.is_synthetic:
            return ""
        return (
            "SYNTHETIC DATA - NOT WAYMO. This report was generated from a synthetic "
            "fixture cache and simulated model variants (scripts/run_demo.py). Its "
            "verdicts demonstrate the gate's mechanics and say nothing about any "
            "real driving model."
        )


# ---------------------------------------------------------------------------
# Small formatting helpers shared by both renderers
# ---------------------------------------------------------------------------


def _fnum(x, nd: int = 3) -> str:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "NA"
    if math.isnan(x):
        return "NA"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return f"{x:.{nd}f}"


def _fpct(x, nd: int = 1) -> str:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "NA"
    if math.isnan(x):
        return "NA"
    return f"{x * 100:.{nd}f}%"


def _text_or_dash(value) -> str:
    return value if isinstance(value, str) and value else "-"


def _row_common_fields(row: pd.Series) -> dict:
    """The seven display fields of the per-group table, for one row.
    NO-TEST rows never leave a blank/garbage cell: mean_diff is shown if
    it happened to be computable from a below-n_min sample, the CI/MDE
    are explicitly "NA (insufficient data)" (no CI or power computation
    is ever done for a NO-TEST group; see decisions.py's
    _no_test_computation), and the annotation states the sample size
    plainly rather than leaving readers to infer why."""
    verdict = row["verdict"]
    n = int(row["n"])
    mean_diff = _fnum(row["mean_diff"]) if pd.notna(row["mean_diff"]) else "NA"
    if verdict == decisions.NO_TEST:
        return {
            "group": str(row["group"]),
            "n": str(n),
            "mean_diff": mean_diff,
            "ci": "NA (insufficient data)",
            "verdict": verdict,
            "mde": "NA",
            "annotation": f"insufficient data (n={n}, below the minimum sample size required for a test)",
        }
    return {
        "group": str(row["group"]),
        "n": str(n),
        "mean_diff": mean_diff,
        "ci": f"[{_fnum(row['ci_lo'])}, {_fnum(row['ci_hi'])}]",
        "verdict": verdict,
        "mde": _fnum(row["mde"]) if pd.notna(row["mde"]) else "NA",
        "annotation": _text_or_dash(row["annotation"]),
    }


def _delta_sensitivity_columns(table_df: pd.DataFrame) -> list[tuple[str, float]]:
    """(column_name, delta_value) pairs for every verdict_delta_* column
    present, ascending by delta. Reads the columns that actually exist
    on `table_df` rather than hardcoding configs/gate.yaml's current
    [0.10, 0.25, 0.50] list, so this keeps working if that list changes."""
    cols = [c for c in table_df.columns if c.startswith("verdict_delta_")]

    def _delta_val(col: str) -> float:
        return float(col[len("verdict_delta_") :].replace("p", ".", 1))

    return sorted(((c, _delta_val(c)) for c in cols), key=lambda t: t[1])


def _failure_mode_rows(ctx: ReportContext) -> list[tuple[str, int, int, float]]:
    rows = []
    for model_id, df in ((ctx.control_model_id, ctx.control_df), (ctx.treatment_model_id, ctx.treatment_df)):
        n = len(df)
        n_fail = int(df["failure_flag"].sum()) if n else 0
        rate = (n_fail / n) if n else float("nan")
        rows.append((model_id, n, n_fail, rate))
    return rows


def _banner(gate_result: decisions.GateResult) -> tuple[str, str]:
    rec = gate_result.ship_recommendation
    if rec == decisions.SHIP:
        why = "Overall passed, and every safety-critical bucket passed."
    elif rec == decisions.NO_SHIP:
        why = f"Blocked by an outright FAIL in: {', '.join(gate_result.blocking_groups)}."
    else:
        why = (
            "Not yet safe to ship: blocked by "
            f"{', '.join(gate_result.blocking_groups)} (Overall and/or a "
            "safety-critical bucket did not clear PASS)."
        )
        by_group = dict(zip(gate_result.table["group"], gate_result.table["annotation"]))
        floored = [
            g
            for g in gate_result.blocking_groups
            if by_group.get(g) == decisions.ANNOTATION_PASS_N_TOO_SMALL
        ]
        if floored:
            why += (
                " Held back by the sample-size floor, not by the data disagreeing: "
                f"{', '.join(floored)} cleared the margin but have too few scenarios "
                "to be certified PASS."
            )
    return rec, why


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _md_group_table(table_df: pd.DataFrame) -> str:
    lines = [
        "| Group | n | Mean diff | CI (simultaneous) | Verdict | MDE | Annotation |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, row in table_df.iterrows():
        f = _row_common_fields(row)
        lines.append(
            f"| {f['group']} | {f['n']} | {f['mean_diff']} | {f['ci']} | "
            f"{f['verdict']} | {f['mde']} | {f['annotation']} |"
        )
    return "\n".join(lines)


def _md_delta_sensitivity_table(table_df: pd.DataFrame) -> str:
    cols = _delta_sensitivity_columns(table_df)
    header = "| Group | " + " | ".join(f"delta={d:.2f}" for _, d in cols) + " |"
    sep = "|---|" + "---|" * len(cols)
    lines = [header, sep]
    for _, row in table_df.iterrows():
        cells = [str(row["group"])] + [str(row[c]) for c, _ in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _md_adjustment_table(table_df: pd.DataFrame) -> str:
    tested = table_df[table_df["verdict"] != decisions.NO_TEST]
    if tested.empty:
        return "No group in this run had enough data to test; there is nothing to compare."
    lines = ["| Group | Variance explained | Note |", "|---|---|---|"]
    for _, row in tested.iterrows():
        var_explained = (
            _fpct(row["variance_explained_frac"])
            if pd.notna(row["variance_explained_frac"])
            else "not available"
        )
        lines.append(f"| {row['group']} | {var_explained} | {_text_or_dash(row['adjustment_note'])} |")
    return "\n".join(lines)


def _md_failure_table(rows: list[tuple[str, int, int, float]]) -> str:
    lines = ["| Model | n scenarios | n parse failures | Failure rate |", "|---|---|---|---|"]
    for model_id, n, n_fail, rate in rows:
        rate_str = f"{rate * 100:.1f}%" if not math.isnan(rate) else "NA"
        lines.append(f"| {model_id} | {n} | {n_fail} | {rate_str} |")
    return "\n".join(lines)


def _md_reliability_section(ctx: ReportContext) -> str:
    ft = decisions.failure_transition_summary(ctx.control_df, ctx.treatment_df)
    lines = [
        "A `failure_flag=True` prediction is scored at the RFS floor rather "
        "than dropped, so a candidate that simply fails to produce a "
        "parseable trajectory more often will pull the mean RFS down even if "
        "its trajectory quality, on the scenarios it does parse, is no "
        "different from the champion's. This section separates the two "
        "questions: is the regression about driving quality, or about "
        "whether the model produces usable output at all? Because it "
        "restricts to scenarios both models actually parsed, it is "
        "descriptive, not a verdict; it decides nothing and is not part "
        "of the per-group table above.",
        "",
        "| Outcome | Count |",
        "|---|---|",
        f"| Both models parsed | {ft.both_parsed} |",
        f"| Only {ctx.control_model_id} (control) failed to parse | {ft.control_only_failed} |",
        f"| Only {ctx.treatment_model_id} (treatment) failed to parse | {ft.treatment_only_failed} |",
        f"| Both models failed to parse | {ft.both_failed} |",
        "",
        f"- Mean paired difference, all scenarios: {_fnum(ft.overall_mean_d)} RFS points.",
        f"- Mean paired difference, restricted to scenarios both models parsed: "
        f"{_fnum(ft.mean_d_both_parsed)} RFS points.",
        f"- Of the {ft.n_discordant} scenarios where exactly one model failed to "
        "parse, counting how often each model was the one that failed gives an "
        f"exact test against a fair coin: p = {_fnum(ft.binom_p, 4)}. If quantization "
        "had no effect on reliability, which model happens to fail on a given "
        "scenario should look like a coin flip; this checks whether it does.",
        "- The gap between the two mean-difference numbers above is attributable "
        "to the scenarios where only one model produced parseable output. If the "
        "restricted mean is close to zero while the overall mean is not, the "
        "regression this gate flagged is a reliability issue (the candidate "
        "failing to respond) more than a driving-quality one.",
    ]
    return "\n".join(lines)


def _md_power_section(table_df: pd.DataFrame, delta: float) -> str:
    tested = table_df[table_df["verdict"] != decisions.NO_TEST]
    lines = [
        "Every tested group's confidence interval is only as fine-grained as its "
        "sample size allows. The minimum detectable effect (MDE) below is the "
        "smallest true regression this test could reliably catch (80% power) at "
        "that group's actual sample size, computed from a standard power formula; "
        "a group whose MDE is much larger than the non-inferiority margin "
        f"(delta={delta:.2f}) cannot rule a real regression in or out with "
        "confidence yet, even where its current verdict reads PASS. The "
        "'nonzero differences' column shows how many of the group's paired "
        "differences are not exactly tied at zero; a group with very few can be "
        "structurally unable to reject at any effect size, which the MDE alone "
        "would otherwise read as merely 'large'. That flag describes the sign-flip "
        "permutation diagnostic, not the verdict: the verdict comes from the "
        "confidence interval, so it is not a statement that the verdict cannot be FAIL.",
        "",
        "| Group | n | Nonzero differences | MDE | Structurally underpowered |",
        "|---|---|---|---|---|",
    ]
    for _, row in tested.iterrows():
        flag = "YES" if bool(row["structurally_underpowered"]) else "no"
        lines.append(
            f"| {row['group']} | {int(row['n'])} | {int(row['n_nonzero'])} | "
            f"{_fnum(row['mde'])} | {flag} |"
        )
    return "\n".join(lines)


def _md_what_would_change(table_df: pd.DataFrame, delta: float) -> str:
    underpowered = table_df[table_df["structurally_underpowered"] == True]  # noqa: E712
    if underpowered.empty:
        return (
            "No group in this run is structurally underpowered at the current "
            f"non-inferiority margin (delta={delta:.2f}): every tested group's MDE "
            "is within a reasonable factor of the margin itself."
        )
    lines = []
    for _, row in underpowered.iterrows():
        n_star = row["n_star"]
        n_star_str = (
            "an unbounded number of" if not math.isfinite(n_star) else f"roughly {int(round(n_star))}"
        )
        lines.append(
            f"- **{row['group']}** would need {n_star_str} scenarios of this type "
            f"to reliably detect a {delta:.2f}-point regression; only "
            f"{int(row['n'])} are available in this run."
        )
    return "\n".join(lines)


def _md_aa_placebo_section(gate_result: decisions.GateResult) -> str:
    table = gate_result.table
    tested = table[table["verdict"] != decisions.NO_TEST]
    max_abs_mean = float(tested["mean_diff"].abs().max()) if not tested.empty else float("nan")
    max_ci_width = float((tested["ci_hi"] - tested["ci_lo"]).abs().max()) if not tested.empty else float("nan")
    any_fail = bool((table["verdict"] == decisions.FAIL).any())
    counts = table["verdict"].value_counts().to_dict()
    counts_str = ", ".join(f"{k}={v}" for k, v in counts.items())
    lines = [
        "An A/A placebo run compares the champion model against a second copy of "
        "itself (same weights, a different run-level seed) instead of a real "
        "candidate. Because both arms are the same model, the true effect is zero "
        "by construction in every group; this section checks that the gate's "
        "own machinery reports that honestly, rather than manufacturing a false "
        "regression out of noise.",
        "",
        f"- Largest observed absolute mean difference across tested groups: {_fnum(max_abs_mean)} RFS points.",
        f"- Widest confidence interval across tested groups: {_fnum(max_ci_width)} RFS points.",
        f"- Verdict counts: {counts_str}",
        "- Any FAIL verdicts: "
        + ("YES: this would indicate miscalibration and needs investigating." if any_fail else "none, as expected."),
    ]
    return "\n".join(lines)


def _render_markdown(ctx: ReportContext, forest_name: str, dist_name: str) -> str:
    banner_word, banner_why = _banner(ctx.gate_result)
    table = ctx.gate_result.table

    notice = [f"> **{ctx.synthetic_notice}**", ""] if ctx.is_synthetic else []
    parts = [
        f"# {ctx.resolved_title}",
        "",
        *notice,
        f"Control (champion): `{ctx.control_model_id}`. Treatment (candidate): "
        f"`{ctx.treatment_model_id}`. Non-inferiority margin (delta): {ctx.delta:.2f} RFS points.",
        "",
        "## Verdict",
        "",
        f"# {banner_word}",
        "",
        banner_why,
        "",
        "## Per-group results",
        "",
        _md_group_table(table),
        "",
        "## Forest plot",
        "",
        f"![Forest plot: per-group treatment effect]({forest_name})",
        "",
        "Each line spans a group's simultaneous confidence interval for the mean "
        "paired RFS difference (candidate minus champion); the dot is the point "
        "estimate. The dashed line at 0 marks no effect; the dotted line at "
        f"-{ctx.delta:.2f} marks the non-inferiority margin. NO-TEST groups show an "
        "x marker instead of an interval, since no test was run.",
        "",
        "## Score distribution shift",
        "",
        f"![Overall RFS distribution and spread, champion vs candidate]({dist_name})",
        "",
        "Overall (all scenarios) RFS distribution for both models: a histogram of "
        "the raw scores and a boxplot of their spread, side by side.",
    ]

    if ctx.is_placebo:
        parts += ["", "## A/A placebo", "", _md_aa_placebo_section(ctx.gate_result)]

    parts += [
        "",
        "## Regression adjustment",
        "",
        "The verdict above always comes from the primary (unadjusted) confidence "
        "interval. The regression-adjusted estimate (PLAN.md Section 6.3: initial "
        "ego speed and routing command as pre-treatment covariates) is a "
        "robustness check reported alongside it, never blended into the verdict. "
        "Because the covariates are centered within each group, the adjusted "
        "point estimate is always identical to the plain mean difference above "
        "by construction; the only new information here is how much of the "
        "within-group variance the covariates explain.",
        "",
        _md_adjustment_table(table),
        "",
        "## Failure-mode table",
        "",
        "A `failure_flag=True` row means the model's raw output could not be "
        "parsed into a trajectory at all; it is still scored (at the RFS floor), "
        "never dropped. Differential failure rates between control and "
        "treatment are themselves a finding, not just an implementation detail.",
        "",
        _md_failure_table(_failure_mode_rows(ctx)),
    ]

    if not ctx.is_placebo:
        parts += [
            "",
            "## Reliability vs. quality: what is driving the regression",
            "",
            _md_reliability_section(ctx),
        ]

    parts += [
        "",
        "## Delta-sensitivity",
        "",
        "How each group's verdict would change if the non-inferiority margin "
        "were tightened or loosened, holding the confidence interval fixed.",
        "",
        _md_delta_sensitivity_table(table),
        "",
        "## Power caveats",
        "",
        _md_power_section(table, ctx.delta),
        "",
        "## What would change this verdict",
        "",
        _md_what_would_change(table, ctx.delta),
        "",
    ]
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

_BADGE_CLASS = {
    decisions.PASS: "badge-pass",
    decisions.FAIL: "badge-fail",
    decisions.INCONCLUSIVE: "badge-inconclusive",
    decisions.NO_TEST: "badge-notest",
}

_BANNER_CLASS = {
    decisions.SHIP: "banner-ship",
    decisions.NO_SHIP: "banner-noship",
    decisions.HOLD: "banner-hold",
}

_CSS = """
body { font-family: Arial, Helvetica, sans-serif; margin: 2rem auto; max-width: 900px;
       color: #0b0b0b; background: #fcfcfb; line-height: 1.5; }
h1, h2 { color: #0b0b0b; }
h2 { border-bottom: 1px solid #e1e0d9; padding-bottom: 0.25rem; margin-top: 2.5rem; }
.subtitle { color: #52514e; }
.banner { display: inline-block; font-size: 2rem; font-weight: bold; padding: 0.4rem 1.2rem;
          border-radius: 8px; letter-spacing: 0.05em; }
.banner-ship { background: #e6f7e6; color: #0b5e0b; }
.banner-noship { background: #fceded; color: #8a1f1f; }
.banner-hold { background: #fff4da; color: #7a5200; }
.banner-why { color: #333; margin-top: 0.6rem; }
.synthetic-banner { background: #3b1d6e; color: #ffffff; font-weight: bold; padding: 0.8rem 1.1rem;
                    border-radius: 8px; margin: 0 0 1.25rem 0; }
table.report-table { border-collapse: collapse; width: 100%; margin: 0.75rem 0 1.25rem 0; font-size: 0.92rem; }
table.report-table th, table.report-table td { border: 1px solid #e1e0d9; padding: 0.35rem 0.6rem; text-align: left; }
table.report-table th { background: #f3f2ee; }
tr.row-notest td { color: #6b6a64; font-style: italic; }
.badge { display: inline-block; padding: 0.1rem 0.55rem; border-radius: 999px; font-weight: bold; font-size: 0.85rem; }
.badge-pass { background: #e6f7e6; color: #0b5e0b; }
.badge-fail { background: #fceded; color: #8a1f1f; }
.badge-inconclusive { background: #fff4da; color: #7a5200; }
.badge-notest { background: #efefee; color: #55534d; }
img.report-plot { max-width: 100%; height: auto; border: 1px solid #e1e0d9; border-radius: 6px; }
.caption { color: #52514e; font-size: 0.9rem; }
.aa-box { background: #f3f2ee; border-left: 4px solid #4a3aa7; padding: 0.75rem 1rem; }
.reliability-box { background: #f3f2ee; border-left: 4px solid #2e6b8a; padding: 0.75rem 1rem; }
"""


def _html_badge(verdict: str) -> str:
    cls = _BADGE_CLASS.get(verdict, "badge-notest")
    return f'<span class="badge {cls}">{html.escape(verdict)}</span>'


def _html_group_table(table_df: pd.DataFrame) -> str:
    rows_html = []
    for _, row in table_df.iterrows():
        f = _row_common_fields(row)
        css = "row-notest" if f["verdict"] == decisions.NO_TEST else ""
        rows_html.append(
            f'<tr class="{css}"><td>{html.escape(f["group"])}</td><td>{f["n"]}</td>'
            f'<td>{f["mean_diff"]}</td><td>{f["ci"]}</td>'
            f'<td>{_html_badge(f["verdict"])}</td><td>{f["mde"]}</td>'
            f'<td>{html.escape(f["annotation"])}</td></tr>'
        )
    return (
        '<table class="report-table"><thead><tr>'
        "<th>Group</th><th>n</th><th>Mean diff</th><th>CI (simultaneous)</th>"
        "<th>Verdict</th><th>MDE</th><th>Annotation</th>"
        f"</tr></thead><tbody>{''.join(rows_html)}</tbody></table>"
    )


def _html_delta_sensitivity_table(table_df: pd.DataFrame) -> str:
    cols = _delta_sensitivity_columns(table_df)
    head = "".join(f"<th>delta={d:.2f}</th>" for _, d in cols)
    rows_html = []
    for _, row in table_df.iterrows():
        cells = "".join(f"<td>{_html_badge(row[c])}</td>" for c, _ in cols)
        rows_html.append(f"<tr><td>{html.escape(str(row['group']))}</td>{cells}</tr>")
    return (
        f'<table class="report-table"><thead><tr><th>Group</th>{head}</tr></thead>'
        f"<tbody>{''.join(rows_html)}</tbody></table>"
    )


def _html_adjustment_table(table_df: pd.DataFrame) -> str:
    tested = table_df[table_df["verdict"] != decisions.NO_TEST]
    if tested.empty:
        return "<p>No group in this run had enough data to test; there is nothing to compare.</p>"
    rows_html = []
    for _, row in tested.iterrows():
        var_explained = (
            _fpct(row["variance_explained_frac"])
            if pd.notna(row["variance_explained_frac"])
            else "not available"
        )
        rows_html.append(
            f"<tr><td>{html.escape(str(row['group']))}</td><td>{var_explained}</td>"
            f"<td>{html.escape(_text_or_dash(row['adjustment_note']))}</td></tr>"
        )
    return (
        '<table class="report-table"><thead><tr><th>Group</th><th>Variance explained</th>'
        f"<th>Note</th></tr></thead><tbody>{''.join(rows_html)}</tbody></table>"
    )


def _html_failure_table(rows: list[tuple[str, int, int, float]]) -> str:
    rows_html = []
    for model_id, n, n_fail, rate in rows:
        rate_str = f"{rate * 100:.1f}%" if not math.isnan(rate) else "NA"
        rows_html.append(f"<tr><td>{html.escape(model_id)}</td><td>{n}</td><td>{n_fail}</td><td>{rate_str}</td></tr>")
    return (
        '<table class="report-table"><thead><tr><th>Model</th><th>n scenarios</th>'
        f"<th>n parse failures</th><th>Failure rate</th></tr></thead><tbody>{''.join(rows_html)}</tbody></table>"
    )


def _html_reliability_section(ctx: ReportContext) -> str:
    ft = decisions.failure_transition_summary(ctx.control_df, ctx.treatment_df)
    return (
        '<div class="reliability-box"><p>A <code>failure_flag=True</code> prediction is '
        "scored at the RFS floor rather than dropped, so a candidate that simply fails "
        "to produce a parseable trajectory more often will pull the mean RFS down even "
        "if its trajectory quality, on the scenarios it does parse, is no different "
        "from the champion's. This section separates the two questions: is the "
        "regression about driving quality, or about whether the model produces usable "
        "output at all? Because it restricts to scenarios both models actually parsed, "
        "it is descriptive, not a verdict; it decides nothing and is not part of the "
        "per-group table above.</p>"
        '<table class="report-table"><thead><tr><th>Outcome</th><th>Count</th></tr></thead><tbody>'
        f"<tr><td>Both models parsed</td><td>{ft.both_parsed}</td></tr>"
        f"<tr><td>Only {html.escape(ctx.control_model_id)} (control) failed to parse</td>"
        f"<td>{ft.control_only_failed}</td></tr>"
        f"<tr><td>Only {html.escape(ctx.treatment_model_id)} (treatment) failed to parse</td>"
        f"<td>{ft.treatment_only_failed}</td></tr>"
        f"<tr><td>Both models failed to parse</td><td>{ft.both_failed}</td></tr>"
        "</tbody></table>"
        f"<ul><li>Mean paired difference, all scenarios: {_fnum(ft.overall_mean_d)} RFS points.</li>"
        f"<li>Mean paired difference, restricted to scenarios both models parsed: "
        f"{_fnum(ft.mean_d_both_parsed)} RFS points.</li>"
        f"<li>Of the {ft.n_discordant} scenarios where exactly one model failed to parse, "
        "counting how often each model was the one that failed gives an exact test "
        f"against a fair coin: p = {_fnum(ft.binom_p, 4)}. If quantization had no effect "
        "on reliability, which model happens to fail on a given scenario should look "
        "like a coin flip; this checks whether it does.</li>"
        "<li>The gap between the two mean-difference numbers above is attributable to "
        "the scenarios where only one model produced parseable output. If the "
        "restricted mean is close to zero while the overall mean is not, the "
        "regression this gate flagged is a reliability issue (the candidate failing "
        "to respond) more than a driving-quality one.</li></ul></div>"
    )


def _html_power_table(table_df: pd.DataFrame) -> str:
    tested = table_df[table_df["verdict"] != decisions.NO_TEST]
    rows_html = []
    for _, row in tested.iterrows():
        flag = "YES" if bool(row["structurally_underpowered"]) else "no"
        rows_html.append(
            f"<tr><td>{html.escape(str(row['group']))}</td><td>{int(row['n'])}</td>"
            f"<td>{int(row['n_nonzero'])}</td><td>{_fnum(row['mde'])}</td><td>{flag}</td></tr>"
        )
    return (
        '<table class="report-table"><thead><tr><th>Group</th><th>n</th>'
        "<th>Nonzero differences</th><th>MDE</th><th>Structurally underpowered</th>"
        f"</tr></thead><tbody>{''.join(rows_html)}</tbody></table>"
    )


def _html_what_would_change(table_df: pd.DataFrame, delta: float) -> str:
    underpowered = table_df[table_df["structurally_underpowered"] == True]  # noqa: E712
    if underpowered.empty:
        return (
            "<p>No group in this run is structurally underpowered at the current "
            f"non-inferiority margin (delta={delta:.2f}): every tested group's MDE is "
            "within a reasonable factor of the margin itself.</p>"
        )
    items = []
    for _, row in underpowered.iterrows():
        n_star = row["n_star"]
        n_star_str = (
            "an unbounded number of" if not math.isfinite(n_star) else f"roughly {int(round(n_star))}"
        )
        items.append(
            f"<li><b>{html.escape(str(row['group']))}</b> would need {n_star_str} scenarios "
            f"of this type to reliably detect a {delta:.2f}-point regression; only "
            f"{int(row['n'])} are available in this run.</li>"
        )
    return "<ul>" + "".join(items) + "</ul>"


def _html_aa_placebo_section(gate_result: decisions.GateResult) -> str:
    table = gate_result.table
    tested = table[table["verdict"] != decisions.NO_TEST]
    max_abs_mean = float(tested["mean_diff"].abs().max()) if not tested.empty else float("nan")
    max_ci_width = float((tested["ci_hi"] - tested["ci_lo"]).abs().max()) if not tested.empty else float("nan")
    any_fail = bool((table["verdict"] == decisions.FAIL).any())
    counts = table["verdict"].value_counts().to_dict()
    counts_str = ", ".join(f"{k}={v}" for k, v in counts.items())
    fail_line = (
        "YES: this would indicate miscalibration and needs investigating."
        if any_fail
        else "none, as expected."
    )
    return (
        '<div class="aa-box"><p>An A/A placebo run compares the champion model '
        "against a second copy of itself (same weights, a different run-level "
        "seed) instead of a real candidate. Because both arms are the same "
        "model, the true effect is zero by construction in every group; this "
        "section checks that the gate's own machinery reports that honestly, "
        "rather than manufacturing a false regression out of noise.</p>"
        f"<ul><li>Largest observed absolute mean difference across tested groups: {_fnum(max_abs_mean)} RFS points.</li>"
        f"<li>Widest confidence interval across tested groups: {_fnum(max_ci_width)} RFS points.</li>"
        f"<li>Verdict counts: {html.escape(counts_str)}</li>"
        f"<li>Any FAIL verdicts: {fail_line}</li></ul></div>"
    )


def _png_data_uri(path: Path) -> str:
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def _render_html(ctx: ReportContext, forest_path: Path, dist_path: Path) -> str:
    banner_word, banner_why = _banner(ctx.gate_result)
    table = ctx.gate_result.table
    banner_cls = _BANNER_CLASS.get(banner_word, "banner-hold")

    aa_section = ""
    if ctx.is_placebo:
        aa_section = f"<h2>A/A placebo</h2>{_html_aa_placebo_section(ctx.gate_result)}"

    reliability_section = ""
    if not ctx.is_placebo:
        reliability_section = (
            "<h2>Reliability vs. quality: what is driving the regression</h2>"
            f"{_html_reliability_section(ctx)}"
        )

    synthetic_html = (
        f'<div class="synthetic-banner">{html.escape(ctx.synthetic_notice)}</div>\n'
        if ctx.is_synthetic
        else ""
    )
    body = f"""<h1>{html.escape(ctx.resolved_title)}</h1>
{synthetic_html}<p class="subtitle">Control (champion): <code>{html.escape(ctx.control_model_id)}</code>.
Treatment (candidate): <code>{html.escape(ctx.treatment_model_id)}</code>.
Non-inferiority margin (delta): {ctx.delta:.2f} RFS points.</p>

<h2>Verdict</h2>
<div class="banner {banner_cls}">{html.escape(banner_word)}</div>
<p class="banner-why">{html.escape(banner_why)}</p>

<h2>Per-group results</h2>
{_html_group_table(table)}

<h2>Forest plot</h2>
<img class="report-plot" src="{_png_data_uri(forest_path)}" alt="Forest plot: per-group treatment effect">
<p class="caption">Each line spans a group's simultaneous confidence interval for the mean paired
RFS difference (candidate minus champion); the dot is the point estimate. The dashed line at 0
marks no effect; the dotted line at -{ctx.delta:.2f} marks the non-inferiority margin. NO-TEST
groups show an x marker instead of an interval, since no test was run.</p>

<h2>Score distribution shift</h2>
<img class="report-plot" src="{_png_data_uri(dist_path)}" alt="Overall RFS distribution and spread, champion vs candidate">
<p class="caption">Overall (all scenarios) RFS distribution for both models: a histogram of the
raw scores and a boxplot of their spread, side by side.</p>

{aa_section}

<h2>Regression adjustment</h2>
<p>The verdict above always comes from the primary (unadjusted) confidence interval. The
regression-adjusted estimate (PLAN.md Section 6.3: initial ego speed and routing command as
pre-treatment covariates) is a robustness check reported alongside it, never blended into the
verdict. Because the covariates are centered within each group, the adjusted point estimate is
always identical to the plain mean difference above by construction; the only new information
here is how much of the within-group variance the covariates explain.</p>
{_html_adjustment_table(table)}

<h2>Failure-mode table</h2>
<p>A <code>failure_flag=True</code> row means the model's raw output could not be parsed into a
trajectory at all; it is still scored (at the RFS floor), never dropped. Differential failure
rates between control and treatment are themselves a finding, not just an implementation detail.</p>
{_html_failure_table(_failure_mode_rows(ctx))}

{reliability_section}

<h2>Delta-sensitivity</h2>
<p>How each group's verdict would change if the non-inferiority margin were tightened or
loosened, holding the confidence interval fixed.</p>
{_html_delta_sensitivity_table(table)}

<h2>Power caveats</h2>
<p>Every tested group's confidence interval is only as fine-grained as its sample size allows.
The minimum detectable effect (MDE) below is the smallest true regression this test could
reliably catch (80% power) at that group's actual sample size, computed from a standard power
formula; a group whose MDE is much larger than the non-inferiority margin (delta={ctx.delta:.2f})
cannot rule a real regression in or out with confidence yet, even where its current verdict reads
PASS. The "nonzero differences" column shows how many of the group's paired differences are not
exactly tied at zero; a group with very few can be structurally unable to reject at any effect
size, which the MDE alone would otherwise read as merely "large". That flag describes the
sign-flip permutation diagnostic, not the verdict: the verdict comes from the confidence
interval, so it is not a statement that the verdict cannot be FAIL.</p>
{_html_power_table(table)}

<h2>What would change this verdict</h2>
{_html_what_would_change(table, ctx.delta)}
"""
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<title>{html.escape(ctx.resolved_title)}</title><style>{_CSS}</style></head>"
        f"<body>{body}</body></html>"
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def write_report(ctx: ReportContext, out_dir: Path) -> None:
    """Writes out_dir/report.md, out_dir/report.html, and out_dir/*.png
    (forest_plot.png, score_distribution.png). Creates out_dir if
    needed. Deterministic given the same ctx: both plot functions use a
    fixed figsize/dpi/style and neither renderer introduces its own
    randomness, so re-running on unchanged inputs produces byte-stable
    markdown/HTML and visually stable (though not necessarily
    byte-identical, since that depends on matplotlib's own internals)
    plots.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    forest_path = out_dir / "forest_plot.png"
    dist_path = out_dir / "score_distribution.png"
    plots.forest_plot(ctx.gate_result.table, ctx.delta, forest_path)
    plots.score_distribution_plot(ctx.control_df, ctx.treatment_df, dist_path)

    md = _render_markdown(ctx, forest_path.name, dist_path.name)
    (out_dir / "report.md").write_text(md, encoding="ascii")

    html_doc = _render_html(ctx, forest_path, dist_path)
    (out_dir / "report.html").write_text(html_doc, encoding="ascii")
