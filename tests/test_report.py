"""Tests for src/e2egate/report/{render,plots}.py: the Phase 4 report
renderer (PLAN.md Section 7). Builds small GateResult objects via the
real e2egate.gate.decisions.run_gate pipeline on synthetic fixtures
(same house pattern as tests/test_scoring.py, tests/test_gate_stats.py:
e2egate.data.synthetic.generate_synthetic_cache in a pytest tmp_path
fixture, a reduced-resample GateConfig for speed). This file checks the
rendered report is complete, self-contained, and never blank/garbage on
a NO-TEST group. It does not re-verify gate statistics themselves
(tests/test_gate_stats.py already owns that)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from e2egate.data import cache as cache_mod
from e2egate.data import synthetic, taxonomy
from e2egate.eval import scoring
from e2egate.gate import decisions
from e2egate.gate.config import GateConfig
from e2egate.models import schema
from e2egate.report import plots
from e2egate.report.render import ReportContext, write_report

# Mirrors configs/gate.yaml's values except much smaller bootstrap/
# permutation budgets (tests/test_gate_stats.py's _fast_config pattern),
# since this file exercises rendering, not statistical calibration. The PASS
# sample-size floor is off (n_pass_min=0) because the 6-scenario fixture
# groups could never PASS under gate.yaml's value of 60, which would leave
# the PASS rendering paths untested.
_SMALL_CONFIG = GateConfig(
    alpha=0.05,
    delta_rfs=0.25,
    delta_sensitivity=(0.10, 0.25, 0.50),
    n_min=5,
    n_pass_min=0,
    bootstrap_resamples=500,
    permutation_exact_max_n=14,
    permutation_mc_draws=1000,
    power_target=0.80,
    underpowered_mde_factor=2.0,
    safety_critical_buckets=("Construction", "Pedestrians", "Cyclists", "Cut-ins"),
)


def _jitter(waypoints, rng, sigma, offset=(0.0, 0.0)):
    ox, oy = offset
    return tuple(
        cache_mod.Waypoint(
            t_offset_s=w.t_offset_s,
            x=w.x + ox + rng.normal(0.0, sigma),
            y=w.y + oy + rng.normal(0.0, sigma),
            z=w.z,
        )
        for w in waypoints
    )


def _build_predictions(cache_root, model_id, rng, *, regressed=None, seed=0):
    config_hash = schema.model_config_hash({"model_id": model_id, "seed": seed})
    rows = []
    for scenario_id in cache_mod.list_scenario_ids(cache_root):
        record = cache_mod.read_scenario(cache_root, scenario_id)
        sigma, offset = 0.1, (0.0, 0.0)
        if regressed is not None and record.cluster in regressed:
            offset, sigma = regressed[record.cluster]
        waypoints = _jitter(record.gt_trajectory.waypoints, rng, sigma, offset)
        rows.append(
            schema.PredictionRow(
                scenario_id=scenario_id,
                model_id=model_id,
                model_config_hash=config_hash,
                seed=seed,
                waypoints=waypoints,
                inference_ms=1.0,
                failure_flag=False,
                raw_text="",
            )
        )
    return rows


def _score(cache_root, predictions_root, rows, model_id):
    path = schema.predictions_path(predictions_root, model_id)
    schema.write_predictions(path, rows)
    scored_rows = scoring.score_predictions(cache_root, path)
    return scoring.rows_to_dataframe(scored_rows)


def _build_context(tmp_path, *, is_placebo=False, config=_SMALL_CONFIG) -> ReportContext:
    """One small synthetic fixture: Construction gets 3 scenarios (below
    n_min=5, so a real NO-TEST row is always present), every other
    cluster gets 6. Cyclists is deliberately regressed in the
    non-placebo case so the fixture also exercises a non-degenerate CI
    (not just all-zero diffs)."""
    cache_root = tmp_path / "cache"
    pred_root = tmp_path / "predictions"
    counts = {c: 6 for c in taxonomy.CLUSTERS}
    counts["Construction"] = 3
    synthetic.generate_synthetic_cache(cache_root, seed=0, counts=counts)

    rng = np.random.default_rng(0)
    champion_rows = _build_predictions(cache_root, "champion", rng)

    if is_placebo:
        candidate_id = "champion_rep"
        candidate_rows = [dataclasses.replace(r, model_id=candidate_id, seed=1) for r in champion_rows]
    else:
        candidate_id = "candidate"
        candidate_rows = _build_predictions(cache_root, candidate_id, rng, regressed={"Cyclists": ((2.0, 2.0), 0.5)})

    control_df = _score(cache_root, pred_root, champion_rows, "champion")
    treatment_df = _score(cache_root, pred_root, candidate_rows, candidate_id)

    result = decisions.run_gate(control_df, treatment_df, config, rng_seed=0)
    return ReportContext(
        gate_result=result,
        control_model_id="champion",
        treatment_model_id=candidate_id,
        control_df=control_df,
        treatment_df=treatment_df,
        delta=config.delta_rfs,
        is_placebo=is_placebo,
    )


def test_synthetic_report_is_labelled_in_markdown_and_html(tmp_path):
    """A report built on the synthetic fixtures must say so, loudly, in the
    title and in a banner, in both formats: a screenshot of the demo verdict
    must never be mistakable for a real Waymo result (audit finding)."""
    ctx = dataclasses.replace(_build_context(tmp_path / "fixture"), is_synthetic=True)
    out_dir = tmp_path / "out"
    write_report(ctx, out_dir)
    md_text = (out_dir / "report.md").read_text(encoding="ascii")
    html_text = (out_dir / "report.html").read_text(encoding="ascii")
    for text in (md_text, html_text):
        assert "SYNTHETIC DATA" in text
        assert "NOT WAYMO" in text
    assert "SYNTHETIC" in md_text.splitlines()[0]  # in the title line itself


def test_hold_banner_names_the_sample_size_floor_when_it_is_the_reason(tmp_path):
    """A group that clears the margin but is smaller than n_pass_min is
    INCONCLUSIVE with an annotation. The HOLD banner must say that, not
    just 'did not clear PASS', which reads as if the data disagreed."""
    ctx = _build_context(tmp_path / "fixture", is_placebo=True, config=_SMALL_CONFIG)
    floored = dataclasses.replace(_SMALL_CONFIG, n_pass_min=1000)
    control_df, treatment_df = ctx.control_df, ctx.treatment_df
    result = decisions.run_gate(control_df, treatment_df, floored, rng_seed=0)
    banner_ctx = dataclasses.replace(ctx, gate_result=result)
    out_dir = tmp_path / "out"
    write_report(banner_ctx, out_dir)
    for name in ("report.md", "report.html"):
        text = (out_dir / name).read_text(encoding="ascii")
        assert "sample-size floor" in text, name


def test_power_section_explains_that_underpowered_describes_the_sign_flip_diagnostic(tmp_path):
    ctx = _build_context(tmp_path / "fixture")
    out_dir = tmp_path / "out"
    write_report(ctx, out_dir)
    for name in ("report.md", "report.html"):
        text = (out_dir / name).read_text(encoding="ascii")
        assert "not a statement that the verdict" in text, name


def test_report_is_unlabelled_unless_the_caller_sets_is_synthetic(tmp_path):
    """is_synthetic is set by the caller (scripts/run_demo.py sets it; the
    real-data path in scripts/run_gate.py does not). This fixture is built
    from synthetic data but leaves the flag at its default, so it pins the
    default (False) and nothing more: the flag is not inferred from the
    data."""
    ctx = _build_context(tmp_path / "fixture")
    assert ctx.is_synthetic is False
    out_dir = tmp_path / "out"
    write_report(ctx, out_dir)
    assert "SYNTHETIC" not in (out_dir / "report.md").read_text(encoding="ascii")
    assert "SYNTHETIC" not in (out_dir / "report.html").read_text(encoding="ascii")


@pytest.mark.parametrize("run", ["aa_placebo", "champion_vs_candidate"])
def test_committed_demo_reports_are_labelled_synthetic(run):
    demo_dir = Path(__file__).resolve().parents[1] / "examples" / "demo_report" / run
    for name in ("report.md", "report.html"):
        assert "SYNTHETIC DATA" in (demo_dir / name).read_text(encoding="ascii"), (
            f"{demo_dir / name} is not labelled synthetic; re-run scripts/run_demo.py"
        )


def test_write_report_produces_expected_files(tmp_path):
    ctx = _build_context(tmp_path / "fixture")
    out_dir = tmp_path / "out"
    write_report(ctx, out_dir)
    assert (out_dir / "report.md").is_file()
    assert (out_dir / "report.html").is_file()
    assert (out_dir / "forest_plot.png").is_file()
    assert (out_dir / "score_distribution.png").is_file()


def test_html_is_self_contained(tmp_path):
    ctx = _build_context(tmp_path / "fixture")
    out_dir = tmp_path / "out"
    write_report(ctx, out_dir)
    html_text = (out_dir / "report.html").read_text(encoding="ascii")
    assert "<link" not in html_text
    assert "http://" not in html_text
    assert "https://" not in html_text
    assert "<script src=" not in html_text
    # Both plots must be embedded as data URIs, not sibling-file references.
    assert html_text.count("data:image/png;base64,") == 2
    assert "forest_plot.png" not in html_text.replace('forest_plot.png"', "")


def test_markdown_has_all_required_sections(tmp_path):
    ctx = _build_context(tmp_path / "fixture")
    out_dir = tmp_path / "out"
    write_report(ctx, out_dir)
    md = (out_dir / "report.md").read_text(encoding="ascii")
    for expected in (
        ctx.gate_result.ship_recommendation,  # the verdict banner itself
        "## Per-group results",
        "## Forest plot",
        "## Score distribution shift",
        "## Failure-mode table",
        "## Reliability vs. quality: what is driving the regression",
        "## Delta-sensitivity",
        "## Power caveats",
        "## What would change this verdict",
    ):
        assert expected in md, f"missing required section/text: {expected!r}"


def test_markdown_omits_aa_section_unless_placebo(tmp_path):
    ctx = _build_context(tmp_path / "fixture", is_placebo=False)
    write_report(ctx, tmp_path / "out")
    md = (tmp_path / "out" / "report.md").read_text(encoding="ascii")
    assert "## A/A placebo" not in md


def test_markdown_includes_aa_section_when_placebo(tmp_path):
    ctx = _build_context(tmp_path / "fixture", is_placebo=True)
    write_report(ctx, tmp_path / "out")
    md = (tmp_path / "out" / "report.md").read_text(encoding="ascii")
    assert "## A/A placebo" in md
    assert "Verdict counts" in md
    # A genuine A/A run on identical (bit-for-bit) trajectories must be
    # degenerate: no FAILs, and the report must say so plainly.
    assert "none, as expected" in md


def test_no_test_group_renders_without_blank_or_garbage_cells(tmp_path):
    ctx = _build_context(tmp_path / "fixture")
    write_report(ctx, tmp_path / "out")
    md = (tmp_path / "out" / "report.md").read_text(encoding="ascii")

    no_test_groups = ctx.gate_result.table.loc[ctx.gate_result.table["verdict"] == decisions.NO_TEST, "group"].tolist()
    assert no_test_groups, "fixture must include a NO-TEST group to exercise this path"

    for group in no_test_groups:
        row_line = next(line for line in md.splitlines() if line.startswith(f"| {group} |"))
        assert "nan" not in row_line.lower()
        assert "none" not in row_line.lower()
        assert "insufficient data" in row_line


def test_power_caveats_render_with_real_power_computation(tmp_path):
    """At n<=6 per group, some group is virtually guaranteed to be
    flagged structurally_underpowered, and that must show up as a plain
    "YES" in the rendered table."""
    ctx = _build_context(tmp_path / "fixture")
    write_report(ctx, tmp_path / "out")
    md = (tmp_path / "out" / "report.md").read_text(encoding="ascii")
    assert "| YES |" in md
    assert "roughly" in md  # the "what would change this verdict" plain sentence
    assert "for 80% power at a" in md and "-point difference; only" in md
    assert "in either direction" in md and "ignores the PASS floor" in md


def test_markdown_and_html_carry_the_same_shared_prose(tmp_path):
    ctx = _build_context(tmp_path / "fixture", is_placebo=False)
    write_report(ctx, tmp_path / "out")
    md = (tmp_path / "out" / "report.md").read_text(encoding="ascii")
    html_text = (tmp_path / "out" / "report.html").read_text(encoding="ascii")
    for phrase in (
        "scored 4.0 rather than dropped (4.0 is the score of a trajectory outside every rater's trust region",
        "Most of the gap between the two mean-difference numbers above comes from the scenarios",
        "it is not an unbiased estimate of either model's trajectory quality",
        "ignores the PASS floor",
        "reflects too little data, not evidence either way",
    ):
        assert phrase in md and phrase in html_text, phrase
    assert "RFS floor rather than" not in md and "attributable to" not in md


def test_reliability_section_renders_for_real_report_not_placebo(tmp_path):
    ctx = _build_context(tmp_path / "fixture", is_placebo=False)
    write_report(ctx, tmp_path / "out")
    md = (tmp_path / "out" / "report.md").read_text(encoding="ascii")
    html_text = (tmp_path / "out" / "report.html").read_text(encoding="ascii")
    assert "Reliability vs. quality" in md
    assert "Both models parsed" in md
    assert "fair coin" in md
    assert "Reliability vs. quality" in html_text
    assert "McNemar" not in md and "McNemar" not in html_text


def test_reliability_section_omitted_for_placebo(tmp_path):
    ctx = _build_context(tmp_path / "fixture", is_placebo=True)
    write_report(ctx, tmp_path / "out")
    md = (tmp_path / "out" / "report.md").read_text(encoding="ascii")
    assert "Reliability vs. quality" not in md


def test_plots_are_independently_callable(tmp_path):
    ctx = _build_context(tmp_path / "fixture")
    forest_path = plots.forest_plot(ctx.gate_result.table, ctx.delta, tmp_path / "forest.png")
    dist_path = plots.score_distribution_plot(ctx.control_df, ctx.treatment_df, tmp_path / "dist.png")
    assert forest_path.is_file() and forest_path.stat().st_size > 0
    assert dist_path.is_file() and dist_path.stat().st_size > 0


def test_write_report_is_deterministic_text(tmp_path):
    ctx_a = _build_context(tmp_path / "fixture_a")
    ctx_b = _build_context(tmp_path / "fixture_b")
    write_report(ctx_a, tmp_path / "out_a")
    write_report(ctx_b, tmp_path / "out_b")
    md_a = (tmp_path / "out_a" / "report.md").read_text(encoding="ascii")
    md_b = (tmp_path / "out_b" / "report.md").read_text(encoding="ascii")
    assert md_a == md_b


def test_all_rendered_outputs_are_pure_ascii(tmp_path):
    ctx = _build_context(tmp_path / "fixture", is_placebo=True)
    out_dir = tmp_path / "out"
    write_report(ctx, out_dir)
    for name in ("report.md", "report.html"):
        data = (out_dir / name).read_bytes()
        assert all(b <= 0x7F for b in data), f"{name} contains a non-ASCII byte"
