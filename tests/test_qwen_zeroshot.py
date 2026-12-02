"""Tests for the pure (no-torch-required) parts of
src/e2egate/models/qwen_zeroshot.py: prompt construction, output
parsing, and cubic-spline upsampling (PLAN.md Section 5).

Deliberately does NOT import QwenZeroShotRunner's model-loading path
(torch/transformers/bitsandbytes): this file must be collectible and
runnable in the plain dev venv (no "model" extra installed), matching
the module's own env-model/env-data-style import split.
"""

from __future__ import annotations

import pytest

from e2egate.data.cache import EgoHistory, EgoStep, GroundTruthTrajectory, ScenarioRecord
from e2egate.models import qwen_zeroshot as qz
from e2egate.models import schema


def _record(routing_command="GO_STRAIGHT", speed0=5.0, scenario_id="scn-1"):
    ego = EgoHistory(
        routing_command=routing_command,
        steps=(
            EgoStep(t_offset_s=-0.25, x=-1.25, y=0.0, heading_rad=0.0, speed_mps=speed0),
            EgoStep(t_offset_s=0.0, x=0.0, y=0.0, heading_rad=0.0, speed_mps=speed0),
        ),
    )
    return ScenarioRecord(
        scenario_id=scenario_id,
        cluster="Others",
        source_shard="shard-000",
        cache_version="test-v1",
        ego=ego,
        gt_trajectory=GroundTruthTrajectory(waypoints=()),
        rater_trajectories=(),
        frames=(),
    )


# ---------------------------------------------------------------------------
# build_prompt
# ---------------------------------------------------------------------------


def test_build_prompt_includes_routing_command_and_speed():
    record = _record(routing_command="GO_LEFT", speed0=7.25)
    prompt = qz.build_prompt(record)
    assert "GO_LEFT" in prompt
    assert "7.25" in prompt


def test_build_prompt_includes_every_history_step():
    record = _record()
    prompt = qz.build_prompt(record)
    for step in record.ego.steps:
        assert f"t={step.t_offset_s:+.2f}s" in prompt


def test_build_prompt_has_no_leaked_worked_example_numbers():
    # Regression test: an earlier prompt draft included a concrete
    # numeric example, and the model copied it verbatim instead of
    # reasoning about the scenario (see module docstring). The fixed
    # prompt must never contain a bracketed numeric pair itself.
    record = _record()
    prompt = qz.build_prompt(record)
    assert "[x_t1,y_t1]" in prompt  # the abstract format spec is fine
    assert qz.parse_waypoint_text(prompt) is None  # but nothing parseable


# ---------------------------------------------------------------------------
# parse_waypoint_text
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_text",
    [
        "[1.0,2.0],[2.0,4.0],[3.0,6.0],[4.0,8.0],[5.0,10.0]",
        "[1,2],[2,4],[3,6],[4,8],[5,10]",  # integers, no decimal point
        "[-1.5,-0.2],[-3.0,-0.4],[-4.5,-0.6],[-6.0,-0.8],[-7.5,-1.0]",  # negatives
        "  [1.0,2.0],[2.0,4.0],[3.0,6.0],[4.0,8.0],[5.0,10.0]  ",  # surrounding whitespace
        "[1.0,2.0],[2.0,4.0],[3.0,6.0],[4.0,8.0],[5.0,10.0].",  # trailing period
    ],
)
def test_parse_waypoint_text_accepts_well_formed_output(raw_text):
    parsed = qz.parse_waypoint_text(raw_text)
    assert parsed is not None
    assert len(parsed) == 5
    assert parsed[0] == (1.0, 2.0) or parsed[0] == (-1.5, -0.2)


def test_parse_waypoint_text_rejects_wrong_count():
    # Real smoke-test failure mode (2026-07-05, NF4 run): the model
    # returned 6 pairs instead of 5.
    six_pairs = "[1,2],[2,4],[3,6],[4,8],[5,10],[6,12]"
    assert qz.parse_waypoint_text(six_pairs) is None

    four_pairs = "[1,2],[2,4],[3,6],[4,8]"
    assert qz.parse_waypoint_text(four_pairs) is None


def test_parse_waypoint_text_rejects_extra_prose():
    verbose = "Sure! Here is the trajectory: [1,2],[2,4],[3,6],[4,8],[5,10]"
    assert qz.parse_waypoint_text(verbose) is None


def test_parse_waypoint_text_rejects_empty_or_none():
    assert qz.parse_waypoint_text("") is None
    assert qz.parse_waypoint_text(None) is None


def test_parse_waypoint_text_rejects_malformed_brackets():
    assert qz.parse_waypoint_text("[1,2,3],[2,4],[3,6],[4,8],[5,10]") is None
    assert qz.parse_waypoint_text("1,2],[2,4],[3,6],[4,8],[5,10]") is None


# ---------------------------------------------------------------------------
# upsample_to_4hz
# ---------------------------------------------------------------------------


def test_upsample_to_4hz_produces_schema_contract_shape():
    points = [(1.0, 0.1), (2.0, 0.2), (3.0, 0.3), (4.0, 0.4), (5.0, 0.5)]
    waypoints = qz.upsample_to_4hz(points)
    assert len(waypoints) == schema.FUTURE_STEPS
    assert tuple(w.t_offset_s for w in waypoints) == schema.FUTURE_OFFSETS


def test_upsample_to_4hz_passes_through_anchor_points_at_integer_seconds():
    points = [(1.0, 0.1), (2.0, 0.2), (3.0, 0.3), (4.0, 0.4), (5.0, 0.5)]
    waypoints = qz.upsample_to_4hz(points)
    by_t = {round(w.t_offset_s, 2): w for w in waypoints}
    for (x, y), t in zip(points, [1.0, 2.0, 3.0, 4.0, 5.0], strict=True):
        assert by_t[t].x == pytest.approx(x, abs=1e-9)
        assert by_t[t].y == pytest.approx(y, abs=1e-9)


def test_upsample_to_4hz_linear_input_stays_linear():
    # A perfectly linear 1Hz sequence should cubic-spline-upsample back
    # to the same line (a cubic spline through collinear/evenly-spaced
    # points reduces to the linear interpolant).
    points = [(2.0, 1.0), (4.0, 2.0), (6.0, 3.0), (8.0, 4.0), (10.0, 5.0)]
    waypoints = qz.upsample_to_4hz(points)
    for w in waypoints:
        assert w.x == pytest.approx(2.0 * w.t_offset_s, abs=1e-6)
        assert w.y == pytest.approx(1.0 * w.t_offset_s, abs=1e-6)


def test_upsample_to_4hz_rejects_wrong_point_count():
    with pytest.raises(ValueError):
        qz.upsample_to_4hz([(1.0, 0.0), (2.0, 0.0)])


# ---------------------------------------------------------------------------
# Run configs
# ---------------------------------------------------------------------------


def test_champion_config_defaults():
    config = qz.champion_config()
    assert config.model_id == "qwen_zs_bf16"
    assert config.quantization is None
    assert config.seed == 0


def test_aa_replicate_config_differs_only_by_seed_and_model_id():
    champion = qz.champion_config()
    aa = qz.aa_replicate_config()
    assert aa.model_id == "qwen_zs_bf16_rep"
    assert aa.seed != champion.seed
    assert aa.quantization == champion.quantization
    assert aa.hf_model_id == champion.hf_model_id


def test_candidate_int4_config_uses_nf4():
    config = qz.candidate_int4_config()
    assert config.model_id == "qwen_zs_int4"
    assert config.quantization == "nf4"


def test_config_dict_hash_changes_with_seed():
    a = qz.champion_config(seed=0).config_dict()
    b = qz.champion_config(seed=1).config_dict()
    assert schema.model_config_hash(a) != schema.model_config_hash(b)


def test_config_dict_hash_differs_between_quantization_variants():
    bf16_hash = schema.model_config_hash(qz.champion_config().config_dict())
    int4_hash = schema.model_config_hash(qz.candidate_int4_config().config_dict())
    assert bf16_hash != int4_hash


def test_config_dict_records_greedy_decoding():
    config = qz.champion_config().config_dict()
    assert config["decoding"] == "greedy"
