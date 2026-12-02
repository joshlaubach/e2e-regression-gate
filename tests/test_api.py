"""Tests for the optional FastAPI service over the gate (src/e2egate/api/).

Skipped when the `api` extra (fastapi, httpx) is not installed.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import threading
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from e2egate.api import routes  # noqa: E402
from e2egate.api.app import CONFIG_ENV_VAR, create_app  # noqa: E402
from e2egate.api.schemas import MAX_ROWS_PER_SIDE, GroupResult  # noqa: E402
from e2egate.data import taxonomy  # noqa: E402
from e2egate.eval import (
    buckets,  # noqa: E402
    scoring,  # noqa: E402
)
from e2egate.gate import decisions  # noqa: E402
from e2egate.gate import power as gate_power  # noqa: E402
from e2egate.gate.config import load_gate_config  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
GATE_YAML = REPO_ROOT / "configs" / "gate.yaml"
POWER_PARAMS = {"n": 40, "sigma": 0.8, "delta": 0.25, "alpha_corrected": 0.05 / 12, "power": 0.8}


@pytest.fixture(scope="module")
def client() -> TestClient:
    # Few resamples keep the suite fast; the statistics themselves are tested elsewhere.
    config = dataclasses.replace(load_gate_config(GATE_YAML), bootstrap_resamples=200, permutation_mc_draws=500)
    return TestClient(create_app(config))


def _strict_json(text: str):
    """Parse JSON refusing NaN/Infinity, which are not valid JSON."""

    def refuse(token: str):
        raise AssertionError(f"non-finite JSON constant {token!r} in response")

    return json.loads(text, parse_constant=refuse)


def _rows(n_per_cluster: int, *, shift: float = 0.0, seed: int = 7, prefix: str = "s") -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for ci, cluster in enumerate(taxonomy.CLUSTERS):
        for i in range(n_per_cluster):
            rows.append(
                {
                    "scenario_id": f"{prefix}-{ci}-{i}",
                    "model_id": "synthetic",
                    "cluster": cluster,
                    "rfs": float(np.clip(rng.normal(8.0 + shift, 0.5), 0.0, 10.0)),
                    "is_fully_within_trust_region": bool(rng.integers(0, 2)),
                    "failure_flag": False,
                }
            )
    return rows


def _gate_body(n_per_cluster: int = 6, **extra) -> dict:
    return {
        "control": _rows(n_per_cluster, seed=1),
        "treatment": _rows(n_per_cluster, shift=-0.3, seed=2),
        **extra,
    }


# --- /health ------------------------------------------------------------------------------------


def test_health_returns_ok(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# --- /power -------------------------------------------------------------------------------------


def test_power_matches_the_gate_power_functions(client):
    response = client.get("/power", params=POWER_PARAMS)

    body = _strict_json(response.text)
    expected_mde = gate_power.mde_normal_approx(40, 0.8, POWER_PARAMS["alpha_corrected"], 0.8)
    expected_n = gate_power.n_star_normal_approx(0.8, 0.25, POWER_PARAMS["alpha_corrected"], 0.8)
    assert response.status_code == 200
    assert body["error"] is None
    assert body["data"]["mde_at_n"] == pytest.approx(expected_mde)
    assert body["data"]["n_star"] == pytest.approx(expected_n)
    assert body["data"]["achievable"] is True


def test_power_unreachable_target_returns_null_and_not_achievable(client):
    params = {**POWER_PARAMS, "sigma": 1e6, "delta": 1e-9}

    response = client.get("/power", params=params)

    body = _strict_json(response.text)
    assert response.status_code == 200
    assert body["data"]["n_star"] is None
    assert body["data"]["achievable"] is False
    assert body["data"]["mde_at_n"] is not None


def test_power_nan_mde_is_returned_as_null(client, monkeypatch):
    monkeypatch.setattr(routes.gate_power, "mde_normal_approx", lambda *a, **k: float("nan"))

    response = client.get("/power", params=POWER_PARAMS)

    body = _strict_json(response.text)
    assert response.status_code == 200
    assert body["data"]["mde_at_n"] is None
    assert body["data"]["achievable"] is False


@pytest.mark.parametrize(
    "override",
    [
        {"n": 1},
        {"n": 0},
        {"n": "abc"},
        {"n": 2.5},
        {"sigma": -0.1},
        {"sigma": "nan"},
        {"sigma": "inf"},
        {"delta": 0},
        {"delta": -1},
        {"alpha_corrected": 0},
        {"alpha_corrected": 1},
        {"alpha_corrected": 1.5},
        {"power": 0},
        {"power": 1},
        {"power": 2},
    ],
)
def test_power_rejects_invalid_parameters(client, override):
    response = client.get("/power", params={**POWER_PARAMS, **override})

    assert response.status_code == 422
    assert response.json()["data"] is None
    assert isinstance(response.json()["error"], str)


def test_power_rejects_missing_parameter(client):
    params = {k: v for k, v in POWER_PARAMS.items() if k != "power"}

    response = client.get("/power", params=params)

    assert response.status_code == 422


# --- POST /gate ---------------------------------------------------------------------------------


def test_gate_returns_twelve_groups_in_order_with_recommendation(client):
    response = client.post("/gate", json=_gate_body(seed=3))

    body = _strict_json(response.text)
    assert response.status_code == 200
    assert body["error"] is None
    data = body["data"]
    assert [g["group"] for g in data["table"]] == list(buckets.GROUPS)
    assert data["ship_recommendation"] in {"SHIP", "HOLD", "NO-SHIP"}
    assert isinstance(data["blocking_groups"], list)
    assert all(set(g["sensitivity"]) for g in data["table"])


def test_gate_non_finite_statistics_are_null(client):
    # 2 scenarios per cluster is below n_min, so every cluster row is NO-TEST with NaN statistics.
    response = client.post("/gate", json=_gate_body(n_per_cluster=2))

    body = _strict_json(response.text)
    assert response.status_code == 200
    cluster_rows = [g for g in body["data"]["table"] if g["group"] != buckets.OVERALL]
    assert all(g["verdict"] == "NO-TEST" for g in cluster_rows)
    assert all(g["ci_lo"] is None and g["mde"] is None and g["n_star"] is None for g in cluster_rows)


def test_gate_is_deterministic_for_a_fixed_seed(client):
    body = _gate_body(seed=11)

    first = client.post("/gate", json=body).json()
    second = client.post("/gate", json=body).json()

    assert first == second


def test_gate_seed_defaults_to_zero(client):
    body = _gate_body()

    default = client.post("/gate", json=body).json()
    explicit = client.post("/gate", json={**body, "seed": 0}).json()

    assert default == explicit


def test_gate_accepts_exactly_the_row_cap(client):
    rows = [
        {
            "scenario_id": f"r{i}",
            "model_id": "m",
            "cluster": "Others",
            "rfs": 8.0,
            "is_fully_within_trust_region": True,
            "failure_flag": False,
        }
        for i in range(MAX_ROWS_PER_SIDE)
    ]

    response = client.post("/gate", json={"control": rows, "treatment": rows})

    assert response.status_code == 200


def test_gate_rejects_more_rows_than_the_cap(client):
    rows = _rows(1)[:1] * (MAX_ROWS_PER_SIDE + 1)

    response = client.post("/gate", json={"control": rows, "treatment": rows})

    assert response.status_code == 422
    assert response.json()["data"] is None
    assert "too_long" in response.json()["error"]


def test_gate_rejects_empty_sides(client):
    response = client.post("/gate", json={"control": [], "treatment": []})

    assert response.status_code == 422


def test_gate_rejects_unknown_cluster_without_echoing_it(client):
    body = _gate_body()
    body["control"][0]["cluster"] = "SECRET-CLUSTER-XYZ"

    response = client.post("/gate", json=body)

    assert response.status_code == 422
    assert "SECRET-CLUSTER-XYZ" not in response.text


def test_gate_rejects_unknown_fields_without_echoing_them(client):
    body = _gate_body()
    body["control"][0]["SECRET_FIELD_XYZ"] = "SECRET-VALUE-XYZ"

    response = client.post("/gate", json=body)

    assert response.status_code == 422
    assert "SECRET_FIELD_XYZ" not in response.text
    assert "SECRET-VALUE-XYZ" not in response.text


def test_gate_rejects_bad_rfs_type_without_echoing_value(client):
    body = _gate_body()
    body["treatment"][3]["rfs"] = "SECRET-RFS-XYZ"

    response = client.post("/gate", json=body)

    assert response.status_code == 422
    assert "SECRET-RFS-XYZ" not in response.text


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity", "11", "-1"])
def test_gate_rejects_non_finite_or_out_of_range_rfs(client, bad):
    body = _gate_body(n_per_cluster=1)
    body["control"][0]["rfs"] = "__BAD__"
    text = json.dumps(body).replace('"__BAD__"', bad)  # a bare JSON literal, as a client could send

    response = client.post("/gate", content=text, headers={"content-type": "application/json"})

    assert response.status_code == 422


@pytest.mark.parametrize("seed", [-1, 2**32, "abc", 1.5])
def test_gate_rejects_invalid_seed(client, seed):
    response = client.post("/gate", json=_gate_body(seed=seed))

    assert response.status_code == 422


def test_gate_value_error_is_generic_and_logged_server_side(client, caplog):
    body = _gate_body()
    body["treatment"][0]["scenario_id"] = "SECRET-SCENARIO-ID-123"

    with caplog.at_level(logging.ERROR, logger="e2egate.api"):
        response = client.post("/gate", json=body)

    assert response.status_code == 400
    assert response.json()["data"] is None
    assert "SECRET-SCENARIO-ID-123" not in response.text
    assert any(r.exc_text and "SECRET-SCENARIO-ID-123" in r.exc_text for r in caplog.records)


def test_gate_unexpected_error_returns_generic_500(monkeypatch, caplog):
    config = dataclasses.replace(load_gate_config(GATE_YAML), bootstrap_resamples=50)
    local = TestClient(create_app(config), raise_server_exceptions=False)

    def boom(*args, **kwargs):
        raise RuntimeError("SECRET-INTERNAL-DETAIL")

    monkeypatch.setattr(routes.decisions, "run_gate", boom)

    with caplog.at_level(logging.ERROR, logger="e2egate.api"):
        response = local.post("/gate", json=_gate_body())

    assert response.status_code == 500
    assert "SECRET-INTERNAL-DETAIL" not in response.text
    assert response.json()["data"] is None


def test_gate_rejects_oversized_body_by_content_length(client):
    response = client.post("/gate", content=b" " * 1_100_000, headers={"content-type": "application/json"})

    assert response.status_code == 413
    assert response.json()["data"] is None


# --- create_app configuration -------------------------------------------------------------------


def test_create_app_loads_default_config_when_none_given(monkeypatch):
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)

    app = create_app()

    assert app.state.gate_config == load_gate_config(GATE_YAML)


def test_create_app_reads_config_path_from_environment(monkeypatch, tmp_path):
    custom = tmp_path / "gate.yaml"
    custom.write_text(GATE_YAML.read_text(encoding="ascii").replace("alpha: 0.05", "alpha: 0.01", 1), encoding="ascii")
    monkeypatch.setenv(CONFIG_ENV_VAR, str(custom))

    app = create_app()

    assert app.state.gate_config.alpha == 0.01


def test_create_app_fails_fast_with_clear_message_when_config_missing(monkeypatch, tmp_path):
    monkeypatch.setenv(CONFIG_ENV_VAR, str(tmp_path / "nope.yaml"))

    with pytest.raises(RuntimeError, match=CONFIG_ENV_VAR):
        create_app()


def test_openapi_documents_corrected_alpha_and_row_cap(client):
    spec = client.get("/openapi.json").json()

    params = {p["name"]: p for p in spec["paths"]["/power"]["get"]["parameters"]}
    assert "Bonferroni" in params["alpha_corrected"]["description"]
    assert "gate" in spec["paths"]["/gate"]["post"]["description"].lower()


# --- review follow-up: concurrency guard, body cap, error envelopes -------------------------------


def test_gate_returns_503_when_all_slots_are_busy(client, monkeypatch):
    slots = threading.BoundedSemaphore(1)
    slots.acquire()
    monkeypatch.setattr(routes, "_gate_slots", slots)

    response = client.post("/gate", json=_gate_body())

    assert response.status_code == 503
    assert response.json()["data"] is None
    assert response.json()["error"] == routes.BUSY_ERROR_TEXT
    assert response.headers["retry-after"]


def test_gate_releases_its_slot_after_success_and_after_error(client, monkeypatch):
    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(routes, "_gate_slots", slots)
    bad = _gate_body()
    bad["treatment"][0]["scenario_id"] = "other"

    assert client.post("/gate", json=_gate_body()).status_code == 200
    assert client.post("/gate", json=bad).status_code == 400
    assert client.post("/gate", json=_gate_body()).status_code == 200

    assert slots.acquire(blocking=False)


@pytest.mark.parametrize(("raw", "expected"), [(None, 2), ("5", 5), ("0", 2), ("-1", 2), ("abc", 2), ("", 2)])
def test_concurrency_limit_reads_environment_with_safe_default(raw, expected):
    environ = {} if raw is None else {routes.CONCURRENCY_ENV_VAR: raw}

    assert routes.concurrency_limit(environ) == expected


def test_chunked_body_over_the_cap_is_rejected_without_content_length(client):
    def chunks():
        for _ in range(40):
            yield b" " * 50_000  # 2 MB, sent chunked

    response = client.post("/gate", content=chunks(), headers={"content-type": "application/json"})

    assert response.status_code == 413
    assert response.json() == {"data": None, "error": "Request body too large."}


def test_chunked_body_under_the_cap_is_served(client):
    raw = json.dumps(_gate_body()).encode("ascii")

    def chunks():
        for i in range(0, len(raw), 4096):
            yield raw[i : i + 4096]

    response = client.post("/gate", content=chunks(), headers={"content-type": "application/json"})

    assert response.status_code == 200


def test_deeply_nested_json_returns_generic_400(client):
    response = client.post("/gate", content=b"[" * 500_000, headers={"content-type": "application/json"})

    assert response.status_code == 400
    assert response.json()["data"] is None
    assert isinstance(response.json()["error"], str)


def test_unknown_path_returns_envelope_404(client):
    response = client.get("/nope/SECRET-PATH")

    assert response.status_code == 404
    assert response.json() == {"data": None, "error": "Not Found"}


def test_wrong_method_returns_envelope_405_with_allow_header(client):
    response = client.get("/gate")

    assert response.status_code == 405
    assert response.json() == {"data": None, "error": "Method Not Allowed"}
    assert "POST" in response.headers["allow"]


def test_openapi_declares_error_responses(client):
    paths = client.get("/openapi.json").json()["paths"]

    assert {"400", "413", "422", "500", "503"} <= set(paths["/gate"]["post"]["responses"])
    assert {"422", "500"} <= set(paths["/power"]["get"]["responses"])
    assert "envelope" in paths["/health"]["get"]["description"].lower()


def test_openapi_lists_verdict_and_recommendation_values(client):
    schemas = client.get("/openapi.json").json()["components"]["schemas"]

    assert set(schemas["GateData"]["properties"]["ship_recommendation"]["enum"]) == {"SHIP", "HOLD", "NO-SHIP"}
    assert set(schemas["GroupResult"]["properties"]["verdict"]["enum"]) == {
        "PASS",
        "FAIL",
        "INCONCLUSIVE",
        "NO-TEST",
    }


def test_group_result_schema_matches_the_gate_table_columns(client):
    config = dataclasses.replace(load_gate_config(GATE_YAML), bootstrap_resamples=50, permutation_mc_draws=50)
    frame = pd.DataFrame(_rows(6), columns=list(scoring.SCORED_COLUMNS))

    table = decisions.run_gate(frame, frame, config).table

    fixed = [c for c in table.columns if not c.startswith("verdict_delta_")]
    assert fixed == [f for f in GroupResult.model_fields if f != "sensitivity"]
    assert any(c.startswith("verdict_delta_") for c in table.columns)


def test_power_with_zero_sigma_needs_one_scenario(client):
    response = client.get("/power", params={**POWER_PARAMS, "sigma": 0})

    data = response.json()["data"]
    assert response.status_code == 200
    assert data["n_star"] == 1.0
    assert data["mde_at_n"] == 0.0
    assert data["achievable"] is True


def test_gate_rejects_mismatched_scenario_sets(client):
    body = _gate_body()
    body["treatment"] = body["treatment"][:-1]

    response = client.post("/gate", json=body)

    assert response.status_code == 400
    assert response.json()["error"] == routes.GATE_ERROR_TEXT


def test_gate_rejects_clusters_that_disagree_between_sides(client):
    body = _gate_body()
    body["treatment"][0]["cluster"] = "Others" if body["control"][0]["cluster"] != "Others" else "Spotlight"

    response = client.post("/gate", json=body)

    assert response.status_code == 400


def test_docs_can_be_disabled_by_environment(monkeypatch):
    config = load_gate_config(GATE_YAML)
    monkeypatch.setenv("E2E_GATE_DOCS", "0")
    off = TestClient(create_app(config))
    monkeypatch.delenv("E2E_GATE_DOCS")
    on = TestClient(create_app(config))

    assert off.get("/docs").status_code == 404
    assert off.get("/openapi.json").status_code == 404
    assert on.get("/docs").status_code == 200


def test_recursion_error_inside_the_app_is_a_generic_400(monkeypatch):
    local = TestClient(create_app(load_gate_config(GATE_YAML)), raise_server_exceptions=False)

    def too_deep(*args, **kwargs):
        raise RecursionError("SECRET-DEPTH")

    monkeypatch.setattr(routes.decisions, "run_gate", too_deep)

    response = local.post("/gate", json=_gate_body())

    assert response.status_code == 400
    assert "SECRET-DEPTH" not in response.text
