"""A small synthetic gate run that shows every verdict, for the results notebook.

The real data cannot show a PASS (its safety-critical buckets are too small), so the
notebook illustrates the four verdicts on a purpose-built synthetic pair of models:
the candidate equals the champion except in one bucket, where it is much worse.
Everything here is synthetic and must be labelled ``[SYNTHETIC]`` wherever shown;
it is never mixed with real rows.
"""

from __future__ import annotations

import dataclasses
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from e2egate.data import cache, synthetic
from e2egate.eval import scoring
from e2egate.gate import decisions
from e2egate.gate.config import GateConfig
from e2egate.models import schema
from e2egate.results import loading
from e2egate.results.config import ResultsConfig

# Scenarios per bucket: large buckets reach PASS, two small ones stay INCONCLUSIVE,
# and Spotlight is empty (NO-TEST), as in the real validation split.
ILLUSTRATION_COUNTS = {
    "Intersection": 70,
    "Foreign Object Debris": 70,
    "Cyclists": 20,
    "Pedestrians": 70,
    "Multi-Lane Maneuvers": 70,
    "Single-Lane Maneuvers": 70,
    "Special Vehicles": 70,
    "Others": 70,
    "Cut-ins": 8,
    "Construction": 70,
    "Spotlight": 0,
}
DEGRADED_BUCKET = "Pedestrians"
CHAMPION_SEED, CANDIDATE_SEED = 1, 3
WOBBLE_M, DEGRADED_WOBBLE_M = 0.15, 2.0  # noise std in metres
GATE_RESAMPLES = 2000  # fewer than the real gate, to keep the notebook quick
GATE_RNG_SEED = 0


@dataclass(frozen=True)
class Illustration:
    """Synthetic champion/candidate scores and the gate's answer on them."""

    champion: pd.DataFrame
    candidate: pd.DataFrame
    gate_cfg: GateConfig
    result: decisions.GateResult


def build_illustration(cfg: ResultsConfig, gate_cfg: GateConfig, scratch: Path | None = None) -> Illustration:
    """Generate the synthetic pair, score it and run the gate. Deterministic given ``cfg.seed``."""
    root = Path(scratch) if scratch is not None else Path(tempfile.mkdtemp(prefix="e2egate_illustration_"))
    cache_root = root / "cache"
    index = synthetic.generate_synthetic_cache(cache_root, seed=cfg.seed, counts=ILLUSTRATION_COUNTS)
    records = [cache.read_scenario(cache_root, sid) for sid in index["scenario_id"]]
    scored = {}
    for name, seed, worse in (
        ("illustration_champion", CHAMPION_SEED, ()),
        ("illustration_candidate", CANDIDATE_SEED, (DEGRADED_BUCKET,)),
    ):
        rows = loading.noisy_rows(records, name, seed, WOBBLE_M, 0.0, worse, DEGRADED_WOBBLE_M)
        path = root / f"{name}.parquet"
        schema.write_predictions(path, rows)
        scored[name] = scoring.rows_to_dataframe(scoring.score_predictions(cache_root, path))
    quick = dataclasses.replace(gate_cfg, bootstrap_resamples=GATE_RESAMPLES, permutation_mc_draws=GATE_RESAMPLES)
    champion, candidate = scored["illustration_champion"], scored["illustration_candidate"]
    result = decisions.run_gate(champion, candidate, quick, rng_seed=GATE_RNG_SEED)
    return Illustration(champion, candidate, quick, result)
