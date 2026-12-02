"""Opening the cache and loading scored predictions for the results notebook.

Ported from cells 2 and 4 of the original notebook, behaviour unchanged. The
synthetic cache here is built WITHOUT the audit's JPEG replacement, so this does
not reuse ``e2egate.audit.loading.open_session`` (a deliberate small duplication).
"""

from __future__ import annotations

import dataclasses
import logging
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from e2egate.data import cache, synthetic
from e2egate.eval import scoring
from e2egate.models import kinematic, schema
from e2egate.results.config import ResultsConfig

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ResultsSession:
    """Which cache the results are looking at.

    Attributes:
        repo_root: repository root; relative config paths resolve against it.
        cache_root: directory holding index.parquet and scenarios/.
        real: True for the real cache, False for the synthetic stand-in.
        index: one row per scenario (index.parquet columns).
        scratch: temporary directory for this run.
    """

    repo_root: Path
    cache_root: Path
    real: bool
    index: pd.DataFrame
    scratch: Path


def open_session(cfg: ResultsConfig, repo_root: Path, environ: Mapping[str, str] | None = None) -> ResultsSession:
    """Open the real cache if present, otherwise build the synthetic stand-in.

    Environment: ``E2E_CACHE_ROOT`` overrides the cache location;
    ``E2E_EDA_FORCE_SYNTHETIC=1`` forces the synthetic stand-in.
    """
    env = os.environ if environ is None else environ
    real_cache = Path(env.get("E2E_CACHE_ROOT", repo_root / cfg.paths.cache_dir))
    force_synthetic = env.get("E2E_EDA_FORCE_SYNTHETIC") == "1"
    real = (not force_synthetic) and cache.index_path(real_cache).is_file()
    scratch = Path(tempfile.mkdtemp(prefix="e2egate_eda_"))
    if real:
        cache_root = real_cache
        index = cache.read_index(cache_root)
        log.info("opened the real cache with %d scenarios", len(index))
    else:
        cache_root = scratch / "cache"
        index = synthetic.generate_synthetic_cache(cache_root, seed=cfg.seed, counts=cfg.synthetic_counts)
        log.info("no real cache found (or forced): using %d synthetic scenarios", len(index))
    return ResultsSession(repo_root, cache_root, real, index, scratch)


def noisy_rows(
    records: Sequence[cache.ScenarioRecord],
    model_id: str,
    seed: int,
    wobble: float,
    fail_rate: float,
    worse_clusters: Sequence[str] = (),
    worse_wobble: float = 0.0,
    inference_ms: float = 1.0,
    failure_text: str = "<no usable answer>",
) -> list[schema.PredictionRow]:
    """Predictions that are the logged future plus Gaussian noise (std ``wobble``, metres).

    Scenarios in ``worse_clusters`` use ``worse_wobble`` instead; a share
    ``fail_rate`` of scenarios get a failure row (no parseable answer).
    """
    rng = np.random.default_rng(seed)
    config_hash = schema.model_config_hash({"model_id": model_id, "seed": seed})
    rows: list[schema.PredictionRow] = []
    for rec in records:
        sigma = worse_wobble if rec.cluster in worse_clusters else wobble
        if rng.random() < fail_rate:
            rows.append(
                schema.failure_row(
                    scenario_id=rec.scenario_id,
                    model_id=model_id,
                    model_config_hash_=config_hash,
                    seed=seed,
                    inference_ms=inference_ms,
                    raw_text=failure_text,
                )
            )
            continue
        waypoints = tuple(
            cache.Waypoint(w.t_offset_s, w.x + rng.normal(0, sigma), w.y + rng.normal(0, sigma), w.z)
            for w in rec.gt_trajectory.waypoints
        )
        rows.append(
            schema.PredictionRow(
                scenario_id=rec.scenario_id,
                model_id=model_id,
                model_config_hash=config_hash,
                seed=seed,
                waypoints=waypoints,
                inference_ms=inference_ms,
                failure_flag=False,
                raw_text="",
            )
        )
    return rows


def _noisy_for(cfg: ResultsConfig, records: Sequence[cache.ScenarioRecord], role: str) -> list[schema.PredictionRow]:
    model = cfg.synthetic_models[role]
    return noisy_rows(
        records,
        cfg.roles[role].synthetic_model_id,
        model.seed,
        model.wobble_m,
        model.fail_rate,
        model.worse_clusters,
        model.worse_wobble_m,
        cfg.synthetic_inference_ms,
        cfg.synthetic_failure_text,
    )


def _score_synthetic(cfg: ResultsConfig, session: ResultsSession) -> dict[str, pd.DataFrame]:
    pred_dir = session.scratch / "predictions"
    pred_dir.mkdir()
    ids = cfg.model_ids(real=False)
    records = [cache.read_scenario(session.cache_root, sid) for sid in session.index["scenario_id"]]
    schema.write_predictions(pred_dir / f"{ids['kinematic']}.parquet", kinematic.predict_all(records))
    champion_rows = _noisy_for(cfg, records, "champion")
    schema.write_predictions(pred_dir / f"{ids['champion']}.parquet", champion_rows)
    # Greedy decoding makes the real A/A replicate bit-identical to the champion;
    # the synthetic one is too, on purpose.
    schema.write_predictions(
        pred_dir / f"{ids['replicate']}.parquet",
        [dataclasses.replace(r, model_id=ids["replicate"], seed=cfg.synthetic_replicate_seed) for r in champion_rows],
    )
    schema.write_predictions(pred_dir / f"{ids['candidate']}.parquet", _noisy_for(cfg, records, "candidate"))
    return {
        role: scoring.rows_to_dataframe(scoring.score_predictions(session.cache_root, pred_dir / f"{model_id}.parquet"))
        for role, model_id in ids.items()
    }


def _load_real(cfg: ResultsConfig, session: ResultsSession) -> dict[str, pd.DataFrame]:
    scored: dict[str, pd.DataFrame] = {}
    for role, model_id in cfg.model_ids(real=True).items():
        scores_path = session.repo_root / cfg.paths.scores_dir / f"{model_id}.parquet"
        pred_path = session.repo_root / cfg.paths.predictions_dir / f"{model_id}.parquet"
        if scores_path.is_file():
            scored[role] = scoring.read_scored(scores_path)
        elif pred_path.is_file():
            scored[role] = scoring.rows_to_dataframe(scoring.score_predictions(session.cache_root, pred_path))
        else:
            log.warning("no scores or predictions for role %r (model %s); it is skipped", role, model_id)
    return scored


def load_scored(cfg: ResultsConfig, session: ResultsSession) -> dict[str, pd.DataFrame]:
    """Scored predictions per role (kinematic, champion, replicate, candidate).

    Real runs read ``scores_dir`` (or score ``predictions_dir``) and skip roles with
    neither; synthetic runs build all four. Raises ValueError on duplicate scenario ids.
    """
    scored = _load_real(cfg, session) if session.real else _score_synthetic(cfg, session)
    for role, frame in scored.items():
        if not frame["scenario_id"].is_unique:
            raise ValueError(f"duplicate scenario ids in {role}")
    return scored
