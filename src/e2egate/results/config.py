"""Results configuration: typed access to configs/results.yaml.

Unknown or missing keys raise, so a typo in the YAML fails loudly instead of
silently falling back to a default.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from e2egate.data import taxonomy

REQUIRED_SYNTHETIC_ROLES = ("champion", "candidate")  # the roles built from noisy_rows


@dataclass(frozen=True)
class PathsConfig:
    """Repository-relative locations."""

    cache_dir: str
    scores_dir: str
    predictions_dir: str
    figures_dir: str


@dataclass(frozen=True)
class RoleConfig:
    """One model role: how it is drawn and which model id fills it."""

    label: str
    color: str
    linestyle: str
    real_model_id: str
    synthetic_model_id: str


@dataclass(frozen=True)
class SyntheticModelConfig:
    """A synthetic noisy model (noise in metres, fail_rate a share in [0, 1])."""

    seed: int
    wobble_m: float
    fail_rate: float
    worse_clusters: tuple[str, ...]
    worse_wobble_m: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.fail_rate <= 1.0:
            raise ValueError(f"fail_rate must be in [0, 1], got {self.fail_rate}")
        if self.wobble_m < 0 or self.worse_wobble_m < 0:
            raise ValueError("wobble_m and worse_wobble_m must be >= 0")


@dataclass(frozen=True)
class PaletteConfig:
    """Colours (hex strings)."""

    ink: str
    ink2: str
    grid: str
    axis: str
    box_face: str
    seq_blue: tuple[str, ...]


@dataclass(frozen=True)
class PlotsConfig:
    """Figure resolution (dots per inch)."""

    screen_dpi: int
    save_dpi: int

    def __post_init__(self) -> None:
        if self.screen_dpi <= 0 or self.save_dpi <= 0:
            raise ValueError("dpi values must be > 0")


@dataclass(frozen=True)
class ResultsConfig:
    """Everything the results notebook reads from configs/results.yaml."""

    seed: int
    paths: PathsConfig
    synthetic_counts: dict[str, int]
    roles: dict[str, RoleConfig]
    synthetic_models: dict[str, SyntheticModelConfig]
    synthetic_replicate_seed: int
    synthetic_inference_ms: float
    synthetic_failure_text: str
    palette: PaletteConfig
    plots: PlotsConfig

    def __post_init__(self) -> None:
        if not self.roles:
            raise ValueError("results config needs at least one entry in roles")
        missing = [r for r in REQUIRED_SYNTHETIC_ROLES if r not in self.synthetic_models]
        if missing:
            raise ValueError(f"synthetic_models must cover {list(REQUIRED_SYNTHETIC_ROLES)}; missing {missing}")

    def model_ids(self, real: bool) -> dict[str, str]:
        """Role -> model id for a real or synthetic run, in role order."""
        return {r: (c.real_model_id if real else c.synthetic_model_id) for r, c in self.roles.items()}


_TOP_LEVEL_KEYS = frozenset(
    {
        "seed",
        "paths",
        "synthetic_counts",
        "roles",
        "synthetic_models",
        "synthetic_replicate_seed",
        "synthetic_inference_ms",
        "synthetic_failure_text",
        "palette",
        "plots",
    }
)


def _section(raw: dict[str, Any], key: str) -> Any:
    if key not in raw:
        raise ValueError(f"results config is missing section {key!r}")
    return raw[key]


def _build(cls: type, raw: Any, where: str) -> Any:
    """Build a dataclass from a mapping; a missing or unknown key is a TypeError naming it."""
    if not isinstance(raw, dict):
        raise TypeError(f"{where} must be a mapping, got {type(raw).__name__}")
    names = {f.name for f in fields(cls)}
    unknown, missing = sorted(set(raw) - names), sorted(names - set(raw))
    if unknown or missing:
        raise TypeError(f"{where}: unknown keys {unknown}, missing keys {missing}")
    return cls(**raw)


def load_results_config(path: Path | str) -> ResultsConfig:
    """Read and validate configs/results.yaml.

    Raises:
        FileNotFoundError: the file does not exist.
        ValueError: the file is not a mapping, a section is missing or unknown,
            or a value is out of range.
        TypeError: a section has a missing or unexpected key.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("results config must be a YAML mapping at the top level")
    unknown = sorted(set(raw) - _TOP_LEVEL_KEYS)
    if unknown:
        raise ValueError(f"results config has unknown sections {unknown}")
    palette = dict(_section(raw, "palette"))
    if "seq_blue" in palette:
        if not isinstance(palette["seq_blue"], list):
            raise ValueError("palette.seq_blue must be a list of colours")
        palette["seq_blue"] = tuple(palette["seq_blue"])
    models = {}
    for role, spec in _section(raw, "synthetic_models").items():
        spec = dict(spec)
        if "worse_clusters" in spec:
            names = spec["worse_clusters"]
            if not isinstance(names, list) or not set(names) <= set(taxonomy.CLUSTERS):
                raise ValueError(
                    f"synthetic_models.{role}.worse_clusters must be a list of known buckets, got {names!r}"
                )
            spec["worse_clusters"] = tuple(spec["worse_clusters"])
        models[str(role)] = _build(SyntheticModelConfig, spec, f"synthetic_models.{role}")
    return ResultsConfig(
        seed=int(_section(raw, "seed")),
        paths=_build(PathsConfig, _section(raw, "paths"), "paths"),
        synthetic_counts={str(k): int(v) for k, v in _section(raw, "synthetic_counts").items()},
        roles={str(k): _build(RoleConfig, v, f"roles.{k}") for k, v in _section(raw, "roles").items()},
        synthetic_models=models,
        synthetic_replicate_seed=int(_section(raw, "synthetic_replicate_seed")),
        synthetic_inference_ms=float(_section(raw, "synthetic_inference_ms")),
        synthetic_failure_text=str(_section(raw, "synthetic_failure_text")),
        palette=_build(PaletteConfig, palette, "palette"),
        plots=_build(PlotsConfig, _section(raw, "plots"), "plots"),
    )
