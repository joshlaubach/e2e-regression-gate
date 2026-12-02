"""Results configuration: typed access to configs/results.yaml.

Unknown or missing keys raise, so a typo in the YAML fails loudly instead of
silently falling back to a default.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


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

    def model_ids(self, real: bool) -> dict[str, str]:
        """Role -> model id for a real or synthetic run, in role order."""
        return {r: (c.real_model_id if real else c.synthetic_model_id) for r, c in self.roles.items()}


def _section(raw: dict[str, Any], key: str) -> Any:
    if key not in raw:
        raise ValueError(f"results config is missing section {key!r}")
    return raw[key]


def _synthetic_model(raw: dict[str, Any]) -> SyntheticModelConfig:
    fields = dict(raw)
    fields["worse_clusters"] = tuple(fields["worse_clusters"])
    return SyntheticModelConfig(**fields)


def load_results_config(path: Path | str) -> ResultsConfig:
    """Read and validate configs/results.yaml.

    Raises:
        FileNotFoundError: the file does not exist.
        ValueError: a section is missing.
        TypeError: a section has a missing or unexpected key.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    palette = dict(_section(raw, "palette"))
    palette["seq_blue"] = tuple(palette["seq_blue"])
    return ResultsConfig(
        seed=int(_section(raw, "seed")),
        paths=PathsConfig(**_section(raw, "paths")),
        synthetic_counts={str(k): int(v) for k, v in _section(raw, "synthetic_counts").items()},
        roles={str(k): RoleConfig(**v) for k, v in _section(raw, "roles").items()},
        synthetic_models={str(k): _synthetic_model(v) for k, v in _section(raw, "synthetic_models").items()},
        synthetic_replicate_seed=int(_section(raw, "synthetic_replicate_seed")),
        synthetic_inference_ms=float(_section(raw, "synthetic_inference_ms")),
        synthetic_failure_text=str(_section(raw, "synthetic_failure_text")),
        palette=PaletteConfig(**palette),
        plots=PlotsConfig(**_section(raw, "plots")),
    )
