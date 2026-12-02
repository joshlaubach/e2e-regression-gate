"""GateConfig: a typed mirror of configs/gate.yaml (PLAN.md Section 6.2-6.4).

Kept as a plain frozen dataclass with attribute names identical to the
yaml keys so callers never have to remember a renaming, and so a diff of
gate.yaml is a diff of this dataclass's fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class GateConfig:
    alpha: float
    delta_rfs: float
    delta_sensitivity: tuple[float, ...]
    n_min: int
    # Smallest group that may be certified PASS. Below it a group whose CI
    # clears -delta is INCONCLUSIVE instead (see decisions.decide_zone).
    n_pass_min: int
    bootstrap_resamples: int
    permutation_exact_max_n: int
    permutation_mc_draws: int
    power_target: float
    underpowered_mde_factor: float
    safety_critical_buckets: tuple[str, ...]


_REQUIRED_KEYS = (
    "alpha",
    "delta_rfs",
    "delta_sensitivity",
    "n_min",
    "n_pass_min",
    "bootstrap_resamples",
    "permutation_exact_max_n",
    "permutation_mc_draws",
    "power_target",
    "underpowered_mde_factor",
    "safety_critical_buckets",
)


def load_gate_config(path: Path) -> GateConfig:
    """Read and validate configs/gate.yaml (or an equivalent test fixture).

    Raises ValueError (naming every missing key at once) rather than a
    bare KeyError on the first one, since a config typo is easier to fix
    when the whole list of problems is visible at once.
    """
    path = Path(path)
    with path.open("r", encoding="ascii") as f:
        raw = yaml.safe_load(f)

    missing = [k for k in _REQUIRED_KEYS if k not in raw]
    if missing:
        raise ValueError(
            f"gate config at {path} is missing required key(s): {missing}"
        )

    return GateConfig(
        alpha=float(raw["alpha"]),
        delta_rfs=float(raw["delta_rfs"]),
        delta_sensitivity=tuple(float(x) for x in raw["delta_sensitivity"]),
        n_min=int(raw["n_min"]),
        n_pass_min=int(raw["n_pass_min"]),
        bootstrap_resamples=int(raw["bootstrap_resamples"]),
        permutation_exact_max_n=int(raw["permutation_exact_max_n"]),
        permutation_mc_draws=int(raw["permutation_mc_draws"]),
        power_target=float(raw["power_target"]),
        underpowered_mde_factor=float(raw["underpowered_mde_factor"]),
        safety_critical_buckets=tuple(raw["safety_critical_buckets"]),
    )
