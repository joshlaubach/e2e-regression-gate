"""The ship decision for the results notebook, computed with the project's gate.

``run_champion_vs_candidate`` makes the same call as ``scripts/run_gate.py``
(``rng_seed`` 0), so the notebook's recommendation and per-group verdicts
equal that script's ``ship_recommendation:`` line and verdict column. ``explain_decision``
turns the gate result into the reasons behind the recommendation; nothing in it is typed
in, every sentence is built from the table and the failure counts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from e2egate.data import disclosure
from e2egate.eval import buckets
from e2egate.gate import decisions
from e2egate.gate.config import GateConfig

GATE_RNG_SEED = 0  # scripts/run_gate.py --rng-seed default
RELIABILITY_SHARE = 0.5  # both-parsed difference under this share of the overall one: mostly reliability


def run_champion_vs_candidate(
    champion: pd.DataFrame, candidate: pd.DataFrame, gate_cfg: GateConfig
) -> decisions.GateResult:
    """Run the gate exactly as ``scripts/run_gate.py`` does (control = champion, treatment = candidate)."""
    return decisions.run_gate(champion, candidate, gate_cfg, rng_seed=GATE_RNG_SEED)


@dataclass(frozen=True)
class Decision:
    """The recommendation, the groups blocking it and one sentence per reason."""

    recommendation: str
    blocking_groups: tuple[str, ...]
    reasons: tuple[str, ...]


def _group_reason(row: pd.Series, gate_cfg: GateConfig) -> str:
    group, verdict = row["group"], row["verdict"]
    n = disclosure.count_text(int(row["n"]))
    if verdict == decisions.FAIL:
        return f"{group} is FAIL: its whole interval ({row['ci_lo']:+.2f} to {row['ci_hi']:+.2f}) is worse than the margin."
    if verdict == decisions.NO_TEST:
        return f"{group} cannot be tested: n = {n} is under the minimum of {gate_cfg.n_min}."
    interval = f"its interval ({row['ci_lo']:+.2f} to {row['ci_hi']:+.2f})"
    floor = f"n = {n} is under the PASS floor of {gate_cfg.n_pass_min}"
    if row.get("annotation") == decisions.ANNOTATION_PASS_N_TOO_SMALL:
        return f"{group} is {verdict}: {interval} clears the margin, but {floor}."
    if row["n"] < gate_cfg.n_pass_min:
        return f"{group} is {verdict}: {interval} does not clear the margin, and {floor} in any case."
    return f"{group} is {verdict}: {interval} does not clear the margin."


def _reliability_reason(
    champion: pd.DataFrame, candidate: pd.DataFrame, transition: decisions.FailureTransition
) -> str:
    champ_share = disclosure.mask_share_text(champion["failure_flag"].astype(bool).to_numpy())
    cand_share = disclosure.mask_share_text(candidate["failure_flag"].astype(bool).to_numpy())
    overall, both = transition.overall_mean_d, transition.mean_d_both_parsed
    split = (
        f"The candidate failed to parse on {cand_share} of scenarios against {champ_share} for the champion "
        f"(only the candidate failed on {disclosure.count_text(transition.treatment_only_failed)}, only the champion "
        f"on {disclosure.count_text(transition.control_only_failed)}; exact sign test p = {transition.binom_p:.2g}). "
        f"The paired difference is {overall:+.3f} RFS overall and {both:+.3f} on the "
        f"{transition.both_parsed} scenarios both parsed"
    )
    mostly = overall < 0 and abs(both) < RELIABILITY_SHARE * abs(overall)
    if not mostly:
        return split + "."
    return split + (
        ": most of the regression comes from scenarios where only one model's answer could be parsed. The "
        "both-parsed difference is descriptive only: which scenarios both models parse depends on the models, "
        "so it is not an unbiased measure of driving quality."
    )


def explain_decision(
    result: decisions.GateResult,
    gate_cfg: GateConfig,
    champion: pd.DataFrame,
    candidate: pd.DataFrame,
) -> Decision:
    """Reasons behind ``result.ship_recommendation``, built from the gate table and parse failures."""
    by_group = result.table.set_index("group", drop=False)
    reasons = [_group_reason(by_group.loc[g], gate_cfg) for g in result.blocking_groups]
    clean = [
        g for g in buckets.GROUPS if g not in result.blocking_groups and by_group.loc[g, "verdict"] == decisions.PASS
    ]
    if clean:
        reasons.append(f"Clean PASS: {', '.join(clean)}.")
    transition = decisions.failure_transition_summary(champion, candidate)
    if np.isfinite(transition.overall_mean_d):
        reasons.append(_reliability_reason(champion, candidate, transition))
    return Decision(result.ship_recommendation, tuple(result.blocking_groups), tuple(reasons))
