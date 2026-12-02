# SYNTHETIC DATA: A/A placebo report: demo_champion (control) vs demo_champion_rep (treatment)

> **SYNTHETIC DATA - NOT WAYMO. This report was generated from a synthetic fixture cache and simulated model variants (scripts/run_demo.py). Its verdicts demonstrate the gate's mechanics and say nothing about any real driving model.**

Control (champion): `demo_champion`. Treatment (candidate): `demo_champion_rep`. Non-inferiority margin (delta): 0.25 RFS points.

## Verdict

# HOLD

Not yet safe to ship: blocked by Construction, Pedestrians, Cyclists, Cut-ins (Overall and/or a safety-critical bucket did not clear PASS). Held back by the sample-size floor, not by the data disagreeing: Pedestrians, Cyclists, Cut-ins cleared the margin but have too few scenarios to be certified PASS.

## Per-group results

| Group | n | Mean diff | CI (simultaneous) | Verdict | MDE | Annotation |
|---|---|---|---|---|---|---|
| Overall | 107 | 0.000 | [0.000, 0.000] | PASS | inf | - |
| Construction | 3 | 0.000 | NA (insufficient data) | NO-TEST | NA | insufficient data (n=3, below the minimum sample size required for a test) |
| Intersection | 8 | 0.000 | [0.000, 0.000] | INCONCLUSIVE | inf | CI clears the margin but n is below the minimum for a PASS claim |
| Pedestrians | 8 | 0.000 | [0.000, 0.000] | INCONCLUSIVE | inf | CI clears the margin but n is below the minimum for a PASS claim |
| Cyclists | 15 | 0.000 | [0.000, 0.000] | INCONCLUSIVE | inf | CI clears the margin but n is below the minimum for a PASS claim |
| Multi-Lane Maneuvers | 8 | 0.000 | [0.000, 0.000] | INCONCLUSIVE | inf | CI clears the margin but n is below the minimum for a PASS claim |
| Single-Lane Maneuvers | 8 | 0.000 | [0.000, 0.000] | INCONCLUSIVE | inf | CI clears the margin but n is below the minimum for a PASS claim |
| Cut-ins | 8 | 0.000 | [0.000, 0.000] | INCONCLUSIVE | inf | CI clears the margin but n is below the minimum for a PASS claim |
| Foreign Object Debris | 25 | 0.000 | [0.000, 0.000] | INCONCLUSIVE | inf | CI clears the margin but n is below the minimum for a PASS claim |
| Special Vehicles | 8 | 0.000 | [0.000, 0.000] | INCONCLUSIVE | inf | CI clears the margin but n is below the minimum for a PASS claim |
| Spotlight | 8 | 0.000 | [0.000, 0.000] | INCONCLUSIVE | inf | CI clears the margin but n is below the minimum for a PASS claim |
| Others | 8 | 0.000 | [0.000, 0.000] | INCONCLUSIVE | inf | CI clears the margin but n is below the minimum for a PASS claim |

## Forest plot

![Forest plot: per-group treatment effect](forest_plot.png)

Each line spans a group's simultaneous confidence interval for the mean paired RFS difference (candidate minus champion); the dot is the point estimate. The dashed line at 0 marks no effect; the dotted line at -0.25 marks the non-inferiority margin. NO-TEST groups show an x marker instead of an interval, since no test was run.

## Score distribution shift

![Overall RFS distribution and spread, champion vs candidate](score_distribution.png)

Overall (all scenarios) RFS distribution for both models: a histogram of the raw scores and a boxplot of their spread, side by side.

## A/A placebo

An A/A placebo run compares the champion model against a second copy of itself (same weights, a different run-level seed) instead of a real candidate. Because both arms are the same model, the true effect is zero by construction in every group; this section checks that the gate's own machinery reports that honestly, rather than manufacturing a false regression out of noise.

- Largest observed absolute mean difference across tested groups: 0.000 RFS points.
- Widest confidence interval across tested groups: 0.000 RFS points.
- Verdict counts: INCONCLUSIVE=10, PASS=1, NO-TEST=1
- Any FAIL verdicts: none, as expected.

## Regression adjustment

The verdict above always comes from the primary (unadjusted) confidence interval. The regression-adjusted estimate (PLAN.md Section 6.3: initial ego speed and routing command as pre-treatment covariates) is a robustness check reported alongside it, never blended into the verdict. Because the covariates are centered within each group, the adjusted point estimate is always identical to the plain mean difference above by construction; the only new information here is how much of the within-group variance the covariates explain.

| Group | Variance explained | Note |
|---|---|---|
| Overall | 0.0% | - |
| Intersection | 0.0% | - |
| Pedestrians | 0.0% | - |
| Cyclists | 0.0% | - |
| Multi-Lane Maneuvers | 0.0% | - |
| Single-Lane Maneuvers | 0.0% | - |
| Cut-ins | 0.0% | - |
| Foreign Object Debris | 0.0% | - |
| Special Vehicles | 0.0% | - |
| Spotlight | 0.0% | - |
| Others | 0.0% | - |

## Failure-mode table

A `failure_flag=True` row means the model's raw output could not be parsed into a trajectory at all; it is still scored (at the RFS floor), never dropped. Differential failure rates between control and treatment are themselves a finding, not just an implementation detail.

| Model | n scenarios | n parse failures | Failure rate |
|---|---|---|---|
| demo_champion | 107 | 0 | 0.0% |
| demo_champion_rep | 107 | 0 | 0.0% |

## Delta-sensitivity

How each group's verdict would change if the non-inferiority margin were tightened or loosened, holding the confidence interval fixed.

| Group | delta=0.10 | delta=0.25 | delta=0.50 |
|---|---|---|---|
| Overall | PASS | PASS | PASS |
| Construction | NO-TEST | NO-TEST | NO-TEST |
| Intersection | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| Pedestrians | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| Cyclists | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| Multi-Lane Maneuvers | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| Single-Lane Maneuvers | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| Cut-ins | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| Foreign Object Debris | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| Special Vehicles | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| Spotlight | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| Others | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |

## Power caveats

Every tested group's confidence interval is only as fine-grained as its sample size allows. The minimum detectable effect (MDE) below is the smallest true regression this test could reliably catch (80% power) at that group's actual sample size, computed from a standard power formula; a group whose MDE is much larger than the non-inferiority margin (delta=0.25) cannot rule a real regression in or out with confidence yet, even where its current verdict reads PASS. The 'nonzero differences' column shows how many of the group's paired differences are not exactly tied at zero; a group with very few can be structurally unable to reject at any effect size, which the MDE alone would otherwise read as merely 'large'. That flag describes the sign-flip permutation diagnostic, not the verdict: the verdict comes from the confidence interval, so it is not a statement that the verdict cannot be FAIL.

| Group | n | Nonzero differences | MDE | Structurally underpowered |
|---|---|---|---|---|
| Overall | 107 | 0 | inf | YES |
| Intersection | 8 | 0 | inf | YES |
| Pedestrians | 8 | 0 | inf | YES |
| Cyclists | 15 | 0 | inf | YES |
| Multi-Lane Maneuvers | 8 | 0 | inf | YES |
| Single-Lane Maneuvers | 8 | 0 | inf | YES |
| Cut-ins | 8 | 0 | inf | YES |
| Foreign Object Debris | 25 | 0 | inf | YES |
| Special Vehicles | 8 | 0 | inf | YES |
| Spotlight | 8 | 0 | inf | YES |
| Others | 8 | 0 | inf | YES |

## What would change this verdict

- **Overall** would need roughly 1 scenarios of this type to reliably detect a 0.25-point regression; only 107 are available in this run.
- **Intersection** would need roughly 1 scenarios of this type to reliably detect a 0.25-point regression; only 8 are available in this run.
- **Pedestrians** would need roughly 1 scenarios of this type to reliably detect a 0.25-point regression; only 8 are available in this run.
- **Cyclists** would need roughly 1 scenarios of this type to reliably detect a 0.25-point regression; only 15 are available in this run.
- **Multi-Lane Maneuvers** would need roughly 1 scenarios of this type to reliably detect a 0.25-point regression; only 8 are available in this run.
- **Single-Lane Maneuvers** would need roughly 1 scenarios of this type to reliably detect a 0.25-point regression; only 8 are available in this run.
- **Cut-ins** would need roughly 1 scenarios of this type to reliably detect a 0.25-point regression; only 8 are available in this run.
- **Foreign Object Debris** would need roughly 1 scenarios of this type to reliably detect a 0.25-point regression; only 25 are available in this run.
- **Special Vehicles** would need roughly 1 scenarios of this type to reliably detect a 0.25-point regression; only 8 are available in this run.
- **Spotlight** would need roughly 1 scenarios of this type to reliably detect a 0.25-point regression; only 8 are available in this run.
- **Others** would need roughly 1 scenarios of this type to reliably detect a 0.25-point regression; only 8 are available in this run.

