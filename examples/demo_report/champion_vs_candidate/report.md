# SYNTHETIC DATA: Regression gate report: demo_champion (control) vs demo_candidate (treatment)

> **SYNTHETIC DATA - NOT WAYMO. This report was generated from a synthetic fixture cache and simulated model variants (scripts/run_demo.py). Its verdicts demonstrate the gate's mechanics and say nothing about any real driving model.**

Control (champion): `demo_champion`. Treatment (candidate): `demo_candidate`. Non-inferiority margin (delta): 0.25 RFS points.

## Verdict

# NO-SHIP

Blocked by an outright FAIL in: Foreign Object Debris, Overall.

## Per-group results

| Group | n | Mean diff | CI (simultaneous) | Verdict | MDE | Annotation |
|---|---|---|---|---|---|---|
| Overall | 107 | -0.745 | [-1.226, -0.294] | FAIL | 0.620 | - |
| Construction | 3 | 0.000 | NA (insufficient data) | NO-TEST | NA | insufficient data (n=3, below the minimum sample size required for a test) |
| Intersection | 8 | 0.000 | [0.000, 0.000] | INCONCLUSIVE | inf | CI clears the margin but n is below the minimum for a PASS claim |
| Pedestrians | 8 | 0.000 | [0.000, 0.000] | INCONCLUSIVE | inf | CI clears the margin but n is below the minimum for a PASS claim |
| Cyclists | 15 | -0.369 | [-1.093, 0.172] | INCONCLUSIVE | inf | - |
| Multi-Lane Maneuvers | 8 | -0.124 | [-0.496, 0.000] | INCONCLUSIVE | inf | - |
| Single-Lane Maneuvers | 8 | 0.000 | [0.000, 0.000] | INCONCLUSIVE | inf | CI clears the margin but n is below the minimum for a PASS claim |
| Cut-ins | 8 | -0.312 | [-1.250, 0.000] | INCONCLUSIVE | inf | - |
| Foreign Object Debris | 25 | -2.834 | [-4.123, -1.305] | FAIL | 1.966 | - |
| Special Vehicles | 8 | 0.000 | [0.000, 0.000] | INCONCLUSIVE | inf | CI clears the margin but n is below the minimum for a PASS claim |
| Spotlight | 8 | 0.000 | [0.000, 0.000] | INCONCLUSIVE | inf | CI clears the margin but n is below the minimum for a PASS claim |
| Others | 8 | 0.020 | [0.000, 0.081] | INCONCLUSIVE | inf | CI clears the margin but n is below the minimum for a PASS claim |

## Forest plot

![Forest plot: per-group treatment effect](forest_plot.png)

Each line spans a group's simultaneous confidence interval for the mean paired RFS difference (candidate minus champion); the dot is the point estimate. The dashed line at 0 marks no effect; the dotted line at -0.25 marks the non-inferiority margin. NO-TEST groups show an x marker instead of an interval, since no test was run.

## Score distribution shift

![Overall RFS distribution and spread, champion vs candidate](score_distribution.png)

Overall (all scenarios) RFS distribution for both models: a histogram of the raw scores and a boxplot of their spread, side by side.

## Regression adjustment

The verdict above always comes from the primary (unadjusted) confidence interval. The regression-adjusted estimate (PLAN.md Section 6.3: initial ego speed and routing command as pre-treatment covariates) is a robustness check reported alongside it, never blended into the verdict. Because the covariates are centered within each group, the adjusted point estimate is always identical to the plain mean difference above by construction; the only new information here is how much of the within-group variance the covariates explain.

| Group | Variance explained | Note |
|---|---|---|
| Overall | 1.4% | - |
| Intersection | 0.0% | - |
| Pedestrians | 0.0% | - |
| Cyclists | 18.5% | - |
| Multi-Lane Maneuvers | 74.8% | - |
| Single-Lane Maneuvers | 0.0% | - |
| Cut-ins | 16.1% | - |
| Foreign Object Debris | 4.8% | - |
| Special Vehicles | 0.0% | - |
| Spotlight | 0.0% | - |
| Others | 49.5% | - |

## Failure-mode table

A `failure_flag=True` row means the model's raw output could not be parsed into a trajectory at all; it is still scored (at the RFS floor), never dropped. Differential failure rates between control and treatment are themselves a finding, not just an implementation detail.

| Model | n scenarios | n parse failures | Failure rate |
|---|---|---|---|
| demo_champion | 107 | 0 | 0.0% |
| demo_candidate | 107 | 2 | 1.9% |

## Reliability vs. quality: what is driving the regression

A `failure_flag=True` prediction is scored at the RFS floor rather than dropped, so a candidate that simply fails to produce a parseable trajectory more often will pull the mean RFS down even if its trajectory quality, on the scenarios it does parse, is no different from the champion's. This section separates the two questions: is the regression about driving quality, or about whether the model produces usable output at all? Because it restricts to scenarios both models actually parsed, it is descriptive, not a verdict; it decides nothing and is not part of the per-group table above.

| Outcome | Count |
|---|---|
| Both models parsed | 105 |
| Only demo_champion (control) failed to parse | 0 |
| Only demo_candidate (treatment) failed to parse | 2 |
| Both models failed to parse | 0 |

- Mean paired difference, all scenarios: -0.745 RFS points.
- Mean paired difference, restricted to scenarios both models parsed: -0.683 RFS points.
- Of the 2 scenarios where exactly one model failed to parse, counting how often each model was the one that failed gives an exact test against a fair coin: p = 0.5000. If quantization had no effect on reliability, which model happens to fail on a given scenario should look like a coin flip; this checks whether it does.
- The gap between the two mean-difference numbers above is attributable to the scenarios where only one model produced parseable output. If the restricted mean is close to zero while the overall mean is not, the regression this gate flagged is a reliability issue (the candidate failing to respond) more than a driving-quality one.

## Delta-sensitivity

How each group's verdict would change if the non-inferiority margin were tightened or loosened, holding the confidence interval fixed.

| Group | delta=0.10 | delta=0.25 | delta=0.50 |
|---|---|---|---|
| Overall | FAIL | FAIL | INCONCLUSIVE |
| Construction | NO-TEST | NO-TEST | NO-TEST |
| Intersection | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| Pedestrians | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| Cyclists | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| Multi-Lane Maneuvers | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| Single-Lane Maneuvers | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| Cut-ins | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| Foreign Object Debris | FAIL | FAIL | FAIL |
| Special Vehicles | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| Spotlight | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| Others | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |

## Power caveats

Every tested group's confidence interval is only as fine-grained as its sample size allows. The minimum detectable effect (MDE) below is the smallest true regression this test could reliably catch (80% power) at that group's actual sample size, computed from a standard power formula; a group whose MDE is much larger than the non-inferiority margin (delta=0.25) cannot rule a real regression in or out with confidence yet, even where its current verdict reads PASS. The 'nonzero differences' column shows how many of the group's paired differences are not exactly tied at zero; a group with very few can be structurally unable to reject at any effect size, which the MDE alone would otherwise read as merely 'large'. That flag describes the sign-flip permutation diagnostic, not the verdict: the verdict comes from the confidence interval, so it is not a statement that the verdict cannot be FAIL.

| Group | n | Nonzero differences | MDE | Structurally underpowered |
|---|---|---|---|---|
| Overall | 107 | 30 | 0.620 | YES |
| Intersection | 8 | 0 | inf | YES |
| Pedestrians | 8 | 0 | inf | YES |
| Cyclists | 15 | 5 | inf | YES |
| Multi-Lane Maneuvers | 8 | 1 | inf | YES |
| Single-Lane Maneuvers | 8 | 0 | inf | YES |
| Cut-ins | 8 | 1 | inf | YES |
| Foreign Object Debris | 25 | 22 | 1.966 | YES |
| Special Vehicles | 8 | 0 | inf | YES |
| Spotlight | 8 | 0 | inf | YES |
| Others | 8 | 1 | inf | YES |

## What would change this verdict

- **Overall** would need roughly 641 scenarios of this type to reliably detect a 0.25-point regression; only 107 are available in this run.
- **Intersection** would need roughly 1 scenarios of this type to reliably detect a 0.25-point regression; only 8 are available in this run.
- **Pedestrians** would need roughly 1 scenarios of this type to reliably detect a 0.25-point regression; only 8 are available in this run.
- **Cyclists** would need roughly 192 scenarios of this type to reliably detect a 0.25-point regression; only 15 are available in this run.
- **Multi-Lane Maneuvers** would need roughly 31 scenarios of this type to reliably detect a 0.25-point regression; only 8 are available in this run.
- **Single-Lane Maneuvers** would need roughly 1 scenarios of this type to reliably detect a 0.25-point regression; only 8 are available in this run.
- **Cut-ins** would need roughly 176 scenarios of this type to reliably detect a 0.25-point regression; only 8 are available in this run.
- **Foreign Object Debris** would need roughly 1326 scenarios of this type to reliably detect a 0.25-point regression; only 25 are available in this run.
- **Special Vehicles** would need roughly 1 scenarios of this type to reliably detect a 0.25-point regression; only 8 are available in this run.
- **Spotlight** would need roughly 1 scenarios of this type to reliably detect a 0.25-point regression; only 8 are available in this run.
- **Others** would need roughly 5 scenarios of this type to reliably detect a 0.25-point regression; only 8 are available in this run.

