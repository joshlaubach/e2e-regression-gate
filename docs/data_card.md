# WOD-E2E Eval Cache - Data Card

## Overview

Total scenarios: 479. Cache version: wod-e2e-v1. Source shards: 93.

## Per-bucket counts

The 11 WOD-E2E scenario clusters (PLAN.md Section 1); see src/e2egate/data/taxonomy.py for the canonical list and tag normalization rules.

| Cluster | Count |
|---|---|
| Construction | 15 |
| Intersection | 116 |
| Pedestrians | 52 |
| Cyclists | 71 |
| Multi-Lane Maneuvers | 42 |
| Single-Lane Maneuvers | 38 |
| Cut-ins | 20 |
| Foreign Object Debris | 78 |
| Special Vehicles | 25 |
| Spotlight | 0 |
| Others | 22 |
| Total | 479 |

Spotlight has zero scenarios in this val split. This is not a rounding artifact or a rare bucket that happened to score low: the real WOD-E2E val split, as downloaded and parsed, contains no Spotlight-tagged scenario at all (PLAN.md D10). The gate always reports Spotlight as NO-TEST as a direct consequence, a fact about this evaluation set, not a power-analysis footnote.

## Speed distribution

Ego speed at the decision timestamp (t=0), across all scenarios in the cache.

| Statistic | Value (m/s) |
|---|---|
| count | 479 |
| mean | 4.68 |
| std | 5.06 |
| min | 0.00 |
| 25th pct | 0.50 |
| median | 3.16 |
| 75th pct | 7.19 |
| max | 28.84 |
| stationary (speed == 0) | 38 (7.9%) |

## Label coverage

Rater preference labels, up to 3 rated trajectories per scenario with scores in [0, 10], are only present on a subset of frames in the real dataset; see src/e2egate/data/protos/README.md.

Scenarios with at least one valid rater trajectory: 479 / 479 (100.0%).

| n_rater_trajs | Scenario count |
|---|---|
| 3 | 479 |

## Decision timestamp and coordinate conventions

Each scenario is anchored at a single decision timestamp t=0. Ego history covers t in (-4s, 0] at 4Hz, 16 steps; the ground truth future trajectory covers t in (0, 5s] at 4Hz, 20 steps, explicitly confirmed by end_to_end_driving_submission.proto. Positions are in the proto's native ego vehicle frame, origin at the mid-rear-axle, +x forward, +y left, +z up, assumed fixed at t=0 for the whole scenario. `heading_rad` is not a native proto field; it is derived from vel_x/vel_y as atan2(vel_y, vel_x). See src/e2egate/data/protos/README.md for exactly what is proto-confirmed versus derived, including the open R4 coordinate-frame caveat from PLAN.md's risk register.

## Leakage and contamination policy

We do no training, so classic train/eval leakage is absent by
construction. What still matters, documented here:

(a) Eval = all 479 val scenarios. No train split was downloaded, and
the primary `qwen_zs` model is zero-shot: no few-shot exemplars are
used.

(b) The eval set is not independent of prompt development. The prompt
wording was refined after a smoke test of the real model on val
scenarios (2026-07-05; see src/e2egate/models/qwen_zeroshot.py), and
the strict parsing rule (exactly five [x, y] pairs) was fixed on
2026-07-09, after six-pair answers had been seen in a 4-bit smoke-test
run. Both model variants share the prompt and the parser, so the
paired design still controls for scenario differences, but it does not
show that the measured effect would hold on an untouched evaluation
set.

(c) Contamination caveat: published models that were fine-tuned or
RL-trained touched val during their own development (Poutine's GRPO
used fewer than 500 val frames; AutoVLA likely similar), so absolute
RFS on val is optimistic for them. This project never trains or
fine-tunes on val; whether the base Qwen2.5-VL weights saw these
scenes in pretraining is unknown. Contamination cannot confound the
champion-vs-quantized-candidate gate, because both variants run on
every scenario (see the identification DAG below), but it can modify
the effect: if quantization interacts with memorized scenarios, the
measured difference may not carry over to clean data. Stated in the
data card and writeup.

## License posture

This cache is derived from the Waymo Open Dataset for End-to-End Driving (WOD-E2E), licensed by Waymo for non-commercial use only under the Waymo Dataset License Agreement for Non-Commercial Use (waymo.com/open/terms). Access requires registration. No frames, images, drawn trajectories or scenario identifiers from this cache are committed to the repository; the cache itself is gitignored and reproducible only by someone who has separately registered and run `scripts/download_data.sh` and `scripts/distill_cache.py`. The numbers this project publishes, in PLAN.md, the writeup, and rendered reports, are aggregate benchmark statistics. The two notebooks' saved outputs also contain plots of per-scenario summary values (such as speed, forward distance or principal-component scores) without identifiers; figures that draw individual scenarios' paths are not committed, because permission to redistribute them has not been established (see the README's data section).

Required attribution: "This work was made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset License Agreement for Non-Commercial Use, available at waymo.com/open/terms, and your access and use of such work are governed by the terms and conditions therein."

## Identification DAG

Potential-outcomes identification argument for the regression gate (PLAN.md Section 6.0), reproduced here because the leakage and contamination story above only makes sense with it.

```mermaid
graph LR
  D[Model version D] --> T[Predicted trajectory]
  S[Scenario] --> X[Cameras + ego state]
  X --> T
  S --> L[Rater labels]
  T --> Y[RFS]
  L --> Y
  S -. latent difficulty .-> Y
  C[Val exposure during model development] -.-> D
```
