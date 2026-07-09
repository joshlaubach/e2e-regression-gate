# WOD-E2E reference protos

This directory holds a verbatim reference copy of the upstream protobuf
schema that defines the Waymo Open Dataset End-to-End Driving (WOD-E2E)
record format. It is vendored here (Apache-2.0 header intact, byte-for-byte
as fetched) so that `scripts/distill_cache.py` can be written and read
against the real field names, without requiring the Linux-only
`waymo-open-dataset-tf-2-12-0` package to be installed just to look up a
schema.

## Source

- File: `end_to_end_driving_data.proto`
- Fetched from: `https://raw.githubusercontent.com/waymo-research/waymo-open-dataset/master/src/waymo_open_dataset/protos/end_to_end_driving_data.proto`
- Upstream path: `src/waymo_open_dataset/protos/end_to_end_driving_data.proto`
- Branch: `master`
- Fetch date: 2026-07-04
- License: Apache-2.0 (header preserved verbatim at the top of the file)

Two companion protos in the same upstream directory were inspected (not
vendored, since `distill_cache.py` does not need them at parse time) to
cross-check field names and confirm what is and is not present in the
data format:

- `src/waymo_open_dataset/protos/end_to_end_driving_metrics.proto` (fetched
  2026-07-04): defines `E2EDMetrics`, the eval server's *output* aggregate,
  with one score field per scenario cluster (`construction_score`,
  `intersection_score`, `pedestrian_score`, `cyclist_score`,
  `multi_lane_maneuver_score`, `single_lane_maneuver_score`, `cut_in_score`,
  `foreign_object_debris_score`, `special_vehicle_score`,
  `spotlight_score`, `others_score`, plus `average_score`,
  `ade_at_three_sec`, `ade_at_five_sec`). This confirms the 11 canonical
  cluster names (see `src/e2egate/data/taxonomy.py`) but is an output
  metrics message, not a per-scenario input tag.
- `src/waymo_open_dataset/protos/end_to_end_driving_submission.proto`
  (fetched 2026-07-04): defines the challenge submission format
  (`TrajectoryPrediction`, `FrameTrajectoryPredictions`,
  `E2EDChallengeSubmission`). Confirms, in its own comment: "The
  prediction length should be 5s at 4Hz, containing 20 waypoints. The
  first waypoint should be at t+0.25s and the last waypoint should be at
  t+5s." This is the explicit, textual confirmation used to fix the
  future-trajectory step count at 20 in this codebase.

The official tutorial notebook was also fetched and read cell-by-cell to
confirm real field usage (not vendored, since it is a demo notebook, not
a schema):
`https://raw.githubusercontent.com/waymo-research/waymo-open-dataset/master/tutorial/tutorial_vision_based_e2e_driving.ipynb`
(fetched 2026-07-04).

## What is confirmed from these sources (used directly in distill_cache.py)

- `E2EDFrame.frame` (`waymo.open_dataset.Frame`): `frame.context.name` is
  the unique per-record identifier; `frame.images` holds the camera
  images for exactly one timestamp (the decision instant); each image's
  raw encoded bytes are in `.image` (confirmed by the tutorial calling
  `tf.io.decode_image(image_content.image)`); `frame.context.camera_calibrations`
  holds per-camera calibration. All other `frame.context` fields are
  explicitly documented as unused in this dataset.
- `E2EDFrame.past_states` / `E2EDFrame.future_states`
  (`EgoTrajectoryStates`): `pos_x`, `pos_y`, `pos_z` (meters, right-handed,
  +x forward / +y left / +z up, origin at the mid-rear-axle),
  `vel_x`, `vel_y` (m/s), `accel_x`, `accel_y` (m/s^2).
  `past_states` covers `t = (-4s, 0]` at 4Hz; `future_states` covers
  `t = (0, 5s]` at 4Hz. The future side's step count (20) is explicitly
  stated in `end_to_end_driving_submission.proto`; the past side's step
  count (16) is derived by this codebase from the same open-closed
  interval convention at 4Hz and is defensively asserted at parse time
  (see the step-count derivation comment in `scripts/distill_cache.py`;
  confirmed on all 479 real val scenarios, 2026-07-05).

  **Derived-field caveat (PLAN.md risk R11):** there is no `heading`
  field anywhere in `EgoTrajectoryStates`. `cache.EgoStep.heading_rad` is
  derived in `distill_cache.py` as the velocity vector's direction
  (`atan2(vel_y, vel_x)`), which is a fine proxy at real driving speeds
  but is noisy or arbitrary when the ego is nearly stopped (velocity near
  zero in every direction) -- a common situation in this dataset (e.g.
  waiting at an intersection, yielding to a pedestrian). **RESOLVED**:
  the `kinematic` floor baseline (PLAN.md Section 5, R11) is the one
  model that reads `heading_rad`, and it guards against this explicitly
  (holds the last heading computed at a speed above a small threshold
  rather than trusting a near-zero-speed `atan2` -- see
  `src/e2egate/models/kinematic.py`).
- `E2EDFrame.intent` (`EgoIntent.Intent` enum: `UNKNOWN`, `GO_STRAIGHT`,
  `GO_LEFT`, `GO_RIGHT`): the routing command.
- `E2EDFrame.preference_trajectories` (repeated `EgoTrajectoryStates`, up
  to 3): the rater-labeled trajectories. Only `pos_x`/`pos_y` and
  `preference_score` are populated; `preference_score` is in `[0, 10]`
  when valid, or `-1` / unset when the frame carries no rater label.

## What is NOT confirmed anywhere in these sources (load-bearing gap)

**The per-scenario cluster/tag field does not exist in `E2EDFrame`.** The
message has exactly five populated fields (numbers 1, 5, 6, 7, 8; field
numbers 2-4 are gaps with no public documentation of a former use). There
is no tag, category, or cluster field anywhere in this proto, in
`end_to_end_driving_metrics.proto` (whose per-cluster fields are eval
*output* scores, not an input tag), in the tutorial notebook (which never
reads or sets such a value), or in the readable text of the WOD-E2E paper
(arXiv 2510.26125), which states only "each segment is tagged with one of
11 scenario types" without describing the delivery mechanism (verified by
fetching the paper's HTML rendering on 2026-07-04; no metadata file name,
proto field, or filename convention is given).

Consequently, `scripts/distill_cache.py`'s real-data extraction path
raises `NotImplementedError` when asked to determine a scenario's cluster
tag, unless the caller supplies an explicit `--tag-map` (a JSON file
mapping `scenario_id -> raw tag string`). This is a deliberate loud
failure, not a silent guess. **RESOLVED (PLAN.md D10)**: the real bucket
does ship this file (`val_sequence_name_to_scenario_cluster.json`,
confirmed 2026-07-05 post-registration bucket browse); its schema is one
level more nested than originally assumed, and `distill_cache.py`'s
`_lookup_raw_cluster_tag` handles it. See `docs/data_card.md` for the
same information surfaced to readers.
