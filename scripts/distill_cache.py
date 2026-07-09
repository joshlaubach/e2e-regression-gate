#!/usr/bin/env python3
"""Shard -> cache distiller (PLAN.md Section 4, item 1).

Two modes:

  --synthetic N       Generate N synthetic scenarios end-to-end via
                      e2egate.data.synthetic, with no Waymo data or
                      Waymo packages required. This is the only mode
                      that is exercisable today on Windows (see this
                      project's environment-reality notes: WSL2 is not
                      installed and Waymo registration is not done yet).

  --shards F [F...]   Parse real WOD-E2E TFRecord shard(s) (E2EDFrame
                      records) into the eval cache. Requires the
                      env-data environment: TensorFlow plus
                      waymo-open-dataset-tf-2-12-0 (Linux-only, Python
                      3.10; PLAN.md decisions D2/D6, and the "data"
                      extra in pyproject.toml). All imports of
                      tensorflow / waymo_open_dataset are lazy (done
                      inside _lazy_import_waymo, not at module level) so
                      that --synthetic mode works with neither package
                      installed, and so that this script fails with a
                      clear, actionable error message (naming the
                      env-data WSL2 setup) if real-shard mode is
                      attempted without them, rather than an opaque
                      ImportError.

Called per-batch by scripts/download_data.sh once a batch of shards has
been downloaded and before the raw batch is deleted; also runnable
standalone. See src/e2egate/data/protos/README.md for the full proto
provenance (source URL, fetch date, what is confirmed vs. derived vs.
genuinely unknown) that this file's extraction logic is grounded in.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional

from tqdm import tqdm

from e2egate.data import cache
from e2egate.data import index as index_mod
from e2egate.data import synthetic
from e2egate.data import taxonomy

# Proto provenance (see src/e2egate/data/protos/README.md for the full
# writeup, including the two companion protos cross-checked and the
# tutorial notebook read to confirm real field usage).
PROTO_SOURCE_URL = (
    "https://raw.githubusercontent.com/waymo-research/waymo-open-dataset/"
    "master/src/waymo_open_dataset/protos/end_to_end_driving_data.proto"
)
PROTO_FETCH_DATE = "2026-07-04"

DEFAULT_CACHE_VERSION = "wod-e2e-v1"

# Confirmed verbatim by end_to_end_driving_submission.proto's own
# comment: "The prediction length should be 5s at 4Hz, containing 20
# waypoints. The first waypoint should be at t+0.25s and the last
# waypoint should be at t+5s."
EXPECTED_FUTURE_STEPS = 20
FUTURE_STEP_S = 0.25

# Derived, not literally stated as a count in the proto's own comments.
# end_to_end_driving_data.proto documents past_states as covering
# "t = (-4s, 0] past history states at 4Hz" (an open-closed interval);
# at a 0.25s step that is 16 samples (-3.75, -3.50, ..., 0.00), matching
# the tutorial's own use of `data.past_states.vel_x[-1]` as "the current
# velocity" (i.e. the last past sample IS the t=0 sample -- confirms the
# interval is closed on the t=0 end). Confirmed on the real val split
# 2026-07-05: _assert_step_count below checks this against every real
# record parsed and never fired on any of the 479 real scenarios.
EXPECTED_PAST_STEPS = 16
PAST_STEP_S = 0.25


def _lazy_import_waymo():
    """Import tensorflow + waymo_open_dataset only when actually needed
    (real-shard mode), so --synthetic mode works with zero Linux-only
    dependencies installed. Raises RuntimeError with a clear, actionable
    message naming the env-data WSL2 setup if either import fails.
    """
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "Real-shard distillation requires TensorFlow, which is not "
            "installed in this Python environment. This is expected on "
            "Windows: TensorFlow and the official Waymo tooling only need "
            "to exist in the 'env-data' environment (PLAN.md decisions D2 "
            "and D6), which is Linux-only (WSL2 Ubuntu, Python 3.10). Set "
            "it up inside WSL2 Ubuntu with:\n"
            "  uv venv env-data --python 3.10\n"
            "  uv pip install -e '.[data]' --python env-data/bin/python\n"
            "then re-run this script using env-data's python. For "
            "synthetic fixtures that need no Waymo data or packages at "
            "all, use --synthetic N instead."
        ) from exc

    try:
        from waymo_open_dataset import dataset_pb2
        from waymo_open_dataset.protos import (
            end_to_end_driving_data_pb2 as wod_e2ed_pb2,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Real-shard distillation requires the "
            "'waymo-open-dataset-tf-2-12-0' package, which is not "
            "installed (and is Linux-only; it cannot be installed on "
            "Windows Python -- see PLAN.md decisions D2/D6). Set up "
            "env-data inside WSL2 Ubuntu:\n"
            "  uv venv env-data --python 3.10\n"
            "  uv pip install -e '.[data]' --python env-data/bin/python\n"
            "then re-run this script using env-data's python. For "
            "synthetic fixtures that need no Waymo data or packages at "
            "all, use --synthetic N instead."
        ) from exc

    return tf, dataset_pb2, wod_e2ed_pb2


def _camera_name(dataset_pb2, image) -> str:
    """e.g. 'FRONT_LEFT'. Uses the real protobuf enum descriptor's own
    reverse lookup (not a hand-maintained parallel table), so this can
    never silently drift from the installed waymo_open_dataset
    package's enum definition."""
    return dataset_pb2.CameraName.Name.Name(image.name)


def _routing_command(wod_e2ed_pb2, e2ed_frame) -> str:
    """e.g. 'GO_STRAIGHT'; see EgoIntent.Intent in
    end_to_end_driving_data.proto (UNKNOWN, GO_STRAIGHT, GO_LEFT,
    GO_RIGHT)."""
    return wod_e2ed_pb2.EgoIntent.Intent.Name(e2ed_frame.intent)


def _assert_step_count(field_name: str, actual: int, expected: int, scenario_id: str) -> None:
    if actual != expected:
        raise RuntimeError(
            f"scenario={scenario_id} field={field_name}: expected exactly "
            f"{expected} steps (see the step-count derivation comment "
            f"near EXPECTED_PAST_STEPS/EXPECTED_FUTURE_STEPS at the top of "
            f"scripts/distill_cache.py), but this record has {actual}. "
            f"Real data disagrees with a derived assumption here -- do "
            f"not silently truncate or pad; fix the offset derivation "
            f"instead of ignoring this."
        )


def _ego_history_from_past_states(past_states, routing_command: str, scenario_id: str):
    n = len(past_states.pos_x)
    _assert_step_count("past_states", n, EXPECTED_PAST_STEPS, scenario_id)
    steps = []
    for i in range(n):
        # i=0 is the earliest sample; i=n-1 is t=0 (see module docstring
        # / EXPECTED_PAST_STEPS comment for why the last sample is t=0).
        t_offset_s = round(-PAST_STEP_S * (n - 1 - i), 2)
        vx = float(past_states.vel_x[i])
        vy = float(past_states.vel_y[i])
        # heading_rad is NOT a native proto field -- there is no heading
        # field anywhere in EgoTrajectoryStates. Derived here as the
        # velocity vector's direction, atan2(vel_y, vel_x): the standard
        # "heading = direction of travel" convention. See
        # src/e2egate/data/protos/README.md. This derivation degenerates
        # at near-zero speed (PLAN.md risk R11); Phase 2's kinematic.py
        # guards against it rather than trusting it blindly (RESOLVED,
        # see R11 and kinematic.py's heading-hold guard).
        heading_rad = math.atan2(vy, vx) if (vx != 0.0 or vy != 0.0) else 0.0
        speed_mps = math.sqrt(vx * vx + vy * vy)
        steps.append(
            cache.EgoStep(
                t_offset_s=t_offset_s,
                x=float(past_states.pos_x[i]),
                y=float(past_states.pos_y[i]),
                heading_rad=heading_rad,
                speed_mps=speed_mps,
            )
        )
    return cache.EgoHistory(routing_command=routing_command, steps=tuple(steps))


def _gt_trajectory_from_future_states(future_states, scenario_id: str):
    n = len(future_states.pos_x)
    _assert_step_count("future_states", n, EXPECTED_FUTURE_STEPS, scenario_id)
    n_z = len(future_states.pos_z)
    waypoints = []
    for i in range(n):
        t_offset_s = round(FUTURE_STEP_S * (i + 1), 2)
        z = float(future_states.pos_z[i]) if n_z > i else 0.0
        waypoints.append(
            cache.Waypoint(
                t_offset_s=t_offset_s,
                x=float(future_states.pos_x[i]),
                y=float(future_states.pos_y[i]),
                z=z,
            )
        )
    return cache.GroundTruthTrajectory(waypoints=tuple(waypoints))


def _rater_trajectories_from_preference(preference_trajectories, scenario_id: str):
    """Only include trajectories with an explicitly-set, non-negative
    preference_score. The proto documents invalid/absent labels as
    either an explicit -1 or the field "left empty" (i.e. HasField is
    False); proto2's default-read-as-0.0-when-unset behavior means we
    must check HasField explicitly here, not just `score < 0`, or an
    unset field would be silently miscounted as a valid score of 0.
    """
    trajs = []
    for pt in preference_trajectories:
        if not pt.HasField("preference_score"):
            continue
        score = pt.preference_score
        if score < 0:
            continue
        n = len(pt.pos_x)
        n_z = len(pt.pos_z)
        waypoints = tuple(
            cache.Waypoint(
                t_offset_s=round(FUTURE_STEP_S * (i + 1), 2),
                x=float(pt.pos_x[i]),
                y=float(pt.pos_y[i]),
                z=float(pt.pos_z[i]) if n_z > i else 0.0,
            )
            for i in range(n)
        )
        trajs.append(cache.RaterTrajectory(score=float(score), waypoints=waypoints))
    if len(trajs) > 3:
        raise RuntimeError(
            f"scenario={scenario_id} field=preference_trajectories: found "
            f"{len(trajs)} valid rater trajectories; the proto documents "
            f"'up to 3'. Not silently truncating -- investigate."
        )
    return tuple(trajs)


def _frame_has_valid_rater_trajectory(e2ed_frame) -> bool:
    """True iff this frame has at least one valid (HasField, score >= 0)
    preference_trajectory.

    Discovered 2026-07-05 by directly inspecting the real val-split
    shards: each 20s sequence yields many E2EDFrame records sharing one
    sequence_name (context.name minus its trailing "-NNN" suffix; see
    `_sequence_name_from_context`), but only a small number of them are
    the actual rated decision instant(s). A full 93-shard scan (not just
    an earlier 3-shard sample, which suggested a clean one-per-sequence
    pattern that turned out to be incomplete) found the real picture:
    of the 479 tag_map sequences, 477 have exactly one rated frame, one
    (`bff795a5...cccb0175`) genuinely has two independently-rated frames
    (different ego state and future trajectory, both real), and one
    (`f154a9a5...9bbfa1a41`) has an explicit -1.0 sentinel score on
    every one of its ~100+ candidate frames -- i.e. Waymo deliberately
    never rated it at all, not a gap in this scan. That last one is a
    documented exclusion (PLAN.md D12), not a bug. All non-rated frames
    are skipped here, not treated as additional scenarios -- otherwise
    "scenario_id" would explode from ~479 to tens of thousands of
    frames, and PLAN.md's entire statistical design (D3: ~479 units)
    would be wrong.
    """
    return any(
        pt.HasField("preference_score") and pt.preference_score >= 0
        for pt in e2ed_frame.preference_trajectories
    )


def _sequence_name_from_context(context_name: str) -> str:
    """Strip the trailing "-NNN" frame-index suffix from a real
    E2EDFrame's context.name, e.g. "11d68b18...86d-058" ->
    "11d68b18...86d". This is what val_sequence_name_to_scenario_cluster
    .json is actually keyed by (confirmed 2026-07-05). It is NOT used as
    `scenario_id` (see `extract_scenario_from_frame`'s docstring for
    why); it is only used to go from a scenario_id to its tag_map entry.
    """
    return context_name.rsplit("-", 1)[0]


def _lookup_raw_cluster_tag(tag_map: Optional[dict], scenario_id: str) -> str:
    """Look up scenario_id's raw cluster tag string in tag_map.

    `scenario_id` here is the FULL context.name (e.g.
    "bff795a...cccb0175-203"), not the bare sequence_name -- see
    `extract_scenario_from_frame`'s docstring for why (confirmed
    2026-07-05: one real sequence has two independently-rated frames,
    both real scenarios, so scenario_id must stay frame-unique). The
    tag_map is keyed by sequence_name, so this derives it internally via
    `_sequence_name_from_context` before looking up.

    Confirmed real schema (2026-07-05, from actually opening the real
    `val_sequence_name_to_scenario_cluster.json`): one level more nested
    than originally assumed -- `{sequence_name: {"scenario_cluster": raw}}`,
    not a flat `{sequence_name: raw}` map. Raises NotImplementedError
    (naming the scenario) if tag_map is None or missing this sequence,
    or if the entry is present but malformed -- never guesses a default.
    """
    sequence_name = _sequence_name_from_context(scenario_id)
    if tag_map is None or sequence_name not in tag_map:
        raise NotImplementedError(
            f"scenario={scenario_id} sequence={sequence_name} field=cluster: "
            f"no tag_map entry for this sequence. Pass --tag-map pointing "
            f"at a downloaded val_sequence_name_to_scenario_cluster.json "
            f"(PLAN.md D10); see src/e2egate/data/protos/README.md for how "
            f"this was confirmed."
        )
    entry = tag_map[sequence_name]
    if not isinstance(entry, dict) or "scenario_cluster" not in entry:
        raise NotImplementedError(
            f"scenario={scenario_id} sequence={sequence_name} field=cluster: "
            f"tag_map entry {entry!r} does not match the confirmed real "
            f'schema {{"scenario_cluster": <raw tag>}}. The tag-map '
            f"file's format may have changed since 2026-07-05; investigate "
            f"before adapting this parser."
        )
    return entry["scenario_cluster"]


def extract_scenario_from_frame(
    e2ed_frame,
    *,
    source_shard: str,
    cache_version: str,
    dataset_pb2,
    wod_e2ed_pb2,
    tag_map: Optional[dict] = None,
) -> cache.ScenarioRecord:
    """Build a cache.ScenarioRecord from one parsed E2EDFrame.

    Only called for frames that already passed
    `_frame_has_valid_rater_trajectory` (see `distill_shard`) -- i.e.
    this is always a real, rated scenario, never one of the many
    unrated candidate frames sharing its sequence_name.

    `scenario_id` = the FULL `context.name` (with its "-NNN" suffix),
    not the bare sequence_name. This was revised 2026-07-05 after a
    full 93-shard scan (not just a small sample): one sequence
    (confirmed: `bff795a5...cccb0175`) genuinely has TWO independently
    rated frames -- different ego state, different future trajectory,
    both real scenarios, not a duplicate. Using the bare sequence_name
    as scenario_id would have silently collapsed one of these two real,
    valid scenarios into the other. Keeping the full frame-unique name
    avoids that at zero cost: `_lookup_raw_cluster_tag` derives the
    sequence_name internally when it needs to consult tag_map.

    RESOLVED 2026-07-05 (PLAN.md D10/R10): E2EDFrame itself has no
    per-scenario cluster field (confirmed by inspecting
    end_to_end_driving_data.proto directly: exactly five populated
    fields, cluster is not one of them). But the real bucket ships a
    companion file, `val_sequence_name_to_scenario_cluster.json`, keyed
    by sequence_name, that no public source (paper, tutorial, GitHub
    docs) had documented -- see src/e2egate/data/protos/README.md for
    the full history of that gap. `tag_map` should be loaded from that
    file via `_load_tag_map`; `_lookup_raw_cluster_tag` below handles
    its confirmed real schema. This function still raises
    NotImplementedError if `tag_map` is None or missing this scenario's
    sequence, as a deliberate loud failure rather than ever inventing a
    default cluster.

    Also NOT implemented (documented, not guessed): a multi-offset
    "past 1s trail" of camera frames. E2EDFrame.frame carries images for
    exactly one timestamp (the decision instant); obtaining a trail
    would require correlating multiple consecutive TFRecord entries by
    context.name/timestamp_micros, which neither the proto nor the
    tutorial demonstrates, and no planned model needs it (PLAN.md
    Section 4, item 2). Only the t=0 frame is extracted here.
    """
    scenario_id = e2ed_frame.frame.context.name
    cluster = taxonomy.normalize_cluster_tag(_lookup_raw_cluster_tag(tag_map, scenario_id))

    frames = tuple(
        cache.FrameRef(
            camera=_camera_name(dataset_pb2, image), offset_s=0.0, data=image.image
        )
        for image in e2ed_frame.frame.images
    )

    routing_command = _routing_command(wod_e2ed_pb2, e2ed_frame)
    ego = _ego_history_from_past_states(e2ed_frame.past_states, routing_command, scenario_id)
    gt_trajectory = _gt_trajectory_from_future_states(e2ed_frame.future_states, scenario_id)
    rater_trajectories = _rater_trajectories_from_preference(
        e2ed_frame.preference_trajectories, scenario_id
    )

    return cache.ScenarioRecord(
        scenario_id=scenario_id,
        cluster=cluster,
        source_shard=source_shard,
        cache_version=cache_version,
        ego=ego,
        gt_trajectory=gt_trajectory,
        rater_trajectories=rater_trajectories,
        frames=frames,
    )


def distill_shard(
    shard_path: Path,
    cache_root: Path,
    cache_version: str,
    tag_map: Optional[dict] = None,
) -> list[str]:
    """Parse one TFRecord shard of E2EDFrame records and write each rated
    scenario. Returns the list of scenario_ids written. Requires the
    env-data environment (see _lazy_import_waymo).

    Skips any record with zero valid rater trajectories: each 20s
    sequence has many candidate frames sharing one sequence_name, but
    only the single rated one is a real scenario (see
    `_frame_has_valid_rater_trajectory`'s docstring for how this was
    confirmed 2026-07-05). Unrated frames are not scenarios, not errors;
    silently skipping them (not writing anything) is correct here.
    """
    tf, dataset_pb2, wod_e2ed_pb2 = _lazy_import_waymo()
    dataset = tf.data.TFRecordDataset([str(shard_path)], compression_type="")
    written = []
    n_skipped_unrated = 0
    for raw_bytes in dataset.as_numpy_iterator():
        frame = wod_e2ed_pb2.E2EDFrame()
        frame.ParseFromString(raw_bytes)
        if not _frame_has_valid_rater_trajectory(frame):
            n_skipped_unrated += 1
            continue
        record = extract_scenario_from_frame(
            frame,
            source_shard=shard_path.name,
            cache_version=cache_version,
            dataset_pb2=dataset_pb2,
            wod_e2ed_pb2=wod_e2ed_pb2,
            tag_map=tag_map,
        )
        cache.write_scenario(cache_root, record)
        written.append(record.scenario_id)
    if n_skipped_unrated:
        tqdm.write(
            f"{shard_path.name}: skipped {n_skipped_unrated} unrated "
            f"candidate frame(s) (0 valid rater trajectories)"
        )
    return written


def _load_tag_map(path: Optional[str]) -> Optional[dict]:
    if path is None:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Distill WOD-E2E TFRecord shards (or synthetic fixtures) into "
            "the eval cache. See PLAN.md Section 4 and this script's "
            "module docstring."
        )
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--synthetic",
        type=int,
        metavar="N",
        help=(
            "Generate N synthetic scenarios end-to-end via "
            "e2egate.data.synthetic (no Waymo data or packages required; "
            "runs on Windows today)."
        ),
    )
    mode.add_argument(
        "--shards",
        nargs="+",
        metavar="SHARD",
        help=(
            "Real WOD-E2E TFRecord shard file(s) to parse. Requires the "
            "env-data WSL2 environment (TensorFlow + waymo-open-dataset)."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        required=True,
        help="Target cache directory, e.g. data/cache.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RNG seed for --synthetic mode (default 0).",
    )
    parser.add_argument(
        "--cache-version",
        default=None,
        help=(
            "Override cache_version for --shards mode (default "
            f"'{DEFAULT_CACHE_VERSION}'). --synthetic mode always uses "
            "synthetic.SYNTHETIC_CACHE_VERSION regardless of this flag."
        ),
    )
    parser.add_argument(
        "--tag-map",
        default=None,
        metavar="PATH",
        help=(
            "Path to a downloaded val_sequence_name_to_scenario_cluster.json "
            "(--shards mode only; confirmed real file, PLAN.md D10, "
            "2026-07-05). Schema: {scenario_id: {\"scenario_cluster\": "
            "raw_tag}}. Required; omitting this raises NotImplementedError "
            "per scenario. See src/e2egate/data/protos/README.md."
        ),
    )
    return parser


def main(argv: Optional[list] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cache_root = Path(args.cache_dir)

    if args.synthetic is not None:
        if args.synthetic < 0:
            print("error: --synthetic N must be >= 0", file=sys.stderr)
            return 2
        df = synthetic.generate_synthetic_cache_total(
            cache_root, total_n=args.synthetic, seed=args.seed
        )
        print(f"wrote {len(df)} synthetic scenarios to {cache_root}")
        print(taxonomy.format_bucket_report(taxonomy.bucket_counts(df["cluster"])))
        return 0

    # Real-shard mode: requires env-data (TensorFlow + waymo_open_dataset);
    # _lazy_import_waymo (called inside distill_shard) raises a clear
    # RuntimeError if they are not installed.
    tag_map = _load_tag_map(args.tag_map)
    cache_version = args.cache_version or DEFAULT_CACHE_VERSION
    total = 0
    seen_scenario_ids: set[str] = set()
    progress = tqdm(args.shards, desc="distilling shards", unit="shard")
    for shard in progress:
        written = distill_shard(Path(shard), cache_root, cache_version, tag_map=tag_map)
        # scenario_id is the full context.name (frame-unique by
        # construction; confirmed 2026-07-05 across a 3-shard sample:
        # zero collisions among 3439 records). A literal repeat here
        # would mean the same exact frame was parsed twice -- real
        # corruption or a re-run writing over itself, not the "two
        # rated frames per sequence" case (that produces two DIFFERENT
        # full names, handled correctly by construction). Investigate,
        # don't silently absorb.
        dupes = seen_scenario_ids.intersection(written)
        if dupes:
            raise RuntimeError(
                f"shard={shard}: {len(dupes)} scenario_id(s) already written "
                f"by an earlier shard in this run: {sorted(dupes)[:5]}... "
                f"A scenario_id (full context.name) should never repeat; "
                f"investigate before proceeding."
            )
        seen_scenario_ids.update(written)
        total += len(written)
        progress.set_postfix(scenarios=total)
        tqdm.write(f"{shard}: wrote {len(written)} scenarios")

    df = index_mod.build_index(cache_root)
    cache.write_index(cache_root, df)
    print(f"total scenarios written this run: {total}; index now has {len(df)} rows")

    if tag_map is not None:
        used_sequences = {_sequence_name_from_context(sid) for sid in seen_scenario_ids}
        unused = set(tag_map.keys()) - used_sequences
        if unused:
            print(
                f"NOTE (documented exclusion, PLAN.md D12): {len(unused)} "
                f"tag_map sequence(s) had zero rated frames in the shards "
                f"processed this run and are therefore absent from the "
                f"cache: {sorted(unused)}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
