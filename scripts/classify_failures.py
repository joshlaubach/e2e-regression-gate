#!/usr/bin/env python
"""Describe the champion's and candidate's saved answers, including the ones that
did not parse, and write an aggregate-only Markdown report.

Usage:
    python scripts/classify_failures.py --out docs/parse_failures.md
    python scripts/classify_failures.py --count-tokens   # needs the "model" extra

Reads `--predictions-dir/<model_id>.parquet` and ego speed from the eval cache at
`--cache-dir`. No GPU and no new model runs. The report holds only suppressed
counts and group statistics: no scenario ids and no model output text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from e2egate import provenance
from e2egate.data import cache
from e2egate.models import qwen_zeroshot, schema
from e2egate.results import parse_failures

ROLES = {"champion": "qwen_zs_bf16", "candidate": "qwen_zs_int4"}


def _ego_speed(cache_dir: Path, scenario_id: str) -> float:
    ego = json.loads(cache.ego_path(cache_dir, scenario_id).read_text(encoding="utf-8"))
    return float(ego["history"][-1]["speed_mps"])


def _token_counter():
    """Token count of a decoded answer, from the locally cached tokenizer."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(qwen_zeroshot.HF_MODEL_ID, local_files_only=True)
    return lambda text: len(tokenizer(text, add_special_tokens=False).input_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--predictions-dir", type=Path, default=Path("data/predictions"))
    parser.add_argument("--out", type=Path, default=Path("docs/parse_failures.md"))
    parser.add_argument("--count-tokens", action="store_true", help="add median answer length in tokens")
    args = parser.parse_args()

    count_tokens = _token_counter() if args.count_tokens else None
    frames: dict[str, pd.DataFrame] = {}
    inputs = {"cache_index": cache.index_path(args.cache_dir)}
    for role, model_id in ROLES.items():
        inputs[f"{role}_predictions"] = schema.predictions_path(args.predictions_dir, model_id)
        df = pd.read_parquet(inputs[f"{role}_predictions"])
        df = df.assign(speed_mps=[_ego_speed(args.cache_dir, s) for s in df["scenario_id"]])
        if count_tokens is not None:
            df = df.assign(tokens=df["raw_text"].map(count_tokens))
        frames[role] = df

    args.out.write_text(parse_failures.render_report(frames), encoding="ascii", newline="\n")
    settings = {"count_tokens": args.count_tokens}
    provenance.write_record(args.out, step="classify_failures", inputs=inputs, settings=settings)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
