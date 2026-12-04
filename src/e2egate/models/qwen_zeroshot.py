"""qwen_zeroshot.py is zero-shot Qwen2.5-VL-3B-Instruct, prompted
Poutine-style (PLAN.md Section 1, D4, Section 5): front-3 cameras + ego
history + routing command -> 5 waypoints at 1Hz as text -> cubic-spline
upsampled to the schema's 20-waypoint/4Hz contract. This is Poutine's
own literal base model (Qwen Research License, non-commercial use only;
not Apache-2.0), zero-shot (D4): no few-shot exemplars, no
fine-tuning, no train-split data.

Three of the four Section-5 runs are this same model under different
configs (`champion_config` / `aa_replicate_config` / `candidate_int4_config`):

  qwen_zs_bf16      bf16, the champion ("currently shipped")
  qwen_zs_bf16_rep  bf16, a different seed: the A/A placebo arm
  qwen_zs_int4      NF4/INT4-quantized (bitsandbytes): the candidate

**Deferred imports, on purpose**: the pure functions below (build_prompt,
parse_waypoint_text, upsample_to_4hz, *_config) need only stdlib + scipy
(a base repo dependency) and are unit-tested without any model stack
installed. `QwenZeroShotRunner` needs torch/transformers/PIL/
bitsandbytes/qwen_vl_utils (the "model" extra, env-model only, PLAN.md
Section 5's hardware note). Those imports are deferred to
`QwenZeroShotRunner.__init__`/`predict_one` so importing this module at
all (e.g. from tests/test_qwen_zeroshot.py, run in the plain dev venv)
never requires the model stack to be installed. This is D6's env-data /
env-model split, applied a second time within Phase 2 itself.

**Decoding is greedy** (`do_sample=False`), confirmed by real testing on
this hardware (2026-07-05, RTX 5080/sm_120) to be bit-identical across
different torch seeds for this model/config. See PLAN.md's Decision
log. This means `qwen_zs_bf16_rep` (the A/A arm) is, in practice, a
pipeline-determinism check rather than a sampling-noise-floor
measurement; both `champion_config` and `aa_replicate_config` still
record their (different) seeds for provenance, and this module does not
pretend otherwise.
"""

from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

from e2egate.data.cache import ScenarioRecord, Waypoint
from e2egate.models import schema

HF_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
# The weights and processor behind the published results (the 1 December 2026 run).
HF_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"

# Matches Poutine's own front-3 camera order (PLAN.md Section 1); the
# other 5 cached cameras (REAR*, SIDE*) are ignored (Section 4 note).
FRONT_CAMERAS: tuple[str, ...] = ("FRONT_LEFT", "FRONT", "FRONT_RIGHT")

MAX_NEW_TOKENS = 128

# Bumped whenever build_prompt's template changes materially, so
# model_config_hash changes too (a config hash is supposed to capture
# "what was actually asked", not just the model weights/quantization).
PROMPT_VERSION = "poutine-zs-v2"

_DEFAULT_CHAMPION_SEED = 0
_DEFAULT_AA_SEED = 12345
_DEFAULT_INT4_SEED = 0


# ---------------------------------------------------------------------------
# Pure functions: prompt construction (no heavy deps; unit-testable)
# ---------------------------------------------------------------------------


def build_prompt(record: ScenarioRecord) -> str:
    """Build the text half of the Poutine-style prompt: ego history +
    routing command + explicit output-format instructions. The image
    half (front-3 cameras) is attached separately by the caller (see
    QwenZeroShotRunner.predict_one), since a ScenarioRecord's frames are
    raw bytes, not something this pure function should decode.

    Real-model iteration notes (2026-07-05 smoke test, kept here because
    they explain two non-obvious wording choices):
      - An early version of this prompt included a concrete worked
        numeric example of the output format. The model consistently
        copied those example numbers verbatim instead of reasoning
        about the actual scenario. Removed; the format is now described
        only in words (variable names, not example numbers).
      - Without an explicit "don't repeat the same point five times"
        instruction, the model's most common failure mode was returning
        one plausible-looking [x,y] pair five times (i.e., answering
        "where will you be", not "where will you be at each of these
        five times"). The instruction below measurably fixed this in
        the smoke test; it is kept because the failure mode was real,
        not because it is elegant.
    """
    hist_lines = [
        f"t={s.t_offset_s:+.2f}s: x={s.x:.2f}, y={s.y:.2f}, "
        f"heading={s.heading_rad:.3f} rad, speed={s.speed_mps:.2f} m/s"
        for s in record.ego.steps
    ]
    hist_text = "\n".join(hist_lines)
    speed0 = record.ego.speed_at_t0_mps
    return (
        "You are an autonomous driving planner. You are given three "
        "camera images (front-left, front-center, front-right) from a "
        "car at the current instant (t=0), plus the car's recent motion "
        "history in its own coordinate frame (x=forward meters, y=left "
        "meters, origin and heading zeroed at t=0), and a routing "
        "command.\n\n"
        f"Routing command: {record.ego.routing_command}\n\n"
        f"Ego history (most recent last):\n{hist_text}\n\n"
        f"Current speed at t=0 is {speed0:.2f} m/s. Continue the motion "
        "smoothly and physically: unless the scene clearly requires "
        "stopping or turning, each successive point should move further "
        "from the origin along the direction of travel; do not repeat "
        "the same point five times.\n\n"
        "Predict the car's future position at each of t=1s, t=2s, t=3s, "
        "t=4s, t=5s, in the same ego-centered coordinate frame "
        "(x=forward meters, y=left meters, relative to the car's "
        "position and heading at t=0).\n\n"
        "Base your answer on this scenario's own images, history, and "
        "speed only; never reuse numbers from any example.\n\n"
        "Respond with ONLY a single line of the exact form (five [x,y] "
        "pairs, one per second, in order, each a plain decimal number "
        "in meters):\n"
        "[x_t1,y_t1],[x_t2,y_t2],[x_t3,y_t3],[x_t4,y_t4],[x_t5,y_t5]\n"
        "with no other text."
    )


# ---------------------------------------------------------------------------
# Pure functions: output parsing + upsampling
# ---------------------------------------------------------------------------

_NUM = r"-?\d+(?:\.\d+)?"
_PAIR = rf"\[\s*{_NUM}\s*,\s*{_NUM}\s*\]"
# The whole (stripped) response must be exactly 5 comma-separated pairs,
# optionally followed by a single trailing period: "respond with ONLY
# a single line" is taken literally; anything else is a parse failure,
# not a best-effort scrape (PLAN.md Section 5: failures are recorded,
# not silently coerced).
_FULL_LINE_RE = re.compile(rf"^\s*{_PAIR}(?:\s*,\s*{_PAIR}){{4}}\s*\.?\s*$")
_PAIR_CAPTURE_RE = re.compile(rf"\[\s*({_NUM})\s*,\s*({_NUM})\s*\]")


def find_pairs(text: str) -> tuple[tuple[tuple[float, float], ...], str]:
    """(every complete [x,y] pair in ``text``, whatever text is left once they are
    removed). Used to describe outputs; it does not decide whether one parses."""
    pairs = tuple((float(x), float(y)) for x, y in _PAIR_CAPTURE_RE.findall(text))
    return pairs, _PAIR_CAPTURE_RE.sub("", text)


def parse_waypoint_text(raw_text: Optional[str]) -> Optional[tuple[tuple[float, float], ...]]:
    """Parse a model response into exactly 5 (x, y) pairs (t=1s..5s, in
    that order), or return None if it does not match the required
    single-line format. None (not an exception) is the "unparseable"
    signal; callers turn that into a schema.failure_row."""
    if not raw_text:
        return None
    text = raw_text.strip()
    if not _FULL_LINE_RE.match(text):
        return None
    pairs = _PAIR_CAPTURE_RE.findall(text)
    if len(pairs) != 5:
        return None
    return tuple((float(x), float(y)) for x, y in pairs)


def upsample_to_4hz(points_1hz: Sequence[tuple[float, float]]) -> tuple[Waypoint, ...]:
    """Cubic-spline-upsample 5 (x, y) points at 1Hz (t=1s..5s) to the
    schema's 20-waypoint/4Hz contract (t=0.25s..5.0s), anchored at the
    ego origin (0, 0) at t=0. This mirrors Poutine's own described
    post-processing (PLAN.md Section 1: "5 waypoints at 1Hz ...
    cubic-spline upsampled")."""
    if len(points_1hz) != 5:
        raise ValueError(f"expected exactly 5 (x, y) points, got {len(points_1hz)}")

    from scipy.interpolate import CubicSpline  # base dependency; safe at import time

    anchor_t = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    xs = [0.0] + [p[0] for p in points_1hz]
    ys = [0.0] + [p[1] for p in points_1hz]
    spline_x = CubicSpline(anchor_t, xs)
    spline_y = CubicSpline(anchor_t, ys)
    return tuple(
        Waypoint(t_offset_s=t, x=float(spline_x(t)), y=float(spline_y(t)), z=0.0)
        for t in schema.FUTURE_OFFSETS
    )


# ---------------------------------------------------------------------------
# Run configs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QwenRunConfig:
    model_id: str
    seed: int
    quantization: Optional[str] = None  # None (bf16) or "nf4"
    hf_model_id: str = HF_MODEL_ID
    # Not part of config_dict, so the published config hashes stay valid; run
    # records (e2egate.provenance) carry it.
    hf_revision: str = HF_REVISION
    compute_dtype: str = "bfloat16"
    max_new_tokens: int = MAX_NEW_TOKENS

    def config_dict(self) -> dict:
        """The resolved config, hashed by schema.model_config_hash.
        Decoding is hardcoded to "greedy" here because that is what this
        module actually does (see module docstring), not a knob."""
        return {
            "model_id": self.model_id,
            "hf_model_id": self.hf_model_id,
            "quantization": self.quantization,
            "compute_dtype": self.compute_dtype,
            "max_new_tokens": self.max_new_tokens,
            "cameras": list(FRONT_CAMERAS),
            "prompt_version": PROMPT_VERSION,
            "decoding": "greedy",
            "seed": self.seed,
        }


def champion_config(seed: int = _DEFAULT_CHAMPION_SEED) -> QwenRunConfig:
    """qwen_zs_bf16: the champion ("currently shipped")."""
    return QwenRunConfig(model_id="qwen_zs_bf16", seed=seed, quantization=None)


def aa_replicate_config(seed: int = _DEFAULT_AA_SEED) -> QwenRunConfig:
    """qwen_zs_bf16_rep: the A/A placebo arm. Identical model/config to
    champion_config, different seed by construction (see module
    docstring on what that does and doesn't measure here)."""
    return QwenRunConfig(model_id="qwen_zs_bf16_rep", seed=seed, quantization=None)


def candidate_int4_config(seed: int = _DEFAULT_INT4_SEED) -> QwenRunConfig:
    """qwen_zs_int4: the candidate (NF4/INT4-quantized via bitsandbytes)."""
    return QwenRunConfig(model_id="qwen_zs_int4", seed=seed, quantization="nf4")


# ---------------------------------------------------------------------------
# The heavy runner (deferred imports; needs env-model / a CUDA GPU)
# ---------------------------------------------------------------------------


class QwenZeroShotRunner:
    """Loads Qwen2.5-VL-3B-Instruct once (bf16, or NF4-quantized per
    `config.quantization`) and predicts scenario-by-scenario. Satisfies
    runner.Predictor (a `model_id` attribute + `predict_one(record)`).

    All torch/transformers/PIL/qwen_vl_utils imports happen inside
    `__init__`/`predict_one`, not at module level. See the module
    docstring for why."""

    def __init__(self, config: QwenRunConfig):
        import torch
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            Qwen2_5_VLForConditionalGeneration,
        )

        self.config = config
        self.model_config_hash = schema.model_config_hash(config.config_dict())
        self._torch = torch

        compute_dtype = getattr(torch, config.compute_dtype)
        torch.manual_seed(config.seed)

        load_kwargs: dict = {}
        if config.quantization == "nf4":
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                # Hugging Face's own documented standard NF4 recipe, not a
                # custom scheme (PLAN.md Section 5: quantization is treated
                # as a black-box regression axis here, community default).
                bnb_4bit_use_double_quant=True,
            )
        elif config.quantization is None:
            load_kwargs["torch_dtype"] = compute_dtype
        else:
            raise ValueError(
                f"unknown quantization: {config.quantization!r}; expected None or 'nf4'"
            )

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            config.hf_model_id, revision=config.hf_revision, device_map="cuda:0", **load_kwargs
        )
        self.processor = AutoProcessor.from_pretrained(config.hf_model_id, revision=config.hf_revision)

    @property
    def model_id(self) -> str:
        return self.config.model_id

    def _load_front_images(self, record: ScenarioRecord) -> list:
        from PIL import Image

        by_cam = {f.camera: f for f in record.frames}
        missing = [c for c in FRONT_CAMERAS if c not in by_cam]
        if missing:
            raise ValueError(
                f"scenario {record.scenario_id} is missing required camera(s) "
                f"{missing}; cache contract requires all of {FRONT_CAMERAS!r}"
            )
        return [Image.open(io.BytesIO(by_cam[c].data)).convert("RGB") for c in FRONT_CAMERAS]

    def predict_one(self, record: ScenarioRecord) -> schema.PredictionRow:
        from qwen_vl_utils import process_vision_info

        torch = self._torch
        imgs = self._load_front_images(record)
        prompt_text = build_prompt(record)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": imgs[0]},
                    {"type": "image", "image": imgs[1]},
                    {"type": "image", "image": imgs[2]},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        chat_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[chat_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to("cuda:0")

        t0 = time.perf_counter()
        with torch.no_grad():
            gen_ids = self.model.generate(
                **inputs, max_new_tokens=self.config.max_new_tokens, do_sample=False
            )
        inference_ms = (time.perf_counter() - t0) * 1000.0

        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, gen_ids)]
        raw_text = self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        pairs = parse_waypoint_text(raw_text)
        if pairs is None:
            return schema.failure_row(
                scenario_id=record.scenario_id,
                model_id=self.model_id,
                model_config_hash_=self.model_config_hash,
                seed=self.config.seed,
                inference_ms=inference_ms,
                raw_text=raw_text,
            )

        waypoints = upsample_to_4hz(pairs)
        return schema.PredictionRow(
            scenario_id=record.scenario_id,
            model_id=self.model_id,
            model_config_hash=self.model_config_hash,
            seed=self.config.seed,
            waypoints=waypoints,
            inference_ms=inference_ms,
            failure_flag=False,
            raw_text=raw_text,
        )

    def predict_all(self, records: Iterable[ScenarioRecord]) -> list[schema.PredictionRow]:
        return [self.predict_one(r) for r in records]
