"""Gemini Developer API adapter, Decimal budget estimator, and crash-safe per-run reservations."""
from __future__ import annotations

import base64
from contextlib import contextmanager
from decimal import Decimal as D, InvalidOperation, ROUND_HALF_UP
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

from config import (
    ROOT,
    MODEL,
    FX,
    FX_DATE,
    RATES,
    EST_IMAGE_INPUT_TOKENS,
    EST_VIDEO_TOKENS_PER_SEC,
    MAX_IMAGE_REFS,
    cost,
    money,
    parse_decimal,
    PLANNING_INR,
    PLANNING_LIMITS,
)
from zackdclose.media import probe

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
ALLOWED_RESOLUTIONS = set(RATES.keys())
ALLOWED_ASPECT_RATIOS = {"9:16"}

# Official documented gemini-omni-1.2-flash Paid Tier bounds vs local token estimates.
# Keep these strictly separated so reports never confuse documented rates with local heuristics.
IMAGE_INPUT_TOKENS_ESTIMATE = EST_IMAGE_INPUT_TOKENS
VIDEO_INPUT_TOKENS_PER_SEC_ESTIMATE = EST_VIDEO_TOKENS_PER_SEC
ENVELOPE_TOKENS_ESTIMATE = 512
FRESH_VIDEO_RESERVE_MULTIPLIER = D("1.25")
MAX_CONTEXT_INPUT_TOKENS = 131072
MAX_TEXT_OUTPUT_TOKENS = 65536
MAX_VIDEO_OUTPUT_TOKENS = 260640  # 15s * 17,376 tok/s (4k documented bound)
HISTORY_OR_UNCAPPED_RESERVE_USD = cost(MAX_CONTEXT_INPUT_TOKENS, 0, MAX_VIDEO_OUTPUT_TOKENS)
TOKEN_BASIS_ESTIMATED = "estimated_locally_not_provider_reported"

PRICING_METADATA = {
    "model": MODEL,
    "official_documented_pricing": {
        "tier": "paid_tier_only",
        "usd_per_1m_tokens": {
            "input": "1.50",
            "text_output_including_thoughts": "9.00",
            "video_output_with_native_audio": "12.00",
        },
        "video_output_tokens_per_sec_24fps": dict(RATES),
        "limits": {
            "max_input_context_tokens": MAX_CONTEXT_INPUT_TOKENS,
            "max_text_output_tokens": MAX_TEXT_OUTPUT_TOKENS,
            "max_image_refs": MAX_IMAGE_REFS,
            "standard_duration_s": [3, 15],
            "boundary_duration_s": [3, 10],
            "boundary_image_refs": 2,
        },
    },
    "local_estimates": {
        "token_basis": TOKEN_BASIS_ESTIMATED,
        "image_input_tokens_per_png": IMAGE_INPUT_TOKENS_ESTIMATE,
        "legacy_video_input_tokens_per_sec": VIDEO_INPUT_TOKENS_PER_SEC_ESTIMATE,
        "prompt_input_tokens_rule": "1_token_per_utf8_byte_upper_bound",
        "envelope_overhead_tokens": ENVELOPE_TOKENS_ESTIMATE,
        "fresh_video_safety_multiplier": str(FRESH_VIDEO_RESERVE_MULTIPLIER),
        "history_or_uncapped_reserve_usd": str(HISTORY_OR_UNCAPPED_RESERVE_USD),
    },
}

_CONFIRMED_REJECTION_HTTP_CODES = frozenset({400, 401, 403, 404, 413, 422, 429})
_CONFIRMED_REJECTION_ERROR_NAMES = frozenset({
    "RateLimitError",
    "BadRequestError",
    "AuthenticationError",
    "PermissionDeniedError",
    "NotFoundError",
    "UnprocessableEntityError",
})


def _to_decimal(value: object, label: str = "value") -> D:
    if isinstance(value, D):
        return value
    if isinstance(value, bool) or value is None or value == "":
        raise ValueError(f"Invalid decimal for {label}: {value!r}")
    try:
        return D(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid decimal for {label}: {value!r}") from exc


def _quantize(value: D, places: str) -> D:
    return value.quantize(D(places), rounding=ROUND_HALF_UP)


def _round_usd(value: D) -> float:
    return float(_quantize(value, "0.00001"))


def _round_inr(value: D) -> float:
    return float(_quantize(value, "0.01"))


@contextmanager
def _ledger_lock(path: Path):
    """Acquire an OS advisory lock on a sidecar lock file for crash-safe ledger I/O."""
    lock_path = path.with_name(path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _read_ledger(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with _ledger_lock(path):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Corrupt ledger {path.name}; inspect and recover manually before any paid call."
            ) from exc
    if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
        raise ValueError(f"Invalid ledger structure in {path.name}; expected a list of records.")
    return data


def _atomic_write_json(path: Path, value: object) -> None:
    """Write JSON atomically with flush + fsync under the sidecar ledger lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    with _ledger_lock(path):
        temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        with temp.open("w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)


def _atomic_write_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial" + path.suffix)
    with temp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return temp


def planning_stage(stage: str) -> str | None:
    """Return the PLANNING_LIMITS key for an exact or batched stage name (e.g. analysis_b2)."""
    if stage in PLANNING_LIMITS:
        return stage
    base, sep, suffix = stage.rpartition("_b")
    if sep and base in PLANNING_LIMITS and suffix.isdigit() and int(suffix) >= 1:
        return base
    return None


def effective_planning_inr(args=None) -> D:
    """Return the configured INR planning cap without ever silently raising the default INR 20 limit."""
    raw = getattr(args, "max_planning_inr", None) if args is not None else None
    if raw is None or raw == "":
        return PLANNING_INR
    cap = _to_decimal(raw, "max_planning_inr")
    if not cap.is_finite() or cap <= 0:
        raise ValueError("Set a positive finite --max-planning-inr ceiling.")
    return cap


def _current_fx_and_date(fx: D | None = None, fx_date: str | None = None) -> tuple[D, str]:
    if fx is not None:
        rate = _to_decimal(fx, "USD_INR") if fx != "" else D(0)
    else:
        rate = _to_decimal(FX, "USD_INR") if FX not in (None, "") else D(0)
        if rate <= 0 and os.getenv("USD_INR"):
            rate = parse_decimal(os.getenv("USD_INR"), D(0))
    if fx_date is not None:
        date = str(fx_date).strip()
    else:
        date = str(FX_DATE or "").strip()
        if not date and os.getenv("FX_DATE"):
            date = os.getenv("FX_DATE", "").strip()
    return rate, date


def _current_fx(fx: D | None = None) -> D:
    rate, _ = _current_fx_and_date(fx=fx)
    return rate


def _validate_video_format(fmt: dict, operation: str = "") -> tuple[int, str]:
    duration = fmt.get("duration")
    match = re.fullmatch(r"([1-9]\d*)s", duration) if isinstance(duration, str) else None
    if not match:
        raise ValueError(f"Invalid video duration format: {duration!r}. Expected integer seconds like '5s'.")
    secs = int(match.group(1))
    max_s = 10 if operation == "boundary" else 15
    if not (3 <= secs <= max_s):
        raise ValueError(
            f"Video duration {secs}s outside allowed 3s..{max_s}s range for operation {operation or 'generate'!r}."
        )
    resolution = fmt.get("resolution")
    if resolution not in ALLOWED_RESOLUTIONS or resolution not in RATES:
        raise ValueError(f"Invalid resolution {resolution!r}. Allowed: {sorted(ALLOWED_RESOLUTIONS)}.")
    aspect_ratio = fmt.get("aspect_ratio")
    if aspect_ratio not in ALLOWED_ASPECT_RATIOS:
        raise ValueError(f"Invalid aspect_ratio {aspect_ratio!r}. Expected '9:16'.")
    return secs, resolution


def validate_image_only_payload(body: dict, assets: list[Path], operation: str = "",
                                image_only: bool = True) -> None:
    """Validate that an Omni request payload strictly adheres to image-only constraints."""
    if not image_only:
        return
    if not isinstance(body, dict):
        raise ValueError("Image-only validation expected a request body dict.")
    if body.get("model") != MODEL:
        raise ValueError(f"Image-only mode requires model {MODEL!r}, got {body.get('model')!r}.")
    if str(operation or "").lower() == "extend":
        raise ValueError("Image-only mode rejects video extend operations.")
    if body.get("previous_interaction_id"):
        raise ValueError("Image-only mode rejects previous_interaction_id to avoid implicit video history.")
    gen_cfg = body.get("generation_config")
    if isinstance(gen_cfg, dict):
        video_cfg = gen_cfg.get("video_config")
        if isinstance(video_cfg, dict):
            task = str(video_cfg.get("task", "")).lower()
            if task in ("edit", "extend"):
                raise ValueError(f"Image-only mode rejects generation_config.video_config.task={task!r}.")
    asset_paths = [Path(p) for p in (assets or [])]
    for path in asset_paths:
        if path.suffix.lower() != ".png":
            raise ValueError(f"Image-only mode rejects non-PNG asset: {path.name}")
        if not path.is_file():
            raise ValueError(f"Image-only mode requires an existing PNG file: {path.name}")
        with path.open("rb") as handle:
            header = handle.read(len(PNG_SIGNATURE))
        if header != PNG_SIGNATURE:
            raise ValueError(f"Image-only mode requires valid PNG signature: {path.name}")
    items = body.get("input")
    image_item_count = 0
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type", "")).lower()
            mime = str(item.get("mime_type", "")).lower()
            if item_type == "video" or mime.startswith("video/"):
                raise ValueError("Image-only mode rejects video input items.")
            if item_type == "audio" or mime.startswith("audio/"):
                raise ValueError("Image-only mode rejects standalone audio input items.")
            if item_type == "image" or mime.startswith("image/"):
                image_item_count += 1
                if mime != "image/png":
                    raise ValueError(f"Image-only mode requires image/png mime_type, got {mime!r}.")
                item_path = item.get("path")
                if item_path and Path(str(item_path)).suffix.lower() != ".png":
                    raise ValueError(f"Image-only mode rejects non-PNG image path: {item_path}")
                raw_b64 = item.get("data")
                if isinstance(raw_b64, str) and raw_b64:
                    try:
                        decoded_prefix = base64.b64decode(raw_b64[:16], validate=False)
                    except Exception as exc:
                        raise ValueError("Image-only mode received invalid base64 image payload.") from exc
                    if not decoded_prefix.startswith(PNG_SIGNATURE):
                        raise ValueError("Image-only mode requires valid PNG signature in inline image data.")
    if len(asset_paths) > MAX_IMAGE_REFS or image_item_count > MAX_IMAGE_REFS:
        raise ValueError(f"Image-only mode allows at most {MAX_IMAGE_REFS} reference images per request.")
    if operation == "boundary":
        if (asset_paths and len(asset_paths) != 2) or (image_item_count and image_item_count != 2) or (
            not asset_paths and not image_item_count
        ):
            raise ValueError("Boundary operation requires exactly 2 PNG reference images.")
    fmt = body.get("response_format") or {}
    if isinstance(fmt, dict) and fmt.get("type") == "video":
        _validate_video_format(fmt, operation=operation)


def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def build_image_only_request_body(prompt: str, image_paths: list[Path], duration_s: int,
                                  resolution: str, aspect_ratio: str = "9:16",
                                  operation: str = "reference_images") -> dict:
    """Build and validate a metadata-only (no base64 blobs) image-only Omni request body."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")
    if isinstance(duration_s, bool) or not isinstance(duration_s, int):
        raise ValueError("duration_s must be an integer number of seconds.")
    paths = [Path(p) for p in image_paths]
    content = [{"type": "text", "text": prompt}]
    for path in paths:
        entry = {"type": "image", "mime_type": "image/png", "path": str(path)}
        if path.suffix.lower() == ".png" and path.is_file():
            file_hash, file_size = _sha256_file(path)
            entry["sha256"] = file_hash
            entry["size_bytes"] = file_size
        content.append(entry)
    fmt = {
        "type": "video",
        "duration": f"{duration_s}s",
        "resolution": resolution,
        "aspect_ratio": aspect_ratio,
    }
    body = {
        "model": MODEL,
        "input": content,
        "response_format": fmt,
        "store": True,
        "background": True,
    }
    validate_image_only_payload(body, paths, operation=operation, image_only=True)
    return body


def digest(value: object) -> str:
    data = value if isinstance(value, bytes) else json.dumps(value, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def amount(row: dict) -> D:
    actual = row.get("actual_usd")
    if actual not in (None, ""):
        return _to_decimal(actual, "actual_usd")
    return _to_decimal(row["reserve_usd"], "reserve_usd")


def metered(usage: dict, is_text_only: bool = False) -> D | None:
    """Compute exact metered USD from provider Usage using strict Decimal arithmetic.

    Thought tokens are billed at the text output rate ($9/1M). Returns None whenever
    modality breakdown is missing on a non-text call so the conservative reservation stays held.
    """
    if not isinstance(usage, dict) or usage.get("total_input_tokens") is None:
        return None
    total_output = usage.get("total_output_tokens")
    if total_output is None:
        return None
    outputs = usage.get("output_tokens_by_modality") or []
    if not outputs:
        if not is_text_only:
            return None
        video = 0
    else:
        video = sum(
            int(x.get("tokens") or 0)
            for x in outputs
            if isinstance(x, dict) and str(x.get("modality") or "").lower() == "video"
        )
    thought = int(usage.get("total_thought_tokens") or 0)
    tool_use = int(usage.get("total_tool_use_tokens") or 0)
    text = int(total_output) - video + thought
    if text < 0 or video < 0:
        return None
    inputs = int(usage["total_input_tokens"]) + tool_use
    if inputs < 0:
        return None
    return cost(inputs, text, video)


def estimate_request_cost(
    stage: str,
    prompt_bytes: int,
    image_count: int = 0,
    video_seconds_inputs: list[float] | None = None,
    resolution: str = "",
    seconds: int = 0,
    previous: str = "",
    max_output_tokens: int | None = None,
) -> dict:
    """Calculate strict Decimal estimate and conservative reservation for one Omni request."""
    if prompt_bytes < 0 or image_count < 0 or seconds < 0:
        raise ValueError("Token/media estimation counts must be non-negative.")
    vid_in_tokens = sum(
        int(float(sec) * VIDEO_INPUT_TOKENS_PER_SEC_ESTIMATE + VIDEO_INPUT_TOKENS_PER_SEC_ESTIMATE)
        for sec in (video_seconds_inputs or [])
    )
    img_in_tokens = image_count * IMAGE_INPUT_TOKENS_ESTIMATE
    inputs = int(prompt_bytes) + img_in_tokens + vid_in_tokens

    plan_kind = planning_stage(stage)
    if resolution:
        if resolution not in RATES:
            raise ValueError(f"Invalid resolution {resolution!r}. Allowed: {sorted(RATES)}.")
        video_out_tokens = RATES[resolution] * int(seconds)
        expected = cost(inputs, 0, video_out_tokens)
        if previous:
            reserve = HISTORY_OR_UNCAPPED_RESERVE_USD
            reserve_basis = "official_context_and_4k_video_bounds_for_prior_history"
        else:
            reserve = cost(inputs + ENVELOPE_TOKENS_ESTIMATE, 0, video_out_tokens) * FRESH_VIDEO_RESERVE_MULTIPLIER
            reserve_basis = "local_input_estimate_plus_documented_video_rate_times_1.25_safety_margin"
        text_out_bound = 0
    elif plan_kind is not None:
        text_out_bound = int(PLANNING_LIMITS[plan_kind])
        video_out_tokens = 0
        expected = cost(inputs, 0, 0)
        reserve = cost(inputs + ENVELOPE_TOKENS_ESTIMATE, text_out_bound, 0)
        reserve_basis = "local_input_byte_and_image_upper_bound_plus_stage_max_output_tokens"
    elif previous or max_output_tokens is None:
        text_out_bound = 0
        video_out_tokens = 0
        expected = cost(inputs, 0, 0)
        reserve = HISTORY_OR_UNCAPPED_RESERVE_USD
        reserve_basis = "official_context_and_4k_video_bounds_for_uncapped_or_history_call"
    else:
        text_out_bound = int(max_output_tokens)
        video_out_tokens = 0
        expected = cost(inputs, text_out_bound, 0)
        reserve = cost(inputs + ENVELOPE_TOKENS_ESTIMATE, text_out_bound, 0)
        reserve_basis = "local_input_upper_bound_plus_explicit_max_output_tokens"

    return {
        "stage": stage,
        "token_basis": TOKEN_BASIS_ESTIMATED,
        "reserve_basis": reserve_basis,
        "input_tokens_estimated": inputs,
        "image_input_tokens_estimated": img_in_tokens,
        "video_input_tokens_estimated": vid_in_tokens,
        "text_output_tokens_bound": text_out_bound,
        "video_output_tokens_documented": video_out_tokens,
        "estimate_usd": expected,
        "reserve_usd": reserve,
    }


def estimate_planning_budget(
    plan: dict,
    fx: D | None = None,
    planning_cap_inr: D | None = None,
    batch_size: int = 6,
    include_author: bool = False,
    include_continuity: bool | None = None,
    analysis_image_count: int | None = None,
) -> dict:
    """Compute upfront itemized estimated vs reserved planning cost across all batches."""
    takes = plan.get("takes") or []
    take_count = len(takes)
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if include_continuity is None:
        include_continuity = "continuity" in PLANNING_LIMITS

    fx_rate = _current_fx(fx)
    cap_inr = PLANNING_INR if planning_cap_inr is None else _to_decimal(planning_cap_inr, "planning_cap_inr")

    sheet_counts = []
    if take_count <= batch_size:
        sheet_counts = [take_count] if take_count else [0]
    else:
        for i in range(0, take_count, batch_size):
            sheet_counts.append(min(batch_size, take_count - i))

    multi_batch = len(sheet_counts) > 1
    avg_prompt_bytes = (
        int(sum(len(str(t.get("prompt") or "").encode("utf-8")) for t in takes) / take_count)
        if take_count
        else 1024
    )

    stages_spec: list[tuple[str, int, int, int]] = []
    # (stage_name, est_prompt_bytes, image_count, est_typical_output_tokens)
    if include_author:
        stages_spec.append(("author", 600, 0, min(500, PLANNING_LIMITS["author"])))

    for idx, count in enumerate(sheet_counts, 1):
        suffix = f"_b{idx}" if multi_batch else ""
        brief_bytes = max(1200, count * 650)
        analysis_bytes = max(2400, count * 1100)
        prompts_bytes = max(2400, count * max(900, avg_prompt_bytes))
        stages_spec.append((f"analysis{suffix}", brief_bytes, count, min(1600, PLANNING_LIMITS["analysis"])))
        stages_spec.append((f"direction{suffix}", brief_bytes + analysis_bytes, count, min(3200, PLANNING_LIMITS["direction"])))
        stages_spec.append((f"verification{suffix}", brief_bytes + prompts_bytes, count, min(900, PLANNING_LIMITS["verification"])))

    if include_continuity and "continuity" in PLANNING_LIMITS:
        cont_bytes = max(2000, take_count * 400)
        stages_spec.append(("continuity", cont_bytes, min(MAX_IMAGE_REFS, take_count), min(1200, PLANNING_LIMITS["continuity"])))

    itemized = []
    total_est_usd = D(0)
    total_res_usd = D(0)
    for stage_name, est_bytes, img_cnt, est_out_tok in stages_spec:
        est = estimate_request_cost(stage_name, est_bytes, image_count=img_cnt)
        typical_usd = cost(est["input_tokens_estimated"], est_out_tok, 0)
        reserve_usd = est["reserve_usd"]
        total_est_usd += typical_usd
        total_res_usd += reserve_usd
        item = {
            "stage": stage_name,
            "image_count": img_cnt,
            "estimated_input_tokens": est["input_tokens_estimated"],
            "estimated_output_tokens": est_out_tok,
            "max_output_tokens": est["text_output_tokens_bound"],
            "estimated_usd": _round_usd(typical_usd),
            "reserved_usd": _round_usd(reserve_usd),
        }
        if fx_rate > 0:
            item["estimated_inr"] = _round_inr(typical_usd * fx_rate)
            item["reserved_inr"] = _round_inr(reserve_usd * fx_rate)
        itemized.append(item)

    # Optional separate accounting for full analysis frame set (e.g. 48 adaptive PNGs)
    full_analysis_images_usd = None
    full_analysis_images_inr = None
    if analysis_image_count is not None and analysis_image_count >= 0:
        full_analysis_images_usd = cost(analysis_image_count * IMAGE_INPUT_TOKENS_ESTIMATE, 0, 0)
        if fx_rate > 0:
            full_analysis_images_inr = full_analysis_images_usd * fx_rate

    total_est_inr = total_est_usd * fx_rate if fx_rate > 0 else None
    total_res_inr = total_res_usd * fx_rate if fx_rate > 0 else None
    exceeds_default = bool(total_res_inr is not None and total_res_inr > PLANNING_INR)
    exceeds_configured = bool(total_res_inr is not None and total_res_inr > cap_inr)
    warning = None
    if exceeds_default:
        suggested = math.ceil(float(total_res_inr))
        warning = (
            f"Projected multi-batch planning reservation INR {_round_inr(total_res_inr):.2f} "
            f"(estimated typical INR {_round_inr(total_est_inr):.2f}) exceeds the default INR {PLANNING_INR} "
            f"planning cap across {len(sheet_counts)} batch(es) ({len(itemized)} call(s)). "
            f"Pre-flight validation will block paid planning before Batch 1 unless you explicitly opt in "
            f"with --max-planning-inr {suggested} or reduce batches."
        )

    result = {
        "token_basis": TOKEN_BASIS_ESTIMATED,
        "batch_count": len(sheet_counts),
        "batch_sheet_counts": sheet_counts,
        "call_count": len(itemized),
        "default_cap_inr": float(PLANNING_INR),
        "configured_cap_inr": float(cap_inr),
        "exceeds_default_cap": exceeds_default,
        "exceeds_configured_cap": exceeds_configured,
        "warning": warning,
        "total_estimated_usd": _round_usd(total_est_usd),
        "total_reserved_usd": _round_usd(total_res_usd),
        "total_estimated_usd_exact": str(total_est_usd),
        "total_reserved_usd_exact": str(total_res_usd),
        "stages": itemized,
    }
    if fx_rate > 0:
        result["total_estimated_inr"] = _round_inr(total_est_inr)
        result["total_reserved_inr"] = _round_inr(total_res_inr)
    if full_analysis_images_usd is not None:
        result["analysis_frame_set_input_only"] = {
            "image_count": analysis_image_count,
            "estimated_input_tokens": analysis_image_count * IMAGE_INPUT_TOKENS_ESTIMATE,
            "usd": _round_usd(full_analysis_images_usd),
            **({"inr": _round_inr(full_analysis_images_inr)} if full_analysis_images_inr is not None else {}),
        }
    return result


def build_budget_report(
    plan: dict,
    fx: D | None = None,
    fx_date: str = "",
    planning_cap_inr: D | None = None,
    analysis_image_count: int | None = None,
    qa_output_tokens_est: int = 1000,
    batch_size: int = 6,
    pilot_take_ids: list[str] | None = None,
) -> dict:
    """Build a complete strict-Decimal budget_report.json dictionary."""
    fx_rate, used_fx_date = _current_fx_and_date(fx=fx, fx_date=fx_date or None)
    takes = plan.get("takes") or []
    fps = D(str(plan.get("fps") or 24))
    total_frames = int(plan.get("frames") or sum(int(t["end"]) - int(t["start"]) for t in takes))
    retained_s = D(total_frames) / fps if fps > 0 else D(0)
    generated_s = sum(int(t["seconds"]) for t in takes)
    wasted_s = max(D(0), D(generated_s) - retained_s)
    util_pct = (retained_s / D(generated_s) * D(100)) if generated_s > 0 else D(0)

    png_count = 0
    video_ref_count = 0
    prompt_bytes_total = 0
    for take in takes:
        prompt_bytes_total += len(str(take.get("prompt") or "").encode("utf-8"))
        for asset in take.get("assets") or []:
            if str(asset).lower().endswith((".mp4", ".mov", ".webm", ".mkv")):
                video_ref_count += 1
            else:
                png_count += 1

    gen_ref_tokens = png_count * IMAGE_INPUT_TOKENS_ESTIMATE
    gen_input_tokens = gen_ref_tokens + prompt_bytes_total

    def _money_pair(usd_val: D) -> dict:
        out = {"usd": _round_usd(usd_val)}
        if fx_rate > 0:
            out["inr"] = _round_inr(usd_val * fx_rate)
        return out

    def _pass_breakdown(res: str) -> dict:
        est_usd = D(0)
        res_usd = D(0)
        vid_only_usd = D(0)
        for take in takes:
            p_bytes = len(str(take.get("prompt") or "").encode("utf-8"))
            img_n = sum(1 for a in (take.get("assets") or []) if not str(a).lower().endswith((".mp4", ".mov", ".webm", ".mkv")))
            e = estimate_request_cost("gen", p_bytes, image_count=img_n, resolution=res, seconds=int(take["seconds"]))
            est_usd += e["estimate_usd"]
            res_usd += e["reserve_usd"]
            vid_only_usd += cost(0, 0, int(take["seconds"]) * RATES[res])
        return {
            "video_output_only": _money_pair(vid_only_usd),
            "estimated_with_inputs": _money_pair(est_usd),
            "reserved_with_25pct_margin": _money_pair(res_usd),
            "estimated_usd_exact": str(est_usd),
            "reserved_usd_exact": str(res_usd),
        }

    draft_360 = _pass_breakdown("360p")
    final_720 = _pass_breakdown("720p")
    final_1080 = _pass_breakdown("1080p")

    planning_summary = estimate_planning_budget(
        plan,
        fx=fx_rate if fx_rate > 0 else None,
        planning_cap_inr=planning_cap_inr,
        batch_size=batch_size,
        analysis_image_count=analysis_image_count,
    )

    # QA estimate: up to 6 PNGs per take (3 generated review frames + up to 3 source refs) + prompt + est output tokens
    qa_est_usd = D(0)
    qa_uncapped_res_usd = D(0)
    for take in takes:
        refs_n = min(3, sum(1 for a in (take.get("assets") or []) if str(a).lower().endswith(".png")))
        qa_imgs = 3 + refs_n
        qa_bytes = len(str(take.get("prompt") or "").encode("utf-8")) + 160
        qa_est_usd += cost(qa_bytes + qa_imgs * IMAGE_INPUT_TOKENS_ESTIMATE, qa_output_tokens_est, 0)
        qa_uncapped_res_usd += HISTORY_OR_UNCAPPED_RESERVE_USD

    plan_est_usd = _to_decimal(planning_summary["total_estimated_usd_exact"], "plan_est_usd")
    plan_res_usd = _to_decimal(planning_summary["total_reserved_usd_exact"], "plan_res_usd")
    draft_est_usd = _to_decimal(draft_360["estimated_usd_exact"], "draft_est_usd")
    draft_res_usd = _to_decimal(draft_360["reserved_usd_exact"], "draft_res_usd")
    final720_est_usd = _to_decimal(final_720["estimated_usd_exact"], "final720_est_usd")
    final720_res_usd = _to_decimal(final_720["reserved_usd_exact"], "final720_res_usd")

    rec_est_usd = plan_est_usd + draft_est_usd + final720_est_usd + qa_est_usd
    rec_res_usd = plan_res_usd + draft_res_usd + final720_res_usd + qa_est_usd

    report = {
        "model": MODEL,
        "fx_inr": float(fx_rate) if fx_rate > 0 else None,
        "fx_date": used_fx_date or None,
        "token_basis": TOKEN_BASIS_ESTIMATED,
        "pricing_basis": PRICING_METADATA,
        "timeline_summary": {
            "take_count": len(takes),
            "generated_seconds": generated_s,
            "retained_seconds": float(_quantize(retained_s, "0.0001")),
            "wasted_seconds": float(_quantize(wasted_s, "0.0001")),
            "utilization_pct": float(_quantize(util_pct, "0.01")),
            "video_ref_clips": video_ref_count,
            "gen_ref_image_count": png_count,
            "estimated_gen_ref_input_tokens": gen_ref_tokens,
            "estimated_prompt_input_tokens": prompt_bytes_total,
            "estimated_total_gen_input_tokens": gen_input_tokens,
        },
        "planning": planning_summary,
        "generation_inputs_only": _money_pair(cost(gen_input_tokens, 0, 0)),
        "generation_ref_images_input_only": _money_pair(cost(gen_ref_tokens, 0, 0)),
        "draft_360p": draft_360,
        "final_720p": final_720,
        "final_1080p": final_1080,
        "automated_qa": {
            "estimated": _money_pair(qa_est_usd),
            "uncapped_ledger_reserve": _money_pair(qa_uncapped_res_usd),
            "note": "Estimated at 1,000 text output tokens/take; live uncapped QA reserves $3.324288/call.",
        },
        "correction_reserves": {
            "max_corrections_per_take": 1,
            "one_draft_correction_all_takes": _money_pair(draft_est_usd),
            "one_draft_correction_all_takes_reserved": _money_pair(draft_res_usd),
            "one_720p_correction_all_takes": _money_pair(final720_est_usd),
            "one_720p_correction_all_takes_reserved": _money_pair(final720_res_usd),
        },
        "recommended_full_run_plan_draft_720p_qa": {
            "estimated": _money_pair(rec_est_usd),
            "reserved_excluding_uncapped_qa": _money_pair(rec_res_usd),
            "with_one_draft_correction_estimated": _money_pair(rec_est_usd + draft_est_usd),
        },
    }

    if pilot_take_ids:
        selected = [t for t in takes if t.get("id") in set(pilot_take_ids)]
        p_draft_est = D(0)
        p_draft_res = D(0)
        p_720_est = D(0)
        p_720_res = D(0)
        for t in selected:
            pb = len(str(t.get("prompt") or "").encode("utf-8"))
            im = sum(1 for a in (t.get("assets") or []) if not str(a).lower().endswith((".mp4", ".mov", ".webm", ".mkv")))
            ed = estimate_request_cost("pilot-draft", pb, image_count=im, resolution="360p", seconds=int(t["seconds"]))
            ef = estimate_request_cost("pilot-720p", pb, image_count=im, resolution="720p", seconds=int(t["seconds"]))
            p_draft_est += ed["estimate_usd"]
            p_draft_res += ed["reserve_usd"]
            p_720_est += ef["estimate_usd"]
            p_720_res += ef["reserve_usd"]
        report["pilot_budget"] = {
            "take_ids": [t["id"] for t in selected],
            "generated_seconds": sum(int(t["seconds"]) for t in selected),
            "draft_360p_estimated": _money_pair(p_draft_est),
            "draft_360p_reserved": _money_pair(p_draft_res),
            "final_720p_estimated": _money_pair(p_720_est),
            "final_720p_reserved": _money_pair(p_720_res),
            "draft_plus_one_correction_reserved": _money_pair(p_draft_res * 2),
        }

    return report


class _WaveSpeedOutputVideo:
    def __init__(self, data: str):
        self.data = data


class _WaveSpeedResponse:
    def __init__(self, task_id: str, status: str, output_video_b64: str | None = None,
                 output_text: str | None = None, usage=None):
        self.id = task_id
        self.status = status
        self.output_video = _WaveSpeedOutputVideo(output_video_b64) if output_video_b64 else None
        self.output_text = output_text
        self.usage = usage


class _WaveSpeedInteractions:
    BASE_URL = "https://api.wavespeed.ai/api/v3"

    def __init__(self, api_key: str):
        self._api_key = api_key

    def _request_json(self, method: str, url: str, payload: dict | None = None) -> dict:
        import urllib.request
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def create(self, **body) -> _WaveSpeedResponse:
        fmt = body.get("response_format") or {}
        if fmt.get("type") != "video":
            raise ValueError(
                "WaveSpeed only supports video generation; set GEMINI_API_KEY for text/JSON planning "
                "or use offline Stage E prompts."
            )
        prompt_parts = []
        image_uris = []
        for item in body.get("input") or []:
            if item.get("type") == "text":
                prompt_parts.append(item.get("text", ""))
            elif item.get("type") == "image":
                mime = item.get("mime_type") or "image/png"
                image_uris.append(f"data:{mime};base64,{item['data']}")
        prompt = "\n".join(p for p in prompt_parts if p).strip()
        duration_str = str(fmt.get("duration") or "3s").rstrip("s")
        duration = int(duration_str)
        resolution = fmt.get("resolution") or "360p"
        aspect_ratio = fmt.get("aspect_ratio") or "9:16"
        task = ((body.get("generation_config") or {}).get("video_config") or {}).get("task", "")

        if task == "image_to_video" or (len(image_uris) == 2 and duration <= 10 and not task):
            endpoint = f"{self.BASE_URL}/google/gemini-omni-1.2-flash/image-to-video"
            payload = {
                "prompt": prompt,
                "image": image_uris[0],
                "duration": duration,
                "resolution": resolution,
                "aspect_ratio": aspect_ratio,
            }
            if len(image_uris) == 2:
                payload["last_image"] = image_uris[1]
        elif image_uris:
            endpoint = f"{self.BASE_URL}/google/gemini-omni-1.2-flash/reference-to-video"
            payload = {
                "prompt": prompt,
                "images": image_uris,
                "duration": duration,
                "resolution": resolution,
                "aspect_ratio": aspect_ratio,
            }
        else:
            endpoint = f"{self.BASE_URL}/google/gemini-omni-1.2-flash/text-to-video"
            payload = {
                "prompt": prompt,
                "duration": duration,
                "resolution": resolution,
                "aspect_ratio": aspect_ratio,
            }

        res = self._request_json("POST", endpoint, payload)
        data = res.get("data") or {}
        task_id = data.get("id")
        if not task_id:
            raise ValueError(f"WaveSpeed returned no task ID: {res}")
        return _WaveSpeedResponse(task_id=task_id, status="in_progress")

    def get(self, task_id: str) -> _WaveSpeedResponse:
        import urllib.request
        url = f"{self.BASE_URL}/predictions/{task_id}/result"
        res = self._request_json("GET", url)
        data = res.get("data") or {}
        raw_status = str(data.get("status") or "").lower()
        if raw_status in ("created", "processing", "queued", "in_progress", "pending"):
            return _WaveSpeedResponse(task_id=task_id, status="in_progress")
        if raw_status == "completed":
            outputs = data.get("outputs") or []
            if not outputs:
                raise ValueError(f"WaveSpeed completed without outputs: {res}")
            req = urllib.request.Request(outputs[0], method="GET")
            with urllib.request.urlopen(req, timeout=120) as resp:
                video_b64 = base64.b64encode(resp.read()).decode("ascii")
            return _WaveSpeedResponse(task_id=task_id, status="completed", output_video_b64=video_b64)
        return _WaveSpeedResponse(task_id=task_id, status="failed")


class WaveSpeedClient:
    def __init__(self, api_key: str):
        self.interactions = _WaveSpeedInteractions(api_key)


def create_client():
    provider = (os.getenv("OMNI_PROVIDER") or "").strip().lower()
    ws_key = os.getenv("WAVESPEED_API_KEY")
    gem_key = os.getenv("GEMINI_API_KEY")
    if provider == "wavespeed" or (ws_key and provider != "google"):
        if not ws_key:
            raise ValueError("Set WAVESPEED_API_KEY for WaveSpeed live use.")
        return WaveSpeedClient(ws_key)
    if not gem_key:
        raise ValueError("Set GEMINI_API_KEY (or WAVESPEED_API_KEY) for live use.")
    sdk_dir = ROOT / ".sdk"
    if sdk_dir.is_dir():
        sdk_str = str(sdk_dir)
        if sdk_str not in sys.path:
            sys.path.insert(0, sdk_str)
    from google import genai
    return genai.Client(api_key=gem_key, vertexai=False,
                        http_options={"retry_options": {"attempts": 1}})


class Session:
    def __init__(self, folder: Path, args, client=None):
        self.folder = Path(folder)
        self.args = args
        self.path = self.folder / "cost_log.json"
        self.rows = _read_ledger(self.path)
        self.client = client

    def effective_planning_inr(self) -> D:
        return effective_planning_inr(self.args)

    # Alias for callers preferring planning_cap_inr()
    planning_cap_inr = effective_planning_inr

    def committed(self) -> D:
        return sum((amount(row) for row in self.rows), D(0))

    def planning_spend(self) -> D:
        total = D(0)
        for row in self.rows:
            if not planning_stage(row.get("stage", "")):
                continue
            amt = amount(row)
            if amt == 0:
                continue
            raw_fx = row.get("fx")
            if raw_fx in (None, ""):
                raise ValueError(f"Missing FX rate on planning ledger row {row.get('stage')!r}.")
            row_fx = _to_decimal(raw_fx, "row.fx")
            if not row_fx.is_finite() or row_fx <= 0:
                raise ValueError(f"Invalid FX rate {raw_fx!r} on planning ledger row {row.get('stage')!r}.")
            total += amt * row_fx
        return total

    def has_unconfirmed_submissions(self) -> list[dict]:
        return [row for row in self.rows if row.get("status") == "submitting"]

    def pending_interactions(self) -> list[dict]:
        return [row for row in self.rows if row.get("status") == "pending"]

    def reconcile_summary(self) -> dict:
        counts = {"done": 0, "pending": 0, "submitting": 0, "failed": 0, "rejected": 0}
        for row in self.rows:
            st = row.get("status", "")
            if st in counts:
                counts[st] += 1
            if row.get("rejected") and not row.get("id"):
                counts["rejected"] += 1
        return {
            "committed_usd": str(self.committed()),
            "planning_spend_inr": str(self.planning_spend()),
            "planning_cap_inr": str(self.effective_planning_inr()),
            "counts": counts,
            "blocked_by_unconfirmed": counts["submitting"] > 0,
            "has_pending_resumable": counts["pending"] > 0,
        }

    def preflight_planning_cap(
        self,
        stages: list[tuple[str, int, int] | dict],
        force_replan: bool = False,
    ) -> dict:
        """Validate total planning reservations across ALL planned batches BEFORE submitting Batch 1.

        Prevents a multi-batch planning run from spending Batch 1 and then failing midway on Batch 2.
        Pass force_replan=True (or per-stage 'key' in dicts) when re-planning after prompt edits so
        prior 'done' stages with stale prompts are NOT treated as already accounted for.
        """
        args = self.args
        if getattr(args, "plan_only", False):
            raise ValueError("Offline mode (--plan-only) prevents paid planning submission.")
        if not getattr(args, "approve_planning", False):
            raise ValueError("Missing spending approval (--approve-planning) for planning stage.")
        max_usd = _to_decimal(getattr(args, "max_usd", 0), "max_usd")
        if not max_usd.is_finite() or max_usd <= 0:
            raise ValueError("Set a positive --max-usd cap.")
        fx, fx_date = _current_fx_and_date()
        if not fx.is_finite() or fx <= 0 or not fx_date:
            raise ValueError("Set positive USD_INR and FX_DATE for the INR planning cap.")
        cap_inr = self.effective_planning_inr()

        if self.has_unconfirmed_submissions():
            raise ValueError("Unconfirmed submission. Reconcile with provider before continuing.")
        committed_stages = {
            row.get("stage") for row in self.rows if row.get("status") in ("done", "pending")
        }
        committed_stage_keys = {
            (row.get("stage"), row.get("key"))
            for row in self.rows
            if row.get("status") in ("done", "pending") and row.get("key")
        }
        remaining_reserve_usd = D(0)
        planned_items = []
        for entry in stages:
            stage_key = None
            if isinstance(entry, dict):
                stage_name = str(entry["stage"])
                prompt_bytes = int(entry.get("prompt_bytes", 0))
                image_count = int(entry.get("image_count", 0))
                stage_key = entry.get("key")
            else:
                stage_name, prompt_bytes, image_count = entry
                stage_name = str(stage_name)
                prompt_bytes = int(prompt_bytes)
                image_count = int(image_count)
            plan_kind = planning_stage(stage_name)
            if plan_kind is None:
                raise ValueError(f"Unknown planning stage in preflight: {stage_name!r}.")
            if force_replan:
                already_accounted = False
            elif stage_key:
                already_accounted = (stage_name, stage_key) in committed_stage_keys
            else:
                already_accounted = stage_name in committed_stages
            est = estimate_request_cost(stage_name, prompt_bytes, image_count=image_count)
            res_usd = D(0) if already_accounted else est["reserve_usd"]
            remaining_reserve_usd += res_usd
            planned_items.append({
                "stage": stage_name,
                "already_done": already_accounted,
                "image_count": image_count,
                "estimated_input_tokens": est["input_tokens_estimated"],
                "max_output_tokens": est["text_output_tokens_bound"],
                "reserve_usd": str(res_usd),
                "reserve_inr": str(_quantize(res_usd * fx, "0.01")),
            })

        committed_planning_inr = self.planning_spend()
        remaining_inr = remaining_reserve_usd * fx
        projected_planning_inr = committed_planning_inr + remaining_inr
        if projected_planning_inr > cap_inr:
            suggested = math.ceil(float(projected_planning_inr))
            raise ValueError(
                f"Pre-flight INR {cap_inr} planning cap would be exceeded: projected INR "
                f"{_quantize(projected_planning_inr, '0.01')} (committed INR "
                f"{_quantize(committed_planning_inr, '0.01')} + remaining reserve INR "
                f"{_quantize(remaining_inr, '0.01')} across {sum(1 for x in planned_items if not x['already_done'])} "
                f"remaining stage(s)) exceeds configured INR {cap_inr} cap (default INR {PLANNING_INR}). "
                f"No request submitted. Pass explicit --max-planning-inr {suggested} or reduce batches."
            )

        projected_run_usd = self.committed() + remaining_reserve_usd
        if projected_run_usd > max_usd:
            raise ValueError(
                f"Pre-flight --max-usd cap exceeded: projected {money(projected_run_usd, fx=fx, fx_date=fx_date)} "
                f"exceeds cap {money(max_usd, fx=fx, fx_date=fx_date)}. No request submitted."
            )

        return {
            "ok": True,
            "committed_planning_inr": str(_quantize(committed_planning_inr, "0.01")),
            "remaining_reserve_usd": str(remaining_reserve_usd),
            "remaining_reserve_inr": str(_quantize(remaining_inr, "0.01")),
            "projected_planning_inr": str(_quantize(projected_planning_inr, "0.01")),
            "default_cap_inr": str(PLANNING_INR),
            "configured_cap_inr": str(cap_inr),
            "exceeds_default_cap": projected_planning_inr > PLANNING_INR,
            "fx": str(fx),
            "fx_date": fx_date,
            "stages": planned_items,
        }

    # Alias for callers preferring validate_planning_budget()
    validate_planning_budget = preflight_planning_cap

    def call(self, stage: str, prompt: str, assets: list[Path], output: Path,
             resolution: str = "", seconds: int = 0, previous: str = "") -> str:
        """Submit one bounded interaction or recover by ID. Unknown POSTs stay blocked."""
        args = self.args
        image_only = bool(getattr(args, "image_only", False))
        operation = getattr(args, "_current_operation", "")
        plan_kind = planning_stage(stage)
        planning = plan_kind is not None

        if getattr(args, "plan_only", False):
            raise ValueError("Offline mode prevents submission.")
        if getattr(args, "dry_run", False) and (resolution or not planning):
            raise ValueError("Offline mode prevents submission.")
        if not (getattr(args, "approve_spend", False) if resolution else getattr(args, "approve_planning", False)):
            raise ValueError("Missing spending approval for this stage.")
        if assets and not getattr(args, "allow_reference_upload", False):
            raise ValueError("Media submission requires --allow-reference-upload.")
        max_usd = _to_decimal(getattr(args, "max_usd", 0), "max_usd")
        if not max_usd.is_finite() or max_usd <= 0:
            raise ValueError("Set a positive --max-usd cap.")
        if image_only and previous:
            raise ValueError("Image-only mode rejects previous_interaction_id to avoid implicit video history.")
        if image_only and str(operation or "").lower() == "extend":
            raise ValueError("Image-only mode rejects video extend operations.")

        assets = [Path(p) for p in assets]
        output = Path(output)
        if resolution:
            if resolution not in RATES:
                raise ValueError(f"Invalid resolution {resolution!r}. Allowed: {sorted(RATES)}.")
            if isinstance(seconds, bool) or not isinstance(seconds, int):
                raise ValueError("Video duration must be an integer number of seconds.")
            max_s = 10 if operation == "boundary" else 15
            if not (3 <= seconds <= max_s):
                raise ValueError(f"Video duration {seconds}s outside allowed 3s..{max_s}s range.")

        if planning:
            if resolution or previous or any(p.suffix.lower() != ".png" for p in assets):
                raise ValueError("Planning permits only text and PNG inputs.")

        if image_only:
            # Fail fast BEFORE reading/base64-encoding large files or touching the ledger.
            if len(assets) > MAX_IMAGE_REFS:
                raise ValueError(f"Image-only mode allows at most {MAX_IMAGE_REFS} reference images per request.")
            for path in assets:
                if path.suffix.lower() != ".png":
                    raise ValueError(f"Image-only mode rejects non-PNG asset: {path.name}")
                if not path.is_file():
                    raise ValueError(f"Image-only mode requires an existing PNG file: {path.name}")

        content = [{"type": "text", "text": prompt}]
        prompt_bytes = len(prompt.encode("utf-8"))
        prompt_hash = digest(prompt.encode("utf-8"))
        inputs = prompt_bytes
        asset_digests = []
        for path in assets:
            data = path.read_bytes()
            asset_digests.append(digest(data))
            video = path.suffix.lower() == ".mp4"
            if not video and not data.startswith(PNG_SIGNATURE):
                raise ValueError("Expected PNG reference.")
            inputs += (
                int(probe(path)["seconds"] * VIDEO_INPUT_TOKENS_PER_SEC_ESTIMATE + VIDEO_INPUT_TOKENS_PER_SEC_ESTIMATE)
                if video
                else IMAGE_INPUT_TOKENS_ESTIMATE
            )
            content.append({
                "type": "video" if video else "image",
                "mime_type": "video/mp4" if video else "image/png",
                "data": base64.b64encode(data).decode(),
            })
        if sum(len(x.get("data", "")) for x in content) > 19_000_000:
            raise ValueError("Inline media too large. Reduce the approved assets.")

        fmt = {"type": "text"}
        if resolution:
            fmt = dict(type="video", duration=f"{seconds}s", resolution=resolution, aspect_ratio="9:16")
        body = dict(model=MODEL, input=content, response_format=fmt, store=True, background=True)
        if planning:
            body["generation_config"] = {"max_output_tokens": PLANNING_LIMITS[plan_kind]}
        if previous:
            body["previous_interaction_id"] = previous

        validate_image_only_payload(body, assets, operation=operation, image_only=image_only)

        key = digest([stage, MODEL, prompt, fmt, asset_digests, previous, body.get("generation_config")])
        keys = {key, digest([stage, body])}
        # A confirmed pre-ID rejection must never shadow a later accepted submission.
        row = next((item for item in reversed(self.rows) if item["key"] in keys
                    and not (item.get("rejected") and not item.get("id"))), None)
        if row and row["status"] == "done":
            if output.exists() and digest(output.read_bytes()) == row["hash"]:
                return row["id"]
            raise ValueError("Cached media changed or missing. Restore it before proceeding.")
        if any(item["status"] == "submitting" for item in self.rows):
            raise ValueError("Unconfirmed submission. Reconcile with provider before continuing.")
        if any(item["status"] == "pending" and item["key"] not in keys for item in self.rows):
            raise ValueError("Resume the pending request with its original settings first.")
        if row and row["status"] == "failed":
            raise ValueError("Provider job failed. Check cost_log.json before requesting a correction.")

        expected = cost(inputs, 0, RATES.get(resolution, 0) * seconds)
        # Estimates include a conservative 25% margin; prior conversation or uncapped QA uses official bounds.
        if previous or not resolution:
            reserve = HISTORY_OR_UNCAPPED_RESERVE_USD
            reserve_basis = "official_context_and_4k_video_bounds_for_uncapped_or_history_call"
        else:
            reserve = cost(inputs + ENVELOPE_TOKENS_ESTIMATE, 0, RATES[resolution] * seconds) * FRESH_VIDEO_RESERVE_MULTIPLIER
            reserve_basis = "local_input_estimate_plus_documented_video_rate_times_1.25_safety_margin"

        fx, fx_date = _current_fx_and_date()
        if planning and not row:
            if not fx.is_finite() or fx <= 0 or not fx_date:
                raise ValueError("Set positive USD_INR and FX_DATE for the INR planning cap.")
            # Allow one token per prompt byte, image inputs, envelope, and capped output.
            reserve = cost(inputs + ENVELOPE_TOKENS_ESTIMATE, PLANNING_LIMITS[plan_kind], 0)
            reserve_basis = "local_input_byte_and_image_upper_bound_plus_stage_max_output_tokens"
            cap_inr = self.effective_planning_inr()
            if self.planning_spend() + reserve * fx > cap_inr:
                raise ValueError(f"INR {cap_inr} planning cap would be exceeded. No request submitted.")
        if not row and self.committed() + reserve > max_usd:
            raise ValueError(f"Cap exceeded. Conservative per-call reservation {money(reserve, fx=fx, fx_date=fx_date)}.")

        if self.client is None:
            self.client = create_client()
        if not row:
            row = dict(
                stage=stage,
                key=key,
                status="submitting",
                estimate_usd=str(expected),
                reserve_usd=str(reserve),
                reserve_basis=reserve_basis,
                token_basis=TOKEN_BASIS_ESTIMATED,
                settings=fmt,
                model=MODEL,
                provider="wavespeed" if isinstance(self.client, WaveSpeedClient) else "google",
                cap=str(max_usd),
                fx=str(fx),
                fx_date=fx_date,
                output=str(output),
                prompt=prompt,
                prompt_sha256=prompt_hash,
                assets=asset_digests,
                previous=previous,
            )
            self.rows.append(row)
            _atomic_write_json(self.path, self.rows)
            print(
                stage,
                "media/input estimate",
                money(expected, fx=fx, fx_date=fx_date),
                "reserved",
                money(reserve, fx=fx, fx_date=fx_date),
                flush=True,
            )

        try:
            if not row.get("id"):
                response = self.client.interactions.create(**body)
                if not getattr(response, "id", None):
                    raise ValueError("Provider returned no ID.")
                row.update(id=response.id, status="pending")
                _atomic_write_json(self.path, self.rows)
            else:
                response = self.client.interactions.get(row["id"])
            deadline = time.monotonic() + 900
            while response.status in ("in_progress", "queued", "pending"):
                if time.monotonic() > deadline:
                    raise ValueError("Polling timeout. Resume with the same arguments.")
                time.sleep(6)
                response = self.client.interactions.get(row["id"])
            usage = response.usage.model_dump(mode="json") if getattr(response, "usage", None) else {}
            row["usage"] = usage
            actual = metered(usage, is_text_only=not resolution)
            if actual is not None:
                row["actual_usd"] = str(actual)
                if row.get("fx_date") and row.get("fx") not in (None, ""):
                    row_fx = _to_decimal(row["fx"], "row.fx")
                    if row_fx.is_finite() and row_fx > 0:
                        row["actual_inr"] = str(actual * row_fx)
            if response.status != "completed":
                row["status"] = "failed"
                row["provider_status"] = str(response.status)
                raise ValueError(f"Provider interaction did not complete (status={response.status!r}).")
            if resolution:
                out_vid = getattr(response, "output_video", None)
                raw_b64 = getattr(out_vid, "data", None)
                if not raw_b64:
                    raise ValueError("Provider completed without inline output_video data.")
                data = base64.b64decode(raw_b64, validate=True)
            else:
                out_txt = getattr(response, "output_text", None)
                if out_txt is None:
                    raise ValueError("Provider completed without output_text.")
                data = out_txt.encode("utf-8")
            temp = _atomic_write_bytes(output, data)
            try:
                if resolution:
                    probe(temp)
                os.replace(temp, output)
            except Exception:
                if temp.exists():
                    temp.unlink(missing_ok=True)
                raise
            row.update(status="done", hash=digest(data))
            row.pop("error", None)
            row.pop("error_code", None)
            _atomic_write_json(self.path, self.rows)
            return row["id"]
        except Exception as error:
            # If SDK raised ContinuationInterruptedError with an interaction_id, record it so it can be reconciled/resumed.
            interrupted_id = getattr(error, "interaction_id", None)
            if interrupted_id and not row.get("id"):
                row["id"] = interrupted_id
                row["status"] = "pending"
            raw_resp = getattr(error, "raw_response", None) or getattr(error, "response", None)
            code = (
                getattr(error, "status_code", None)
                or getattr(error, "code", None)
                or getattr(raw_resp, "status_code", None)
            )
            if isinstance(code, str) and code.isdigit():
                code = int(code)
            rejected = code in _CONFIRMED_REJECTION_HTTP_CODES
            if code is None:
                rejected = type(error).__name__ in _CONFIRMED_REJECTION_ERROR_NAMES
            if not row.get("id") and rejected:
                row.update(status="failed", rejected=True, reserve_usd="0")
            row["error"] = type(error).__name__
            if isinstance(code, int):
                row["error_code"] = code
            _atomic_write_json(self.path, self.rows)
            raise ValueError(f"{stage} stopped ({type(error).__name__}). Check cost_log.json.") from None
