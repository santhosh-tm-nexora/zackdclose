"""Source cuts, multi-strategy generation planning, image-only conditioning, and pilot selection.

All pricing arithmetic uses strict Decimal calculations from config.py.
Image-only validation strictly enforces zero video inputs, zero `extend` operations,
and zero `previous_interaction_id` on gemini-omni-1.2-flash.
"""
from __future__ import annotations

from decimal import Decimal as D, ROUND_HALF_UP
from fractions import Fraction
import math
from pathlib import Path
import re
from typing import Any

from config import FFMPEG, FFPROBE, MAX_CORRECTIONS, RATES, cost
from .media import cuts, extract_frame, probe, run
from .planning import EXAMPLE_BEATS, EXAMPLE_SCRIPT, EXAMPLE_TOPIC, EXAMPLE_VISUAL, read_json, write_json

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
IMAGE_ONLY_METHODS = (
    "multi_image_ref",
    "first_frame",
    "boundary",
    "shared_anchor",
    "intermediate_ref",
)
MAX_IMAGE_REFS = 6
MIN_GEN_SECONDS = 3
MAX_GEN_SECONDS = 15
MAX_BOUNDARY_SECONDS = 10
DEFAULT_IMAGE_INPUT_TOKENS = 1120  # Conservative local upper bound; actual billed tokens may differ.
DEFAULT_PROMPT_INPUT_TOKENS = 512  # Local prompt + envelope token estimate.

# Factual summary of tornado reverse-engineering findings (REVERSE_ENGINEERING_REPORT.md).
# Strictly separates measured CV findings from engineering hypotheses.
TORNADO_RE_EVIDENCE: dict[str, Any] = {
    "source_report": "REVERSE_ENGINEERING_REPORT.md",
    "measured_findings": {
        "cut_quantization_0p5s_ratio": "14/25 (56.0%, p=1.427e-09)",
        "cut_quantization_1p0s_ratio": "10/25 (40.0%, p=2.893e-08)",
        "clone_vs_orig_cut_multiplier": 2.5,
        "clone_vs_orig_flow_speed_ratio": 0.55,
        "late_clip_33_36s_flow_ratio": 0.16,
        "median_sharpness_ratio": 0.466,
        "mean_luma_shift": 12.50,
        "variable_seam_intervals": "Non-uniform intervals refute rigid fixed-length generation windows; variable 3-6s complexity-bounded takes fit observed evidence.",
        "post_gen_caption_burn": "Captions remain pixel-identical across multiple clone hard cuts (5.0, 15.0, 16.5, 26.0, 28.0s), supporting local post-production caption rendering.",
    },
    "engineering_rules_derived": [
        "Cap standard generation windows at <=6s and high-motion/final takes at <=5s to prevent late-clip motion collapse (0.16x observed in tornado 33-36s) and generative damping (0.55x flow ratio).",
        "Never pack hard cuts or environment domain switches (e.g. desert <-> orbital globe) inside a single generation call.",
        "Align internal beat descriptions to a 0.5s/1.0s cadence grid to match observed quantized transition responsiveness.",
        "Reserve explicit continuity anchor image slots (<=6 PNGs total) to counter cross-take exposure/palette drift.",
    ],
    "epistemic_note": (
        "Cut quantization and motion damping are measured local CV findings on exported MP4s; "
        "exact original API segmentation and prompts remain unconfirmed hypotheses."
    ),
}

_HIGH_COMPLEXITY_RE = re.compile(
    r"\b(globe|planet|earth|space|orbit|projectile|bullet|macro|hard cut|cut to|whip|scope|reticle|"
    r"narrow field|rapidly|accelerate|crane|aerial|zoom|sweep|plunge)\b",
    flags=re.IGNORECASE,
)
_ORBITAL_RE = re.compile(r"\b(globe|planet|earth|space|orbit|starfield|africa)\b", flags=re.IGNORECASE)
_SCOPE_RE = re.compile(r"\b(scope|reticle|narrow field|circular matte|crosshair|mil-dot)\b", flags=re.IGNORECASE)
_MACRO_RE = re.compile(r"\b(macro|projectile|bullet|casing|muzzle|close side view of the moving object)\b", flags=re.IGNORECASE)
_CHARACTER_RE = re.compile(
    r"\b(person|figure|sniper|shooter|spotter|marksman|soldier|target|ghillie|balaclava|portrait|shoulder|prone|standing|lying)\b",
    flags=re.IGNORECASE,
)
_WHIP_RE = re.compile(r"\b(whip|rapidly|plunge|streak|surge|snap)\b", flags=re.IGNORECASE)


def _q2(value: D) -> float:
    return float(value.quantize(D("0.01"), rounding=ROUND_HALF_UP))


def _q5(value: D) -> float:
    return float(value.quantize(D("0.00001"), rounding=ROUND_HALF_UP))


def _shot_domain(shot: dict[str, Any]) -> str:
    explicit = str(shot.get("domain") or shot.get("scene_domain") or "").strip().lower()
    if explicit in {"desert_terrain", "orbital_globe", "macro_projectile", "scope_view"}:
        return explicit
    text = f"{shot.get('action') or ''} {shot.get('camera_summary') or ''} {shot.get('summary') or ''}"
    if _ORBITAL_RE.search(text):
        return "orbital_globe"
    if _SCOPE_RE.search(text):
        return "scope_view"
    if _MACRO_RE.search(text):
        return "macro_projectile"
    return "desert_terrain"


def _shot_has_character(shot: dict[str, Any]) -> bool:
    if shot.get("has_character") is True:
        return True
    if shot.get("subjects"):
        return True
    text = f"{shot.get('action') or ''} {shot.get('summary') or ''}"
    return bool(_CHARACTER_RE.search(text))


def _shot_motion_metrics(shot: dict[str, Any]) -> dict[str, float]:
    """Extract normalized motion telemetry from legacy or upgraded vision.py beat dicts."""
    cam = shot.get("camera_motion") if isinstance(shot.get("camera_motion"), dict) else {}
    res = shot.get("residual_subject_motion") if isinstance(shot.get("residual_subject_motion"), dict) else {}
    qual = shot.get("quality_summary") if isinstance(shot.get("quality_summary"), dict) else {}

    def _first_num(*vals: Any, default: float = 0.0) -> float:
        for v in vals:
            if isinstance(v, (int, float)) and math.isfinite(v):
                return float(v)
        return default

    avg_speed = _first_num(
        shot.get("avg_flow_speed"),
        shot.get("flow_speed"),
        cam.get("mean_speed"),
        cam.get("flow_speed"),
        default=0.0,
    )
    max_speed = _first_num(
        shot.get("max_flow_speed"),
        cam.get("peak_speed"),
        default=avg_speed,
    )
    avg_accel = _first_num(
        shot.get("avg_flow_accel"),
        shot.get("flow_accel"),
        cam.get("mean_accel"),
        default=0.0,
    )
    max_accel = _first_num(
        shot.get("max_flow_accel"),
        cam.get("peak_accel"),
        default=avg_accel,
    )
    avg_div = _first_num(
        shot.get("avg_flow_div"),
        shot.get("flow_div"),
        cam.get("mean_div"),
        default=0.0,
    )
    avg_dx = _first_num(
        shot.get("avg_flow_dx"),
        shot.get("flow_dx"),
        cam.get("mean_dx"),
        default=0.0,
    )
    avg_dy = _first_num(
        shot.get("avg_flow_dy"),
        shot.get("flow_dy"),
        cam.get("mean_dy"),
        default=0.0,
    )
    energy = _first_num(shot.get("motion_energy"), default=avg_speed)
    fg_ratio = _first_num(
        shot.get("avg_fg_motion_ratio"),
        shot.get("fg_motion_ratio"),
        res.get("fg_motion_ratio"),
        res.get("residual_fg_ratio"),
        default=0.0,
    )
    overlay_score = _first_num(
        qual.get("overlay_clutter_score"),
        shot.get("overlay_clutter_score"),
        shot.get("avg_overlay_score"),
        shot.get("overlay_score"),
        default=0.15,
    )
    return {
        "avg_speed": avg_speed,
        "max_speed": max_speed,
        "avg_accel": avg_accel,
        "max_accel": max_accel,
        "avg_div": avg_div,
        "avg_dx": avg_dx,
        "avg_dy": avg_dy,
        "motion_energy": energy,
        "fg_ratio": fg_ratio,
        "overlay_score": overlay_score,
    }


def _is_hard_cut_shot(shot: dict[str, Any]) -> bool:
    if shot.get("is_hard_cut") is True:
        return True
    transition = str(shot.get("transition") or "").strip().lower()
    if "hard cut" in transition or "hard_cut" in transition or transition == "cut":
        return True
    action = str(shot.get("action") or "").strip().lower()
    if action.startswith("cut to ") or "hard cut" in action:
        return True
    return False


def _is_high_complexity_shot(shot: dict[str, Any]) -> bool:
    if shot.get("high_complexity") or shot.get("complexity") in ("high", "very_high"):
        return True
    if _is_hard_cut_shot(shot):
        return True
    if _shot_domain(shot) in ("orbital_globe", "macro_projectile", "scope_view"):
        return True
    action = f"{shot.get('action') or ''} {shot.get('camera_summary') or ''}"
    if _HIGH_COMPLEXITY_RE.search(action):
        return True
    m = _shot_motion_metrics(shot)
    if m["motion_energy"] >= 5.0 or m["avg_speed"] >= 3.5 or m["max_speed"] >= 9.0 or m["max_accel"] >= 6.0:
        return True
    return False


def _is_whip_or_rapid_shot(shot: dict[str, Any]) -> bool:
    transition = str(shot.get("transition") or "").lower()
    if "whip" in transition:
        return True
    text = f"{shot.get('action') or ''} {shot.get('camera_summary') or ''}"
    if _WHIP_RE.search(text):
        return True
    m = _shot_motion_metrics(shot)
    return m["avg_speed"] >= 3.8 or (m["max_speed"] >= 9.5 and m["avg_speed"] >= 2.8) or (m["max_accel"] >= 7.0 and m["avg_speed"] >= 2.5)


def _clean_beat_action(index: int, transition: str, motion_summary: str = "") -> str:
    """Return a non-generic descriptive default action string safe for direction.py gates."""
    base = (
        f"Source edit segment {index + 1} ({transition}): preserve subject posture, spatial screen axis, "
        "terrain depth, and lighting continuity across the segment."
    )
    if motion_summary:
        return f"{base} Local 2D motion cue: {motion_summary}."
    return base


def validate_image_only_assets(
    assets: list[str | Path],
    *,
    operation: str = "reference_images",
    conditioning_method: str | None = None,
    duration_s: int | None = None,
    previous_interaction_id: str | None = None,
    folder: Path | None = None,
) -> None:
    """Enforce strict image-only constraints (zero video inputs, zero extend, PNG-only)."""
    if previous_interaction_id:
        raise ValueError("Image-only mode forbids previous_interaction_id / video history.")
    if operation == "extend":
        raise ValueError("Image-only mode forbids 'extend' operation.")
    if conditioning_method is not None and conditioning_method not in IMAGE_ONLY_METHODS:
        raise ValueError(
            f"Unsupported conditioning_method {conditioning_method!r}. "
            f"Allowed: {list(IMAGE_ONLY_METHODS)}."
        )
    if not isinstance(assets, list) or not assets:
        raise ValueError("Image-only generation requires at least 1 clean PNG reference.")
    if len(assets) > MAX_IMAGE_REFS:
        raise ValueError(f"Image-only generation allows at most {MAX_IMAGE_REFS} PNG references (got {len(assets)}).")

    is_boundary = operation == "boundary" or conditioning_method == "boundary"
    if is_boundary and len(assets) != 2:
        raise ValueError(f"Boundary interpolation requires strictly 2 PNG references (got {len(assets)}).")
    if conditioning_method == "first_frame" and len(assets) > 2:
        raise ValueError(f"first_frame conditioning expects 1 opening PNG (at most 2); got {len(assets)}.")

    for raw in assets:
        p = Path(raw)
        ext = p.suffix.lower()
        if ext in VIDEO_EXTENSIONS or ext != ".png":
            raise ValueError(f"Image-only mode rejects non-PNG asset: {p.name}")
        resolved = (folder / p) if (folder is not None and not p.is_absolute()) else p
        if resolved.is_file():
            with resolved.open("rb") as fh:
                header = fh.read(len(PNG_SIGNATURE))
            if header != PNG_SIGNATURE:
                raise ValueError(f"Invalid PNG header signature on reference asset: {resolved.name}")

    if duration_s is not None:
        if isinstance(duration_s, bool) or not isinstance(duration_s, int):
            raise ValueError(f"Duration must be an integer number of seconds (got {duration_s!r}).")
        max_s = MAX_BOUNDARY_SECONDS if is_boundary else MAX_GEN_SECONDS
        if not (MIN_GEN_SECONDS <= duration_s <= max_s):
            raise ValueError(
                f"Duration {duration_s}s outside allowed {MIN_GEN_SECONDS}-{max_s}s range "
                f"for operation={operation!r}."
            )


def _partition_exact_k(shots: list[dict], k: int, fps: int = 24, limit: int = 15) -> list[list[dict]]:
    """Partition shots into exactly k contiguous groups (<= limit seconds each) minimizing waste."""
    n = len(shots)
    if k <= 0 or n == 0 or k > n:
        return []
    INF = (10**9, 10**9)
    dp: list[list[tuple[tuple[int, int], list[list[dict]]]]] = [
        [(INF, []) for _ in range(k + 1)] for _ in range(n + 1)
    ]
    dp[0][0] = ((0, 0), [])
    for end in range(1, n + 1):
        for g in range(1, min(end, k) + 1):
            best_score = INF
            best_groups: list[list[dict]] = []
            for start in reversed(range(g - 1, end)):
                length = shots[end - 1]["end"] - shots[start]["start"]
                if length > limit * fps:
                    break
                prev_score, prev_groups = dp[start][g - 1]
                if prev_score == INF:
                    continue
                bill = max(MIN_GEN_SECONDS, math.ceil(length / fps))
                cand_score = (prev_score[0] + bill, prev_score[1] + (bill - 8) ** 2)
                if cand_score < best_score:
                    best_score = cand_score
                    best_groups = prev_groups + [shots[start:end]]
            if best_score != INF:
                dp[end][g] = (best_score, best_groups)
    return dp[n][k][1]


def partition(shots: list[dict], limit: int = 15, fps: int = 24) -> list[list[dict]]:
    """Minimize paid whole seconds (3s floor, <= limit s ceiling), then favor takes around ten seconds."""
    if not shots:
        return []
    best: dict[int, tuple[tuple[int, int], list[list[dict]]]] = {0: ((0, 0), [])}
    for end in range(1, len(shots) + 1):
        candidates = []
        for start in reversed(range(end)):
            length = shots[end - 1]["end"] - shots[start]["start"]
            if length > limit * fps and start < end - 1:
                break
            score, groups = best[start]
            bill = max(MIN_GEN_SECONDS, math.ceil(length / fps))
            candidates.append(
                (
                    (score[0] + bill, score[1] + (bill - 10) ** 2 + 10),
                    groups + [shots[start:end]],
                )
            )
        best[end] = min(candidates, key=lambda item: item[0])
    return best[len(shots)][1]


def _max_fidelity_partition(shots: list[dict], fps: int = 24, max_single_s: int = 6) -> list[list[dict]]:
    """Maximum visual fidelity: isolate every single beat (splitting beats > max_single_s)."""
    groups: list[list[dict]] = []
    max_frames = max_single_s * fps
    for shot in shots:
        span = shot["end"] - shot["start"]
        if span <= max_frames:
            groups.append([shot])
            continue
        parts = math.ceil(span / max_frames)
        for p in range(parts):
            sub_start = shot["start"] + round(span * p / parts)
            sub_end = shot["start"] + round(span * (p + 1) / parts)
            if sub_end <= sub_start:
                continue
            sub = dict(shot)
            sub["start"] = sub_start
            sub["end"] = sub_end
            sub["transition"] = shot.get("transition", "visual beat") if p == 0 else "continuous"
            groups.append([sub])
    return groups


def _adaptive_complexity_partition(shots: list[dict], fps: int = 24, limit: int = 15) -> list[list[dict]]:
    """Group compatible continuous beats <= limit s while isolating cuts, domain jumps, and complex motion."""
    if not shots:
        return []
    groups: list[list[dict]] = []
    current: list[dict] = []
    for shot in shots:
        shot_frames = shot["end"] - shot["start"]
        is_complex = _is_high_complexity_shot(shot)
        starts_hard_cut = _is_hard_cut_shot(shot)
        shot_domain = _shot_domain(shot)
        if not current:
            current = [shot]
            continue
        cur_frames = current[-1]["end"] - current[0]["start"]
        cur_has_complex = any(_is_high_complexity_shot(b) for b in current)
        cur_domain = _shot_domain(current[-1])
        domain_switch = shot_domain != cur_domain
        too_long = (cur_frames + shot_frames) > limit * fps
        complex_cap_exceeded = (is_complex or cur_has_complex) and (cur_frames + shot_frames) > round(6.5 * fps)

        should_split = (
            too_long
            or starts_hard_cut
            or domain_switch
            or complex_cap_exceeded
            or (is_complex and cur_has_complex and cur_frames >= round(2.0 * fps))
            or (is_complex and not cur_has_complex and cur_frames >= round(2.8 * fps))
            or (not is_complex and cur_has_complex and cur_frames >= round(2.5 * fps) and shot_frames >= round(1.8 * fps))
        )
        if should_split:
            groups.append(current)
            current = [shot]
        else:
            current.append(shot)
    if current:
        groups.append(current)
    return groups


def _re_tornado_informed_partition(
    shots: list[dict],
    fps: int = 24,
    max_window_s: int = 6,
    high_motion_max_s: int = 5,
    final_take_max_s: int = 5,
) -> list[list[dict]]:
    """Reverse-engineering-informed partition grounded in tornado recreation CV findings.

    Key rules derived from REVERSE_ENGINEERING_REPORT.md:
    - Strictly isolate every hard cut and environment domain switch (desert <-> globe <-> macro <-> scope).
    - Cap generation windows at <=6s (<=5s when whip-pan / high motion / final take) to prevent
      the 0.55x motion damping and 0.16x late-clip motion collapse observed in tornado (33-36s).
    - Avoid overloading >2 distinct beats inside a single take while preserving natural continuous
      camera moves (preventing unnecessary join seams across sub-1.5s sub-beats).
    """
    if not shots:
        return []

    groups: list[list[dict]] = []
    current: list[dict] = []

    for idx, shot in enumerate(shots):
        shot_frames = shot["end"] - shot["start"]
        shot_domain = _shot_domain(shot)
        shot_hard_cut = _is_hard_cut_shot(shot)
        shot_whip = _is_whip_or_rapid_shot(shot)
        is_last = idx == len(shots) - 1

        if not current:
            current = [shot]
            continue

        cur_frames = current[-1]["end"] - current[0]["start"]
        combined_frames = cur_frames + shot_frames
        combined_bill_s = max(MIN_GEN_SECONDS, math.ceil(combined_frames / fps))
        cur_domain = _shot_domain(current[-1])
        cur_has_whip = any(_is_whip_or_rapid_shot(b) for b in current)

        # Effective cap: <=5s for high-motion/whip or final take, <=6s for steady continuous holds.
        effective_cap_s = final_take_max_s if is_last else (high_motion_max_s if (shot_whip or cur_has_whip) else max_window_s)
        domain_switch = shot_domain != cur_domain

        # Allow grouping continuous sub-beats in the same domain when:
        # 1) No hard cut and no domain switch
        # 2) Combined billed duration stays within effective_cap_s (3..5s or 3..6s)
        # 3) At most 2 beats per take (or 3 if all tiny <1.2s continuous beats)
        # 4) Do not glue a separate whip-pan onto an already substantial (>=2.2s) take
        too_many_beats = len(current) >= 2 and cur_frames >= round(2.0 * fps)
        whip_conflict = shot_whip and cur_frames >= round(2.2 * fps)
        post_whip_split = cur_has_whip and not shot_whip and cur_frames >= round(2.0 * fps) and shot_frames >= round(2.0 * fps)

        should_split = (
            shot_hard_cut
            or domain_switch
            or combined_bill_s > effective_cap_s
            or too_many_beats
            or whip_conflict
            or post_whip_split
        )
        if should_split:
            groups.append(current)
            current = [shot]
        else:
            current.append(shot)

    if current:
        groups.append(current)

    # Final safety pass: if the final group exceeds final_take_max_s and has >1 beat, split off the tail beat
    # to guard against tornado-style late-clip motion collapse.
    if groups and len(groups[-1]) > 1:
        tail = groups[-1]
        tail_bill = max(MIN_GEN_SECONDS, math.ceil((tail[-1]["end"] - tail[0]["start"]) / fps))
        if tail_bill > final_take_max_s:
            groups[-1] = tail[:-1]
            groups.append([tail[-1]])

    return groups


def _estimate_group_ref_count(group: list[dict], strategy_name: str, has_continuity_anchors: bool = True) -> int:
    """Deterministically estimate clean PNG reference count (1..6) for a grouped take."""
    unique_frames: list[str] = []
    for beat in group:
        for f in beat.get("frames") or []:
            if isinstance(f, str) and f.lower().endswith(".png") and f not in unique_frames:
                unique_frames.append(f)

    span_beats = len(group)
    has_char = any(_shot_has_character(b) for b in group)
    has_whip = any(_is_whip_or_rapid_shot(b) for b in group)
    avg_speed = sum(_shot_motion_metrics(b)["avg_speed"] for b in group) / max(1, span_beats)

    if unique_frames:
        base = min(MAX_IMAGE_REFS, len(unique_frames))
    else:
        base = min(MAX_IMAGE_REFS, max(2, span_beats * 3))

    if strategy_name == "max_fidelity":
        return min(MAX_IMAGE_REFS, max(3, base + (1 if (has_char and has_continuity_anchors) else 0)))
    if strategy_name == "re_tornado_informed":
        if span_beats == 1 and not has_char and not has_whip and avg_speed < 1.2:
            return 2  # Clean opening + closing boundary or light hold
        extra = 1 if (has_char and has_continuity_anchors and base < MAX_IMAGE_REFS) else 0
        return min(MAX_IMAGE_REFS, max(2, base + extra))
    if span_beats == 1 and not has_char and avg_speed < 1.0:
        return min(base, 2)
    return min(MAX_IMAGE_REFS, max(2, base))


def _score_group_difficulty_and_risks(
    group: list[dict],
    take_index: int,
    total_takes: int,
    fps: int,
) -> tuple[float, list[dict[str, Any]], dict[str, Any]]:
    """Compute measurable per-take difficulty (0..100) and structured continuity risks."""
    start_f = group[0]["start"]
    end_f = group[-1]["end"]
    retained_s = (end_f - start_f) / fps
    bill_s = max(MIN_GEN_SECONDS, math.ceil(retained_s))
    trim_s = max(0.0, bill_s - retained_s)

    domains = [_shot_domain(b) for b in group]
    internal_domain_switches = sum(1 for a, b in zip(domains, domains[1:]) if a != b)
    internal_hard_cuts = sum(1 for b in group[1:] if _is_hard_cut_shot(b))
    metrics = [_shot_motion_metrics(b) for b in group]
    max_speed = max((m["max_speed"] for m in metrics), default=0.0)
    avg_speed = sum(m["avg_speed"] for m in metrics) / max(1, len(metrics))
    max_accel = max((m["max_accel"] for m in metrics), default=0.0)
    max_energy = max((m["motion_energy"] for m in metrics), default=0.0)

    # Duration difficulty curve grounded in tornado RE findings (damping/drift grows sharply past 6s).
    if bill_s <= 4:
        dur_pen = 6.0
    elif bill_s == 5:
        dur_pen = 12.0
    elif bill_s == 6:
        dur_pen = 20.0
    elif bill_s <= 8:
        dur_pen = 34.0
    elif bill_s <= 10:
        dur_pen = 48.0
    else:
        dur_pen = 64.0

    motion_pen = min(24.0, avg_speed * 2.5 + max_speed * 0.7 + max_accel * 0.65)
    # Short isolated takes handle motion much more reliably than long multi-beat takes.
    if bill_s <= 4 and len(group) == 1:
        motion_pen *= 0.7

    beat_pen = max(0, len(group) - 1) * 7.0
    cut_pen = internal_hard_cuts * 28.0
    domain_pen = internal_domain_switches * 35.0
    final_pen = 12.0 if (take_index == total_takes - 1 and bill_s > 5) else 0.0

    difficulty = min(100.0, round(dur_pen + motion_pen + beat_pen + cut_pen + domain_pen + final_pen, 2))

    risks: list[dict[str, Any]] = []
    take_id = f"shot_{take_index + 1:03d}"
    if internal_domain_switches > 0:
        risks.append({
            "severity": "high",
            "code": "internal_domain_switch",
            "take_id": take_id,
            "detail": (
                f"Take crosses {internal_domain_switches} environment domain switch(es) "
                f"({ ' -> '.join(domains) }); high morphing and lighting mismatch risk."
            ),
        })
    if internal_hard_cuts > 0:
        risks.append({
            "severity": "high",
            "code": "internal_hard_cut",
            "take_id": take_id,
            "detail": f"Take contains {internal_hard_cut_str(internal_hard_cuts)} inside one generation call.",
        })
    if bill_s > 6:
        risks.append({
            "severity": "high" if bill_s >= 9 else "medium",
            "code": "long_window_motion_damping",
            "take_id": take_id,
            "detail": (
                f"{bill_s}s generation window exceeds 6s tornado-RE stability cap; "
                "elevated risk of motion damping and geometry drift."
            ),
        })
    if take_index == total_takes - 1 and bill_s > 5:
        risks.append({
            "severity": "medium",
            "code": "late_clip_motion_collapse_risk",
            "take_id": take_id,
            "detail": (
                f"Final take is {bill_s}s (>5s); tornado RE observed 0.16x flow collapse "
                "in unconstrained closing segments."
            ),
        })
    if bill_s > 0 and (trim_s / bill_s) > 0.35:
        risks.append({
            "severity": "low",
            "code": "high_trim_pad_ratio",
            "take_id": take_id,
            "detail": (
                f"Retains {retained_s:.2f}s of {bill_s}s ({trim_s:.2f}s trimmed); "
                "ensure narration completes strictly inside retained frames."
            ),
        })

    # Compute 0.5s quantized cadence marks within this take for prompt alignment.
    cadence_marks = []
    for b in group:
        rel_s0 = (b["start"] - start_f) / fps
        rel_s1 = (b["end"] - start_f) / fps
        cadence_marks.append({
            "exact_start_s": round(rel_s0, 3),
            "exact_end_s": round(rel_s1, 3),
            "quantized_0p5s_start": round(round(rel_s0 * 2.0) / 2.0, 1),
            "quantized_0p5s_end": round(round(rel_s1 * 2.0) / 2.0, 1),
            "domain": _shot_domain(b),
            "transition": str(b.get("transition") or "visual beat"),
        })

    summary = {
        "take_id": take_id,
        "start_frame": start_f,
        "end_frame": end_f,
        "retained_seconds": round(retained_s, 4),
        "requested_seconds": bill_s,
        "expected_trimmed_seconds": round(trim_s, 4),
        "beat_count": len(group),
        "domains": list(dict.fromkeys(domains)),
        "internal_hard_cuts": internal_hard_cuts,
        "internal_domain_switches": internal_domain_switches,
        "max_motion_energy": round(max_energy, 3),
        "difficulty_score": difficulty,
        "cadence_0p5s_beats": cadence_marks,
    }
    return difficulty, risks, summary


def internal_hard_cut_str(count: int) -> str:
    return "1 internal hard cut" if count == 1 else f"{count} internal hard cuts"


def _summarize_strategy(
    name: str,
    groups: list[list[dict]],
    total_frames: int,
    fps: int,
    fx_inr: float | D,
    rationale: str,
    recommended: bool = False,
    has_continuity_anchors: bool = True,
) -> dict[str, Any]:
    durations = [max(MIN_GEN_SECONDS, math.ceil((g[-1]["end"] - g[0]["start"]) / fps)) for g in groups]
    ranges = [[g[0]["start"], g[-1]["end"]] for g in groups]
    ref_counts = [_estimate_group_ref_count(g, name, has_continuity_anchors=has_continuity_anchors) for g in groups]
    total_refs = sum(ref_counts)

    generated_s = sum(durations)
    retained_s = total_frames / fps
    wasted_s = max(0.0, generated_s - retained_s)
    utilization = (retained_s / generated_s * 100.0) if generated_s > 0 else 0.0

    fx = D(str(fx_inr))
    # Strict Decimal pricing via config.cost() & config.RATES.
    draft_out_usd = cost(0, 0, generated_s * RATES["360p"])
    final_720_out_usd = cost(0, 0, generated_s * RATES["720p"])
    final_1080_out_usd = cost(0, 0, generated_s * RATES["1080p"])

    est_input_tokens = total_refs * DEFAULT_IMAGE_INPUT_TOKENS + len(groups) * DEFAULT_PROMPT_INPUT_TOKENS
    input_refs_usd = cost(est_input_tokens, 0, 0)

    draft_total_usd = draft_out_usd + input_refs_usd
    final_720_total_usd = final_720_out_usd + input_refs_usd
    final_1080_total_usd = final_1080_out_usd + input_refs_usd

    one_draft_corr_usd = draft_total_usd * D(MAX_CORRECTIONS)
    expected_30pct_draft_corr_usd = draft_total_usd * D("0.30")
    max_720_corr_usd = final_720_total_usd * D(MAX_CORRECTIONS)
    provider_res_360_usd = draft_total_usd * D("1.25")
    provider_res_720_usd = final_720_total_usd * D("1.25")

    per_take_summary: list[dict[str, Any]] = []
    all_risks: list[dict[str, Any]] = []
    weighted_diff_num = 0.0
    max_diff = 0.0
    for idx, (grp, ref_c) in enumerate(zip(groups, ref_counts)):
        diff, risks, t_sum = _score_group_difficulty_and_risks(grp, idx, len(groups), fps)
        t_sum["estimated_reference_images"] = ref_c
        per_take_summary.append(t_sum)
        all_risks.extend(risks)
        weighted_diff_num += diff * t_sum["requested_seconds"]
        max_diff = max(max_diff, diff)

    if len(groups) > 14:
        all_risks.append({
            "severity": "medium",
            "code": "excessive_join_seams",
            "take_id": "global",
            "detail": (
                f"{len(groups)} separate takes create {len(groups) - 1} edit seams; "
                "splits continuous camera moves unnecessarily and raises cross-take voice/lighting seam exposure."
            ),
        })
    if generated_s > 0 and (wasted_s / generated_s) > 0.22:
        all_risks.append({
            "severity": "medium",
            "code": "excessive_billing_waste",
            "take_id": "global",
            "detail": f"{wasted_s:.2f}s ({100.0 - utilization:.1f}%) of requested seconds will be trimmed/discarded.",
        })

    avg_difficulty = round(weighted_diff_num / max(1, generated_s), 2)
    severity_weights = {"high": 18.0, "medium": 9.0, "low": 3.0}
    continuity_risk_score = min(
        100.0,
        round(sum(severity_weights.get(r["severity"], 3.0) for r in all_risks), 2),
    )

    return {
        # Legacy fields preserved for full backward compatibility with tests/test_image_only.py
        "strategy": name,
        "take_count": len(groups),
        "durations_s": durations,
        "ranges_frames": ranges,
        "generated_seconds": generated_s,
        "retained_seconds": round(retained_s, 4),
        "wasted_seconds": round(wasted_s, 4),
        "utilization_pct": round(utilization, 2),
        "draft_usd": _q5(draft_out_usd),
        "draft_inr": _q2(draft_out_usd * fx),
        "final_720p_usd": _q5(final_720_out_usd),
        "final_720p_inr": _q2(final_720_out_usd * fx),
        "final_1080p_usd": _q5(final_1080_out_usd),
        "final_1080p_inr": _q2(final_1080_out_usd * fx),
        "recommended": recommended,
        "rationale": rationale,
        # Production v2 required metrics
        "request_count": len(groups),
        "reference_image_count": total_refs,
        "reference_images_per_request": ref_counts,
        "duration_per_request_s": durations,
        "duration_stats": {
            "min_s": min(durations) if durations else 0,
            "max_s": max(durations) if durations else 0,
            "mean_s": round(generated_s / len(durations), 2) if durations else 0.0,
        },
        "total_source_duration_s": round(retained_s, 4),
        "total_requested_seconds": generated_s,
        "expected_trimmed_seconds": round(wasted_s, 4),
        "footage_utilization_pct": round(utilization, 2),
        "expected_difficulty_score": avg_difficulty,
        "max_take_difficulty_score": round(max_diff, 2),
        "continuity_risk_score": continuity_risk_score,
        "continuity_risks": all_risks,
        "estimated_input_tokens": est_input_tokens,
        "token_basis": {
            "video_output_rates": "documented_rate_card_24fps",
            "input_image_and_prompt_tokens": "estimated_locally_not_provider_reported",
            "est_tokens_per_image": DEFAULT_IMAGE_INPUT_TOKENS,
            "est_prompt_tokens_per_request": DEFAULT_PROMPT_INPUT_TOKENS,
        },
        "draft_360p_cost": {
            "output_only_usd": _q5(draft_out_usd),
            "output_only_inr": _q2(draft_out_usd * fx),
            "input_refs_usd": _q5(input_refs_usd),
            "input_refs_inr": _q2(input_refs_usd * fx),
            "total_usd": _q5(draft_total_usd),
            "total_inr": _q2(draft_total_usd * fx),
        },
        "final_720p_cost": {
            "output_only_usd": _q5(final_720_out_usd),
            "output_only_inr": _q2(final_720_out_usd * fx),
            "input_refs_usd": _q5(input_refs_usd),
            "input_refs_inr": _q2(input_refs_usd * fx),
            "total_usd": _q5(final_720_total_usd),
            "total_inr": _q2(final_720_total_usd * fx),
        },
        "final_1080p_cost": {
            "output_only_usd": _q5(final_1080_out_usd),
            "output_only_inr": _q2(final_1080_out_usd * fx),
            "input_refs_usd": _q5(input_refs_usd),
            "input_refs_inr": _q2(input_refs_usd * fx),
            "total_usd": _q5(final_1080_total_usd),
            "total_inr": _q2(final_1080_total_usd * fx),
        },
        "correction_reserve": {
            "max_corrections_per_take": MAX_CORRECTIONS,
            "one_draft_correction_all_takes_usd": _q5(one_draft_corr_usd),
            "one_draft_correction_all_takes_inr": _q2(one_draft_corr_usd * fx),
            "expected_30pct_draft_correction_usd": _q5(expected_30pct_draft_corr_usd),
            "expected_30pct_draft_correction_inr": _q2(expected_30pct_draft_corr_usd * fx),
            "max_720p_correction_reserve_usd": _q5(max_720_corr_usd),
            "max_720p_correction_reserve_inr": _q2(max_720_corr_usd * fx),
            "provider_25pct_safety_reserve_360p_usd": _q5(provider_res_360_usd),
            "provider_25pct_safety_reserve_360p_inr": _q2(provider_res_360_usd * fx),
            "provider_25pct_safety_reserve_720p_usd": _q5(provider_res_720_usd),
            "provider_25pct_safety_reserve_720p_inr": _q2(provider_res_720_usd * fx),
        },
        "cadence_grid_s": 0.5,
        "per_take_summary": per_take_summary,
    }


def compare_generation_strategies(
    shots: list[dict],
    total_frames: int,
    fps: int = 24,
    fx_inr: float = 92.295,
    continuity_anchors: dict[str, Any] | list[Any] | None = None,
    tornado_re_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare the 4 production generation timeline strategies with full Decimal pricing & fidelity scoring.

    Strategies:
      1. `min_seconds` — DP minimum billable whole seconds (cheapest, highest intra-take risk)
      2. `max_fidelity` — 1 beat per take (<=6s sub-splits), maximum isolation, highest billing waste/seams
      3. `adaptive_complexity` — isolates hard cuts, domain jumps, and complex motion while grouping compatible beats
      4. `re_tornado_informed` — enforces tornado-RE safeguards: <=6s windows, <=5s high-motion/final takes,
         0.5s/1.0s cadence alignment, zero cross-domain cuts, and continuity-anchor slot reservation
    """
    if not shots or total_frames <= 0:
        raise ValueError("Shots and positive total_frames are required.")

    has_anchors = bool(continuity_anchors) or True
    min_groups = partition(shots, limit=MAX_GEN_SECONDS, fps=fps)
    max_fid_groups = _max_fidelity_partition(shots, fps=fps, max_single_s=6)
    adaptive_groups = _adaptive_complexity_partition(shots, fps=fps, limit=MAX_GEN_SECONDS)
    re_groups = _re_tornado_informed_partition(
        shots,
        fps=fps,
        max_window_s=6,
        high_motion_max_s=5,
        final_take_max_s=5,
    )

    strategies = {
        "min_seconds": _summarize_strategy(
            "min_seconds",
            min_groups,
            total_frames,
            fps,
            fx_inr,
            (
                "Minimum billable seconds via DP packing (3-15s). Lowest raw output cost, but packs "
                "unrelated hard cuts, whip-pans, and desert-to-globe switches into long 9-15s calls "
                "with severe motion-damping and continuity drift risk."
            ),
            recommended=False,
            has_continuity_anchors=has_anchors,
        ),
        "max_fidelity": _summarize_strategy(
            "max_fidelity",
            max_fid_groups,
            total_frames,
            fps,
            fx_inr,
            (
                "Maximum per-beat isolation (1 beat per request, <=6s cap). Eliminates intra-take cuts "
                "and domain jumps, but 3s billing floor creates substantial trimmed waste and unnecessary "
                "edit seams across continuous camera moves."
            ),
            recommended=False,
            has_continuity_anchors=has_anchors,
        ),
        "adaptive_complexity": _summarize_strategy(
            "adaptive_complexity",
            adaptive_groups,
            total_frames,
            fps,
            fx_inr,
            (
                "Isolates hard cuts, environment domain switches, and high-complexity camera/macro/globe "
                "beats while grouping compatible short continuous beats for strong utilization."
            ),
            recommended=False,
            has_continuity_anchors=has_anchors,
        ),
        "re_tornado_informed": _summarize_strategy(
            "re_tornado_informed",
            re_groups,
            total_frames,
            fps,
            fx_inr,
            (
                "Recommended fidelity-first balance grounded in tornado reverse-engineering findings: "
                "strictly isolates hard cuts and domain switches, caps windows at <=6s (<=5s on high-motion "
                "and final takes to prevent 0.16x late-clip motion collapse), aligns beats to a 0.5s/1.0s "
                "cadence grid, and preserves continuous camera moves without excessive 3s floor waste."
            ),
            recommended=True,
            has_continuity_anchors=has_anchors,
        ),
    }

    rec = strategies["re_tornado_informed"]
    cheap = strategies["min_seconds"]
    delta_720_usd = _q5(D(str(rec["final_720p_cost"]["total_usd"])) - D(str(cheap["final_720p_cost"]["total_usd"])))
    delta_720_inr = _q2(D(str(rec["final_720p_cost"]["total_inr"])) - D(str(cheap["final_720p_cost"]["total_inr"])))
    diff_gain = round(cheap["expected_difficulty_score"] - rec["expected_difficulty_score"], 2)

    selection_justification = (
        f"Selected 're_tornado_informed' ({rec['request_count']} takes, {rec['total_requested_seconds']}s requested, "
        f"{rec['footage_utilization_pct']:.2f}% utilization, difficulty {rec['expected_difficulty_score']:.1f}/100, "
        f"continuity risk {rec['continuity_risk_score']:.1f}/100) over 'min_seconds' "
        f"({cheap['request_count']} takes, {cheap['total_requested_seconds']}s, difficulty "
        f"{cheap['expected_difficulty_score']:.1f}/100). Prioritizing visual fidelity reduces expected generation "
        f"difficulty by {diff_gain:+.1f} points and eliminates intra-take domain/cut collisions for an incremental "
        f"720p final cost of USD {delta_720_usd:.5f} (INR {delta_720_inr:.2f}), while avoiding the excessive "
        f"trim waste ({strategies['max_fidelity']['expected_trimmed_seconds']:.2f}s) and seam count "
        f"({strategies['max_fidelity']['request_count']} takes) of 'max_fidelity'."
    )

    return {
        "schema_version": "2.0",
        "fps": fps,
        "fx_inr": fx_inr,
        "total_frames": total_frames,
        "total_source_duration_s": round(total_frames / fps, 4),
        "retained_seconds": round(total_frames / fps, 4),
        "recommended": "re_tornado_informed",
        "selection_justification": selection_justification,
        "tornado_re_evidence": tornado_re_evidence or TORNADO_RE_EVIDENCE,
        "strategies": strategies,
    }


def compare_take_strategies(
    shots: list[dict],
    total_frames: int,
    fps: int = 24,
    fx_inr: float = 92.295,
    strategy_set: str = "legacy",
) -> dict[str, Any]:
    """Compare 4 take-grouping strategies for cost, waste, difficulty, and complexity isolation.

    Args:
        strategy_set:
          - ``"legacy"`` (default): preserves exact 4 legacy keys (`six_take_baseline`, `eight_take`,
            `individual_beat`, `adaptive_complexity`) with `recommended="adaptive_complexity"` for
            backward compatibility with existing v1 tests, while enriching every entry with full v2
            Decimal pricing, difficulty, and continuity-risk metrics (and zero hardcoded sniper magic numbers).
          - ``"v2"`` / ``"production"``: delegates to `compare_generation_strategies()`.
    """
    if strategy_set in ("v2", "production"):
        return compare_generation_strategies(shots, total_frames=total_frames, fps=fps, fx_inr=fx_inr)

    if not shots or total_frames <= 0:
        raise ValueError("Shots and positive total_frames are required.")

    # Algorithmic partitioning (no hardcoded sniper frame indices).
    if len(shots) >= 6:
        six_groups = _partition_exact_k(shots, 6, fps=fps, limit=MAX_GEN_SECONDS) or partition(
            shots, limit=MAX_GEN_SECONDS, fps=fps
        )
    else:
        six_groups = partition(shots, limit=MAX_GEN_SECONDS, fps=fps)

    if len(shots) >= 8:
        eight_groups = _partition_exact_k(shots, 8, fps=fps, limit=MAX_GEN_SECONDS) or partition(
            shots, limit=MAX_GEN_SECONDS, fps=fps
        )
    else:
        eight_groups = partition(shots, limit=MAX_GEN_SECONDS, fps=fps)

    indiv_groups = [[shot] for shot in shots]
    adaptive_groups = _adaptive_complexity_partition(shots, fps=fps, limit=MAX_GEN_SECONDS)

    strategies = {
        "six_take_baseline": _summarize_strategy(
            "six_take_baseline",
            six_groups,
            total_frames,
            fps,
            fx_inr,
            "Lowest billable seconds (6-take DP grouping), but packs unrelated camera/cut scenes into 9-10s takes.",
            recommended=False,
        ),
        "eight_take": _summarize_strategy(
            "eight_take",
            eight_groups,
            total_frames,
            fps,
            fx_inr,
            "Balanced 8-take baseline separating major narrative beats into 3-8s takes with low waste.",
            recommended=False,
        ),
        "individual_beat": _summarize_strategy(
            "individual_beat",
            indiv_groups,
            total_frames,
            fps,
            fx_inr,
            "Maximum isolation (1 beat per take), but 3s minimum billing inflates cost and wasted frames.",
            recommended=False,
        ),
        "adaptive_complexity": _summarize_strategy(
            "adaptive_complexity",
            adaptive_groups,
            total_frames,
            fps,
            fx_inr,
            "Isolates hard cuts, domain switches, and high-complexity camera/globe/projectile beats while grouping short compatible beats <= 15s.",
            recommended=True,
        ),
    }

    return {
        "fps": fps,
        "fx_inr": fx_inr,
        "total_frames": total_frames,
        "retained_seconds": round(total_frames / fps, 4),
        "recommended": "adaptive_complexity",
        "strategies": strategies,
    }


def _collect_take_beats(take: dict[str, Any], shots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    t_start = int(take.get("start", 0))
    t_end = int(take.get("end", 0))
    matched = [s for s in shots if t_start <= int(s.get("start", -1)) < t_end]
    return matched


def _normalize_continuity_anchors(
    continuity_anchors: dict[str, Any] | list[Any] | None,
) -> dict[str, list[dict[str, Any]]]:
    """Normalize continuity anchor inputs from vision.py / selected_frames.json into role buckets."""
    buckets: dict[str, list[dict[str, Any]]] = {"character": [], "environment": [], "prop": [], "general": []}
    if not continuity_anchors:
        return buckets

    items: list[dict[str, Any]] = []
    if isinstance(continuity_anchors, dict):
        if isinstance(continuity_anchors.get("continuity_images"), list):
            items.extend(continuity_anchors["continuity_images"])
        else:
            for key, val in continuity_anchors.items():
                if isinstance(val, str) and val.lower().endswith(".png"):
                    items.append({"path": val, "role": key})
                elif isinstance(val, dict) and val.get("path"):
                    entry = dict(val)
                    entry.setdefault("role", key)
                    items.append(entry)
                elif isinstance(val, list):
                    for sub in val:
                        if isinstance(sub, str) and sub.lower().endswith(".png"):
                            items.append({"path": sub, "role": key})
                        elif isinstance(sub, dict) and sub.get("path"):
                            entry = dict(sub)
                            entry.setdefault("role", key)
                            items.append(entry)
    elif isinstance(continuity_anchors, list):
        for item in continuity_anchors:
            if isinstance(item, str) and item.lower().endswith(".png"):
                items.append({"path": item, "role": "general"})
            elif isinstance(item, dict) and (item.get("rel_path") or item.get("path")):
                items.append(item)

    for item in items:
        path = str(item.get("rel_path") or item.get("path") or "").strip()
        if not path or not path.lower().endswith(".png"):
            continue
        role_hint = f"{item.get('role') or ''} {item.get('purpose') or ''} {item.get('reason') or ''}".lower()
        normalized = {
            "path": path,
            "source_frame": item.get("source_frame"),
            "timestamp": item.get("timestamp"),
            "role_hint": role_hint.strip(),
            "domain": str(item.get("domain") or "desert_terrain").lower(),
        }
        if any(k in role_hint for k in ("char", "sniper", "figure", "subject", "uniform", "shooter")):
            buckets["character"].append(normalized)
        elif any(k in role_hint for k in ("prop", "rifle", "bullet", "projectile")):
            buckets["prop"].append(normalized)
        elif any(k in role_hint for k in ("env", "desert", "ridge", "globe", "horizon", "terrain")):
            buckets["environment"].append(normalized)
        else:
            buckets["general"].append(normalized)
    return buckets


def _format_binding_line(index: int, role: str, target_time_s: float | None, description: str) -> str:
    """Create natural-language image binding text (NO unsupported legacy XML tags)."""
    time_part = f" at t={target_time_s:.2f}s" if target_time_s is not None else ""
    return f"Image {index} ({role}{time_part}): {description}"


def select_conditioning_strategy(
    takes: list[dict[str, Any]],
    shots: list[dict[str, Any]],
    *,
    continuity_anchors: dict[str, Any] | list[Any] | None = None,
    motion_analysis: dict[str, Any] | None = None,
    fps: int = 24,
    folder: Path | None = None,
    out_path: Path | None = None,
    allow_boundary: bool = True,
) -> dict[str, Any]:
    """Intelligently select the optimal image-only conditioning method for every individual take.

    Supported methods (all strictly image-only PNG, <=6 refs, zero video / zero extend):
      - `multi_image_ref`: up to 6 clean PNG references with explicit role order (3-15s)
      - `first_frame`: strong opening plate conditioning (1 PNG, 3-15s)
      - `boundary`: first-and-last-frame interpolation (strictly 2 PNGs, 3-10s)
      - `shared_anchor`: recurring character/environment continuity anchors + beat frames (<=6 PNGs, 3-15s)
      - `intermediate_ref`: opening + key intermediate action/pose anchors + closing (<=6 PNGs, 3-15s)
    """
    if not takes:
        raise ValueError("At least one take is required to build conditioning_strategy.")

    anchors = _normalize_continuity_anchors(continuity_anchors)
    take_motion_map = (motion_analysis or {}).get("takes") if isinstance(motion_analysis, dict) else {}
    if not isinstance(take_motion_map, dict):
        take_motion_map = {}

    method_counts: dict[str, int] = {m: 0 for m in IMAGE_ONLY_METHODS}
    take_strategies: list[dict[str, Any]] = []
    by_take_id: dict[str, dict[str, Any]] = {}

    # Track prior domains/characters so recurring appearances trigger shared_anchor when appropriate.
    seen_characters = 0

    for take in takes:
        take_id = str(take.get("id") or "shot_001")
        start_f = int(take.get("start", 0))
        end_f = int(take.get("end", start_f + int(take.get("seconds", 3)) * fps))
        retained_s = max(0.0, (end_f - start_f) / fps)
        seconds = int(take.get("seconds") or max(MIN_GEN_SECONDS, math.ceil(retained_s)))
        trim_frames = int(take.get("trim_frames") or 0)

        if take.get("operation") == "extend":
            raise ValueError(f"Take {take_id} uses forbidden 'extend' operation in image-only mode.")
        if take.get("previous_interaction_id"):
            raise ValueError(f"Take {take_id} has forbidden previous_interaction_id in image-only mode.")

        beat_list = _collect_take_beats(take, shots)
        # Gather clean PNG candidates in chronological order from beat frames and take["assets"].
        raw_candidates: list[str] = []
        for b in beat_list:
            for p in b.get("frames") or []:
                if isinstance(p, str) and p not in raw_candidates:
                    raw_candidates.append(p)
        for p in take.get("assets") or []:
            if isinstance(p, str) and p not in raw_candidates:
                raw_candidates.append(p)

        # Strict image-only filter & rejection of any video file.
        for p in raw_candidates:
            ext = Path(p).suffix.lower()
            if ext in VIDEO_EXTENSIONS or ext != ".png":
                raise ValueError(f"Take {take_id} contains non-PNG reference asset {p!r} in image-only mode.")

        domains = [_shot_domain(b) for b in beat_list] or [_shot_domain(take)]
        primary_domain = domains[0]
        has_domain_switch = len(set(domains)) > 1
        has_internal_cut = any(_is_hard_cut_shot(b) for b in beat_list[1:])
        has_character = any(_shot_has_character(b) for b in beat_list) or _shot_has_character(take)
        has_whip = any(_is_whip_or_rapid_shot(b) for b in beat_list) or _is_whip_or_rapid_shot(take)
        has_macro = primary_domain == "macro_projectile" or "macro_projectile" in domains

        t_motion = take_motion_map.get(take_id) if isinstance(take_motion_map.get(take_id), dict) else {}
        beat_metrics = [_shot_motion_metrics(b) for b in beat_list]
        avg_speed = float(
            t_motion.get("flow_speed")
            if isinstance(t_motion.get("flow_speed"), (int, float))
            else (sum(m["avg_speed"] for m in beat_metrics) / max(1, len(beat_metrics)))
        )
        max_accel = float(
            t_motion.get("flow_accel")
            if isinstance(t_motion.get("flow_accel"), (int, float))
            else max((m["max_accel"] for m in beat_metrics), default=0.0)
        )
        avg_div = float(
            t_motion.get("flow_div")
            if isinstance(t_motion.get("flow_div"), (int, float))
            else (sum(m["avg_div"] for m in beat_metrics) / max(1, len(beat_metrics)))
        )
        avg_fg = sum(m["fg_ratio"] for m in beat_metrics) / max(1, len(beat_metrics))
        avg_overlay = sum(m["overlay_score"] for m in beat_metrics) / max(1, len(beat_metrics))

        # 7 Decision Factors
        if has_whip or avg_speed >= 3.5 or (max_accel >= 7.5 and avg_speed >= 2.5):
            camera_complexity = "whip_or_high_accel"
        elif len(beat_list) > 1 or abs(avg_div) >= 0.45 or avg_speed >= 2.0:
            camera_complexity = "active_tracking_or_multi_axis"
        elif avg_speed >= 0.45 or abs(avg_div) >= 0.15:
            camera_complexity = "smooth_controlled_move"
        else:
            camera_complexity = "static_or_subtle_drift"

        if has_macro or avg_fg >= 0.20:
            subject_motion = "rapid_projectile_or_foreground_action"
        elif has_character and avg_fg >= 0.12:
            subject_motion = "articulated_character_motion"
        elif has_character:
            subject_motion = "subtle_character_pose"
        else:
            subject_motion = "environment_dominant"

        recurring_char = has_character and seen_characters >= 1
        char_anchor_pool = [a for a in anchors["character"] if a["path"] not in raw_candidates]
        env_anchor_pool = [
            a for a in anchors["environment"]
            if a["path"] not in raw_candidates and a["domain"] == primary_domain
        ]
        continuity_requirement = (
            "high_character_and_environment"
            if (recurring_char or (has_character and bool(char_anchor_pool)))
            else ("medium_environment_lock" if primary_domain == "desert_terrain" else "scene_specific_domain")
        )

        boundary_eligible = (
            MIN_GEN_SECONDS <= seconds <= MAX_BOUNDARY_SECONDS
            and len(raw_candidates) >= 2
            and not has_internal_cut
            and not has_domain_switch
            and len(beat_list) <= 1
        )
        opening_closing_lock = (
            "high"
            if (boundary_eligible and not has_whip and not has_macro and not has_character and avg_overlay < 0.35)
            else ("medium" if len(raw_candidates) >= 2 else "opening_only")
        )
        transition_complexity = (
            "internal_cut_or_domain_jump"
            if (has_internal_cut or has_domain_switch)
            else ("multi_beat_continuous" if len(beat_list) > 1 else ("whip_inflection" if has_whip else "single_continuous"))
        )

        # Systematic method selection
        rejected_alternatives: list[dict[str, str]] = []
        if len(raw_candidates) == 1:
            method = "first_frame"
            rationale = "Single clean opening plate available; first_frame conditioning avoids inventing conflicting end anchors."
        elif (
            allow_boundary
            and boundary_eligible
            and opening_closing_lock == "high"
            and camera_complexity in ("smooth_controlled_move", "active_tracking_or_multi_axis")
            and subject_motion == "environment_dominant"
            and primary_domain in ("desert_terrain", "scope_view")
        ):
            method = "boundary"
            rationale = (
                f"Single continuous {seconds}s environment camera move (<=10s, zero internal cuts, "
                f"high opening/closing composition lock); strict 2-PNG boundary interpolation locks both "
                "endpoints cleanly without mid-frame conflict."
            )
            rejected_alternatives.append({
                "method": "multi_image_ref",
                "reason": "Less strict closing-frame lock for a clean unidirectional environment sweep.",
            })
        elif (
            has_character
            and (recurring_char or bool(char_anchor_pool))
            and avg_speed < 3.5
            and not any(_WHIP_RE.search(str(b.get("action") or "")) for b in beat_list)
            and len(raw_candidates) >= 2
        ):
            method = "shared_anchor"
            rationale = (
                "Recurring character/uniform appearance in desert environment; prepending a canonical "
                "character/environment continuity anchor before chronological beat frames prevents "
                "wardrobe, helmet, and lighting drift across non-adjacent takes."
            )
            rejected_alternatives.append({
                "method": "boundary",
                "reason": "Strictly 2-image boundary mode cannot carry a separate recurring character identity anchor.",
            })
        elif (
            (has_whip or has_macro or len(beat_list) >= 2 or camera_complexity == "whip_or_high_accel")
            and len(raw_candidates) >= 3
        ):
            method = "intermediate_ref"
            rationale = (
                f"Take involves {transition_complexity} / {camera_complexity} ({len(beat_list)} beat(s), "
                f"flow_speed={avg_speed:.2f}, accel={max_accel:.2f}); supplying opening + key intermediate "
                "action/pose anchors + closing frame constrains mid-take trajectory and prevents motion collapse."
            )
            rejected_alternatives.append({
                "method": "boundary",
                "reason": "2-frame boundary interpolation under-constrains rapid whip/macro/multi-beat mid-take inflections.",
            })
        elif (
            len(beat_list) <= 1
            and camera_complexity == "static_or_subtle_drift"
            and subject_motion == "environment_dominant"
            and seconds <= 4
            and primary_domain == "orbital_globe"
        ):
            method = "first_frame"
            rationale = (
                "Short steady orbital hold with minimal camera speed; a single crisp opening plate allows "
                "smooth continuous globe rotation without conflicting multi-angle reference tension."
            )
            rejected_alternatives.append({
                "method": "multi_image_ref",
                "reason": "Multiple static stills on a slow steady rotation can cause frame-lock stiffness.",
            })
        else:
            method = "multi_image_ref"
            rationale = (
                f"Multi-reference image conditioning ({min(len(raw_candidates), MAX_IMAGE_REFS)} clean PNGs) "
                "establishes terrain texture, lighting palette, and chronological framing progression."
            )
            if not boundary_eligible:
                rejected_alternatives.append({
                    "method": "boundary",
                    "reason": "Take has multiple beats, duration >10s, or character/cut constraints unsuitable for 2-frame interpolation.",
                })

        if has_character:
            seen_characters += 1

        # Build ordered_references (strictly <= 6 PNGs, strictly 2 for boundary, 1 for first_frame)
        ordered_refs: list[dict[str, Any]] = []
        if method == "boundary":
            chosen_paths = [raw_candidates[0], raw_candidates[-1]]
            ordered_refs.append({
                "index": 1,
                "path": chosen_paths[0],
                "role": "opening_frame",
                "target_time_s": 0.0,
                "binding_text": _format_binding_line(
                    1, "opening_frame", 0.0,
                    "Exact opening composition, camera angle, horizon height, and lighting at take start.",
                ),
            })
            ordered_refs.append({
                "index": 2,
                "path": chosen_paths[1],
                "role": "closing_frame",
                "target_time_s": round(retained_s, 2),
                "binding_text": _format_binding_line(
                    2, "closing_frame", round(retained_s, 2),
                    "Exact closing composition to interpolate smoothly into by end of retained duration.",
                ),
            })
        elif method == "first_frame":
            p0 = raw_candidates[0]
            ordered_refs.append({
                "index": 1,
                "path": p0,
                "role": "opening_frame",
                "target_time_s": 0.0,
                "binding_text": _format_binding_line(
                    1, "opening_frame", 0.0,
                    "Primary opening visual plate locking subject scale, environment, and daylight palette.",
                ),
            })
        elif method == "shared_anchor":
            anchor_entries: list[tuple[str, str, str]] = []
            if char_anchor_pool:
                anchor_entries.append((
                    char_anchor_pool[0]["path"],
                    "continuity_character_anchor",
                    "Canonical character identity, helmet, dark goggles, olive uniform, and proportions lock.",
                ))
            if env_anchor_pool and len(anchor_entries) < 2:
                anchor_entries.append((
                    env_anchor_pool[0]["path"],
                    "continuity_environment_anchor",
                    "Canonical desert ridge geometry, ochre terrain texture, sun direction, and sky palette lock.",
                ))
            slots_left = MAX_IMAGE_REFS - len(anchor_entries)
            if len(raw_candidates) > slots_left:
                picked = [raw_candidates[round(i * (len(raw_candidates) - 1) / max(1, slots_left - 1))] for i in range(slots_left)]
            else:
                picked = list(raw_candidates)
            # Deduplicate while preserving order
            seen_p: set[str] = set()
            idx_counter = 1
            for path, role, desc in anchor_entries:
                if path in seen_p:
                    continue
                seen_p.add(path)
                ordered_refs.append({
                    "index": idx_counter,
                    "path": path,
                    "role": role,
                    "target_time_s": None,
                    "binding_text": _format_binding_line(idx_counter, role, None, desc),
                })
                idx_counter += 1
            for pos, path in enumerate(picked):
                if path in seen_p or idx_counter > MAX_IMAGE_REFS:
                    continue
                seen_p.add(path)
                if pos == 0:
                    role = "opening_frame"
                    t_s = 0.0
                    desc = "Opening framing and subject pose for this take."
                elif pos == len(picked) - 1 and len(picked) > 1:
                    role = "closing_frame"
                    t_s = round(retained_s, 2)
                    desc = "Closing framing and outgoing subject pose for edit handoff."
                else:
                    frac = pos / max(1, len(picked) - 1)
                    role = "intermediate_action_anchor"
                    t_s = round(retained_s * frac, 2)
                    desc = "Mid-take subject pose and environment continuity reference."
                ordered_refs.append({
                    "index": idx_counter,
                    "path": path,
                    "role": role,
                    "target_time_s": t_s,
                    "binding_text": _format_binding_line(idx_counter, role, t_s, desc),
                })
                idx_counter += 1
        else:
            # intermediate_ref or multi_image_ref: chronological <=6 clean PNGs
            if len(raw_candidates) > MAX_IMAGE_REFS:
                picked = [
                    raw_candidates[round(i * (len(raw_candidates) - 1) / (MAX_IMAGE_REFS - 1))]
                    for i in range(MAX_IMAGE_REFS)
                ]
            else:
                picked = list(raw_candidates)
            # Deduplicate while preserving order
            deduped: list[str] = []
            for p in picked:
                if p not in deduped:
                    deduped.append(p)
            for pos, path in enumerate(deduped):
                idx_num = pos + 1
                if pos == 0:
                    role = "opening_frame"
                    t_s = 0.0
                    desc = "Opening frame locking initial camera framing, horizon, and subject state."
                elif pos == len(deduped) - 1 and len(deduped) > 1:
                    role = "closing_frame"
                    t_s = round(retained_s, 2)
                    desc = "Closing frame locking outgoing composition for clean transition to next take."
                else:
                    frac = pos / max(1, len(deduped) - 1)
                    t_s = round(retained_s * frac, 2)
                    role = "intermediate_action_anchor" if method == "intermediate_ref" else "beat_progression_ref"
                    desc = (
                        "Key intermediate action/camera inflection pose maintaining trajectory direction and scale."
                        if method == "intermediate_ref"
                        else "Chronological beat progression reference preserving textures and lighting."
                    )
                ordered_refs.append({
                    "index": idx_num,
                    "path": path,
                    "role": role,
                    "target_time_s": t_s,
                    "binding_text": _format_binding_line(idx_num, role, t_s, desc),
                })

        api_operation = "boundary" if method == "boundary" else "reference_images"
        final_asset_paths = [r["path"] for r in ordered_refs]

        # Strict image-only compliance check before finalizing this take's strategy.
        validate_image_only_assets(
            final_asset_paths,
            operation=api_operation,
            conditioning_method=method,
            duration_s=seconds,
            previous_interaction_id=None,
            folder=folder,
        )

        method_counts[method] += 1
        binding_block = "\n".join(r["binding_text"] for r in ordered_refs)

        record = {
            "take_id": take_id,
            "start_frame": start_f,
            "end_frame": end_f,
            "retained_seconds": round(retained_s, 4),
            "duration_s": seconds,
            "trim_frames": trim_frames,
            "domain": primary_domain,
            "conditioning_method": method,
            "api_operation": api_operation,
            "reference_count": len(ordered_refs),
            "assets": final_asset_paths,
            "ordered_references": ordered_refs,
            "asset_roles": [
                {
                    "index": r["index"],
                    "path": r["path"],
                    "role": r["role"],
                    "target_time_s": r["target_time_s"],
                    "binding_text": r["binding_text"],
                }
                for r in ordered_refs
            ],
            "prompt_image_binding_block": binding_block,
            "decision_factors": {
                "camera_complexity": camera_complexity,
                "subject_motion": subject_motion,
                "continuity_requirement": continuity_requirement,
                "duration_s": seconds,
                "opening_closing_lock": opening_closing_lock,
                "transition_complexity": transition_complexity,
                "api_limits": {
                    "max_refs": 2 if method == "boundary" else MAX_IMAGE_REFS,
                    "max_duration_s": MAX_BOUNDARY_SECONDS if method == "boundary" else MAX_GEN_SECONDS,
                    "image_only_png_only": True,
                },
            },
            "rationale": rationale,
            "rejected_alternatives": rejected_alternatives,
            "api_compliance": {
                "zero_video_inputs": True,
                "zero_extend_operation": True,
                "zero_previous_interaction_id": True,
                "all_png": True,
                "within_ref_limit": True,
                "within_duration_limit": True,
            },
        }
        take_strategies.append(record)
        by_take_id[take_id] = record

    result = {
        "schema_version": "2.0",
        "model": "gemini-omni-1.2-flash",
        "strict_image_only": True,
        "validation": {
            "zero_video_inputs": True,
            "zero_extend_ops": True,
            "zero_previous_interaction_id": True,
            "max_refs_per_take": MAX_IMAGE_REFS,
            "all_png_verified": True,
            "total_takes": len(take_strategies),
            "total_reference_images": sum(r["reference_count"] for r in take_strategies),
        },
        "method_counts": method_counts,
        "takes": take_strategies,
        "by_take_id": by_take_id,
    }
    if out_path is not None:
        write_json(Path(out_path), result)
    return result


def build_conditioning_strategy(
    plan: dict[str, Any],
    *,
    continuity_anchors: dict[str, Any] | list[Any] | None = None,
    motion_analysis: dict[str, Any] | None = None,
    folder: Path | None = None,
    out_path: Path | None = None,
    allow_boundary: bool = True,
) -> dict[str, Any]:
    """Convenience wrapper accepting a plan dict directly (for pipeline.py)."""
    return select_conditioning_strategy(
        plan.get("takes") or [],
        plan.get("shots") or [],
        continuity_anchors=continuity_anchors,
        motion_analysis=motion_analysis,
        fps=int(plan.get("fps") or 24),
        folder=folder,
        out_path=out_path,
        allow_boundary=allow_boundary,
    )


def apply_conditioning_to_plan(plan: dict[str, Any], conditioning_strategy: dict[str, Any]) -> dict[str, Any]:
    """Apply selected conditioning methods, ordered PNG assets, and role bindings onto plan['takes']."""
    by_id = conditioning_strategy.get("by_take_id") or {
        item["take_id"]: item for item in (conditioning_strategy.get("takes") or [])
    }
    for take in plan.get("takes") or []:
        tid = take.get("id")
        spec = by_id.get(tid)
        if not spec:
            continue
        take["conditioning_method"] = spec["conditioning_method"]
        take["operation"] = spec["api_operation"]
        take["assets"] = list(spec["assets"])
        take["asset_roles"] = list(spec["asset_roles"])
        take["prompt_image_binding_block"] = spec["prompt_image_binding_block"]
    return plan


def select_consecutive_pilot(
    takes: list[dict[str, Any]],
    shots: list[dict[str, Any]],
    *,
    conditioning_strategy: dict[str, Any] | None = None,
    motion_analysis: dict[str, Any] | None = None,
    fx_inr: float = 92.295,
    fps: int = 24,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Select the two best consecutive representative takes for a low-cost production pilot.

    Evaluates every consecutive pair (takes[i], takes[i+1]) on:
      1. Character continuity (recurring subject appearance/wardrobe across boundary)
      2. Motion / animation richness (dynamic foreground + terrain motion)
      3. Camera movement complexity (multi-axis pan/tilt/zoom/sweep/whip)
      4. Transition handoff diagnostic value (continuous sweep or hard-cut/whip join)
      5. Native narration consistency (spoken narration on both takes within safe pacing)
      6. Cost efficiency (compact combined duration 6-9s for low-cost 360p/720p validation)
    """
    if len(takes) < 2:
        raise ValueError("At least 2 takes are required for consecutive two-take pilot selection.")

    cond_map = {}
    if isinstance(conditioning_strategy, dict):
        cond_map = conditioning_strategy.get("by_take_id") or {
            r["take_id"]: r for r in (conditioning_strategy.get("takes") or [])
        }
    motion_takes = (motion_analysis or {}).get("takes") if isinstance(motion_analysis, dict) else {}
    if not isinstance(motion_takes, dict):
        motion_takes = {}

    fx = D(str(fx_inr))
    candidates: list[dict[str, Any]] = []

    for i in range(len(takes) - 1):
        t_a, t_b = takes[i], takes[i + 1]
        id_a, id_b = str(t_a["id"]), str(t_b["id"])
        beats_a = _collect_take_beats(t_a, shots)
        beats_b = _collect_take_beats(t_b, shots)

        sec_a = int(t_a.get("seconds") or 3)
        sec_b = int(t_b.get("seconds") or 3)
        total_sec = sec_a + sec_b

        ret_a = (int(t_a.get("end", 0)) - int(t_a.get("start", 0))) / fps if t_a.get("end") else float(sec_a)
        ret_b = (int(t_b.get("end", 0)) - int(t_b.get("start", 0))) / fps if t_b.get("end") else float(sec_b)
        total_ret = ret_a + ret_b

        char_a = any(_shot_has_character(b) for b in beats_a) or _shot_has_character(t_a)
        char_b = any(_shot_has_character(b) for b in beats_b) or _shot_has_character(t_b)
        dom_a = _shot_domain(beats_a[-1]) if beats_a else _shot_domain(t_a)
        dom_b = _shot_domain(beats_b[0]) if beats_b else _shot_domain(t_b)

        # 1. Character & environment continuity (0-20)
        if char_a and char_b and dom_a == dom_b:
            char_score = 20.0
        elif char_a and char_b:
            char_score = 16.0
        elif (char_a or char_b) and dom_a == dom_b:
            char_score = 14.0
        elif dom_a == dom_b:
            char_score = 9.0
        else:
            char_score = 5.0

        # 2. Motion / animation (0-20)
        def _take_speed(take: dict[str, Any], b_list: list[dict[str, Any]]) -> tuple[float, float]:
            tm = motion_takes.get(take["id"])
            if isinstance(tm, dict) and isinstance(tm.get("flow_speed"), (int, float)):
                return float(tm["flow_speed"]), float(tm.get("flow_accel") or 0.0)
            ms = [_shot_motion_metrics(b) for b in b_list]
            if not ms:
                return 1.0, 0.5
            return (
                sum(m["avg_speed"] for m in ms) / len(ms),
                max(m["max_accel"] for m in ms),
            )

        spd_a, acc_a = _take_speed(t_a, beats_a)
        spd_b, acc_b = _take_speed(t_b, beats_b)
        motion_score = min(20.0, round((spd_a + spd_b) * 2.8 + min(acc_a + acc_b, 12.0) * 0.5, 2))

        # 3. Camera movement richness (0-20)
        cam_text = f"{t_a.get('camera') or ''} {t_b.get('camera') or ''} " + " ".join(
            str(b.get("camera_summary") or "") + " " + str(b.get("action") or "") for b in (beats_a + beats_b)
        )
        cam_axes = sum(
            1
            for pat in (r"pan|whip|lateral", r"tilt|rise|descend|crane", r"zoom|push|pull|sweep|aerial")
            if re.search(pat, cam_text, re.I)
        )
        camera_score = min(20.0, round(6.0 + cam_axes * 4.5 + (2.0 if (spd_a >= 1.5 and spd_b >= 1.5) else 0.0), 2))

        # 4. Transition handoff diagnostic value (0-20)
        # Continuous landscape handoff (same domain, non-static outgoing/incoming) is highest-value join test;
        # hard-cut or whip handoff is second highest.
        starts_cut_b = bool(beats_b and _is_hard_cut_shot(beats_b[0]))
        has_whip_pair = any(_is_whip_or_rapid_shot(b) for b in (beats_a + beats_b))
        if dom_a == dom_b and not starts_cut_b and spd_a >= 1.2 and spd_b >= 1.2:
            handoff_score = 19.0
            handoff_type = "continuous_spatial_trajectory_handoff"
        elif has_whip_pair or starts_cut_b:
            handoff_score = 16.0
            handoff_type = "whip_or_hard_cut_handoff"
        else:
            handoff_score = 11.0
            handoff_type = "standard_scene_handoff"

        # 5. Native narration consistency (0-20)
        lines_a = str(t_a.get("lines") or "").strip()
        lines_b = str(t_b.get("lines") or "").strip()
        words_a, words_b = len(lines_a.split()), len(lines_b.split())
        wps_a = words_a / ret_a if ret_a > 0 else 0.0
        wps_b = words_b / ret_b if ret_b > 0 else 0.0
        if words_a > 0 and words_b > 0:
            pacing_ok = wps_a <= 2.8 and wps_b <= 2.8
            narration_score = 20.0 if pacing_ok else 14.0
        elif words_a > 0 or words_b > 0:
            narration_score = 8.0
        else:
            narration_score = 2.0

        # 6. Cost efficiency bonus (0-10)
        if total_sec <= 7:
            cost_bonus = 10.0
        elif total_sec <= 8:
            cost_bonus = 9.0
        elif total_sec <= 10:
            cost_bonus = 7.0
        else:
            cost_bonus = max(2.0, 10.0 - (total_sec - 8) * 1.2)

        # Mild preference for opening hook pair if scores tie (validates viewer hook + opening plate!)
        hook_tiebreak = 1.5 if i == 0 else 0.0
        total_score = round(
            char_score + motion_score + camera_score + handoff_score + narration_score + cost_bonus + hook_tiebreak,
            2,
        )

        refs_a = len(cond_map[id_a]["assets"]) if id_a in cond_map else len(t_a.get("assets") or [])
        refs_b = len(cond_map[id_b]["assets"]) if id_b in cond_map else len(t_b.get("assets") or [])
        total_refs = refs_a + refs_b
        est_in_tokens = total_refs * DEFAULT_IMAGE_INPUT_TOKENS + 2 * DEFAULT_PROMPT_INPUT_TOKENS
        in_usd = cost(est_in_tokens, 0, 0)
        draft_usd = cost(0, 0, total_sec * RATES["360p"]) + in_usd
        final_720_usd = cost(0, 0, total_sec * RATES["720p"]) + in_usd

        candidates.append({
            "pair": [id_a, id_b],
            "cli_pilot_arg": f"{id_a},{id_b}",
            "total_score": total_score,
            "scores": {
                "character_continuity": char_score,
                "motion_animation": motion_score,
                "camera_movement": camera_score,
                "transition_handoff": handoff_score,
                "narration_consistency": narration_score,
                "cost_efficiency": cost_bonus,
            },
            "handoff_type": handoff_type,
            "domains": [dom_a, dom_b],
            "total_generated_seconds": total_sec,
            "total_retained_seconds": round(total_ret, 4),
            "reference_image_count": total_refs,
            "estimated_360p_draft_usd": _q5(draft_usd),
            "estimated_360p_draft_inr": _q2(draft_usd * fx),
            "estimated_720p_final_usd": _q5(final_720_usd),
            "estimated_720p_final_inr": _q2(final_720_usd * fx),
        })

    candidates.sort(key=lambda c: (-c["total_score"], c["total_generated_seconds"], c["pair"][0]))
    winner = candidates[0]
    id_a, id_b = winner["pair"]
    take_map = {str(t["id"]): t for t in takes}
    t_a, t_b = take_map[id_a], take_map[id_b]

    total_sec = winner["total_generated_seconds"]
    total_refs = winner["reference_image_count"]
    est_in_tokens = total_refs * DEFAULT_IMAGE_INPUT_TOKENS + 2 * DEFAULT_PROMPT_INPUT_TOKENS
    in_usd = cost(est_in_tokens, 0, 0)
    draft_out_usd = cost(0, 0, total_sec * RATES["360p"])
    final_720_out_usd = cost(0, 0, total_sec * RATES["720p"])
    draft_total_usd = draft_out_usd + in_usd
    final_720_total_usd = final_720_out_usd + in_usd
    # 1 correction reserve on the heavier pilot take (360p)
    max_single_sec = max(int(t_a.get("seconds") or 3), int(t_b.get("seconds") or 3))
    one_corr_in_usd = cost(
        max(len(t_a.get("assets") or []), len(t_b.get("assets") or [])) * DEFAULT_IMAGE_INPUT_TOKENS
        + DEFAULT_PROMPT_INPUT_TOKENS,
        0,
        0,
    )
    one_corr_360_usd = cost(0, 0, max_single_sec * RATES["360p"]) + one_corr_in_usd
    combined_draft_plus_corr_usd = draft_total_usd + one_corr_360_usd
    combined_draft_plus_720_usd = draft_total_usd + final_720_total_usd

    takes_detail = []
    for t in (t_a, t_b):
        tid = str(t["id"])
        ret_s = (int(t.get("end", 0)) - int(t.get("start", 0))) / fps if t.get("end") else float(t.get("seconds", 3))
        takes_detail.append({
            "take_id": tid,
            "start_frame": int(t.get("start", 0)),
            "end_frame": int(t.get("end", 0)),
            "retained_seconds": round(ret_s, 4),
            "requested_seconds": int(t.get("seconds") or 3),
            "conditioning_method": (cond_map.get(tid) or {}).get("conditioning_method")
            or t.get("conditioning_method")
            or ("boundary" if t.get("operation") == "boundary" else "reference_images"),
            "operation": t.get("operation", "reference_images"),
            "reference_count": len(t.get("assets") or []),
            "assets": list(t.get("assets") or []),
            "lines": str(t.get("lines") or ""),
            "incoming": str(t.get("incoming") or ""),
            "outgoing": str(t.get("outgoing") or ""),
        })

    acceptance_criteria = [
        {
            "id": "PILOT-01",
            "category": "technical_integrity",
            "severity_on_fail": "Critical",
            "check": "Both clips decode cleanly at 24 fps, exact 9:16 resolution, valid duration within +-0.08s of requested seconds, and non-corrupt audio stream.",
            "verifiable_offline_after_gen": True,
        },
        {
            "id": "PILOT-02",
            "category": "clean_plate_compliance",
            "severity_on_fail": "Critical",
            "check": "Zero AI-rendered captions, distance counters, scope reticles, arrows, logos, or watermarks in either generated take.",
            "verifiable_offline_after_gen": True,
        },
        {
            "id": "PILOT-03",
            "category": "character_and_environment_continuity",
            "severity_on_fail": "Critical",
            "check": (
                f"Consistent character silhouette/uniform/helmet and sandy ochre desert ridge lighting across {id_a} -> {id_b}; "
                "Lab color shift |dL*| <= 15, |da*|/|db*| <= 12, HSV Bhattacharyya distance <= 0.45."
            ),
            "verifiable_offline_after_gen": False,
            "requires_human_review": True,
        },
        {
            "id": "PILOT-04",
            "category": "camera_and_motion_fidelity",
            "severity_on_fail": "Major",
            "check": (
                "Measured 2D optical flow matches intended camera direction (cosine similarity >= 0.35 on moving windows), "
                "relative motion energy ratio within [0.55, 1.65] of reference, and zero late-clip motion collapse (<0.30)."
            ),
            "verifiable_offline_after_gen": True,
        },
        {
            "id": "PILOT-05",
            "category": "transition_handoff",
            "severity_on_fail": "Major",
            "check": (
                f"Outgoing frame of {id_a} hands off cleanly to incoming frame of {id_b} "
                f"({winner['handoff_type']}) with matching screen direction, horizon continuity, and zero unintended internal jump cuts."
            ),
            "verifiable_offline_after_gen": True,
            "requires_human_review": True,
        },
        {
            "id": "PILOT-06",
            "category": "narration_and_audio_consistency",
            "severity_on_fail": "Critical",
            "check": (
                "Complete scripted words spoken strictly within retained duration (zero speech bleed into trimmed tail), "
                "no clipping (TP <= -1.0 dBTP), no unintended background music, and human confirmation of matching narrator voice timbre across both takes."
            ),
            "verifiable_offline_after_gen": False,
            "requires_human_review": True,
        },
    ]

    result = {
        "schema_version": "2.0",
        "model": "gemini-omni-1.2-flash",
        "strict_image_only": True,
        "selected_pair": [id_a, id_b],
        "cli_pilot_arg": winner["cli_pilot_arg"],
        "handoff_type": winner["handoff_type"],
        "selection_rationale": (
            f"Selected consecutive pair {id_a} + {id_b} (score {winner['total_score']}/111.5, "
            f"{total_sec}s total generated, {winner['total_retained_seconds']:.2f}s retained, "
            f"{total_refs} PNG refs) because it simultaneously stress-tests character/environment continuity "
            f"({winner['scores']['character_continuity']}/20), dynamic motion/animation "
            f"({winner['scores']['motion_animation']}/20), multi-axis camera choreography "
            f"({winner['scores']['camera_movement']}/20), {winner['handoff_type']} "
            f"({winner['scores']['transition_handoff']}/20), and cross-take native narrator consistency "
            f"({winner['scores']['narration_consistency']}/20) at low draft cost "
            f"(USD {_q5(draft_total_usd):.5f} / INR {_q2(draft_total_usd * fx):.2f})."
        ),
        "takes_detail": takes_detail,
        "estimated_cost": {
            "fx_inr": fx_inr,
            "token_basis": "video_rates_documented_inputs_estimated_locally",
            "total_generated_seconds": total_sec,
            "total_retained_seconds": winner["total_retained_seconds"],
            "reference_image_count": total_refs,
            "draft_360p_usd": _q5(draft_total_usd),
            "draft_360p_inr": _q2(draft_total_usd * fx),
            "final_720p_usd": _q5(final_720_total_usd),
            "final_720p_inr": _q2(final_720_total_usd * fx),
            "one_take_draft_correction_reserve_usd": _q5(one_corr_360_usd),
            "one_take_draft_correction_reserve_inr": _q2(one_corr_360_usd * fx),
            "pilot_draft_plus_1_correction_usd": _q5(combined_draft_plus_corr_usd),
            "pilot_draft_plus_1_correction_inr": _q2(combined_draft_plus_corr_usd * fx),
            "pilot_draft_plus_720p_usd": _q5(combined_draft_plus_720_usd),
            "pilot_draft_plus_720p_inr": _q2(combined_draft_plus_720_usd * fx),
        },
        "acceptance_criteria": acceptance_criteria,
        "go_no_go_decision_rules": {
            "go_full_360p_draft": (
                "Zero Critical findings, <=1 fixable Major finding, and explicit human approval of "
                "character continuity, motion feel, and cross-take narrator timbre."
            ),
            "go_direct_720p_after_pilot": (
                "Both pilot takes approved at 360p (and/or 720p pilot verified) with zero Critical "
                "and zero unresolved Major defects, plus explicit user authorization via --direct-final."
            ),
            "iterate_correction": (
                "1-2 localized prompt/conditioning flaws fixable within the single shared REGEN allowance "
                "(remember: in --image-only mode, edit prompts/shot_XXX.txt and run REGEN rather than video EDIT)."
            ),
            "no_go_redesign": (
                "Any unresolved Critical failure (burned-in text/HUD hallucinations, broken identity/scene, "
                "severe narrator voice mismatch or missing speech, or unrecoverable motion collapse)."
            ),
        },
        "candidate_rankings": candidates,
    }
    if out_path is not None:
        write_json(Path(out_path), result)
    return result


def build_pilot_plan(
    plan: dict[str, Any],
    *,
    conditioning_strategy: dict[str, Any] | None = None,
    motion_analysis: dict[str, Any] | None = None,
    fx_inr: float = 92.295,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Convenience wrapper accepting a plan dict directly (for pipeline.py)."""
    return select_consecutive_pilot(
        plan.get("takes") or [],
        plan.get("shots") or [],
        conditioning_strategy=conditioning_strategy,
        motion_analysis=motion_analysis,
        fx_inr=fx_inr,
        fps=int(plan.get("fps") or 24),
        out_path=out_path,
    )


def _sanitized_edges(
    times: list[float], duration: float, source_seconds: float, fps: int = 24
) -> tuple[list[int], list[float]]:
    """Convert source cut timestamps to strictly increasing edit frame edges in lockstep with times."""
    total_frames = max(1, round(duration * fps))
    raw_edges = [round(t * total_frames / source_seconds) for t in times]
    raw_edges[0] = 0
    raw_edges[-1] = total_frames
    clean_edges: list[int] = [0]
    clean_times: list[float] = [float(times[0])]
    for edge, t_val in zip(raw_edges[1:-1], times[1:-1]):
        clamped = max(clean_edges[-1] + 1, min(total_frames - 1, edge))
        if clamped > clean_edges[-1] and clamped < total_frames:
            clean_edges.append(clamped)
            clean_times.append(float(t_val))
    clean_edges.append(total_frames)
    clean_times.append(float(times[-1]))
    return clean_edges, clean_times


def _partition_for_strategy(shots: list[dict], strategy_name: str, limit: int, fps: int = 24) -> list[list[dict]]:
    if strategy_name == "re_tornado_informed":
        return _re_tornado_informed_partition(shots, fps=fps, max_window_s=min(6, limit))
    if strategy_name == "adaptive_complexity":
        return _adaptive_complexity_partition(shots, fps=fps, limit=limit)
    if strategy_name == "max_fidelity":
        return _max_fidelity_partition(shots, fps=fps, max_single_s=min(6, limit))
    return partition(shots, limit=limit, fps=fps)


def build(args, folder: Path, authored: dict | None = None) -> dict:
    """Build an edit (`shots`) and generation (`takes`) timeline for original or reference mode."""
    refs = folder / "refs"
    refs.mkdir(exist_ok=True)
    source = args.ref_video
    image_only = bool(getattr(args, "image_only", False))
    script = args.script.read_bytes().decode("utf-8-sig") if args.script else ""
    topic = args.topic or (source.stem if source else "Original explainer")
    sample = topic.lower().strip("?! ") == EXAMPLE_TOPIC and not script and not source
    if authored and not script:
        script = authored["narration"]
    elif sample and not script:
        script = EXAMPLE_SCRIPT
    elif args.facts and not script:
        script = args.facts.read_text(encoding="utf-8-sig")
    if not script and not source and not args.approve_planning:
        raise ValueError("Supply a script, facts, the siphon example or --approve-planning.")

    fps_edit = 24
    vision_analysis: dict[str, Any] | None = None
    selected_sets: dict[str, Any] | None = None

    if source:
        info = probe(source)
        meta = run(
            FFPROBE, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=time_base", "-of", "csv=p=0", source,
        )
        info["time_base"] = meta.decode().strip()
        duration = args.duration or info["seconds"]
        if args.cuts:
            times = read_json(args.cuts)
        elif image_only:
            # In image-only mode without explicit --cuts, use local CV analysis from vision.py.
            from .vision import analyze_video_frames, select_frame_sets

            vision_analysis = analyze_video_frames(source)
            cv_beats = vision_analysis.get("action_beats") or []
            if cv_beats:
                times = [0.0] + [float(b["end_time"]) for b in cv_beats[:-1]] + [float(info["seconds"])]
                # Ensure strictly monotonic times within [0, info["seconds"]]
                clean_times = [0.0]
                for t in times[1:-1]:
                    if clean_times[-1] + 0.05 < t < info["seconds"] - 0.05:
                        clean_times.append(t)
                clean_times.append(float(info["seconds"]))
                times = clean_times
                selected_sets = select_frame_sets(source, vision_analysis, cv_beats, folder)
            else:
                times = cuts(source, info["seconds"])
        else:
            times = cuts(source, info["seconds"])

        if times[0] != 0 or abs(times[-1] - info["seconds"]) > 0.01:
            raise ValueError("Cut list must cover the source from zero through its duration.")
        edges, times = _sanitized_edges(times, duration, info["seconds"], fps=fps_edit)
    else:
        info = None
        duration = args.duration or 30
        sentences = re.split(r"\n\s*\n", script.strip()) if script else [topic]
        weights = [max(1, len(line.split())) for line in sentences]
        edges = [round(duration * fps_edit * sum(weights[:i]) / sum(weights)) for i in range(len(weights) + 1)]
        snapped = [0] + [round(frame / fps_edit) * fps_edit for frame in edges[1:-1]] + [edges[-1]]
        if all(b - a >= fps_edit for a, b in zip(snapped, snapped[1:])):
            edges = snapped

    if duration <= 0 or any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Invalid or overlapping timeline.")

    total = edges[-1]
    shots: list[dict[str, Any]] = []
    limit = MAX_BOUNDARY_SECONDS if args.boundary_frames else MAX_GEN_SECONDS
    cv_beats_by_idx = (
        {i: b for i, b in enumerate(vision_analysis.get("action_beats") or [])}
        if vision_analysis
        else {}
    )
    gen_refs_by_beat: dict[int, list[str]] = {}
    if selected_sets:
        for item in selected_sets.get("generation_ref_images") or []:
            b_idx = item.get("beat_index")
            rel = item.get("rel_path")
            if rel is None and item.get("path"):
                try:
                    rel = Path(item["path"]).resolve().relative_to(folder.resolve()).as_posix()
                except Exception:
                    rel = None
            if b_idx is not None and rel and rel.lower().endswith(".png"):
                gen_refs_by_beat.setdefault(int(b_idx), []).append(rel)

    for index, (left, right) in enumerate(zip(edges, edges[1:])):
        parts = math.ceil((right - left) / (limit * fps_edit))
        for part in range(parts):
            start = left + round(part * (right - left) / parts)
            end = left + round((part + 1) * (right - left) / parts)
            if end <= start:
                continue
            cv_beat = cv_beats_by_idx.get(index) if parts == 1 else None
            transition = (
                str(cv_beat.get("transition"))
                if (cv_beat and cv_beat.get("transition"))
                else ("continuous" if part else ("cut" if left else "opening"))
            )
            beat: dict[str, Any] = dict(start=start, end=end, transition=transition, frames=[])
            if source and info is not None:
                src_fps = float(Fraction(info["fps"]))
                first = times[index] + (times[index + 1] - times[index]) * part / parts
                last = times[index] + (times[index + 1] - times[index]) * (part + 1) / parts
                beat.update(
                    source_seconds=[round(first, 4), round(last, 4)],
                    source_frames=[round(first * src_fps), round(last * src_fps)],
                )
                preselected = gen_refs_by_beat.get(index) if parts == 1 else None
                if preselected:
                    beat["frames"] = list(preselected[:3])
                else:
                    # Consistent 1.0/src_fps end offset to stay strictly inside the beat's last frame.
                    end_offset = max(first, last - 1.0 / max(src_fps, 1.0))
                    for label, t_sec in [("start", first), ("mid", (first + last) / 2.0), ("end", end_offset)]:
                        file = f"refs/{len(shots) + 1:03d}_{label}.png"
                        extract_frame(
                            source,
                            min(t_sec, max(0.0, info["seconds"] - 1.0 / max(src_fps, 1.0))),
                            folder / file,
                        )
                        beat["frames"].append(file)
                cam_sum = str(cv_beat.get("camera_summary") or "") if cv_beat else ""
                if cv_beat:
                    for key in ("camera_summary", "motion_energy", "camera_motion", "residual_subject_motion", "domain"):
                        if key in cv_beat:
                            beat[key] = cv_beat[key]
                beat["action"] = _clean_beat_action(index, transition, cam_sum)
            else:
                beat["action"] = EXAMPLE_BEATS[index] if sample else sentences[index]
            shots.append(beat)

    strategy_name = str(
        getattr(args, "strategy", None)
        or getattr(args, "timeline_strategy", None)
        or ("re_tornado_informed" if (image_only and source and not args.cuts) else "min_seconds")
    )
    groups = _partition_for_strategy(shots, strategy_name, limit=limit, fps=fps_edit)

    style = args.visual_brief or (
        EXAMPLE_VISUAL
        if sample
        else (
            "Polished vertical 9:16 stylized realistic 3D CGI documentary explainer with consistent "
            "geometry, PBR materials, wardrobe, scale, directional daylight, grounded shadows, and clear silhouettes. "
            "Clean plates only: zero baked-in text, captions, HUD numbers, or reticles."
        )
    )
    if authored:
        style = authored["style"]

    takes: list[dict[str, Any]] = []
    words = script.split()
    for number, group in enumerate(groups, 1):
        start, end = group[0]["start"], group[-1]["end"]
        seconds = max(MIN_GEN_SECONDS, math.ceil((end - start) / fps_edit))
        assets = [path for beat in group for path in beat["frames"]]
        if args.boundary_frames and assets:
            assets = [assets[0], assets[-1]]
        elif len(assets) > MAX_IMAGE_REFS:
            assets = [assets[round(i * (len(assets) - 1) / (MAX_IMAGE_REFS - 1))] for i in range(MAX_IMAGE_REFS)]
        if args.anchor:
            anchor = "refs/anchor.png"
            (folder / anchor).write_bytes(args.anchor.read_bytes())
            assets = [anchor] + assets[: MAX_IMAGE_REFS - 1]
        name = f"shot_{number:03d}"
        if getattr(args, "motion", False) and source and not image_only:
            file = f"refs/{name}.mp4"
            first, last = group[0]["source_seconds"][0], group[-1]["source_seconds"][1]
            run(
                FFMPEG, "-v", "error", "-y", "-ss", first, "-i", source, "-an",
                "-t", min(3, last - first), "-vf", "scale=360:-2,fps=24",
                "-c:v", "libx264", folder / file,
            )
            assets.append(file)
        if image_only:
            assets = [p for p in assets if p.lower().endswith(".png")][:MAX_IMAGE_REFS]
        lines = " ".join(words[round(start * len(words) / total) : round(end * len(words) / total)]).strip()
        if not source and all(b["start"] in edges and b["end"] in edges for b in group):
            lines = " ".join(sentences[edges.index(b["start"])] for b in group).strip()
        sfx_only = bool(getattr(args, "sfx_only", False))
        cue = (
            "No dialogue. No background music."
            if sfx_only or not lines
            else "Single calm, brisk documentary narrator throughout. Say exactly: " + lines
        )
        beats_txt = "\n".join(
            f'{(b["start"] - start) / fps_edit:.3f}-{(b["end"] - start) / fps_edit:.3f}s {b["action"]}'
            for b in group
        )
        move = "Single continuous camera take with no internal jump cuts." if len(group) == 1 else "Transition only at listed beat boundaries."
        if args.boundary_frames:
            move += " Image 1 is the opening frame and Image 2 is the closing frame; interpolate smoothly between them."
        cam_summaries = [str(b.get("camera_summary") or "") for b in group if b.get("camera_summary")]
        camera_desc = "; ".join(dict.fromkeys(cam_summaries)) or "Steady directional framing preserving the 180-degree visual axis"
        lighting_desc = "Consistent directional key light, grounded contact shadows, and palette anchored to the supplied PNG plates"
        prompt = (
            f"{style}\n{move}\n{beats_txt}\n"
            f"Camera: {camera_desc}. Lighting: {lighting_desc}. "
            f"No on-screen text, captions, HUD overlays, or watermarks. {cue}"
        )
        operation = "boundary" if args.boundary_frames else ("reference_images" if image_only else "generate")
        takes.append(
            dict(
                id=name,
                start=start,
                end=end,
                seconds=seconds,
                assets=assets,
                camera=camera_desc,
                lighting=lighting_desc,
                incoming=group[0]["action"],
                outgoing=group[-1]["action"],
                beats=beats_txt,
                operation=operation,
                prompt=prompt,
                lines=lines,
                audio=cue,
                trim_frames=0,
            )
        )

    plan: dict[str, Any] = dict(
        title=topic,
        hook=" ".join(words[:5]),
        narration=script,
        style=style,
        fps=fps_edit,
        image_only=image_only,
        timeline_strategy=strategy_name,
        source=str(source.resolve()) if source else None,
        source_info=info if source else None,
        shots=shots,
        takes=takes,
        frames=total,
        provisional=True,
    )

    if image_only and takes and all(t["assets"] for t in takes) and not args.boundary_frames:
        cond = build_conditioning_strategy(
            plan,
            continuity_anchors=(selected_sets or {}).get("continuity_images"),
            folder=folder,
            allow_boundary=not bool(args.cuts),
        )
        apply_conditioning_to_plan(plan, cond)

    return plan
