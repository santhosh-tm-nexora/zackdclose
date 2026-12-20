"""Deterministic local narration planning, audio verification, captions, and graphic overlays.

Zero AI API calls, zero network access. Uses Python stdlib, Pillow, ASS/SRT, FFmpeg, and FFprobe.
"""
from __future__ import annotations

import array
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from config import FFMPEG, FFPROBE


# ---------------------------------------------------------------------------
# Reference-grounded constants & narrator / caption / overlay specifications
# ---------------------------------------------------------------------------

CAPTION_SAFE_ZONE_Y_NORM: tuple[float, float] = (0.76, 0.855)
SHORTS_BOTTOM_UI_Y_NORM: tuple[float, float] = (0.855, 1.0)

DEFAULT_SNIPER_NARRATOR_SPEC: dict[str, Any] = {
    "voice_id": "documentary_male_en_us_v1",
    "accent": "General American English (neutral, crisp articulation)",
    "perceived_age": "late 20s to mid 30s",
    "vocal_tone": "calm, brisk, authoritative educational documentary explainer; zero melodrama",
    "speaking_speed_wpm": 144,
    "speaking_speed_wps_target": 2.4,
    "speaking_speed_wps_max": 2.8,
    "energy": "steady, engaging, controlled emphasis on distance numbers and ballistic terms",
    "narrative_continuity": (
        "Single consistent narrator voice across every take with uniform mic presence, "
        "pitch register, cadence, and clean breath handoff across edit joins."
    ),
    "audio_bed_policy": "No background music. Clean diegetic SFX bed only (desert wind, rifle report, supersonic crack).",
    "pronunciation_guide": {
        "McMillan TAC-50": "mak-MIL-un tak-FIF-tee",
        ".50 BMG": "FIF-tee B-M-G",
        "Coriolis": "kor-ee-OH-lis",
        "Iraq": "ih-RAHK",
        "Canadian": "kuh-NAY-dee-un",
        "Eiffel Tower": "EYE-ful TOW-er",
        "2.2 miles": "two point two miles",
        "3,540 meters": "three thousand five hundred forty meters",
        "400 meters": "four hundred meters",
        "20 meters": "twenty meters",
        "trajectory": "truh-JEK-tuh-ree",
        "ballistic": "buh-LIS-tik",
        "supersonic": "soo-per-SAH-nik",
    },
    "prompt_voice_directive": (
        "Single consistent late-20s/early-30s General American male documentary narrator; "
        "calm, crisp, brisk cadence (~2.4 words/sec), steady analytical energy, zero background music."
    ),
}

DEFAULT_OVERLAY_PROMPT_EXCLUSIONS: list[str] = [
    "No burned-in captions, subtitles, or narration text anywhere in the frame.",
    "No numerical distance counters or HUD text (e.g., '0.0 MILES', '2.2 MILES', '20 m', '400 m').",
    "No top-down map markers, dashed measurement lines, or 'SNIPER'/'YOU' callout labels.",
    "No circular black sniper scope matte, lens bezel ring, crosshairs, mil-dots, or BDC reticle.",
    "No directional red/coral gravity arrows, white crosswind arrows, or curved Earth-rotation arrows.",
    "No yellow/white parabolic or perspective ballistic trajectory diagram overlays.",
    "No logos, channel badges, or watermarks.",
]

AUDIO_VERIFICATION_CAPABILITIES: dict[str, list[str]] = {
    "offline_verifiable": [
        "Spoken word count and speaking rate (WPS) against actual retained take duration (excluding trim_frames and trailing pad).",
        "Prompt/audio 'No dialogue' contradiction detection on narrated takes.",
        "Narrator specification presence and directive consistency across take prompts.",
        "Audio stream presence, codec, sample rate, channel layout, duration, and A/V start_time sync via FFprobe.",
        "PCM energy inspection: missing narration (near-silence in retained span), trimmed head/tail speech bleed, abrupt cut-edge energy spikes (+/-40ms), excessive silence gaps.",
        "Sample clipping and EBU R128 loudness measurement (integrated I, LRA, true peak TP > -1.0 dBTP) via FFmpeg loudnorm pass 1.",
        "Heuristic sustained-background-music energy-floor indicator (clearly labeled heuristic, not a music classifier).",
    ],
    "requires_live_audio_review": [
        "Perceptual narrator voice timbre, accent, perceived age, and identity consistency across independently generated takes.",
        "Exact word-for-word spoken fidelity, pronunciation accuracy (e.g., Coriolis, Iraq, Eiffel Tower), and absence of slurred or hallucinated words.",
        "Natural prosody, emotional emphasis, and seamless conversational breath pacing across cut joins.",
        "Definitive distinction between subtle ambient synth music and wind/drone sound effects.",
    ],
}

_LOCAL_ALIGNER_PACKAGES = ("whisper", "faster_whisper", "vosk", "whisperx", "aeneas")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _write_json_atomic(path: Path, data: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\calibrib.ttf",
            r"C:\Windows\Fonts\verdanab.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\calibri.ttf",
        ]
    )
    for font_path in candidates:
        if Path(font_path).is_file():
            try:
                return ImageFont.truetype(font_path, size=max(8, int(size)))
            except OSError:
                continue
    return ImageFont.load_default()


def _save_png(image: Image.Image, out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, format="PNG")
    return out_path


def _draw_outlined_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    *,
    fill: tuple[int, int, int, int] = (255, 255, 255, 255),
    outline_fill: tuple[int, int, int, int] = (0, 0, 0, 255),
    stroke_width: int = 4,
    shadow_offset: tuple[int, int] = (2, 3),
    shadow_fill: tuple[int, int, int, int] = (0, 0, 0, 140),
    anchor: str | None = None,
) -> tuple[int, int, int, int]:
    """Draw crisp bold outlined text with subtle drop shadow and return pixel bbox."""
    x, y = xy
    is_ttf = isinstance(font, ImageFont.FreeTypeFont)
    if is_ttf:
        kwargs: dict[str, Any] = {"font": font}
        if anchor is not None:
            kwargs["anchor"] = anchor
        if shadow_offset != (0, 0):
            draw.text(
                (x + shadow_offset[0], y + shadow_offset[1]),
                text,
                fill=shadow_fill,
                stroke_width=stroke_width,
                stroke_fill=shadow_fill,
                **kwargs,
            )
        draw.text(
            (x, y),
            text,
            fill=fill,
            stroke_width=stroke_width,
            stroke_fill=outline_fill,
            **kwargs,
        )
        return draw.textbbox((x, y), text, stroke_width=stroke_width, **kwargs)

    # Bitmap default font fallback (no TrueType anchor / stroke_width support)
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    px, py = x - bb[0], y - bb[1]
    if anchor == "mm":
        px -= tw / 2.0
        py -= th / 2.0
    elif anchor == "lm":
        py -= th / 2.0
    for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        draw.text((px + ox, py + oy), text, font=font, fill=outline_fill)
    draw.text((px, py), text, font=font, fill=fill)
    return (int(px), int(py), int(px + tw), int(py + th))


def _extract_take_text(take: dict) -> str:
    raw = take.get("lines")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                txt = item.get("text") or item.get("line") or ""
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt.strip())
        if parts:
            return " ".join(parts)
    narration = take.get("narration")
    if isinstance(narration, str) and narration.strip():
        return narration.strip()
    return ""


def _compute_take_timing(take: dict, default_fps: float = 24.0, lead_margin_s: float = 0.12) -> dict[str, Any]:
    fps = float(take.get("fps") or default_fps)
    if fps <= 0:
        fps = default_fps
    start = int(take.get("start", 0))
    end = int(take.get("end", 0))
    trim_frames = max(0, int(take.get("trim_frames", 0)))
    retained_frames = max(0, end - start)
    retained_s = (retained_frames / fps) if retained_frames > 0 else float(take.get("seconds") or 0.0)
    generated_s = float(take.get("seconds") or retained_s)
    if generated_s < retained_s:
        generated_s = retained_s
    trim_start_s = trim_frames / fps
    trailing_trim_s = max(0.0, generated_s - trim_start_s - retained_s)
    margin = min(lead_margin_s, retained_s * 0.12) if retained_s > 0 else 0.0
    usable_s = max(0.0, retained_s - 2.0 * margin)
    return {
        "fps": fps,
        "start_frame": start,
        "end_frame": end,
        "trim_frames": trim_frames,
        "timeline_start_s": round(start / fps, 4),
        "timeline_end_s": round((end / fps) if end > start else (start / fps + retained_s), 4),
        "retained_seconds": round(retained_s, 4),
        "generated_seconds": round(generated_s, 4),
        "trim_start_s": round(trim_start_s, 4),
        "trailing_trim_s": round(trailing_trim_s, 4),
        "safe_speech_window_in_clip_s": [
            round(trim_start_s + margin, 4),
            round(trim_start_s + max(margin, retained_s - margin), 4),
        ],
        "usable_speech_seconds": round(usable_s, 4),
    }


# ---------------------------------------------------------------------------
# 1. Narration Planning & Timing Verification (`narration_plan.json`)
# ---------------------------------------------------------------------------

def check_narration_timing(
    takes: list[dict],
    max_wps: float = 2.8,
    narrator_spec: dict[str, Any] | None = None,
    lead_margin_s: float = 0.12,
    default_fps: float = 24.0,
) -> list[dict[str, Any]]:
    """Validate speaking rate against RETAINED duration, trim-bleed risk, and contradictions."""
    spec = {**DEFAULT_SNIPER_NARRATOR_SPEC, **(narrator_spec or {})}
    target_wps = float(spec.get("speaking_speed_wps_target") or 2.4)
    pron_guide = spec.get("pronunciation_guide") or {}

    findings: list[dict[str, Any]] = []
    for take in takes:
        take_id = str(take.get("id", "unknown"))
        timing = _compute_take_timing(take, default_fps=default_fps, lead_margin_s=lead_margin_s)
        retained_s = timing["retained_seconds"]
        usable_s = timing["usable_speech_seconds"]
        trailing_trim_s = timing["trailing_trim_s"]

        text = _extract_take_text(take)
        words = text.split()
        word_count = len(words)
        wps = (word_count / retained_s) if retained_s > 0 else 0.0
        wps_usable = (word_count / usable_s) if usable_s > 0 else wps
        est_speech_s = (word_count / target_wps) if (word_count > 0 and target_wps > 0) else 0.0
        min_speech_s = (word_count / max_wps) if (word_count > 0 and max_wps > 0) else 0.0

        prompt_text = str(take.get("prompt") or "")
        audio_text = str(take.get("audio") or "")
        has_no_dialogue = bool(
            re.search(r"\bno\s+dialogue\b", prompt_text, flags=re.IGNORECASE)
            or re.search(r"\bno\s+dialogue\b", audio_text, flags=re.IGNORECASE)
        )
        contradiction = bool(word_count > 0 and has_no_dialogue)
        too_fast = bool(word_count > 0 and (retained_s <= 0 or wps > max_wps))
        spills_into_trimmed = bool(
            word_count > 0
            and (
                (retained_s <= 0)
                or (min_speech_s > retained_s)
                or (trailing_trim_s > 0.0 and wps > max_wps)
            )
        )
        recommended_max_words = max(0, math.floor(retained_s * max_wps))

        pron_terms = [
            term for term in pron_guide
            if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text, flags=re.IGNORECASE)
        ]

        issues: list[str] = []
        if too_fast:
            issues.append(
                f"Speaking rate {wps:.2f} wps over retained {retained_s:.3f}s exceeds safe limit {max_wps:.2f} wps."
            )
        if spills_into_trimmed:
            issues.append(
                f"Spoken text ({word_count} words, min {min_speech_s:.2f}s at {max_wps:.1f} wps) "
                f"risks spilling past retained window ({retained_s:.2f}s) into trimmed footage "
                f"(head trim {timing['trim_start_s']:.2f}s, tail pad {trailing_trim_s:.2f}s)."
            )
        if contradiction:
            issues.append("Contradiction: 'No dialogue' appears alongside non-empty narration text.")

        findings.append(
            {
                "id": take_id,
                "words": word_count,
                "text": text,
                "timeline_start_s": timing["timeline_start_s"],
                "timeline_end_s": timing["timeline_end_s"],
                "retained_seconds": retained_s,
                "generated_seconds": timing["generated_seconds"],
                "trim_start_s": timing["trim_start_s"],
                "trailing_trim_s": trailing_trim_s,
                "safe_speech_window_in_clip_s": timing["safe_speech_window_in_clip_s"],
                "usable_speech_seconds": usable_s,
                "wps": round(wps, 3),
                "wps_usable": round(wps_usable, 3),
                "max_wps": max_wps,
                "estimated_speech_duration_s": round(est_speech_s, 3),
                "recommended_max_words": recommended_max_words,
                "too_fast": too_fast,
                "spills_into_trimmed_region": spills_into_trimmed,
                "no_dialogue_contradiction": contradiction,
                "pronunciation_terms_used": pron_terms,
                "ok": not issues,
                "issues": issues,
            }
        )
    return findings


def build_narration_plan(
    plan: dict[str, Any],
    folder: Path | None = None,
    *,
    narrator_spec: dict[str, Any] | None = None,
    max_wps: float = 2.8,
    lead_margin_s: float = 0.12,
) -> dict[str, Any]:
    """Build (and optionally write) a complete `narration_plan.json` specification."""
    fps = float(plan.get("fps") or 24.0)
    plan_spec = (
        plan.get("narrator_spec")
        or (plan.get("continuity") or {}).get("narrator_spec")
        or {}
    )
    merged_spec = {**DEFAULT_SNIPER_NARRATOR_SPEC, **(plan_spec if isinstance(plan_spec, dict) else {}), **(narrator_spec or {})}
    merged_spec["speaking_speed_wps_max"] = max_wps

    takes = list(plan.get("takes") or [])
    per_take = check_narration_timing(
        takes,
        max_wps=max_wps,
        narrator_spec=merged_spec,
        lead_margin_s=lead_margin_s,
        default_fps=fps,
    )

    total_words = sum(r["words"] for r in per_take)
    total_retained = round(sum(r["retained_seconds"] for r in per_take), 4)
    total_generated = round(sum(r["generated_seconds"] for r in per_take), 4)
    narrated_count = sum(1 for r in per_take if r["words"] > 0)
    warnings = [r for r in per_take if not r["ok"]]

    result = {
        "schema_version": "2.0",
        "title": plan.get("title", ""),
        "fps": fps,
        "lead_margin_s": lead_margin_s,
        "narrator_spec": merged_spec,
        "summary": {
            "take_count": len(per_take),
            "narrated_takes": narrated_count,
            "silent_or_sfx_only_takes": len(per_take) - narrated_count,
            "total_words": total_words,
            "total_retained_seconds": total_retained,
            "total_generated_seconds": total_generated,
            "total_trimmed_or_padded_seconds": round(max(0.0, total_generated - total_retained), 4),
            "overall_retained_wps": round(total_words / total_retained, 3) if total_retained > 0 else 0.0,
            "warning_count": len(warnings),
            "trim_bleed_risk_takes": [r["id"] for r in per_take if r["spills_into_trimmed_region"]],
            "contradiction_takes": [r["id"] for r in per_take if r["no_dialogue_contradiction"]],
            "ok": len(warnings) == 0,
        },
        "takes": per_take,
        "verification_capabilities": AUDIO_VERIFICATION_CAPABILITIES,
    }
    if folder is not None:
        out_path = _write_json_atomic(Path(folder) / "narration_plan.json", result)
        result["plan_path"] = str(out_path)
    return result


# ---------------------------------------------------------------------------
# 2. Offline Audio Inspection Utilities (FFmpeg / FFprobe / PCM analysis)
# ---------------------------------------------------------------------------

def _parse_loudnorm_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("", "-inf", "inf", "nan", "-nan"):
        return None
    try:
        parsed = float(text)
        return parsed if math.isfinite(parsed) else None
    except ValueError:
        return None


def measure_audio_loudness(
    path: Path,
    *,
    target_i: float = -14.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
) -> dict[str, Any]:
    """Run FFmpeg EBU R128 loudnorm measurement pass (Pass 1) and parse JSON stats."""
    path = Path(path)
    proc = subprocess.run(
        [
            FFMPEG,
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-vn",
            "-af",
            f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json",
            "-f",
            "null",
            "-",
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise ValueError(f"FFmpeg loudnorm measurement failed for {path}: {proc.stderr.strip()}")

    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", proc.stderr, flags=re.DOTALL)
    if not matches:
        raise ValueError(f"Could not parse loudnorm JSON from FFmpeg output for {path}.")
    raw = json.loads(matches[-1])

    measured_i = _parse_loudnorm_float(raw.get("input_i"))
    measured_tp = _parse_loudnorm_float(raw.get("input_tp"))
    measured_lra = _parse_loudnorm_float(raw.get("input_lra"))
    measured_thresh = _parse_loudnorm_float(raw.get("input_thresh"))
    target_offset = _parse_loudnorm_float(raw.get("target_offset"))
    is_silence = measured_i is None or measured_tp is None

    return {
        "target_i": target_i,
        "target_tp": target_tp,
        "target_lra": target_lra,
        "measured_i": measured_i,
        "measured_tp": measured_tp,
        "measured_lra": measured_lra,
        "measured_thresh": measured_thresh,
        "target_offset": target_offset,
        "is_silence": is_silence,
        "true_peak_exceeds_minus_1_dbtp": bool(measured_tp is not None and measured_tp > -1.0),
        "raw": raw,
    }


def _rms_dbfs(samples: array.array, start: int, end: int) -> float:
    n = max(0, end - start)
    if n == 0:
        return -120.0
    acc = 0.0
    for idx in range(start, end):
        v = samples[idx] / 32768.0
        acc += v * v
    rms = math.sqrt(acc / n)
    if rms <= 1e-6:
        return -120.0
    return round(20.0 * math.log10(rms), 2)


def _peak_dbfs(samples: array.array, start: int, end: int) -> tuple[float, int]:
    if end <= start:
        return -120.0, 0
    max_abs = 0
    clipped = 0
    for idx in range(start, end):
        a = abs(samples[idx])
        if a > max_abs:
            max_abs = a
        if a >= 32760:
            clipped += 1
    if max_abs == 0:
        return -120.0, clipped
    return round(20.0 * math.log10(max_abs / 32768.0), 2), clipped


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return -120.0
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 2)


def inspect_audio_file(
    path: Path,
    *,
    retained_start_s: float = 0.0,
    retained_end_s: float | None = None,
    expect_speech: bool = True,
    max_silence_gap_s: float = 1.5,
    edge_window_s: float = 0.04,
    peak_limit_dbtp: float = -1.0,
    silence_threshold_dbfs: float = -45.0,
    speech_threshold_dbfs: float = -34.0,
    edge_spike_threshold_dbfs: float = -18.0,
) -> dict[str, Any]:
    """Offline FFprobe + PCM energy + EBU R128 audio anomaly detector.

    Detects missing narration, trimmed-region speech bleed, abrupt cut-edge energy,
    excessive silence gaps, clipping/true-peak violations, and heuristic music-floor signals.
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Audio inspection target does not exist: {path}")

    probe_proc = subprocess.run(
        [FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if probe_proc.returncode != 0:
        raise ValueError(f"FFprobe failed for {path}: {probe_proc.stderr.strip()}")
    probe_data = json.loads(probe_proc.stdout or "{}")
    audio_stream = next((s for s in probe_data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if audio_stream is None:
        anomalies = ["missing_audio_stream"] if expect_speech else []
        return {
            "path": str(path),
            "has_audio": False,
            "expect_speech": expect_speech,
            "anomalies": anomalies,
            "ok": not anomalies,
            "verification_scope": AUDIO_VERIFICATION_CAPABILITIES,
        }

    sr = 16000
    pcm_proc = subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
        check=False,
        capture_output=True,
    )
    if pcm_proc.returncode != 0:
        raise ValueError(f"FFmpeg PCM decode failed for {path}: {pcm_proc.stderr.decode('utf-8', 'replace').strip()}")

    samples = array.array("h")
    raw_bytes = pcm_proc.stdout
    usable_len = len(raw_bytes) - (len(raw_bytes) % 2)
    samples.frombytes(raw_bytes[:usable_len])
    total_samples = len(samples)
    total_duration_s = total_samples / sr if sr > 0 else 0.0

    r_start_s = max(0.0, float(retained_start_s))
    r_end_s = total_duration_s if retained_end_s is None else min(total_duration_s, float(retained_end_s))
    r_start_i = min(total_samples, max(0, round(r_start_s * sr)))
    r_end_i = min(total_samples, max(r_start_i, round(r_end_s * sr)))

    frame_s = 0.02
    frame_n = int(sr * frame_s)
    ret_frame_rms: list[float] = []
    for pos in range(r_start_i, r_end_i, frame_n):
        stop = min(r_end_i, pos + frame_n)
        if stop > pos:
            ret_frame_rms.append(_rms_dbfs(samples, pos, stop))

    sorted_rms = sorted(ret_frame_rms)
    mean_rms = _rms_dbfs(samples, r_start_i, r_end_i)
    p10_rms = _percentile(sorted_rms, 0.10)
    p90_rms = _percentile(sorted_rms, 0.90)
    sample_peak_dbfs, clipped_samples = _peak_dbfs(samples, r_start_i, r_end_i)

    silent_frames = sum(1 for v in ret_frame_rms if v < silence_threshold_dbfs)
    active_frames = sum(1 for v in ret_frame_rms if v > speech_threshold_dbfs)
    frame_count = max(1, len(ret_frame_rms))
    silence_ratio = round(silent_frames / frame_count, 4)
    speech_active_ratio = round(active_frames / frame_count, 4)

    # Longest contiguous silence gap inside the retained region
    longest_gap_frames = 0
    cur_gap = 0
    for v in ret_frame_rms:
        if v < silence_threshold_dbfs:
            cur_gap += 1
            if cur_gap > longest_gap_frames:
                longest_gap_frames = cur_gap
        else:
            cur_gap = 0
    longest_silence_s = round(longest_gap_frames * frame_s, 3)

    # Abrupt cut-edge energy check (+/- edge_window_s at start/end of retained span)
    edge_n = max(1, min((r_end_i - r_start_i) // 2, round(edge_window_s * sr)))
    start_edge_rms = _rms_dbfs(samples, r_start_i, r_start_i + edge_n)
    end_edge_rms = _rms_dbfs(samples, max(r_start_i, r_end_i - edge_n), r_end_i)

    # Trimmed head/tail speech bleed check
    def _region_bleed(i0: int, i1: int) -> dict[str, Any]:
        dur = (i1 - i0) / sr
        if dur < 0.04:
            return {"duration_s": round(dur, 4), "active_s": 0.0, "max_rms_dbfs": -120.0, "bleed_detected": False}
        rms_vals = [_rms_dbfs(samples, p, min(i1, p + frame_n)) for p in range(i0, i1, frame_n)]
        active = sum(1 for v in rms_vals if v > speech_threshold_dbfs) * frame_s
        peak_r = max(rms_vals) if rms_vals else -120.0
        return {
            "duration_s": round(dur, 4),
            "active_s": round(active, 3),
            "max_rms_dbfs": peak_r,
            "bleed_detected": bool(active >= 0.12 and peak_r > -32.0),
        }

    head_trim = _region_bleed(0, r_start_i)
    tail_trim = _region_bleed(r_end_i, total_samples)

    # Loudness pass 1 (EBU R128)
    loudness = measure_audio_loudness(path)
    measured_tp = loudness.get("measured_tp")

    # Heuristic background-music / steady-bed floor indicator
    retained_dur = max(0.0, (r_end_i - r_start_i) / sr)
    dynamic_spread_db = round(p90_rms - p10_rms, 2)
    possible_music_bed = bool(
        retained_dur >= 1.5
        and p10_rms > -34.0
        and dynamic_spread_db < 14.0
        and silence_ratio < 0.02
    )

    anomalies: list[str] = []
    warnings: list[str] = []
    if expect_speech and (speech_active_ratio < 0.08 or p90_rms < -40.0):
        anomalies.append("missing_narration")
    if head_trim["bleed_detected"]:
        anomalies.append("trimmed_head_speech_bleed")
    if tail_trim["bleed_detected"]:
        anomalies.append("trimmed_tail_speech_bleed")
    if measured_tp is not None and measured_tp > peak_limit_dbtp:
        anomalies.append("true_peak_exceeds_limit")
    if clipped_samples > 0:
        anomalies.append("sample_clipping_detected")
    if start_edge_rms > edge_spike_threshold_dbfs:
        warnings.append("abrupt_start_boundary_energy")
    if end_edge_rms > edge_spike_threshold_dbfs:
        warnings.append("abrupt_end_boundary_energy")
    if expect_speech and longest_silence_s > max_silence_gap_s:
        warnings.append("excessive_silence_gap")
    if possible_music_bed:
        warnings.append("possible_unintended_background_music_heuristic")

    return {
        "path": str(path),
        "has_audio": True,
        "expect_speech": expect_speech,
        "stream": {
            "codec_name": audio_stream.get("codec_name"),
            "sample_rate": int(audio_stream.get("sample_rate") or 0),
            "channels": int(audio_stream.get("channels") or 0),
            "channel_layout": audio_stream.get("channel_layout"),
            "duration_s": round(total_duration_s, 4),
            "start_time_s": round(float(audio_stream.get("start_time") or 0.0), 4),
        },
        "retained_window_s": [round(r_start_s, 4), round(r_end_s, 4)],
        "pcm_metrics": {
            "mean_rms_dbfs": mean_rms,
            "p10_rms_dbfs": p10_rms,
            "p90_rms_dbfs": p90_rms,
            "dynamic_spread_db": dynamic_spread_db,
            "sample_peak_dbfs": sample_peak_dbfs,
            "clipped_samples": clipped_samples,
            "silence_ratio": silence_ratio,
            "speech_active_ratio": speech_active_ratio,
            "longest_silence_gap_s": longest_silence_s,
            "start_edge_rms_dbfs": start_edge_rms,
            "end_edge_rms_dbfs": end_edge_rms,
        },
        "trimmed_region_bleed": {
            "head": head_trim,
            "tail": tail_trim,
        },
        "background_music_indicator": {
            "possible_music_bed": possible_music_bed,
            "heuristic_only": True,
            "note": (
                "Local PCM energy-floor heuristic only (high p10 RMS with narrow dynamic spread and near-zero pauses). "
                "Requires live audio review to distinguish subtle music from wind/ambient SFX."
            ),
        },
        "loudness_ebu_r128": loudness,
        "anomalies": anomalies,
        "warnings": warnings,
        "ok": len(anomalies) == 0,
        "verification_scope": AUDIO_VERIFICATION_CAPABILITIES,
    }


def inspect_assembly_audio(
    final_path: Path,
    *,
    take_paths: list[Path] | None = None,
    plan: dict[str, Any] | None = None,
    expect_speech: bool = True,
) -> dict[str, Any]:
    """Run offline audio verification on the final export and optional per-take clips."""
    final_report = inspect_audio_file(final_path, expect_speech=expect_speech)
    per_take_reports: list[dict[str, Any]] = []

    if take_paths and plan and plan.get("takes"):
        fps = float(plan.get("fps") or 24.0)
        for take, clip_path in zip(plan["takes"], take_paths):
            trim_start_s = int(take.get("trim_frames", 0)) / fps
            retained_s = max(0, int(take["end"]) - int(take["start"])) / fps
            has_lines = bool(_extract_take_text(take))
            take_rep = inspect_audio_file(
                clip_path,
                retained_start_s=trim_start_s,
                retained_end_s=trim_start_s + retained_s,
                expect_speech=has_lines,
            )
            take_rep["take_id"] = take.get("id")
            per_take_reports.append(take_rep)

    return {
        "final": final_report,
        "takes": per_take_reports,
        "all_ok": final_report["ok"] and all(r["ok"] for r in per_take_reports),
        "verification_scope": AUDIO_VERIFICATION_CAPABILITIES,
    }


# ---------------------------------------------------------------------------
# 3. Captions (`caption_plan.json` + editable SRT/ASS + alignment provenance)
# ---------------------------------------------------------------------------

def detect_local_alignment_tools() -> dict[str, Any]:
    """Check which local speech-to-text / forced-alignment packages are installed."""
    installed = {pkg: (importlib.util.find_spec(pkg) is not None) for pkg in _LOCAL_ALIGNER_PACKAGES}
    available = [pkg for pkg, ok in installed.items() if ok]
    return {
        **installed,
        "available_tools": available,
        "active_aligner": None,
        "timing_method_default": "estimated_word_proportional",
        "note": (
            "No local forced-alignment pass executed; caption timestamps are word-count-proportional "
            "estimates over retained take durations unless replaced by verified_speech_timestamps."
        ),
    }


def _format_srt_time(seconds: float) -> str:
    ms = max(0, round(seconds * 1000))
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _format_ass_time(seconds: float) -> str:
    cs = max(0, round(seconds * 100))
    hours, cs = divmod(cs, 360_000)
    minutes, cs = divmod(cs, 6_000)
    secs, cs = divmod(cs, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _parse_srt_time(stamp: str) -> float:
    m = re.fullmatch(r"\s*(\d+):(\d{2}):(\d{2})[,.](\d{3})\s*", stamp)
    if not m:
        raise ValueError(f"Invalid SRT timestamp: {stamp!r}")
    h, mn, s, ms = map(int, m.groups())
    return h * 3600.0 + mn * 60.0 + s + ms / 1000.0


def _parse_ass_time(stamp: str) -> float:
    m = re.fullmatch(r"\s*(\d+):(\d{2}):(\d{2})\.(\d{2})\s*", stamp)
    if not m:
        raise ValueError(f"Invalid ASS timestamp: {stamp!r}")
    h, mn, s, cs = map(int, m.groups())
    return h * 3600.0 + mn * 60.0 + s + cs / 100.0


def _escape_ass_text(text: str) -> str:
    cleaned = text.replace("\\", "\\\\").replace("{", r"\{").replace("}", r"\}")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n").replace("\n", r"\N")
    return cleaned


def _group_caption_words(words: list[str], words_per_cue: int = 3) -> list[list[str]]:
    """Split words into balanced 2-3 word groups without creating 1-word orphans when avoidable."""
    if words_per_cue < 1:
        raise ValueError("words_per_cue must be at least 1.")
    n = len(words)
    if n == 0:
        return []
    if words_per_cue == 3 and n >= 4 and (n % 3) == 1:
        # Balance trailing 4 words into 2 + 2 instead of 3 + 1; preserves exact cue count ceil(n/3).
        chunks = [words[i : i + 3] for i in range(0, n - 4, 3)]
        chunks.append(words[n - 4 : n - 2])
        chunks.append(words[n - 2 : n])
        return chunks
    return [words[i : i + words_per_cue] for i in range(0, n, words_per_cue)]


def default_caption_style(size: tuple[int, int] = (720, 1280)) -> dict[str, Any]:
    """Return sniper-reference-validated bold white caption style scaled to target resolution."""
    w, h = size
    scale = h / 1280.0
    return {
        "font_name": "Arial",
        "bold": True,
        "font_size": max(18, round(50 * scale)),
        "primary_color_ass": "&H00FFFFFF",
        "secondary_color_ass": "&H0000FFFF",
        "outline_color_ass": "&H00000000",
        "back_color_ass": "&H64000000",
        "border_style": 1,
        "outline_px": round(4.5 * scale, 1),
        "shadow_px": round(2.0 * scale, 1),
        "alignment": 2,
        "margin_l": max(16, round(44 * scale)),
        "margin_r": max(16, round(44 * scale)),
        "margin_v": max(40, round(245 * scale)),
        "target_y_norm": 0.785,
        "safe_zone_y_norm": list(CAPTION_SAFE_ZONE_Y_NORM),
        "play_res_x": w,
        "play_res_y": h,
    }


def write_srt(cues: list[dict[str, Any]], out_srt: Path) -> Path:
    out_srt = Path(out_srt)
    out_srt.parent.mkdir(parents=True, exist_ok=True)
    srt_lines = [
        f"{idx}\n{_format_srt_time(float(cue['start']))} --> {_format_srt_time(float(cue['end']))}\n{cue['text']}\n"
        for idx, cue in enumerate(cues, 1)
    ]
    out_srt.write_text("\n".join(srt_lines), encoding="utf-8")
    return out_srt


def write_ass(
    cues: list[dict[str, Any]],
    out_ass: Path,
    size: tuple[int, int] = (720, 1280),
    style: dict[str, Any] | None = None,
) -> Path:
    out_ass = Path(out_ass)
    out_ass.parent.mkdir(parents=True, exist_ok=True)
    st = {**default_caption_style(size), **(style or {})}
    bold_flag = -1 if st.get("bold", True) else 0
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {int(st['play_res_x'])}\n"
        f"PlayResY: {int(st['play_res_y'])}\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{st['font_name']},{int(st['font_size'])},{st['primary_color_ass']},"
        f"{st['secondary_color_ass']},{st['outline_color_ass']},{st['back_color_ass']},"
        f"{bold_flag},0,0,0,100,100,0,0,{int(st['border_style'])},{st['outline_px']},{st['shadow_px']},"
        f"{int(st['alignment'])},{int(st['margin_l'])},{int(st['margin_r'])},{int(st['margin_v'])},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    events = [
        f"Dialogue: 0,{_format_ass_time(float(cue['start']))},{_format_ass_time(float(cue['end']))},"
        f"Default,,0,0,0,,{_escape_ass_text(str(cue['text']))}"
        for cue in cues
    ]
    out_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return out_ass


def parse_srt(path: Path) -> list[dict[str, Any]]:
    content = Path(path).read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    blocks = [b.strip() for b in re.split(r"\n\s*\n", content) if b.strip()]
    cues: list[dict[str, Any]] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        time_idx = 0 if "-->" in lines[0] else (1 if len(lines) > 1 and "-->" in lines[1] else -1)
        if time_idx < 0:
            continue
        left, _, right = lines[time_idx].partition("-->")
        start_s = _parse_srt_time(left)
        end_s = _parse_srt_time(right)
        text = " ".join(lines[time_idx + 1 :]).strip()
        if end_s > start_s and text:
            cues.append(
                {
                    "index": len(cues) + 1,
                    "start": round(start_s, 3),
                    "end": round(end_s, 3),
                    "text": text,
                    "word_count": len(text.split()),
                }
            )
    return cues


def parse_ass(path: Path) -> list[dict[str, Any]]:
    content = Path(path).read_text(encoding="utf-8-sig")
    cues: list[dict[str, Any]] = []
    for raw_line in content.splitlines():
        if not raw_line.startswith("Dialogue:"):
            continue
        payload = raw_line[len("Dialogue:") :].strip()
        parts = payload.split(",", 9)
        if len(parts) < 10:
            continue
        start_s = _parse_ass_time(parts[1])
        end_s = _parse_ass_time(parts[2])
        text = re.sub(r"\{[^}]*\}", "", parts[9]).replace(r"\N", " ").strip()
        if end_s > start_s and text:
            cues.append(
                {
                    "index": len(cues) + 1,
                    "start": round(start_s, 3),
                    "end": round(end_s, 3),
                    "text": text,
                    "word_count": len(text.split()),
                }
            )
    return cues


def load_editable_captions(path: Path) -> dict[str, Any]:
    """Load editable captions from JSON (`caption_plan.json`), `.srt`, or `.ass`."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        cues = list(data.get("cues") or [])
        timing_method = str(data.get("timing_method") or "estimated_word_proportional")
        return {
            "source_path": str(path),
            "timing_method": timing_method,
            "timing_verified": bool(data.get("timing_verified", timing_method == "verified_speech_timestamps")),
            "style": data.get("style"),
            "resolution": tuple(data["resolution"]) if data.get("resolution") else (720, 1280),
            "cues": cues,
        }
    if suffix == ".srt":
        cues = parse_srt(path)
        return {
            "source_path": str(path),
            "timing_method": "user_edited_srt",
            "timing_verified": False,
            "style": None,
            "resolution": (720, 1280),
            "cues": cues,
        }
    if suffix == ".ass":
        cues = parse_ass(path)
        return {
            "source_path": str(path),
            "timing_method": "user_edited_ass",
            "timing_verified": False,
            "style": None,
            "resolution": (720, 1280),
            "cues": cues,
        }
    raise ValueError(f"Unsupported editable caption format: {path.suffix} (expected .json, .srt, or .ass)")


def sync_caption_plan(
    source: Path | dict[str, Any],
    *,
    out_srt: Path | None = None,
    out_ass: Path | None = None,
    size: tuple[int, int] = (720, 1280),
) -> dict[str, Any]:
    """Validate and re-sync editable captions (JSON/SRT/ASS) into fresh SRT/ASS files."""
    loaded = load_editable_captions(source) if isinstance(source, (Path, str)) else dict(source)
    cues = list(loaded.get("cues") or [])
    prev_end = 0.0
    normalized: list[dict[str, Any]] = []
    for idx, cue in enumerate(cues, 1):
        start_s = float(cue["start"])
        end_s = float(cue["end"])
        text = str(cue.get("text") or "").strip()
        if start_s < 0 or end_s <= start_s:
            raise ValueError(f"Invalid caption cue timing at index {idx}: {start_s} -> {end_s}")
        if start_s + 0.001 < prev_end:
            raise ValueError(f"Overlapping caption cue at index {idx}: {start_s} < previous end {prev_end}")
        prev_end = end_s
        if text:
            normalized.append({**cue, "index": len(normalized) + 1, "start": round(start_s, 3), "end": round(end_s, 3), "text": text})

    srt_written = str(write_srt(normalized, out_srt)) if out_srt is not None else None
    ass_written = str(write_ass(normalized, out_ass, size=size, style=loaded.get("style"))) if out_ass is not None else None
    return {
        "cue_count": len(normalized),
        "timing_method": loaded.get("timing_method", "estimated_word_proportional"),
        "timing_verified": bool(loaded.get("timing_verified", False)),
        "srt_path": srt_written,
        "ass_path": ass_written,
        "cues": normalized,
    }


def generate_timed_captions(
    takes: list[dict],
    out_srt: Path | None,
    out_ass: Path | None = None,
    words_per_cue: int = 3,
    fps: int = 24,
    max_wps: float = 2.8,
    size: tuple[int, int] = (720, 1280),
    style: dict[str, Any] | None = None,
    timing_method: str = "estimated_word_proportional",
) -> dict[str, Any]:
    """Generate 2-to-3-word-balanced proportional SRT and bold white ASS captions.

    Explicitly labels `timing_method` (`estimated_word_proportional` vs `verified_speech_timestamps`)
    so estimated timings are never mistaken for verified forced-alignment timestamps.
    """
    if words_per_cue < 1:
        raise ValueError("words_per_cue must be at least 1.")

    cues: list[dict[str, Any]] = []
    total_words = 0
    total_duration = 0.0

    for take in takes:
        take_fps = float(take.get("fps") or fps)
        start_s = float(take.get("start", 0)) / take_fps
        end_s = float(take.get("end", 0)) / take_fps
        if end_s <= start_s:
            continue
        total_duration = max(total_duration, end_s)
        text = _extract_take_text(take)
        words = text.split()
        if not words:
            continue
        total_words += len(words)
        span = end_s - start_s
        chunks = _group_caption_words(words, words_per_cue=words_per_cue)
        cursor_words = 0
        for chunk in chunks:
            cue_start = start_s + span * (cursor_words / len(words))
            cursor_words += len(chunk)
            cue_end = start_s + span * (cursor_words / len(words))
            if cue_end <= cue_start:
                continue
            cues.append(
                {
                    "index": len(cues) + 1,
                    "take_id": take.get("id", ""),
                    "start": round(cue_start, 3),
                    "end": round(cue_end, 3),
                    "text": " ".join(chunk),
                    "word_count": len(chunk),
                    "timing_method": timing_method,
                }
            )

    srt_path_str = str(write_srt(cues, Path(out_srt))) if out_srt is not None else None
    cap_style = {**default_caption_style(size), **(style or {})}
    ass_path_str = str(write_ass(cues, Path(out_ass), size=size, style=cap_style)) if out_ass is not None else None

    timing_report = check_narration_timing(takes, max_wps=max_wps, default_fps=float(fps))
    warnings = [row for row in timing_report if not row["ok"]]
    aligners = detect_local_alignment_tools()

    return {
        "schema_version": "2.0",
        "timing_method": timing_method,
        "timing_verified": timing_method == "verified_speech_timestamps",
        "timing_disclaimer": (
            "Cue timestamps are word-count-proportional estimates across retained take durations, "
            "NOT verified forced-alignment speech timestamps."
            if timing_method != "verified_speech_timestamps"
            else "Cue timestamps verified against speech alignment."
        ),
        "local_alignment_tools": aligners,
        "resolution": list(size),
        "style": cap_style,
        "cue_count": len(cues),
        "word_count": total_words,
        "total_duration_s": round(total_duration, 4),
        "overall_wps": round(total_words / total_duration, 3) if total_duration > 0 else 0.0,
        "srt_path": srt_path_str,
        "ass_path": ass_path_str,
        "timing_report": timing_report,
        "timing_warnings": warnings,
        "cues": cues,
    }


def build_caption_plan(
    plan_or_takes: dict[str, Any] | list[dict[str, Any]],
    folder: Path | None = None,
    *,
    words_per_cue: int = 3,
    fps: int = 24,
    size: tuple[int, int] = (720, 1280),
    max_wps: float = 2.8,
) -> dict[str, Any]:
    """Build `caption_plan.json` plus editable `overlays/captions.srt` and `overlays/captions.ass`."""
    if isinstance(plan_or_takes, dict):
        takes = list(plan_or_takes.get("takes") or [])
        fps = int(plan_or_takes.get("fps") or fps)
    else:
        takes = list(plan_or_takes)

    out_srt = (Path(folder) / "overlays" / "captions.srt") if folder is not None else None
    out_ass = (Path(folder) / "overlays" / "captions.ass") if folder is not None else None

    caption_plan = generate_timed_captions(
        takes,
        out_srt=out_srt,
        out_ass=out_ass,
        words_per_cue=words_per_cue,
        fps=fps,
        max_wps=max_wps,
        size=size,
    )
    caption_plan["editable_files"] = {
        "plan_json": "caption_plan.json",
        "srt": "overlays/captions.srt",
        "ass": "overlays/captions.ass",
    }
    if folder is not None:
        plan_path = _write_json_atomic(Path(folder) / "caption_plan.json", caption_plan)
        caption_plan["plan_path"] = str(plan_path)
    return caption_plan


# ---------------------------------------------------------------------------
# 4. Local Deterministic Graphical Overlay Renderers (Reference-Calibrated)
# ---------------------------------------------------------------------------

def render_distance_counter(
    text: str,
    out_path: Path,
    size: tuple[int, int] = (720, 1280),
    *,
    style: str = "clean_outlined",
    y_norm: float = 0.13,
    label: str = "DISTANCE",
) -> Path:
    """Render a clean RGBA distance counter HUD overlay PNG (e.g., '2.2 MILES').

    `style='clean_outlined'` matches the inspected sniper reference video (bold white
    uppercase text with crisp black outline & subtle drop shadow centered near y=0.13h).
    `style='pill_hud'` renders the translucent pill backdrop variant.
    """
    w, h = size
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    if style == "pill_hud":
        font_size = max(24, round(w * 0.088))
        label_font_size = max(12, round(w * 0.025))
        font = _load_font(font_size, bold=True)
        label_font = _load_font(label_font_size, bold=True)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad_x = max(20, round(w * 0.045))
        pad_y = max(12, round(h * 0.015))
        cx = w // 2
        top_y = round(h * y_norm)
        pill_w = tw + pad_x * 2
        pill_h = th + pad_y * 2 + label_font_size + 10
        x0, y0, x1, y1 = cx - pill_w // 2, top_y, cx + pill_w // 2, top_y + pill_h
        radius = max(10, round(pill_h * 0.22))
        draw.rounded_rectangle((x0 + 3, y0 + 4, x1 + 3, y1 + 4), radius=radius, fill=(0, 0, 0, 85))
        draw.rounded_rectangle(
            (x0, y0, x1, y1),
            radius=radius,
            fill=(14, 18, 24, 192),
            outline=(255, 255, 255, 110),
            width=max(2, round(w * 0.003)),
        )
        bar_pad = round(pill_w * 0.18)
        draw.line((x0 + bar_pad, y0 + 6, x1 - bar_pad, y0 + 6), fill=(245, 185, 66, 235), width=max(3, round(w * 0.005)))
        lb = draw.textbbox((0, 0), label, font=label_font)
        draw.text((cx - (lb[2] - lb[0]) // 2, y0 + 12), label, font=label_font, fill=(220, 226, 235, 220))
        tx = cx - tw // 2 - bbox[0]
        ty = y0 + 14 + label_font_size + pad_y // 2 - bbox[1]
        draw.text((tx + 2, ty + 2), text, font=font, fill=(0, 0, 0, 150))
        draw.text((tx, ty), text, font=font, fill=(255, 255, 255, 255))
        return _save_png(img, out_path)

    # Sniper-reference style: crisp bold white outlined uppercase centered at y_norm
    font_size = max(24, round(w * 0.086))
    stroke_w = max(3, round(w * 0.0075))
    font = _load_font(font_size, bold=True)
    _draw_outlined_text(
        draw,
        (w / 2.0, h * y_norm),
        text.upper(),
        font,
        fill=(255, 255, 255, 255),
        outline_fill=(0, 0, 0, 255),
        stroke_width=stroke_w,
        shadow_offset=(max(1, round(w * 0.003)), max(2, round(w * 0.005))),
        anchor="mm",
    )
    return _save_png(img, out_path)


def render_distance_counter_sequence(
    start_val: float,
    end_val: float,
    steps: int,
    out_dir: Path,
    *,
    start_s: float,
    end_s: float,
    unit: str = "MILES",
    decimals: int = 1,
    size: tuple[int, int] = (720, 1280),
    prefix: str = "distance_counter",
    style: str = "clean_outlined",
    y_norm: float = 0.13,
) -> list[dict[str, Any]]:
    """Render an animated numerical distance counter sequence as timed RGBA PNG steps."""
    if steps < 1:
        raise ValueError("steps must be >= 1.")
    if end_s <= start_s:
        raise ValueError("end_s must exceed start_s.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    span = end_s - start_s
    actual_steps = max(1, min(steps, max(1, int(span / 0.05))))
    entries: list[dict[str, Any]] = []
    for idx in range(actual_steps):
        frac = (idx / (actual_steps - 1)) if actual_steps > 1 else 1.0
        val = start_val + (end_val - start_val) * frac
        label = f"{val:.{decimals}f} {unit}".strip()
        t0 = start_s + span * (idx / actual_steps)
        t1 = start_s + span * ((idx + 1) / actual_steps)
        file_path = out_dir / f"{prefix}_{idx:03d}.png"
        render_distance_counter(label, file_path, size=size, style=style, y_norm=y_norm)
        entries.append(
            {
                "step": idx,
                "label": label,
                "path": str(file_path),
                "start": round(t0, 3),
                "end": round(t1, 3),
                "x": 0,
                "y": 0,
            }
        )
    return entries


def render_aerial_distance_map(
    out_path: Path,
    size: tuple[int, int] = (720, 1280),
    *,
    top_label: str = "SNIPER",
    bottom_label: str = "YOU",
    distance_label: str = "2.2 MILES",
) -> Path:
    """Render the sniper-reference aerial top-down distance map (SNIPER <-> YOU, dashed line, 2.2 MILES)."""
    w, h = size
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx = w // 2
    top_y = round(h * 0.185)
    bot_y = round(h * 0.700)  # Clears caption safe zone (0.76..0.855) cleanly
    ring_r = max(10, round(w * 0.025))
    dot_r = max(3, round(w * 0.0075))
    line_w = max(3, round(w * 0.008))

    # Vertical dashed measurement line with crisp dark outline
    dash_len = max(12, round(h * 0.018))
    gap_len = max(8, round(h * 0.011))
    y = top_y + ring_r + 6
    y_stop = bot_y - ring_r - 6
    while y < y_stop:
        seg_end = min(y + dash_len, y_stop)
        draw.line((cx, y, cx, seg_end), fill=(0, 0, 0, 220), width=line_w + 4)
        draw.line((cx, y, cx, seg_end), fill=(255, 255, 255, 250), width=line_w)
        y += dash_len + gap_len

    # Concentric target rings (top = SNIPER, bottom = YOU)
    ring_w = max(3, round(w * 0.006))
    for cy_pt in (top_y, bot_y):
        draw.ellipse((cx - ring_r - 2, cy_pt - ring_r - 2, cx + ring_r + 2, cy_pt + ring_r + 2), outline=(0, 0, 0, 220), width=ring_w + 3)
        draw.ellipse((cx - ring_r, cy_pt - ring_r, cx + ring_r, cy_pt + ring_r), outline=(255, 255, 255, 255), width=ring_w)
        draw.ellipse((cx - dot_r - 1, cy_pt - dot_r - 1, cx + dot_r + 1, cy_pt + dot_r + 1), fill=(0, 0, 0, 220))
        draw.ellipse((cx - dot_r, cy_pt - dot_r, cx + dot_r, cy_pt + dot_r), fill=(255, 255, 255, 255))

    label_font = _load_font(max(18, round(w * 0.044)), bold=True)
    dist_font = _load_font(max(26, round(w * 0.088)), bold=True)
    stroke_sm = max(2, round(w * 0.0055))
    stroke_lg = max(3, round(w * 0.0075))

    _draw_outlined_text(draw, (cx, top_y - ring_r - round(h * 0.022)), top_label.upper(), label_font, stroke_width=stroke_sm, anchor="mm")
    _draw_outlined_text(draw, (cx, bot_y + ring_r + round(h * 0.020)), bottom_label.upper(), label_font, stroke_width=stroke_sm, anchor="mm")
    _draw_outlined_text(
        draw,
        (cx + round(w * 0.045), round(h * 0.452)),
        distance_label.upper(),
        dist_font,
        stroke_width=stroke_lg,
        anchor="lm",
    )
    return _save_png(img, out_path)


def render_force_arrow(
    out_path: Path,
    size: tuple[int, int] = (720, 1280),
    *,
    direction: str = "down",
    color: tuple[int, int, int, int] = (255, 92, 78, 252),
    x_norm: float = 0.625,
    y_start_norm: float = 0.255,
    y_end_norm: float = 0.440,
    label: str | None = None,
) -> Path:
    """Render a bold coral/red educational force vector arrow (e.g., Gravity pull onto bullet)."""
    w, h = size
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx = round(w * x_norm)
    y0 = round(h * y_start_norm)
    y1 = round(h * y_end_norm)
    shaft_half = max(8, round(w * 0.026))
    head_half = max(18, round(w * 0.062))
    head_len = max(24, round((y1 - y0) * 0.38))

    if direction == "up":
        pts = [
            (cx, y0),
            (cx + head_half, y0 + head_len),
            (cx + shaft_half, y0 + head_len),
            (cx + shaft_half, y1),
            (cx - shaft_half, y1),
            (cx - shaft_half, y0 + head_len),
            (cx - head_half, y0 + head_len),
        ]
    else:
        neck_y = y1 - head_len
        pts = [
            (cx - shaft_half, y0),
            (cx + shaft_half, y0),
            (cx + shaft_half, neck_y),
            (cx + head_half, neck_y),
            (cx, y1),
            (cx - head_half, neck_y),
            (cx - shaft_half, neck_y),
        ]

    # Soft drop shadow + main beveled body
    shadow_pts = [(px + 4, py + 5) for px, py in pts]
    draw.polygon(shadow_pts, fill=(0, 0, 0, 115))
    draw.polygon(pts, fill=color, outline=(180, 42, 34, 240))
    # Subtle highlight strip along left edge of shaft for 3D CGI match
    hi_color = (255, 160, 148, 130)
    if direction != "up":
        draw.rectangle((cx - shaft_half + 3, y0 + 3, cx - shaft_half + max(5, shaft_half // 2), y1 - head_len), fill=hi_color)

    if label:
        font = _load_font(max(18, round(w * 0.044)), bold=True)
        _draw_outlined_text(draw, (cx, y0 - round(h * 0.025)), label.upper(), font, stroke_width=max(2, round(w * 0.005)), anchor="mm")

    return _save_png(img, out_path)


def render_scope_reticle(
    out_path: Path,
    size: tuple[int, int] = (720, 1280),
    *,
    style: str = "ffp_bdc",
) -> Path:
    """Render the sniper-reference circular optical scope matte with FFP BDC ballistic reticle.

    Aperture radius is 0.488*min(w,h) centered at (w/2, h/2), leaving y >= 0.775h as clean
    black backdrop directly behind the bottom captions.
    """
    w, h = size
    cx, cy = w // 2, h // 2
    radius = round(min(w, h) * 0.488)

    img = Image.new("RGBA", (w, h), (0, 0, 0, 255))
    draw = ImageDraw.Draw(img)

    # Punch out clean circular optical interior
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=(0, 0, 0, 0))

    # Smooth inward dark optical vignette inside aperture
    vignette_depth = max(14, round(radius * 0.14))
    steps = 16
    for i in range(steps):
        frac = 1.0 - (i / steps)
        alpha = int(175 * (frac ** 2.2))
        r_cur = radius - round((i / steps) * vignette_depth)
        ring_w = max(2, math.ceil(vignette_depth / steps) + 1)
        draw.ellipse((cx - r_cur, cy - r_cur, cx + r_cur, cy + r_cur), outline=(0, 0, 0, alpha), width=ring_w)

    # Dual-tone optical chromatic bezel rings (outer blue + inner amber/gold) matching reference
    bezel_w = max(2, round(w * 0.0055))
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), outline=(50, 108, 181, 245), width=bezel_w)
    r_amber = radius - bezel_w
    draw.ellipse((cx - r_amber, cy - r_amber, cx + r_amber, cy + r_amber), outline=(200, 136, 32, 245), width=max(2, round(w * 0.0045)))

    # Reticle lines (pure crisp black FFP BDC ballistic tree)
    ret_color = (10, 12, 14, 245)
    fine_w = max(1, round(w * 0.0028))
    post_w = max(5, round(w * 0.015))
    post_inner = round(radius * 0.62)

    # Fine central crosshairs spanning entire aperture
    draw.line((cx - radius + 6, cy, cx + radius - 6, cy), fill=ret_color, width=fine_w)
    draw.line((cx, cy - radius + 6, cx, cy + radius - 6), fill=ret_color, width=fine_w)

    # Thick outer duplex posts (top, bottom, left, right)
    for x0, y0, x1, y1 in (
        (cx - post_w // 2, cy - radius + 4, cx + post_w // 2, cy - post_inner),
        (cx - post_w // 2, cy + post_inner, cx + post_w // 2, cy + radius - 4),
        (cx - radius + 4, cy - post_w // 2, cx - post_inner, cy + post_w // 2),
        (cx + post_inner, cy - post_w // 2, cx + radius - 4, cy + post_w // 2),
    ):
        draw.rectangle((x0, y0, x1, y1), fill=ret_color)

    # Mil-dot beads along horizontal and upper vertical stadia
    dot_step = max(12, round(radius * 0.095))
    dot_r = max(2, round(w * 0.0042))
    for i in range(1, 7):
        off = i * dot_step
        if off >= post_inner - 6:
            break
        for sign in (-1, 1):
            # Horizontal mil-dots
            hx = cx + sign * off
            draw.ellipse((hx - dot_r, cy - dot_r, hx + dot_r, cy + dot_r), fill=ret_color)
        # Upper vertical mil-dots
        vy = cy - off
        draw.ellipse((cx - dot_r, vy - dot_r, cx + dot_r, vy + dot_r), fill=ret_color)

    # Lower vertical BDC (Bullet Drop Compensator) ladder widening downward
    bdc_step = max(14, round(radius * 0.098))
    for i in range(1, 10):
        by = cy + i * bdc_step
        if by >= cy + radius - 14:
            break
        half_bar = max(7, round(w * (0.013 + i * 0.0085)))
        bar_w = max(2, fine_w)
        draw.line((cx - half_bar, by, cx + half_bar, by), fill=ret_color, width=bar_w)
        # Small windage end ticks & intermediate ticks on lower bars
        tick_h = max(3, round(w * 0.0055))
        draw.line((cx - half_bar, by - tick_h, cx - half_bar, by + tick_h), fill=ret_color, width=fine_w)
        draw.line((cx + half_bar, by - tick_h, cx + half_bar, by + tick_h), fill=ret_color, width=fine_w)
        if i >= 4:
            mid_x = half_bar // 2
            draw.line((cx - mid_x, by - tick_h + 1, cx - mid_x, by + tick_h - 1), fill=ret_color, width=fine_w)
            draw.line((cx + mid_x, by - tick_h + 1, cx + mid_x, by + tick_h - 1), fill=ret_color, width=fine_w)

    return _save_png(img, out_path)


def render_trajectory_wind_diagram(
    out_path: Path,
    size: tuple[int, int] = (720, 1280),
    wind_label: str = "20 m",
    *,
    style: str = "perspective_drift",
    wind_phase: float = 0.0,
    you_label: str = "YOU",
) -> Path:
    """Render the ballistic trajectory + wind-drift diagram RGBA PNG.

    Default `style='perspective_drift'` matches the inspected sniper reference (horizon origin,
    curved yellow wind-deflected trajectory to 'YOU' ring, straight dashed white aim line,
    horizontal double-headed measurement bar with bold label, and staggered left-pointing
    white crosswind arrows). `wind_phase` (0..1) shifts crosswind arrows for smooth animation.
    """
    w, h = size
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    if style == "side_parabola":
        margin_x = round(w * 0.12)
        base_y = round(h * 0.62)
        x_start, x_end = margin_x, w - margin_x
        apex_rise = round(h * 0.19)
        line_w = max(3, round(w * 0.006))
        points = [
            (x_start + (x_end - x_start) * (i / 80), base_y - 4.0 * apex_rise * (i / 80) * (1.0 - i / 80))
            for i in range(81)
        ]
        draw.line([(px, py + 2) for px, py in points], fill=(0, 0, 0, 130), width=line_w + 4, joint="curve")
        draw.line(points, fill=(255, 200, 65, 245), width=line_w, joint="curve")
        return _save_png(img, out_path)

    # Perspective ground wind-drift diagram calibrated to sniper beat 12 (gen_b12_034_f00777.png)
    apex_x, apex_y = round(w * 0.50), round(h * 0.39)
    you_x, you_y = round(w * 0.15), round(h * 0.57)
    aim_x, aim_y = round(w * 0.85), round(h * 0.59)
    line_w = max(3, round(w * 0.008))

    # 1. Staggered left-pointing white crosswind arrows (animated via wind_phase)
    arrow_specs = [
        (0.22, 0.440, 0.13),
        (0.38, 0.442, 0.10),
        (0.76, 0.445, 0.12),
        (0.25, 0.468, 0.15),
        (0.72, 0.464, 0.16),
        (0.14, 0.495, 0.14),
        (0.84, 0.555, 0.18),
    ]
    a_stroke = max(2, round(w * 0.0055))
    a_head = max(8, round(w * 0.019))
    for base_x_norm, ay_norm, len_norm in arrow_specs:
        # Smooth right-to-left wrap shift across frame width
        shifted_x = ((base_x_norm - wind_phase * 0.28) % 0.92) + 0.04
        x1 = round(w * shifted_x)
        x0 = round(x1 - w * len_norm)
        ay = round(h * ay_norm)
        if x0 < 6:
            continue
        draw.line((x0 + a_head, ay, x1, ay), fill=(0, 0, 0, 165), width=a_stroke + 3)
        draw.line((x0 + a_head, ay, x1, ay), fill=(255, 255, 255, 225), width=a_stroke)
        tri = [(x0, ay), (x0 + a_head, ay - a_head // 2), (x0 + a_head, ay + a_head // 2)]
        draw.polygon(tri, fill=(255, 255, 255, 225), outline=(0, 0, 0, 180))

    # 2. Straight dashed white no-wind line-of-aim (apex -> right ring)
    total_len = math.hypot(aim_x - apex_x, aim_y - apex_y)
    dash = max(10, round(w * 0.025))
    gap = max(8, round(w * 0.018))
    d = 0.0
    while d < total_len:
        t0 = d / total_len
        t1 = min(1.0, (d + dash) / total_len)
        p0 = (apex_x + (aim_x - apex_x) * t0, apex_y + (aim_y - apex_y) * t0)
        p1 = (apex_x + (aim_x - apex_x) * t1, apex_y + (aim_y - apex_y) * t1)
        draw.line((p0, p1), fill=(0, 0, 0, 210), width=max(2, line_w - 1) + 3)
        draw.line((p0, p1), fill=(255, 255, 255, 245), width=max(2, line_w - 1))
        d += dash + gap

    # 3. Curved bright yellow wind-deflected trajectory arc (Quadratic Bezier: apex -> ctrl -> YOU)
    ctrl_x, ctrl_y = round(w * 0.42), round(h * 0.50)
    arc_pts = []
    for i in range(61):
        t = i / 60.0
        omt = 1.0 - t
        px = omt * omt * apex_x + 2 * omt * t * ctrl_x + t * t * you_x
        py = omt * omt * apex_y + 2 * omt * t * ctrl_y + t * t * you_y
        arc_pts.append((px, py))
    draw.line(arc_pts, fill=(0, 0, 0, 230), width=line_w + 4, joint="curve")
    draw.line(arc_pts, fill=(246, 222, 62, 255), width=line_w, joint="curve")

    # 4. Target rings (left yellow = YOU, right white = Aim point)
    ring_r = max(10, round(w * 0.022))
    ring_w = max(3, round(w * 0.006))
    for rx, ry, rcol in ((you_x, you_y, (246, 222, 62, 255)), (aim_x, aim_y, (255, 255, 255, 255))):
        draw.ellipse((rx - ring_r - 2, ry - ring_r - 2, rx + ring_r + 2, ry + ring_r + 2), outline=(0, 0, 0, 225), width=ring_w + 3)
        draw.ellipse((rx - ring_r, ry - ring_r, rx + ring_r, ry + ring_r), outline=rcol, width=ring_w)

    # 5. Horizontal white double-headed measurement arrow between YOU and Aim line
    bar_y = round(h * 0.542)
    bar_x0 = you_x + round(w * 0.01)
    bar_x1 = aim_x - round(w * 0.01)
    bh = max(10, round(w * 0.022))
    draw.line((bar_x0 + bh, bar_y, bar_x1 - bh, bar_y), fill=(0, 0, 0, 220), width=a_stroke + 4)
    draw.line((bar_x0 + bh, bar_y, bar_x1 - bh, bar_y), fill=(255, 255, 255, 255), width=a_stroke + 1)
    draw.polygon([(bar_x0, bar_y), (bar_x0 + bh, bar_y - bh // 2), (bar_x0 + bh, bar_y + bh // 2)], fill=(255, 255, 255, 255), outline=(0, 0, 0, 210))
    draw.polygon([(bar_x1, bar_y), (bar_x1 - bh, bar_y - bh // 2), (bar_x1 - bh, bar_y + bh // 2)], fill=(255, 255, 255, 255), outline=(0, 0, 0, 210))

    # 6. Bold outlined labels: '20 m' above measurement bar + 'YOU' below left ring
    dist_font = _load_font(max(26, round(w * 0.095)), bold=True)
    you_font = _load_font(max(18, round(w * 0.044)), bold=True)
    _draw_outlined_text(
        draw,
        (w / 2.0, bar_y - round(h * 0.036)),
        wind_label,
        dist_font,
        stroke_width=max(3, round(w * 0.008)),
        anchor="mm",
    )
    _draw_outlined_text(
        draw,
        (you_x, you_y + ring_r + round(h * 0.024)),
        you_label.upper(),
        you_font,
        stroke_width=max(2, round(w * 0.0055)),
        anchor="mm",
    )
    return _save_png(img, out_path)


def render_wind_drift_sequence(
    out_dir: Path,
    *,
    start_s: float,
    end_s: float,
    steps: int = 8,
    distance_label: str = "20 m",
    size: tuple[int, int] = (720, 1280),
    prefix: str = "wind_drift",
) -> list[dict[str, Any]]:
    """Render an animated crosswind-drift diagram sequence as timed RGBA PNG steps."""
    if steps < 1:
        raise ValueError("steps must be >= 1.")
    if end_s <= start_s:
        raise ValueError("end_s must exceed start_s.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    span = end_s - start_s
    actual_steps = max(1, min(steps, max(1, int(span / 0.05))))
    entries: list[dict[str, Any]] = []
    for idx in range(actual_steps):
        phase = idx / float(actual_steps)
        t0 = start_s + span * (idx / actual_steps)
        t1 = start_s + span * ((idx + 1) / actual_steps)
        file_path = out_dir / f"{prefix}_{idx:03d}.png"
        render_trajectory_wind_diagram(file_path, size=size, wind_label=distance_label, wind_phase=phase)
        entries.append(
            {
                "step": idx,
                "phase": round(phase, 3),
                "path": str(file_path),
                "start": round(t0, 3),
                "end": round(t1, 3),
                "x": 0,
                "y": 0,
            }
        )
    return entries


def render_coriolis_arrow(
    out_path: Path,
    size: tuple[int, int] = (720, 1280),
    *,
    color: tuple[int, int, int, int] = (255, 108, 98, 250),
    label: str | None = None,
) -> Path:
    """Render the curved eastward coral/red Earth-rotation (Coriolis) arrow over the globe."""
    w, h = size
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    p0 = (w * 0.66, h * 0.470)
    p1 = (w * 0.77, h * 0.455)
    p2 = (w * 0.855, h * 0.425)
    half_thick = max(8, round(w * 0.022))

    # Build curved ribbon polygon from Quadratic Bezier normals
    upper: list[tuple[float, float]] = []
    lower: list[tuple[float, float]] = []
    steps = 28
    for i in range(steps + 1):
        t = i / float(steps)
        omt = 1.0 - t
        px = omt * omt * p0[0] + 2 * omt * t * p1[0] + t * t * p2[0]
        py = omt * omt * p0[1] + 2 * omt * t * p1[1] + t * t * p2[1]
        dx = 2 * omt * (p1[0] - p0[0]) + 2 * t * (p2[0] - p1[0])
        dy = 2 * omt * (p1[1] - p0[1]) + 2 * t * (p2[1] - p1[1])
        norm = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / norm, dx / norm
        upper.append((px + nx * half_thick, py + ny * half_thick))
        lower.append((px - nx * half_thick, py - ny * half_thick))

    # Arrowhead at p2 along tangent
    dx = 2 * (p2[0] - p1[0])
    dy = 2 * (p2[1] - p1[1])
    norm = math.hypot(dx, dy) or 1.0
    tx, ty = dx / norm, dy / norm
    nx, ny = -ty, tx
    head_len = max(18, round(w * 0.055))
    head_w = max(16, round(w * 0.050))
    tip = (p2[0] + tx * head_len, p2[1] + ty * head_len)
    wing_u = (p2[0] - tx * 4 + nx * head_w, p2[1] - ty * 4 + ny * head_w)
    wing_l = (p2[0] - tx * 4 - nx * head_w, p2[1] - ty * 4 - ny * head_w)

    ribbon = upper + list(reversed(lower))
    head_poly = [tip, wing_u, wing_l]

    draw.polygon([(x + 4, y + 6) for x, y in ribbon], fill=(0, 0, 0, 110))
    draw.polygon([(x + 4, y + 6) for x, y in head_poly], fill=(0, 0, 0, 110))
    draw.polygon(ribbon, fill=color, outline=(190, 48, 42, 235))
    draw.polygon(head_poly, fill=color, outline=(190, 48, 42, 235))

    if label:
        font = _load_font(max(16, round(w * 0.036)), bold=True)
        _draw_outlined_text(draw, (w * 0.76, h * 0.375), label.upper(), font, stroke_width=max(2, round(w * 0.005)), anchor="mm")

    return _save_png(img, out_path)


def render_text_callout(
    text: str,
    out_path: Path,
    size: tuple[int, int] = (720, 1280),
    *,
    x_norm: float = 0.5,
    y_norm: float = 0.18,
    font_scale: float = 0.075,
    fill: tuple[int, int, int, int] = (255, 255, 255, 255),
) -> Path:
    """Render a deterministic bold outlined educational callout RGBA PNG."""
    w, h = size
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font = _load_font(max(18, round(w * font_scale)), bold=True)
    _draw_outlined_text(
        draw,
        (w * x_norm, h * y_norm),
        text,
        font,
        fill=fill,
        stroke_width=max(3, round(w * 0.007)),
        anchor="mm",
    )
    return _save_png(img, out_path)


# ---------------------------------------------------------------------------
# 5. Overlay Plan Builder & Bounding-Box / Collision Validator (`overlay_plan.json`)
# ---------------------------------------------------------------------------

def _intervals_overlap(a0: float, a1: float, b0: float, b1: float) -> bool:
    return min(a1, b1) - max(a0, b0) > 1e-4


def validate_overlay_plan(overlay_plan: dict[str, Any], *, check_files: bool = True) -> dict[str, Any]:
    """Validate overlay timing, screen bounds, asset files, and caption/Shorts UI safe-zone clearance."""
    overlays = list(overlay_plan.get("overlays") or [])
    total_dur = float(overlay_plan.get("total_duration_s") or 0.0)
    cap_y0, cap_y1 = overlay_plan.get("caption_safe_zone_y_norm") or CAPTION_SAFE_ZONE_Y_NORM
    ui_y0, ui_y1 = SHORTS_BOTTOM_UI_Y_NORM

    collisions: list[dict[str, Any]] = []
    issues: list[str] = []

    for item in overlays:
        oid = str(item.get("id") or "overlay")
        start_s = float(item.get("start", 0.0))
        end_s = float(item.get("end", 0.0))
        if start_s < 0 or end_s <= start_s:
            issues.append(f"{oid}: invalid time window [{start_s}, {end_s}].")
        if total_dur > 0 and end_s > total_dur + 0.05:
            issues.append(f"{oid}: end {end_s:.3f}s exceeds timeline duration {total_dur:.3f}s.")

        bbox = item.get("bbox_norm")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            issues.append(f"{oid}: missing valid 4-element bbox_norm.")
        else:
            x0, y0, x1, y1 = [float(v) for v in bbox]
            if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
                issues.append(f"{oid}: bbox_norm {bbox} out of [0, 1] screen bounds.")
            if item.get("kind") == "scope_reticle":
                # Circular matte explicitly frames y=[0.225, 0.775] and leaves dark backdrop behind caption zone
                aperture_bot = float(item.get("aperture_bottom_y_norm", 0.775))
                if aperture_bot > cap_y0 + 0.02:
                    collisions.append({"id": oid, "zone": "caption_safe_zone", "aperture_bottom_y_norm": aperture_bot})
                    issues.append(f"{oid}: scope aperture bottom {aperture_bot:.3f} encroaches on caption safe zone.")
            else:
                if _intervals_overlap(y0, y1, cap_y0, cap_y1):
                    collisions.append({"id": oid, "zone": "caption_safe_zone", "bbox_y": [y0, y1], "zone_y": [cap_y0, cap_y1]})
                    issues.append(f"{oid}: bbox y=[{y0:.3f},{y1:.3f}] collides with caption safe zone [{cap_y0:.3f},{cap_y1:.3f}].")
                if _intervals_overlap(y0, y1, ui_y0, ui_y1):
                    collisions.append({"id": oid, "zone": "shorts_bottom_ui", "bbox_y": [y0, y1], "zone_y": [ui_y0, ui_y1]})
                    issues.append(f"{oid}: bbox y=[{y0:.3f},{y1:.3f}] collides with Shorts bottom UI [{ui_y0:.3f},{ui_y1:.3f}].")

        if check_files:
            steps = item.get("steps")
            if isinstance(steps, list) and steps:
                for step in steps:
                    sp = Path(step["path"])
                    if not sp.is_file():
                        issues.append(f"{oid}: missing animated step PNG {sp}.")
            elif item.get("path"):
                p = Path(item["path"])
                if not p.is_file():
                    issues.append(f"{oid}: missing overlay PNG {p}.")

    return {
        "ok": len(issues) == 0,
        "checked_count": len(overlays),
        "collisions": collisions,
        "issues": issues,
    }


def _find_window_by_keywords(
    plan: dict[str, Any],
    keywords: tuple[str, ...],
    fallback_norm: tuple[float, float],
    total_dur: float,
) -> tuple[float, float]:
    """Match an overlay window to plan shots/beats by action keywords, falling back to reference ratios."""
    fps = float(plan.get("fps") or 24.0)
    matched: list[tuple[float, float]] = []
    for shot in plan.get("shots") or []:
        text = " ".join(str(shot.get(k) or "") for k in ("action", "summary", "camera_summary", "domain")).lower()
        if any(kw in text for kw in keywords):
            s0 = float(shot.get("start", 0)) / fps
            s1 = float(shot.get("end", 0)) / fps
            if s1 > s0:
                matched.append((s0, s1))
    if matched:
        return round(min(a for a, _ in matched), 3), round(min(total_dur, max(b for _, b in matched)), 3)
    return round(total_dur * fallback_norm[0], 3), round(total_dur * fallback_norm[1], 3)


def build_overlay_plan(
    plan: dict[str, Any],
    folder: Path | None = None,
    *,
    size: tuple[int, int] = (720, 1280),
    render_assets: bool = True,
    animate_sequences: bool = True,
) -> dict[str, Any]:
    """Build (and render) the reference-calibrated `overlay_plan.json` for a run.

    Maps all 6 observed sniper graphical overlays with exact positions, timings, animations,
    bounding-box collision checks, and explicit generation prompt exclusions.
    """
    fps = float(plan.get("fps") or 24.0)
    frames = int(plan.get("frames") or 0)
    total_dur = round(frames / fps, 4) if frames > 0 else round(
        sum(float(t.get("seconds") or 0.0) for t in plan.get("takes") or []), 4
    )
    if total_dur <= 0:
        total_dur = 38.75

    out_dir = (Path(folder) / "overlays") if folder is not None else None
    if out_dir is not None and render_assets:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Compute reference-aligned timing windows (matches beat actions or reference proportions)
    dist_t0, dist_t1 = _find_window_by_keywords(plan, ("accelerate backwards", "valley", "distance"), (0.65 / 38.75, 3.55 / 38.75), total_dur)
    map_t0, map_t1 = _find_window_by_keywords(plan, ("aerial", "straight-down", "both ends"), (4.50 / 38.75, 7.20 / 38.75), total_dur)
    grav_t0, grav_t1 = _find_window_by_keywords(plan, ("whip sideways", "moving object", "gravity"), (16.62 / 38.75, 18.75 / 38.75), total_dur)
    scope_t0, scope_t1 = _find_window_by_keywords(plan, ("circular matte", "scope", "open sky", "ridge centered"), (18.75 / 38.75, 24.52 / 38.75), total_dur)
    wind_t0, wind_t1 = _find_window_by_keywords(plan, ("clear for graphics", "wide desert plate", "wind"), (24.52 / 38.75, 27.25 / 38.75), total_dur)
    coriolis_t0, coriolis_t1 = _find_window_by_keywords(plan, ("globe", "africa", "planet", "orbital"), (28.36 / 38.75, 30.73 / 38.75), total_dur)

    overlays: list[dict[str, Any]] = []

    # 1. Animated Distance Counter (0.0 MILES -> 2.2 MILES)
    dist_entry: dict[str, Any] = {
        "id": "distance_counter_animated",
        "kind": "distance_counter",
        "source_basis": "inspected_sniper_reference_frames (f00022..f00103)",
        "start": dist_t0,
        "end": dist_t1,
        "x": 0,
        "y": 0,
        "size": list(size),
        "bbox_norm": [0.22, 0.095, 0.78, 0.175],
        "animation": {"type": "counter_sequence", "start_value": 0.0, "end_value": 2.2, "unit": "MILES", "steps": 12, "fade_in_s": 0.12, "fade_out_s": 0.15},
        "render_mode": "pillow_rgba_sequence" if animate_sequences else "pillow_rgba_static",
    }
    if out_dir is not None and render_assets:
        static_dist = render_distance_counter("2.2 MILES", out_dir / "overlay_distance_counter.png", size=size)
        dist_entry["preview_path"] = str(static_dist)
        dist_entry["path"] = str(static_dist)
        if animate_sequences:
            dist_entry["steps"] = render_distance_counter_sequence(
                0.0, 2.2, 12, out_dir / "seq_distance_counter",
                start_s=dist_t0, end_s=dist_t1, unit="MILES", decimals=1, size=size,
            )
    overlays.append(dist_entry)

    # 2. Aerial Top-Down Distance Map (SNIPER <-> YOU, 2.2 MILES)
    map_entry: dict[str, Any] = {
        "id": "aerial_distance_map",
        "kind": "aerial_distance_map",
        "source_basis": "inspected_sniper_reference_frames (f00154..f00162)",
        "start": map_t0,
        "end": map_t1,
        "x": 0,
        "y": 0,
        "size": list(size),
        "bbox_norm": [0.35, 0.135, 0.96, 0.748],
        "animation": {"type": "fade", "fade_in_s": 0.2, "fade_out_s": 0.2},
        "render_mode": "pillow_rgba_static",
    }
    if out_dir is not None and render_assets:
        map_path = render_aerial_distance_map(out_dir / "overlay_aerial_distance_map.png", size=size)
        map_entry["path"] = str(map_path)
    overlays.append(map_entry)

    # 3. Downward Gravity Force Arrow
    grav_entry: dict[str, Any] = {
        "id": "gravity_force_arrow",
        "kind": "force_arrow",
        "source_basis": "inspected_sniper_reference_frames (f00519)",
        "start": grav_t0,
        "end": grav_t1,
        "x": 0,
        "y": 0,
        "size": list(size),
        "bbox_norm": [0.54, 0.250, 0.71, 0.450],
        "animation": {"type": "fade", "fade_in_s": 0.15, "fade_out_s": 0.15},
        "render_mode": "pillow_rgba_static",
    }
    if out_dir is not None and render_assets:
        grav_path = render_force_arrow(out_dir / "overlay_gravity_arrow.png", size=size)
        grav_entry["path"] = str(grav_path)
    overlays.append(grav_entry)

    # 4. Circular Sniper Scope Reticle (FFP BDC Ballistic Tree)
    scope_entry: dict[str, Any] = {
        "id": "scope_reticle_matte",
        "kind": "scope_reticle",
        "source_basis": "inspected_sniper_reference_frames (f00587..f00704)",
        "start": scope_t0,
        "end": scope_t1,
        "x": 0,
        "y": 0,
        "size": list(size),
        "bbox_norm": [0.0, 0.0, 1.0, 1.0],
        "aperture_center_norm": [0.5, 0.5],
        "aperture_top_y_norm": 0.225,
        "aperture_bottom_y_norm": 0.775,
        "animation": {"type": "hard_cut_matte", "fade_in_s": 0.0, "fade_out_s": 0.0},
        "render_mode": "pillow_rgba_static",
    }
    if out_dir is not None and render_assets:
        scope_path = render_scope_reticle(out_dir / "overlay_scope_reticle.png", size=size)
        scope_entry["path"] = str(scope_path)
    overlays.append(scope_entry)

    # 5. Perspective Ballistic Wind-Drift Diagram (20 m + Animated Crosswind Arrows)
    wind_entry: dict[str, Any] = {
        "id": "wind_drift_diagram",
        "kind": "trajectory_wind_diagram",
        "source_basis": "inspected_sniper_reference_frames (f00777..f00816)",
        "start": wind_t0,
        "end": wind_t1,
        "x": 0,
        "y": 0,
        "size": list(size),
        "bbox_norm": [0.04, 0.380, 0.96, 0.640],
        "animation": {"type": "crosswind_arrow_drift", "steps": 8, "distance_label": "20 m", "fade_in_s": 0.15, "fade_out_s": 0.15},
        "render_mode": "pillow_rgba_sequence" if animate_sequences else "pillow_rgba_static",
    }
    if out_dir is not None and render_assets:
        static_wind = render_trajectory_wind_diagram(out_dir / "overlay_wind_drift.png", size=size, wind_label="20 m")
        wind_entry["preview_path"] = str(static_wind)
        wind_entry["path"] = str(static_wind)
        if animate_sequences:
            wind_entry["steps"] = render_wind_drift_sequence(
                out_dir / "seq_wind_drift",
                start_s=wind_t0, end_s=wind_t1, steps=8, distance_label="20 m", size=size,
            )
    overlays.append(wind_entry)

    # 6. Earth Rotation (Coriolis) Curved Arrow
    coriolis_entry: dict[str, Any] = {
        "id": "coriolis_rotation_arrow",
        "kind": "coriolis_arrow",
        "source_basis": "inspected_sniper_reference_frames (f00893)",
        "start": coriolis_t0,
        "end": coriolis_t1,
        "x": 0,
        "y": 0,
        "size": list(size),
        "bbox_norm": [0.64, 0.390, 0.92, 0.505],
        "animation": {"type": "fade", "fade_in_s": 0.2, "fade_out_s": 0.2},
        "render_mode": "pillow_rgba_static",
    }
    if out_dir is not None and render_assets:
        coriolis_path = render_coriolis_arrow(out_dir / "overlay_coriolis_arrow.png", size=size)
        coriolis_entry["path"] = str(coriolis_path)
    overlays.append(coriolis_entry)

    overlay_plan: dict[str, Any] = {
        "schema_version": "2.0",
        "title": plan.get("title", ""),
        "resolution": list(size),
        "fps": fps,
        "total_duration_s": total_dur,
        "caption_safe_zone_y_norm": list(CAPTION_SAFE_ZONE_Y_NORM),
        "shorts_bottom_ui_y_norm": list(SHORTS_BOTTOM_UI_Y_NORM),
        "prompt_exclusions": list(DEFAULT_OVERLAY_PROMPT_EXCLUSIONS),
        "overlays": overlays,
    }
    overlay_plan["validation"] = validate_overlay_plan(overlay_plan, check_files=bool(out_dir is not None and render_assets))

    if folder is not None:
        out_json = _write_json_atomic(Path(folder) / "overlay_plan.json", overlay_plan)
        overlay_plan["plan_path"] = str(out_json)
    return overlay_plan


# Alias matching reference-specific naming
build_sniper_overlay_plan = build_overlay_plan
