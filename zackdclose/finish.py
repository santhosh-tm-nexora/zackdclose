"""Frame-accurate 24 fps assembly, two-pass EBU R128 loudnorm, overlays, captions, and verification."""
from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
from typing import Any

from config import FFMPEG, FFPROBE
from .media import cuts, extract_frame, pixel_change, probe, review_pixels, run, scale_and_pad
from .overlays import (
    inspect_assembly_audio,
    measure_audio_loudness,
    sync_caption_plan,
)
from .planning import write_json

RESOLUTION_WIDTHS: dict[str, int] = {
    "360p": 360,
    "720p": 720,
    "1080p": 1080,
}


def escape_ffmpeg_filter_path(path: Path | str) -> str:
    """Escape a filesystem path (including Windows drive colons and backslashes) for libavfilter."""
    raw = str(path).replace("\\", "/")
    escaped = (
        raw.replace(":", r"\:")
        .replace("'", r"\'")
        .replace("[", r"\[")
        .replace("]", r"\]")
        .replace(";", r"\;")
        .replace(",", r"\,")
    )
    return escaped


def _parse_fps(value: Any) -> float:
    if value is None:
        return 0.0
    text = str(value).strip()
    if not text or text == "0/0":
        return 0.0
    try:
        return float(Fraction(text))
    except (ValueError, ZeroDivisionError):
        return 0.0


def _stream_frame_count(video: dict[str, Any], path: Path, duration: float, fps: float) -> int:
    raw = video.get("nb_frames")
    if raw is not None and str(raw).isdigit():
        return int(raw)
    try:
        probed = json.loads(
            run(
                FFPROBE,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "json",
                path,
            )
        )
        streams_list = probed.get("streams") or []
        if streams_list and str(streams_list[0].get("nb_read_frames", "")).isdigit():
            return int(streams_list[0]["nb_read_frames"])
    except (ValueError, KeyError, json.JSONDecodeError):
        pass
    return round(duration * fps)


def command(folder: Path, *args) -> None:
    cmd = [FFMPEG, "-v", "error", "-y", *args]
    line = "& " + " ".join("'" + str(x).replace("'", "''") + "'" for x in cmd)
    with (folder / "commands.ps1").open("a", encoding="utf-8") as log:
        log.write(line + "\n")
    print(line)
    run(*cmd, cwd=folder)


def inspect_clip(folder: Path, path: Path, take: dict, label: str) -> dict:
    info = probe(path)
    directory = folder / "review"
    directory.mkdir(exist_ok=True)
    prefix = directory / (label + "_" + take["id"])
    fps = _parse_fps(info.get("fps")) or 24.0
    images = []
    for name, second in [
        ("start", 0.0),
        ("middle", info["seconds"] / 2.0),
        ("end", max(0.0, info["seconds"] - 1.2 / fps)),
    ]:
        file = prefix.with_name(prefix.name + "_" + name + ".png")
        extract_frame(path, second, file)
        images.append(file)
    command(
        folder,
        "-i",
        images[0],
        "-i",
        images[1],
        "-i",
        images[2],
        "-filter_complex",
        "hstack=inputs=3",
        "-frames:v",
        1,
        prefix.with_suffix(".png"),
    )
    return dict(
        info=info,
        sheet=str(prefix.with_suffix(".png")),
        frames=list(map(str, images)),
        detected_cuts=cuts(path, info["seconds"])[1:-1],
        timing_error=round(info["seconds"] - float(take.get("seconds", info["seconds"])), 4),
    )


def streams(path: Path) -> list[dict]:
    return json.loads(
        run(FFPROBE, "-v", "error", "-show_streams", "-show_data_hash", "sha256", "-of", "json", path)
    )["streams"]


def measure_loudnorm(
    path: Path,
    *,
    target_i: float = -14.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
) -> dict[str, Any]:
    """Run Pass 1 EBU R128 loudness measurement via FFmpeg loudnorm."""
    return measure_audio_loudness(path, target_i=target_i, target_tp=target_tp, target_lra=target_lra)


def _build_loudnorm_filter(
    pass1: dict[str, Any],
    *,
    target_i: float = -14.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
) -> tuple[str, str]:
    """Build Pass 2 linear loudnorm filter (with aresample=48000) or single-pass fallback for silence."""
    if (
        not pass1.get("is_silence")
        and pass1.get("measured_i") is not None
        and pass1.get("measured_tp") is not None
        and pass1.get("measured_lra") is not None
        and pass1.get("measured_thresh") is not None
        and pass1.get("target_offset") is not None
    ):
        filt = (
            f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}"
            f":measured_I={pass1['measured_i']}:measured_TP={pass1['measured_tp']}"
            f":measured_LRA={pass1['measured_lra']}:measured_thresh={pass1['measured_thresh']}"
            f":offset={pass1['target_offset']}:linear=true:print_format=summary,aresample=48000"
        )
        return filt, "two_pass_linear"
    return f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra},aresample=48000", "single_pass_silence_fallback"


def _resolve_overlay_path(raw_path: str | Path, folder: Path, spec_dir: Path) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        resolved = candidate.resolve()
        if not resolved.is_file():
            raise ValueError(f"Overlay asset does not exist: {resolved}")
        return resolved
    for base in (folder, spec_dir, Path.cwd()):
        attempt = (base / candidate).resolve()
        if attempt.is_file():
            return attempt
    raise ValueError(f"Overlay asset not found relative to run folder or overlay spec: {raw_path}")


def _load_overlay_items(overlays_spec: Path | str | None, folder: Path) -> list[dict[str, Any]]:
    """Load overlays from either a legacy JSON list or structured `overlay_plan.json`.

    Expands animated `steps` entries into individual timed overlay layers and validates files.
    """
    if not overlays_spec:
        return []
    spec_path = Path(overlays_spec)
    if not spec_path.is_absolute() and not spec_path.is_file():
        candidate = folder / spec_path
        if candidate.is_file():
            spec_path = candidate
    if not spec_path.is_file():
        raise ValueError(f"Overlay spec file does not exist: {spec_path}")
    spec_dir = spec_path.resolve().parent
    raw = json.loads(spec_path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict):
        items = raw.get("overlays") or []
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("Overlay spec must be a JSON array or an overlay_plan object with 'overlays'.")

    expanded: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Each overlay entry must be a JSON object.")
        anim = item.get("animation") if isinstance(item.get("animation"), dict) else {}
        steps = item.get("steps")
        if isinstance(steps, list) and steps:
            for s_idx, step in enumerate(steps):
                if not isinstance(step, dict) or not step.get("path"):
                    continue
                resolved = _resolve_overlay_path(step["path"], folder, spec_dir)
                expanded.append(
                    {
                        "id": f"{item.get('id', 'ov')}_step{s_idx:03d}",
                        "path": resolved,
                        "start": step.get("start", item.get("start")),
                        "end": step.get("end", item.get("end")),
                        "x": step.get("x", item.get("x", 0)),
                        "y": step.get("y", item.get("y", 0)),
                        "scale_to_frame": bool(item.get("scale_to_frame", True)),
                        "fade_in_s": float(anim.get("fade_in_s", 0.0)) if s_idx == 0 else 0.0,
                        "fade_out_s": float(anim.get("fade_out_s", 0.0)) if s_idx == len(steps) - 1 else 0.0,
                    }
                )
        elif item.get("path"):
            resolved = _resolve_overlay_path(item["path"], folder, spec_dir)
            expanded.append(
                {
                    "id": str(item.get("id", f"ov_{len(expanded)}")),
                    "path": resolved,
                    "start": item.get("start"),
                    "end": item.get("end"),
                    "x": item.get("x", 0),
                    "y": item.get("y", 0),
                    "scale_to_frame": bool(item.get("scale_to_frame", True)),
                    "fade_in_s": float(item.get("fade_in_s", anim.get("fade_in_s", 0.0)) or 0.0),
                    "fade_out_s": float(item.get("fade_out_s", anim.get("fade_out_s", 0.0)) or 0.0),
                }
            )
    return expanded


def _stage_captions(captions_path: Path | None, folder: Path, width: int, height: int) -> tuple[str | None, str | None]:
    """Stage `.srt`, `.ass`, or editable `caption_plan.json` into `folder` and return FFmpeg filter + staged name."""
    if not captions_path:
        return None, None
    src = Path(captions_path)
    if not src.is_absolute() and not src.is_file():
        candidate = folder / src
        if candidate.is_file():
            src = candidate
    if not src.is_file():
        raise ValueError(f"Captions file does not exist: {src}")

    suffix = src.suffix.lower()
    if suffix == ".json":
        staged = folder / "timed.ass"
        sync_caption_plan(src, out_ass=staged, size=(width, height))
        return f"ass=filename='{escape_ffmpeg_filter_path(staged.name)}'", staged.name
    if suffix == ".ass":
        staged = folder / "timed.ass"
        staged.write_bytes(src.read_bytes())
        return f"ass=filename='{escape_ffmpeg_filter_path(staged.name)}'", staged.name
    if suffix == ".srt":
        staged = folder / "timed.srt"
        staged.write_bytes(src.read_bytes())
        return f"subtitles=filename='{escape_ffmpeg_filter_path(staged.name)}'", staged.name
    raise ValueError(f"Unsupported captions file extension: {suffix} (expected .srt, .ass, or .json)")


def assemble(folder: Path, plan: dict, paths: list[Path], args) -> None:
    folder = Path(folder)
    res_key = getattr(args, "res", "720p")
    if res_key not in RESOLUTION_WIDTHS:
        raise ValueError(f"Unsupported export resolution: {res_key!r}")
    width = RESOLUTION_WIDTHS[res_key]
    height = width * 16 // 9
    fps_target = float(plan.get("fps") or 24)
    duration = plan["frames"] / fps_target

    (folder / "commands.ps1").write_text(
        "Set-Location -LiteralPath '" + str(folder).replace("'", "''") + "'\n",
        encoding="utf-8",
    )

    files: list[str] = []
    signatures: list[list[list[Any]]] = []
    native_audio: list[bool] = []
    review: list[dict[str, Any]] = []
    previous = None
    copy = True
    narration_raw = getattr(args, "narration", None)
    sfx_mix_raw = getattr(args, "sfx_mix", None)
    captions_raw = getattr(args, "captions", None)
    overlays_spec = getattr(args, "overlays", None)
    narration_arg = Path(narration_raw) if narration_raw else None
    sfx_mix_arg = Path(sfx_mix_raw) if sfx_mix_raw else None
    captions_arg = Path(captions_raw) if captions_raw else None
    use_loudnorm = bool(getattr(args, "loudnorm", False))

    for take, path in zip(plan["takes"], paths, strict=True):
        start = int(take.get("trim_frames", 0))
        count = int(take["end"]) - int(take["start"])
        if start < 0 or count <= 0:
            raise ValueError(f"Invalid frame range for {take.get('id')}: trim={start}, count={count}")
        info = probe(path)
        native_audio.append(bool(info["audio"]))
        if info["seconds"] + 0.001 < (start + count) / fps_target:
            raise ValueError(f"Insufficient footage in {path}")
        if not info["audio"] and not narration_arg:
            raise ValueError(f"Missing native audio in {path}")
        metadata = streams(path)
        keys = (
            "codec_name",
            "codec_type",
            "extradata_hash",
            "time_base",
            "pix_fmt",
            "width",
            "height",
            "sample_rate",
            "channel_layout",
            "avg_frame_rate",
        )
        signatures.append([[stream.get(key) for key in keys] for stream in metadata])
        fps_ok = abs(_parse_fps(info.get("fps")) - fps_target) < 0.01
        copy &= (
            bool(info["audio"])
            and start == 0
            and abs(info["seconds"] - count / fps_target) < 0.001
            and (info["width"], info["height"]) == (width, height)
            and fps_ok
            and len(metadata) == 2
            and all(abs(float(s.get("duration", 0)) - count / fps_target) < 0.01 for s in metadata)
        )
        entry = inspect_clip(folder, path, take, "final")
        if previous:
            entry["join_pixel_change_pct"] = pixel_change(review_pixels(previous), review_pixels(entry["frames"][0]))
        previous = entry["frames"][-1]
        review.append(entry)

    copy &= all(s == signatures[0] for s in signatures) if signatures else False

    for take, path, has_audio in zip(plan["takes"], paths, native_audio, strict=True):
        if not copy:
            normalized = folder / ("trim_" + take["id"] + ".mp4")
            trim_s = int(take.get("trim_frames", 0)) / fps_target
            keep_s = (int(take["end"]) - int(take["start"])) / fps_target
            # Place -ss AFTER -i when trim_s > 0 for frame-accurate decoded seek
            seek_args = ["-ss", f"{trim_s:.6f}"] if trim_s > 0 else []
            if has_audio:
                command(
                    folder,
                    "-i",
                    path,
                    *seek_args,
                    "-t",
                    f"{keep_s:.6f}",
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0",
                    "-vf",
                    scale_and_pad(width, height) + f",fps={int(round(fps_target))}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-pix_fmt",
                    "yuv420p",
                    "-af",
                    "apad",
                    "-ar",
                    48000,
                    "-ac",
                    2,
                    "-c:a",
                    "aac",
                    normalized,
                )
            else:
                command(
                    folder,
                    "-i",
                    path,
                    *seek_args,
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=r=48000:cl=stereo",
                    "-t",
                    f"{keep_s:.6f}",
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-vf",
                    scale_and_pad(width, height) + f",fps={int(round(fps_target))}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-pix_fmt",
                    "yuv420p",
                    "-ar",
                    48000,
                    "-ac",
                    2,
                    "-c:a",
                    "aac",
                    "-shortest",
                    normalized,
                )
            path = normalized
        p_res = path.resolve()
        f_res = folder.resolve()
        rel_entry = p_res.relative_to(f_res).as_posix() if p_res.is_relative_to(f_res) else p_res.as_posix()
        files.append("file '" + rel_entry.replace("'", r"'\''") + "'")

    (folder / "edit.txt").write_text("\n".join(files) + "\n", encoding="utf-8")
    command(folder, "-f", "concat", "-safe", 0, "-i", "edit.txt", "-c", "copy", "native.mp4")
    # Always preserve separate native audio track
    command(folder, "-i", "native.mp4", "-vn", "-c:a", "copy", "native.mka")

    # Stage overlays & captions cleanly before building unified filtergraph
    overlay_items = _load_overlay_items(overlays_spec, folder)
    caption_filter, staged_caption_name = _stage_captions(captions_arg, folder, width, height)

    # Prepare two-pass EBU R128 loudnorm measurement if requested
    loudnorm_pass1: dict[str, Any] | None = None
    loudnorm_filter = ""
    loudnorm_mode = "disabled"
    pre_mix_tmp: Path | None = None

    if use_loudnorm:
        if sfx_mix_arg:
            pre_mix_tmp = folder / "_pre_loudnorm_mix.wav"
            base_audio_file = narration_arg.resolve() if narration_arg else (folder / "native.mka")
            command(
                folder,
                "-i",
                base_audio_file,
                "-i",
                sfx_mix_arg.resolve(),
                "-filter_complex",
                f"[0:a]apad,atrim=0:{duration:.6f},asetpts=PTS-STARTPTS[base];"
                "[1:a]volume=0.4[fx];[base][fx]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.92[mix]",
                "-map",
                "[mix]",
                "-t",
                f"{duration:.6f}",
                "-ar",
                48000,
                "-ac",
                2,
                pre_mix_tmp,
            )
            loudnorm_pass1 = measure_loudnorm(pre_mix_tmp)
        else:
            measure_target = narration_arg.resolve() if narration_arg else (folder / "native.mka")
            loudnorm_pass1 = measure_loudnorm(measure_target)
        loudnorm_filter, loudnorm_mode = _build_loudnorm_filter(loudnorm_pass1)

    # Build inputs + unified filtergraph cleanly (never mixing -af/-vf with -filter_complex)
    inputs: list[Any] = ["-i", "native.mp4"]
    next_input_idx = 1

    audio_src = "0:a:0"
    if narration_arg:
        inputs.extend(["-i", narration_arg.resolve()])
        audio_src = f"{next_input_idx}:a:0"
        next_input_idx += 1

    sfx_idx: int | None = None
    if sfx_mix_arg:
        inputs.extend(["-i", sfx_mix_arg.resolve()])
        sfx_idx = next_input_idx
        next_input_idx += 1

    filter_chains: list[str] = []
    video_map = "0:v:0"
    audio_map = audio_src
    reencode_video = False
    reencode_audio = False

    # Video filtergraph: overlays (with scaling + optional fade alpha) -> captions
    if overlay_items:
        reencode_video = True
        last_v = "0:v:0"
        fps_int = max(1, int(round(fps_target)))
        for i, item in enumerate(overlay_items):
            ov_path = item["path"]
            ov_idx = next_input_idx
            x_pos = item.get("x", 0)
            y_pos = item.get("y", 0)
            s_val = item.get("start")
            e_val = item.get("end")
            ov_dur = min(duration, float(e_val) + 0.1) if e_val is not None else duration
            eof_mode = "pass" if e_val is not None else "repeat"
            inputs.extend(["-loop", "1", "-framerate", str(fps_int), "-t", f"{ov_dur:.6f}", "-i", ov_path])
            next_input_idx += 1

            enable = f"between(t,{s_val},{e_val})" if (s_val is not None and e_val is not None) else "1"

            ov_filters = ["format=rgba"]
            if item.get("scale_to_frame", True) and x_pos == 0 and y_pos == 0:
                ov_filters.append(f"scale={width}:{height}:flags=lanczos")

            fade_in = float(item.get("fade_in_s", 0.0) or 0.0)
            fade_out = float(item.get("fade_out_s", 0.0) or 0.0)
            if s_val is not None and e_val is not None:
                s_f, e_f = float(s_val), float(e_val)
                span = e_f - s_f
                if fade_in > 0 and span > fade_in * 1.5:
                    ov_filters.append(f"fade=t=in:st={s_f:.3f}:d={fade_in:.3f}:alpha=1")
                if fade_out > 0 and span > (fade_in + fade_out) * 1.2:
                    ov_filters.append(f"fade=t=out:st={e_f - fade_out:.3f}:d={fade_out:.3f}:alpha=1")

            prep_label = f"ovp{i}"
            filter_chains.append(f"[{ov_idx}:v]{','.join(ov_filters)}[{prep_label}]")

            is_last = (i == len(overlay_items) - 1) and (caption_filter is None)
            out_label = "vout" if is_last else f"ov{i}"
            filter_chains.append(
                f"[{last_v}][{prep_label}]overlay={x_pos}:{y_pos}:enable='{enable}':eof_action={eof_mode}:format=auto[{out_label}]"
            )
            last_v = out_label

        if caption_filter is not None:
            filter_chains.append(f"[{last_v}]{caption_filter}[vout]")
        video_map = "[vout]"
    elif caption_filter is not None:
        reencode_video = True
        filter_chains.append(f"[0:v:0]{caption_filter}[vout]")
        video_map = "[vout]"

    # Audio filtergraph (always routed into filter_chains if any filter_complex is active)
    if sfx_idx is not None:
        reencode_audio = True
        tail = f",{loudnorm_filter}" if use_loudnorm else ""
        filter_chains.append(
            f"[{audio_src}]apad,atrim=0:{duration:.6f},asetpts=PTS-STARTPTS[base];"
            f"[{sfx_idx}:a:0]volume=0.4[fx];"
            f"[base][fx]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.92{tail}[aout]"
        )
        audio_map = "[aout]"
    elif narration_arg or use_loudnorm:
        reencode_audio = True
        af_parts = []
        if narration_arg:
            af_parts.append(f"apad,atrim=0:{duration:.6f},asetpts=PTS-STARTPTS")
        if use_loudnorm:
            af_parts.append(loudnorm_filter)
        af_expr = ",".join(af_parts)
        filter_chains.append(f"[{audio_src}]{af_expr}[aout]")
        audio_map = "[aout]"

    options: list[Any] = []
    if filter_chains:
        options.extend(["-filter_complex", ";".join(filter_chains)])

    options.extend(["-map", video_map])
    if reencode_video:
        options.extend(["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p"])
    else:
        options.extend(["-c:v", "copy"])

    options.extend(["-map", audio_map])
    if reencode_audio:
        options.extend(["-c:a", "aac", "-ar", 48000, "-ac", 2])
    else:
        options.extend(["-c:a", "copy"])

    final = folder / "verify.mp4"
    try:
        command(folder, *inputs, *options, "-t", f"{duration:.6f}", "-movflags", "+faststart", final)
    finally:
        if pre_mix_tmp is not None and pre_mix_tmp.exists():
            try:
                pre_mix_tmp.unlink()
            except OSError:
                pass

    # Preserve final processed audio track separately when audio was modified
    final_audio_mka: str | None = None
    if reencode_audio or narration_arg or sfx_mix_arg:
        command(folder, "-i", final, "-vn", "-c:a", "copy", "final_audio.mka")
        final_audio_mka = "final_audio.mka"

    # Strict stream, resolution, FPS, frame count, and A/V sync verification
    meta = streams(final)
    write_json(folder / "ffprobe.json", meta)
    video = next((s for s in meta if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in meta if s.get("codec_type") == "audio"), None)
    if video is None or audio_stream is None:
        raise ValueError("Final export is missing a video or audio stream. Inspect ffprobe.json.")

    r_fps = _parse_fps(video.get("r_frame_rate"))
    avg_fps = _parse_fps(video.get("avg_frame_rate"))
    effective_fps = r_fps or avg_fps or fps_target
    v_dur = float(video.get("duration") or duration)
    a_dur = float(audio_stream.get("duration") or duration)
    v_start = float(video.get("start_time") or 0.0)
    a_start = float(audio_stream.get("start_time") or 0.0)
    frame_count = _stream_frame_count(video, final, v_dur, effective_fps)
    pix_fmt = str(video.get("pix_fmt") or "")

    errors: list[str] = []
    if (video["width"], video["height"]) != (width, height):
        errors.append(f"Resolution mismatch: got {video['width']}x{video['height']}, expected {width}x{height}.")
    if pix_fmt and pix_fmt != "yuv420p":
        errors.append(f"Unexpected pixel format: {pix_fmt} (expected yuv420p).")
    if abs(effective_fps - fps_target) > 0.25:
        errors.append(f"r_frame_rate mismatch: {effective_fps:.3f} vs {fps_target:.3f}.")
    if avg_fps > 0 and abs(avg_fps - fps_target) > 0.35:
        errors.append(f"avg_frame_rate drift (VFR risk): {avg_fps:.3f} vs {fps_target:.3f}.")
    if abs(frame_count - plan["frames"]) > 1:
        errors.append(f"Frame count mismatch: {frame_count} vs {plan['frames']}.")
    if abs(v_dur - duration) > (1.0 / fps_target) + 0.001:
        errors.append(f"Video duration mismatch: {v_dur:.4f}s vs {duration:.4f}s.")
    if abs(a_dur - duration) > 0.085:
        errors.append(f"Audio duration mismatch: {a_dur:.4f}s vs {duration:.4f}s.")
    if abs(a_start - v_start) > 0.06:
        errors.append(f"A/V start_time desync: audio={a_start:.4f}s vs video={v_start:.4f}s.")
    if errors:
        raise ValueError("Final timing or stream verification failed: " + " ".join(errors) + " Inspect ffprobe.json.")

    # Full decode integrity check
    command(folder, "-xerror", "-i", final, "-f", "null", "-")

    # Offline audio anomaly & post-loudnorm peak verification
    has_any_lines = any(bool(t.get("lines") or t.get("narration")) for t in plan.get("takes") or [])
    audio_verification = inspect_assembly_audio(
        final,
        take_paths=paths,
        plan=plan,
        expect_speech=bool(has_any_lines or narration_arg),
    )

    observed = cuts(final, duration)[1:-1]
    planned = [beat["start"] / fps_target for beat in plan.get("shots") or [] if beat.get("transition") == "cut"]

    comparison_status = "not_applicable"
    source_str = plan.get("source")
    if source_str:
        source_path = Path(source_str)
        if source_path.is_file():
            src_info = plan.get("source_info") or probe(source_path)
            src_sec = float(src_info.get("seconds") or 0.0)
            if src_sec > 0:
                ratio = duration / src_sec
                command(
                    folder,
                    "-i",
                    source_path,
                    "-i",
                    final,
                    "-filter_complex",
                    f"[0:v]setpts={ratio:.8f}*(PTS-STARTPTS),{scale_and_pad(360, 640)},fps={int(round(fps_target))}[a];"
                    f"[1:v]{scale_and_pad(360, 640)}[b];[a][b]hstack=shortest=1[v]",
                    "-map",
                    "[v]",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-pix_fmt",
                    "yuv420p",
                    "comparison.mp4",
                )
                comparison_status = "generated"
            else:
                comparison_status = "skipped_invalid_source_duration"
        else:
            comparison_status = f"skipped_missing_source ({source_str})"

    report = {
        "takes": review,
        "expected_cuts": planned,
        "detected_cuts": observed,
        "check_cuts": [t for t in planned if not any(abs(t - x) < 0.09 for x in observed)],
        "normalized": not copy,
        "export_resolution": [width, height],
        "export_fps": {"r_frame_rate": round(r_fps, 4), "avg_frame_rate": round(avg_fps, 4), "target": fps_target},
        "frame_count": frame_count,
        "av_sync_offset_s": round(a_start - v_start, 4),
        "captions_reencoded": bool(caption_filter),
        "captions_staged": staged_caption_name,
        "loudnorm": use_loudnorm,
        "loudnorm_mode": loudnorm_mode,
        "loudnorm_pass1": loudnorm_pass1,
        "overlays_applied": bool(overlay_items),
        "overlay_layer_count": len(overlay_items),
        "audio_tracks": {
            "native_mka": "native.mka",
            "final_audio_mka": final_audio_mka,
            "narration_source": str(narration_arg.resolve()) if narration_arg else None,
            "sfx_mix_source": str(sfx_mix_arg.resolve()) if sfx_mix_arg else None,
        },
        "audio_verification": audio_verification,
        "comparison_status": comparison_status,
        "visual_review": "Inspect identity, framing, props, motion, speech, overlays, captions, and joins against the source.",
    }
    write_json(folder / "review.json", report)

    final_short = folder / "final_short.mp4"
    final.replace(final_short)
    print("Verified", final_short, width, height, f"{int(round(fps_target))} fps", round(duration, 4), "seconds with audio")
