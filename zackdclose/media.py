"""Local media analysis, captioning, and assembly."""

import json
import math
import re
import subprocess
from fractions import Fraction
from pathlib import Path
from config import FFMPEG, FFPROBE

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def run(tool, *args, cwd=None):
    tool = {"ffmpeg": FFMPEG, "ffprobe": FFPROBE}.get(tool, tool)
    try:
        return subprocess.run(
            [tool, *map(str, args)], cwd=cwd, check=True, capture_output=True
        ).stdout
    except subprocess.CalledProcessError as error:
        raise ValueError(error.stderr.decode("utf-8", errors="replace").strip()) from error
    except FileNotFoundError as error:
        raise ValueError(f"Install {tool} and put it on PATH.") from error


def _parse_fps(video: dict) -> str:
    """Parse video frame rate safely, falling back from avg_frame_rate to r_frame_rate."""
    for key in ("avg_frame_rate", "r_frame_rate"):
        raw = str(video.get(key) or "").strip()
        if not raw or raw in {"0/0", "0", "N/A"}:
            continue
        try:
            frac = Fraction(raw)
        except (ValueError, ZeroDivisionError):
            continue
        if frac > 0:
            return str(frac)
    raise ValueError("Video stream has invalid or zero frame rate.")


def _parse_duration(video: dict, fmt: dict) -> float:
    for raw in (video.get("duration"), fmt.get("duration")):
        if raw is None or str(raw).strip() in {"", "N/A"}:
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val) and val > 0:
            return val
    raise ValueError("Media file has invalid or missing duration.")


def probe(path):
    result = json.loads(run("ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path))
    video = next((stream for stream in result.get("streams", []) if stream.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError(f"No video stream in {path}")
    return {
        "seconds": _parse_duration(video, result.get("format", {})),
        "width": int(video["width"]),
        "height": int(video["height"]),
        "fps": _parse_fps(video),
        "audio": any(stream.get("codec_type") == "audio" for stream in result.get("streams", [])),
    }


def probe_detailed(path) -> dict:
    """Return full FFprobe metadata plus normalized summary for source_probe.json."""
    resolved = Path(path).resolve()
    result = json.loads(run("ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", resolved))
    streams = result.get("streams", [])
    fmt = result.get("format", {})
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError(f"No video stream in {resolved}")
    audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    basic = {
        "seconds": _parse_duration(video, fmt),
        "width": int(video["width"]),
        "height": int(video["height"]),
        "fps": _parse_fps(video),
        "audio": audio is not None,
    }
    nb_frames_raw = video.get("nb_frames")
    nb_frames = int(nb_frames_raw) if str(nb_frames_raw or "").isdigit() else None
    summary = {
        "codec_name": video.get("codec_name"),
        "pix_fmt": video.get("pix_fmt"),
        "r_frame_rate": video.get("r_frame_rate"),
        "avg_frame_rate": video.get("avg_frame_rate"),
        "time_base": video.get("time_base"),
        "nb_frames": nb_frames,
        "video_start_time": float(video["start_time"]) if video.get("start_time") not in (None, "", "N/A") else 0.0,
        "container_start_time": float(fmt["start_time"]) if fmt.get("start_time") not in (None, "", "N/A") else 0.0,
        "file_size_bytes": int(fmt["size"]) if str(fmt.get("size") or "").isdigit() else resolved.stat().st_size,
        "audio_codec": audio.get("codec_name") if audio else None,
        "audio_sample_rate": int(audio["sample_rate"]) if audio and str(audio.get("sample_rate") or "").isdigit() else None,
        "audio_channels": int(audio["channels"]) if audio and audio.get("channels") is not None else None,
    }
    return {
        "source": str(resolved),
        "probe": basic,
        "summary": summary,
        "ffprobe": result,
    }


def cuts(path, duration):
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Duration must be finite and positive for cut detection.")
    # Showinfo writes timestamps to stderr. Frames near each other count as one cut.
    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-i", str(path), "-an", "-vf",
         "scale=320:-2,select='gt(scene,0.32)',showinfo", "-f", "null", "-"],
        check=False, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if result.returncode:
        raise ValueError(result.stderr)
    points = [0.0]
    for match in re.finditer(r"pts_time:(\d+(?:\.\d+)?)", result.stderr):
        point = float(match[1])
        if points[-1] + 0.18 < point < duration - 0.18:
            points.append(point)
    return [*points, duration]


def extract_frame(path, second, output, max_width: int | None = 540):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    second = max(0.0, float(second))
    vf_args = (
        ["-vf", f"scale={int(max_width)}:-2:force_original_aspect_ratio=decrease"]
        if max_width is not None else []
    )
    run("ffmpeg", "-v", "error", "-y", "-ss", f"{second:.6f}", "-i", path,
        "-frames:v", 1, *vf_args, "-threads", 1, output)
    if not output.is_file() or not output.stat().st_size:
        raise ValueError(f"No source frame at {second:.3f}s in {path}")
    if output.suffix.lower() == ".png":
        with output.open("rb") as handle:
            if handle.read(len(PNG_SIGNATURE)) != PNG_SIGNATURE:
                raise ValueError(f"Extracted frame is not a valid PNG: {output}")


def scale_and_pad(width, height):
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    )


def stamp(seconds):
    ms = round(seconds * 1000)
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    seconds, ms = divmod(ms, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"


def write_captions(plan, folder, supplied, duration, timings):
    if supplied:
        content = supplied.read_text(encoding="utf-8-sig")
        if "-->" not in content:
            raise ValueError("Supplied captions must be an SRT file with timed cues.")
        (folder / "captions.srt").write_text(content, encoding="utf-8")
        return "supplied SRT"
    cues = []
    offset = 0.0
    for shot, rendered_duration in timings:
        words = shot.get("narration", "").split()
        for index in range(0, len(words), 8):
            start = offset + rendered_duration * index / len(words)
            end = min(duration, offset + rendered_duration * min(len(words), index + 8) / len(words))
            if end > start:
                cues.append(f"{len(cues) + 1}\n{stamp(start)} --> {stamp(end)}\n"
                            + " ".join(words[index:index + 8]) + "\n")
        offset += rendered_duration
    if cues:
        (folder / "captions.srt").write_text("\n".join(cues), encoding="utf-8")
    return "estimated from shot timing" if cues else None


def review_pixels(path):
    return run("ffmpeg", "-v", "error", "-i", path, "-vf", scale_and_pad(36, 64),
               "-frames:v", 1, "-pix_fmt", "rgb24", "-f", "rawvideo", "-")


def pixel_change(first, second):
    return round(100 * sum(abs(a - b) for a, b in zip(first, second)) / (255 * len(first)), 2)


def assemble(plan, folder, clips_dir, narration=None, captions=None, pilot=False):
    shots = plan["shots"][:1] if pilot else plan["shots"]
    width, height = plan["export"]["width"], plan["export"]["height"]
    fps = plan["export"]["fps"]
    normal = folder / "normalized"
    normal.mkdir(exist_ok=True)
    files, timings, checks = [], [], []
    previous_pixels = None
    timeline_frames = 0
    timeline_seconds = 0.0
    for shot in shots:
        source = clips_dir / f'{shot["id"]}.mp4'
        info = probe(source)
        timeline_seconds += shot["end"] - shot["start"]
        next_frame = max(timeline_frames + 1, round(timeline_seconds * fps))
        frames = next_frame - timeline_frames
        timeline_frames = next_frame
        target = frames / fps
        out = normal / source.name
        run("ffmpeg", "-v", "error", "-y", "-i", source, "-an", "-vf",
            f"{scale_and_pad(width, height)},fps={fps},tpad=stop_mode=clone:stop_duration={target:.6f}",
            "-frames:v", frames, "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", out)
        files.append(f"file 'normalized/{out.name}'")
        timings.append((shot, target))
        review_folder = folder / "review"
        review_paths = {}
        for label, index in (("start", 0), ("middle", frames // 2), ("end", frames - 1)):
            frame_path = review_folder / f'{shot["id"]}_{label}.png'
            extract_frame(out, max(0, (index - 0.25) / fps), frame_path)
            review_paths[label] = frame_path
        pixels = {label: review_pixels(path) for label, path in review_paths.items()}
        check = {
            "shot": shot["id"], "planned_seconds": round(target, 4), "input_seconds": info["seconds"],
            "trimmed_seconds": round(max(0, info["seconds"] - target), 4),
            "held_frame_seconds": round(max(0, target - info["seconds"]), 4),
            "review_frames": {label: path.relative_to(folder).as_posix() for label, path in review_paths.items()},
            "transition": shot["transition"],
        }
        if previous_pixels is not None:
            check["pixel_change_from_previous_shot_pct"] = pixel_change(previous_pixels, pixels["start"])
        previous_pixels = pixels["end"]
        if shot.get("review_frames"):
            reference_pixels = {label: review_pixels(folder / frame)
                                for label, frame in shot["review_frames"].items()}
            check["reference_pixel_difference_pct"] = {
                label: pixel_change(reference_pixels[label], pixels[label]) for label in pixels
            }
            check["reference_start_to_end_change_pct"] = pixel_change(reference_pixels["start"],
                                                                     reference_pixels["end"])
            check["generated_start_to_end_change_pct"] = pixel_change(pixels["start"], pixels["end"])
        checks.append(check)

    duration = timeline_frames / fps
    (folder / "concat.txt").write_text("\n".join(files) + "\n", encoding="ascii")
    cue_method = write_captions(plan, folder, captions, duration, timings)
    mux = ["-f", "concat", "-safe", 0, "-i", "concat.txt"]
    if narration:
        mux += ["-i", narration.resolve()]
    mux += ["-map", "0:v:0"]
    if narration:
        mux += ["-map", "1:a:0", "-af", "apad", "-c:a", "aac"]
    else:
        mux += ["-an"]
    if cue_method:
        mux += ["-vf", "subtitles=filename=captions.srt:force_style='FontSize=24,MarginV=28'",
                "-c:v", "libx264", "-preset", "fast"]
    else:
        mux += ["-c:v", "copy"]
    final_name = "pilot.mp4" if pilot else "final.mp4"
    run("ffmpeg", "-v", "error", "-y", *mux, "-t", f"{duration:.6f}", "-movflags", "+faststart",
        final_name, cwd=folder)
    actual = probe(folder / final_name)
    if (actual["width"], actual["height"], Fraction(actual["fps"])) != (width, height, fps):
        raise ValueError("Export dimensions or frame rate differ from the plan.")
    if abs(actual["seconds"] - duration) > 1 / fps + 0.002 or actual["audio"] != bool(narration):
        raise ValueError("Export audio or duration differs from the plan.")

    if plan["mode"] == "reference":
        comparison = "pilot_comparison.mp4" if pilot else "comparison.mp4"
        run("ffmpeg", "-v", "error", "-y", "-i", plan["reference"], "-i", final_name,
            "-filter_complex", f"[0:v]{scale_and_pad(540, 960)},fps={fps}[left];"
            f"[1:v]{scale_and_pad(540, 960)},fps={fps}[right];[left][right]hstack=shortest=1[v]",
            "-map", "[v]", "-an", "-c:v", "libx264", "-preset", "fast", comparison, cwd=folder)
    review = {
        "output": final_name, "video": actual, "caption_timing": cue_method, "timing_by_shot": checks,
        "review": "Compare framing and action against the source frames where available. Compare the end "
                  "of each shot with the next start for pose, props, direction and lighting. "
                  "Pixel difference is a rough cue for inspection. It cannot score framing, action, or fidelity.",
    }
    (folder / ("pilot_review.json" if pilot else "review.json")).write_text(
        json.dumps(review, indent=2) + "\n", encoding="utf-8"
    )
    return folder / final_name

