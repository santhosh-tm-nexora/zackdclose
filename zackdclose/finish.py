"""Frame-accurate 24 fps edit with native audio."""
import json
from pathlib import Path
from fractions import Fraction
from config import FFMPEG, FFPROBE
from .media import run, probe, extract_frame, scale_and_pad, cuts, pixel_change, review_pixels
from .planning import write_json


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
    images = []
    for name, second in [("start", 0), ("middle", info["seconds"]/2),
                         ("end", max(0, info["seconds"]-1.3/float(Fraction(info["fps"]))))]:
        file = prefix.with_name(prefix.name + "_" + name + ".png")
        extract_frame(path, second, file)
        images.append(file)
    command(folder, "-i", images[0], "-i", images[1], "-i", images[2],
            "-filter_complex", "hstack=inputs=3", "-frames:v", 1, prefix.with_suffix(".png"))
    return dict(info=info, sheet=str(prefix.with_suffix(".png")), frames=list(map(str, images)),
                detected_cuts=cuts(path, info["seconds"])[1:-1],
                timing_error=round(info["seconds"]-take["seconds"], 4))


def streams(path: Path) -> list[dict]:
    return json.loads(run(FFPROBE, "-v", "error", "-show_streams", "-show_data_hash",
                          "sha256", "-of", "json", path))["streams"]


def assemble(folder: Path, plan: dict, paths: list[Path], args) -> None:
    width = {"720p": 720, "1080p": 1080}[args.res]
    height = width * 16 // 9
    duration = plan["frames"] / 24
    (folder / "commands.ps1").write_text("Set-Location -LiteralPath '" +
        str(folder).replace("'", "''") + "'\n", encoding="utf-8")
    files = []
    signatures = []
    native_audio = []
    review = []
    previous = None
    copy = True
    for take, path in zip(plan["takes"], paths, strict=True):
        start = take["trim_frames"]
        count = take["end"] - take["start"]
        info = probe(path)
        native_audio.append(info["audio"])
        if info["seconds"] + 0.001 < (start+count)/24:
            raise ValueError(f"Insufficient footage in {path}")
        if not info["audio"] and not args.narration:
            raise ValueError(f"Missing native audio in {path}")
        metadata = streams(path)
        keys = ("codec_name", "codec_type", "extradata_hash", "time_base", "pix_fmt",
                "width", "height", "sample_rate", "channel_layout", "avg_frame_rate")
        signatures.append([[stream.get(key) for key in keys] for stream in metadata])
        copy &= (info["audio"] and start == 0 and abs(info["seconds"]-count/24) < .001 and
                 (info["width"], info["height"], info["fps"]) == (width, height, "24")
                 and len(metadata) == 2 and all(abs(float(s.get("duration",0))-count/24)<.01 for s in metadata))
        entry = inspect_clip(folder, path, take, "final")
        if previous:
            entry["join_pixel_change_pct"] = pixel_change(review_pixels(previous), review_pixels(entry["frames"][0]))
        previous = entry["frames"][-1]
        review.append(entry)
    copy &= all(s == signatures[0] for s in signatures)
    for take, path, has_audio in zip(plan["takes"], paths, native_audio, strict=True):
        if not copy:
            normalized = folder / ("trim_" + take["id"] + ".mp4")
            if has_audio:
                command(folder, "-ss", take["trim_frames"]/24, "-i", path,
                        "-t", (take["end"]-take["start"])/24, "-vf", scale_and_pad(width,height)+",fps=24",
                        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                        "-af", "apad", "-ar", 48000, "-ac", 2, "-c:a", "aac", normalized)
            else:
                command(folder, "-ss", take["trim_frames"]/24, "-i", path,
                        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
                        "-t", (take["end"]-take["start"])/24, "-vf", scale_and_pad(width,height)+",fps=24",
                        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-shortest", normalized)
            path = normalized
        files.append("file '" + path.relative_to(folder).as_posix() + "'")
    (folder / "edit.txt").write_text("\n".join(files)+"\n", encoding="utf-8")
    command(folder, "-f", "concat", "-safe", 0, "-i", "edit.txt", "-c", "copy", "native.mp4")
    command(folder, "-i", "native.mp4", "-vn", "-c:a", "copy", "native.mka")
    inputs = ["-i", "native.mp4"]
    audio = "0:a"
    if args.narration:
        inputs.extend(["-i", args.narration.resolve()])
        audio = "1:a"
    options = ["-map", "0:v:0"]
    if args.sfx_mix:
        index = len(inputs)//2
        inputs.extend(["-i", args.sfx_mix.resolve()])
        options.extend(["-filter_complex", f"[{audio}]apad[base];[{index}:a]volume=0.4[fx];"
                        "[base][fx]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.92[mix]",
                        "-map", "[mix]", "-c:a", "aac"])
    elif args.narration:
        options.extend(["-map", audio, "-af", "apad", "-c:a", "aac"])
    else:
        options.extend(["-map", audio, "-c:a", "copy"])
    if args.captions:
        (folder / "timed.srt").write_bytes(args.captions.read_bytes())
        options.extend(["-vf", "subtitles=timed.srt", "-c:v", "libx264"])
    else:
        options.extend(["-c:v", "copy"])
    final = folder / "verify.mp4"
    command(folder, *inputs, *options, "-t", duration, "-movflags", "+faststart", final)
    meta = streams(final)
    write_json(folder / "ffprobe.json", meta)
    video = next(s for s in meta if s["codec_type"] == "video")
    audio_stream = next(s for s in meta if s["codec_type"] == "audio")
    if ((video["width"], video["height"], Fraction(video["avg_frame_rate"])) != (width,height,24)
            or abs(int(video["nb_frames"])-plan["frames"]) > 1
            or abs(float(video["duration"])-duration) > 1/24+.001
            or abs(float(audio_stream["duration"])-duration) > .085
            or abs(float(audio_stream["start_time"])-float(video["start_time"])) > .06):
        raise ValueError("Final timing or stream verification failed. Inspect ffprobe.json.")
    command(folder, "-xerror", "-i", final, "-f", "null", "-")
    observed = cuts(final, duration)[1:-1]
    planned = [beat["start"]/24 for beat in plan["shots"] if beat["transition"]=="cut"]
    report = dict(takes=review, expected_cuts=planned, detected_cuts=observed,
                  check_cuts=[t for t in planned if not any(abs(t-x)<.09 for x in observed)],
                  normalized=not copy, captions_reencoded=bool(args.captions),
                  visual_review="Inspect identity, framing, props, motion, speech and joins against the source.")
    write_json(folder / "review.json", report)
    if plan["source"]:
        ratio = duration / plan["source_info"]["seconds"]
        command(folder, "-i", plan["source"], "-i", final, "-filter_complex",
                f"[0:v]setpts={ratio}*(PTS-STARTPTS),{scale_and_pad(360,640)},fps=24[a];"
                f"[1:v]{scale_and_pad(360,640)}[b];[a][b]hstack=shortest=1[v]",
                "-map", "[v]", "-an", "-c:v", "libx264", "-preset", "veryfast", "comparison.mp4")
    final.replace(folder / "final_short.mp4")
    print("Verified", folder / "final_short.mp4", width, height, "24 fps", duration, "seconds with audio")
