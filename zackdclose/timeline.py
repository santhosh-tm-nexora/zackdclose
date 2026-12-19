"""Source cuts and billable generation takes use separate clocks."""
import math
import re
from fractions import Fraction
from pathlib import Path

from config import FFMPEG, FFPROBE
from .media import probe, cuts, extract_frame, run
from .planning import EXAMPLE_SCRIPT, EXAMPLE_TOPIC, EXAMPLE_VISUAL, EXAMPLE_BEATS, read_json


def partition(shots: list[dict], limit: int = 15) -> list[list[dict]]:
    """Minimize paid seconds before favoring takes around ten seconds."""
    best = {0: ((0, 0), [])}
    for end in range(1, len(shots) + 1):
        candidates = []
        for start in reversed(range(end)):
            length = shots[end-1]["end"] - shots[start]["start"]
            if length > limit * 24:
                break
            score, groups = best[start]
            bill = max(3, math.ceil(length / 24))
            candidates.append(((score[0] + bill, score[1] + (bill - 10)**2 + 10),
                               groups + [shots[start:end]]))
        best[end] = min(candidates, key=lambda item: item[0])
    return best[len(shots)][1]


def build(args, folder: Path, authored: dict | None = None) -> dict:
    refs = folder / "refs"
    refs.mkdir(exist_ok=True)
    source = args.ref_video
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
    if source:
        info = probe(source)
        meta = run(FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                   "stream=time_base", "-of", "csv=p=0", source)
        info["time_base"] = meta.decode().strip()
        times = read_json(args.cuts) if args.cuts else cuts(source, info["seconds"])
        if times[0] != 0 or abs(times[-1] - info["seconds"]) > 0.001:
            raise ValueError("Cut list must cover the source from zero through its duration.")
        duration = args.duration or info["seconds"]
        edges = [round(t * duration * 24 / info["seconds"]) for t in times]
    else:
        duration = args.duration or 30
        sentences = re.split(r"\n\s*\n", script.strip()) if script else [topic]
        weights = [max(1, len(line.split())) for line in sentences]
        edges = [round(duration * 24 * sum(weights[:i]) / sum(weights)) for i in range(len(weights)+1)]
        snapped = [0] + [round(frame/24)*24 for frame in edges[1:-1]] + [edges[-1]]
        if all(b-a >= 24 for a,b in zip(snapped,snapped[1:])):
            edges = snapped
    if duration <= 0 or any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Invalid or overlapping timeline.")
    total = edges[-1]
    shots = []
    limit = 10 if args.boundary_frames else 15
    for index, (left, right) in enumerate(zip(edges, edges[1:])):
        parts = math.ceil((right - left) / (limit * 24))
        for part in range(parts):
            start = left + round(part * (right-left) / parts)
            end = left + round((part+1) * (right-left) / parts)
            beat = dict(start=start, end=end, transition="continuous" if part else
                        ("cut" if left else "opening"), frames=[])
            if source:
                fps = float(Fraction(info["fps"]))
                first = times[index] + (times[index+1]-times[index]) * part / parts
                last = times[index] + (times[index+1]-times[index]) * (part+1) / parts
                beat.update(source_seconds=[first, last], source_frames=[round(first*fps), round(last*fps)])
                for label, time in [("start", first), ("mid", (first+last)/2), ("end", max(first,last-1.2/fps))]:
                    file = f"refs/{len(shots)+1:03}_{label}.png"
                    extract_frame(source, min(time, max(0, info["seconds"]-1.2/fps)), folder / file)
                    beat["frames"].append(file)
                beat["action"] = f"Follow source beat {index+1}, preserve screen direction and object positions."
            else:
                beat["action"] = EXAMPLE_BEATS[index] if sample else sentences[index]
            shots.append(beat)
    groups = partition(shots, limit)
    style = args.visual_brief or (EXAMPLE_VISUAL if sample else
        "Polished vertical 3D CGI. Consistent geometry, materials, wardrobe, scale, soft key light, clear silhouettes.")
    if authored:
        style = authored["style"]
    takes = []
    words = script.split()
    for number, group in enumerate(groups, 1):
        start, end = group[0]["start"], group[-1]["end"]
        seconds = max(3, math.ceil((end-start)/24))
        assets = [path for beat in group for path in beat["frames"]]
        if args.boundary_frames and assets:
            assets = [assets[0], assets[-1]]
        elif len(assets) > 6:
            assets = [assets[round(i*(len(assets)-1)/5)] for i in range(6)]
        if args.anchor:
            anchor = "refs/anchor.png"
            (folder / anchor).write_bytes(args.anchor.read_bytes())
            assets = [anchor] + assets[:5]
        name = f"shot_{number:03}"
        if args.motion and source:
            file = f"refs/{name}.mp4"
            first, last = group[0]["source_seconds"][0], group[-1]["source_seconds"][1]
            run(FFMPEG, "-v", "error", "-y", "-ss", first, "-i", source, "-an", "-t", min(3,last-first),
                "-vf", "scale=360:-2,fps=24", "-c:v", "libx264", folder / file)
            assets.append(file)
        lines = " ".join(words[round(start*len(words)/total):round(end*len(words)/total)])
        if not source and all(b["start"] in edges and b["end"] in edges for b in group):
            lines = " ".join(sentences[edges.index(b["start"])] for b in group)
        cue = "No dialogue. No background music." if args.sfx_only or not lines else (
            "Same calm, brisk narrator throughout. Say exactly: " + lines)
        beats = "\n".join(f'{(b["start"]-start)/24:.3f}-{(b["end"]-start)/24:.3f}s {b["action"]}' for b in group)
        move = "Single continuous shot, no jump cuts." if len(group)==1 else "Cut only at listed beat boundaries."
        if args.boundary_frames:
            move += " Use the supplied images as first and last frames."
        prompt = f"{style}\n{move}\n{beats}\nControlled camera, stable lighting. No text overlays. {cue}"
        takes.append(dict(id=name, start=start, end=end, seconds=seconds, assets=assets,
                          camera="Controlled, preserve the axis", lighting="Match the visual brief",
                          incoming=group[0]["action"], outgoing=group[-1]["action"], beats=beats,
                          operation="boundary" if args.boundary_frames else "generate",
                          prompt=prompt, lines=lines, audio=cue, trim_frames=0))
    return dict(title=topic, hook=" ".join(words[:5]), narration=script, style=style, fps=24,
                source=str(source.resolve()) if source else None, source_info=info if source else None,
                shots=shots, takes=takes, frames=total, provisional=True)
