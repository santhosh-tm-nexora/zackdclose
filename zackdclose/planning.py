"""Build inspectable shot plans without a provider connection."""

import json
import math
import re
from fractions import Fraction

from .media import cuts, extract_frame, probe

EXAMPLE_TOPIC = "why a siphon works"
EXAMPLE_SCRIPT = (
    "How can water climb a tube without a pump? Watch this transparent siphon.\n\n"
    "Fill the curved tube with water first. Its outlet sits below the water level in the upper tank.\n\n"
    "Gravity pulls water down the longer side. The unbroken column carries more water over the crest.\n\n"
    "Raise the outlet to the tank's water level and the flow stops. The height difference drove it."
)
EXAMPLE_VISUAL = (
    "One cross-section CGI lab set throughout. Clear U-shaped tube, translucent cyan water, "
    "left tank on a charcoal pedestal, right tank below, soft white lighting and fixed neutral background."
)
EXAMPLE_BEATS = [
    "Begin on the tank and a dry clear tube, then reveal the full siphon silhouette with a single smooth dolly.",
    "Show the already primed tube filled continuously with cyan water. Hold both the crest and the lower outlet in frame.",
    "Track the same cyan water through the crest and down into the lower tank. Keep the apparatus fixed.",
    "Lift only the flexible outlet to the height of the upper tank surface. Show the stream stop while the tube stays filled.",
]
EXPORT = {"width": 1080, "height": 1920, "fps": 30}


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def draft_text(topic, facts):
    facts = [line.strip(" -\t") for line in facts.splitlines() if line.strip(" -\t")]
    if not facts:
        raise ValueError("Supply --facts for a new topic, --author-topic for Gemini writing, "
                         "or --script for an existing script.")
    opening = f"Here's a closer look at {topic.rstrip('?.!')}."
    return "\n\n".join([opening, *facts[:-1], f"Watch for the result. {facts[-1]}"])


def original_plan(folder, script_path, topic, facts_path, visual, authored_script=None, anchor=None):
    example = authored_script is None and script_path is None and not facts_path and topic and (
        topic.strip().lower().rstrip("?!") == EXAMPLE_TOPIC
    )
    if authored_script is not None:
        script = authored_script
    elif script_path:
        script = script_path.read_bytes().decode("utf-8-sig")
    elif example:
        script = EXAMPLE_SCRIPT
    else:
        script = draft_text(topic, facts_path.read_text(encoding="utf-8-sig") if facts_path else "")
    if not script.strip():
        raise ValueError("Supply a narration script containing text.")
    (folder / "narration.txt").write_bytes(script.encode("utf-8"))

    visual = visual or (EXAMPLE_VISUAL if example else (
        "Polished stylized 3D CGI, matte neutral studio background, clear silhouettes and soft lighting. "
        "Keep the same recurring subject, recognizable props, scale, palette and camera axis throughout."
    ))
    frames = []
    if anchor:
        data = anchor.read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n") or len(data) > 30_000_000:
            raise ValueError("--anchor needs a PNG under 30 MB.")
        frames = ["frames/visual_anchor.png"]
        target = folder / frames[0]
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(data)
        visual += " Use the shared image to preserve subject design, materials and lighting across shots."
    # Blank lines are editable cut boundaries. Split longer spoken beats by sentence or word count.
    groups = []
    for paragraph in re.split(r"\n\s*\n", script.strip().replace("\r\n", "\n")):
        words = paragraph.split()
        while len(words) > 32:
            cut = max((i for i in range(18, 32) if words[i - 1].endswith((".", "?", "!"))), default=30)
            groups.append(" ".join(words[:cut]))
            words = words[cut:]
        groups.append(" ".join(words))

    shots = []
    start = 0.0
    for index, narration in enumerate(groups):
        duration = max(2.0, round(len(narration.split()) / 2.6, 2))
        end = round(start + duration, 3)
        previous = groups[index - 1] if index else "Open on the subject already visible."
        next_beat = groups[index + 1] if index + 1 < len(groups) else "Finish with a readable hold."
        direction = EXAMPLE_BEATS[index] if example else (
            "Translate the spoken beat into one clearly staged motion or cutaway. Illustrate cause and "
            "effect through the subject and props. Keep the important action in the center of the frame."
        )
        if index == 0:
            transition = "opening"
        else:
            transition = "motivated cut"
        shots.append({
            "id": f"shot_{index + 1:03}", "start": start, "end": end,
            "transition": transition, "narration": narration, "action": direction,
            "continuity_in": previous, "continuity_out": next_beat,
            "framing": "Vertical, centered demonstration", "lighting": "Match the visual brief",
            "camera_motion": "Read the action first, use a single controlled camera move if useful",
            "operation": "reference_to_video" if frames else "text_to_video", "frames": frames,
            "prompt": f"Create one 9:16 stylized 3D CGI explainer sequence. {visual}\n"
                      f"Current narration context: {narration}\nVisual action: {direction}\n"
                      f"Incoming context: {previous}\nNext beat: {next_beat}\n"
                      "Carry the same subject, prop positions and action state across the edit. "
                      "Show the current action only. Keep the ending readable. Avoid titles and captions.",
        })
        start = end
    return {"mode": "original", "visual_brief": visual, "export": EXPORT, "shots": shots}


def reference_plan(folder, source, boundary_frames, notes_path, script_path):
    source = source.resolve(strict=True)
    info = probe(source)
    duration = info["seconds"]
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("The reference must have a finite positive duration.")
    boundaries = cuts(source, duration)
    limit = 10 if boundary_frames else 15
    notes = read_json(notes_path) if notes_path else {}
    if not isinstance(notes, dict):
        raise ValueError("Reference notes must be a JSON object keyed by shot ID.")
    narration = script_path.read_bytes().decode("utf-8-sig") if script_path else ""
    (folder / "narration.txt").write_bytes(narration.encode("utf-8"))
    script_lines = [line.strip() for line in re.split(r"\n\s*\n", narration) if line.strip()]
    brief = ("Match the supplied source's CGI staging, object proportions, camera axis and scene lighting. "
             "Use consistent geometry, palette and prop state at adjacent shots unless the source cuts away.")
    shots = []
    fps = float(Fraction(info["fps"]))
    if fps <= 0:
        raise ValueError("Could not determine the reference video frame rate.")
    for left, right in zip(boundaries, boundaries[1:]):
        segments = math.ceil((right - left) / limit)
        for segment in range(segments):
            start = left + (right - left) * segment / segments
            end = left + (right - left) * (segment + 1) / segments
            number = len(shots) + 1
            shot_id = f"shot_{number:03}"
            offsets = [("start", start), ("middle", (start + end) / 2),
                       ("end", max(start, end - 1.1 / fps))]
            frames = {}
            for label, offset in offsets:
                file = f"frames/{shot_id}_{label}.png"
                extract_frame(source, min(offset, max(0, duration - 1.1 / fps)), folder / file)
                frames[label] = file
            transition = "continuous" if segment else "hard cut" if number > 1 else "opening"
            shot_notes = notes.get(shot_id, {})
            if not isinstance(shot_notes, dict):
                raise ValueError(f"Notes for {shot_id} must be a JSON object.")
            framing = shot_notes.get("framing", "Match layout, lens perspective and subject scale in the reference.")
            motion = shot_notes.get("camera_motion", "Follow the change in framing across the supplied frames.")
            action = shot_notes.get("action", "Follow the movement and object state shown from start to finish.")
            lighting = shot_notes.get("lighting", "Match the reference light direction, intensity and palette.")
            continuity_in = shot_notes.get("continuity_in", "Match the opening pose, subject position and props.")
            continuity_out = shot_notes.get("continuity_out", "Land on the source ending pose and prop positions.")
            operation = "image_to_video" if boundary_frames else "reference_to_video"
            instruction = (
                "The first image is the opening frame and the second image is the closing frame."
                if boundary_frames else "Reference images are ordered opening, midpoint, ending."
            )
            shots.append({
                "id": shot_id, "start": start, "end": end, "transition": transition,
                "narration": script_lines[number - 1] if number <= len(script_lines) else "",
                "framing": framing, "camera_motion": motion, "action": action, "lighting": lighting,
                "continuity_in": continuity_in, "continuity_out": continuity_out,
                "operation": operation, "frames": [frames["start"], frames["end"]] if boundary_frames
                else list(frames.values()),
                "review_frames": frames,
                "prompt": f"Generate a new portrait CGI shot matching this {end - start:.2f}s source beat. "
                          f"{instruction} {brief}\n"
                          f"Framing: {framing}\nCamera: {motion}\nAction: {action}\nLighting: {lighting}\n"
                          f"Transition: {transition}\nOpening state: {continuity_in}\nEnding state: {continuity_out}\n"
                          "Keep this a single shot. Omit original captions and watermarks.",
            })
    if set(notes) - {shot["id"] for shot in shots}:
        raise ValueError("Some note keys do not match a shot ID in the detected edit.")
    if len(script_lines) > len(shots):
        raise ValueError("Reference narration needs at most one paragraph per planned shot.")
    return {"mode": "reference", "reference": str(source), "reference_info": info,
            "visual_brief": brief, "export": EXPORT, "shots": shots}


def save_plan(folder, plan):
    prompt_folder = folder / "prompts"
    prompt_folder.mkdir(exist_ok=True)
    for shot in plan["shots"]:
        path = prompt_folder / f'{shot["id"]}.txt'
        path.write_text(shot.pop("prompt") + "\n", encoding="utf-8")
        shot["prompt_file"] = path.relative_to(folder).as_posix()
    write_json(folder / "plan.json", plan)

