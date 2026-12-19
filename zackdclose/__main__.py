"""Command-line interface for ZackDClose."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import re

from .media import assemble
from .omni import ApiError, MODEL, Omni, generate, requests_for
from .planning import original_plan, read_json, reference_plan, save_plan, write_json


@contextmanager
def run_lock(folder):
    """Hold an OS lock which is also released if the process exits."""
    with (folder / ".run.lock").open("ab") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"Another process is using {folder}") from error
        yield


def parser():
    cli = argparse.ArgumentParser(description="Plan, generate, and assemble vertical CGI Shorts.")
    modes = cli.add_subparsers(dest="mode", required=True)
    for mode in ("original", "reference"):
        cmd = modes.add_parser(mode)
        cmd.add_argument("--run-dir", required=True, type=Path)
        action = cmd.add_mutually_exclusive_group()
        action.add_argument("--plan-only", action="store_true", help="Make a local plan. This is the default.")
        action.add_argument("--generate", action="store_true", help="Submit paid requests for a saved plan.")
        action.add_argument("--assemble", action="store_true", help="Assemble local clips offline.")
        cmd.add_argument("--script", type=Path, help="Narration text file.")
        cmd.add_argument("--model", default=os.environ.get("ZACKDCLOSE_MODEL", MODEL))
        cmd.add_argument("--project", default=os.environ.get("GOOGLE_CLOUD_PROJECT"))
        cmd.add_argument("--pilot", action="store_true", help="Generate or assemble only the first shot.")
        cmd.add_argument("--regenerate", metavar="SHOT", help="Replace this shot in a live run.")
        cmd.add_argument("--clips-dir", type=Path, help="Override the local clip folder for --assemble.")
        cmd.add_argument("--narration", type=Path, help="Optional audio track to mux into the export.")
        cmd.add_argument("--captions", type=Path, help="Optional SRT aligned to your audio.")
        cmd.add_argument("--allow-reference-upload", action="store_true")
        cmd.add_argument("--bucket", default=os.environ.get("ZACKDCLOSE_BUCKET"))
        if mode == "original":
            cmd.add_argument("--topic")
            cmd.add_argument("--facts", type=Path)
            cmd.add_argument("--visual-brief")
            cmd.add_argument("--anchor", type=Path, help="Shared PNG character, prop, or scene reference.")
            cmd.add_argument("--author-topic", action="store_true", help="Use paid Gemini text drafting.")
        else:
            cmd.add_argument("--input", type=Path, help="Local reference video for planning.")
            cmd.add_argument("--notes", type=Path, help="JSON direction notes by shot ID.")
            cmd.add_argument("--boundary-frames", action="store_true", help="Condition on first and last frames.")
    return cli


def make_plan(args, folder):
    if (folder / "plan.json").exists():
        raise ValueError("This run already has a plan. Edit it in place or choose a new --run-dir.")
    if args.mode == "reference":
        if not args.input:
            raise ValueError("Supply --input for reference planning.")
        return reference_plan(folder, args.input, args.boundary_frames, args.notes, args.script)
    if bool(args.topic) == bool(args.script):
        raise ValueError("Supply exactly one of --topic and --script.")
    authored = None
    if args.author_topic:
        if args.plan_only or not args.topic:
            raise ValueError("--author-topic is an online operation. Use --topic and omit --plan-only.")
        facts = args.facts.read_text(encoding="utf-8-sig") if args.facts else ""
        print("Requesting a Gemini text draft. Video generation is a separate step.", flush=True)
        authored = Omni(args.project).author(args.topic, facts)
    return original_plan(folder, args.script, args.topic, args.facts, args.visual_brief, authored, args.anchor)


def open_plan(folder, mode):
    path = folder / "plan.json"
    if not path.is_file():
        raise ValueError("Create a plan for this run first.")
    plan = read_json(path)
    if plan["mode"] != mode:
        raise ValueError(f"This run was planned in {plan['mode']} mode.")
    shot_ids = set()
    previous_end = 0.0
    for shot in plan["shots"]:
        shot_id = shot["id"]
        if not re.fullmatch(r"shot_[0-9]{3,}", shot_id) or shot_id in shot_ids:
            raise ValueError(f"Invalid or duplicate shot ID: {shot_id}")
        if abs(shot["start"] - previous_end) > 0.001 or not shot["end"] > shot["start"]:
            raise ValueError(f"Noncontiguous or empty planned shot: {shot_id}")
        previous_end = shot["end"]
        shot_ids.add(shot_id)
    if not shot_ids:
        raise ValueError("The plan has no shots.")
    return plan


def write_manifest(folder, requests):
    write_json(folder / "request_manifest.json", {
        "estimate_scope": "720p video and image media only; excludes text, storage, taxes and retries.",
        "requests": requests,
    })


def execute(args, folder):
    if args.generate or getattr(args, "author_topic", False):
        if args.generate and args.mode == "reference" and not args.allow_reference_upload:
            raise ValueError("Reference generation needs --allow-reference-upload.")
        if args.generate and args.mode == "original" and (folder / "frames/visual_anchor.png").exists() and not args.allow_reference_upload:
            raise ValueError("Anchor generation needs --allow-reference-upload.")
        raise ValueError("Use pipeline.py for paid operations with a run cap and explicit approval.")
    if args.regenerate and (not args.generate or args.pilot):
        raise ValueError("--regenerate requires --generate and runs one selected shot.")
    if getattr(args, "author_topic", False) and (args.generate or args.assemble):
        raise ValueError("--author-topic writes a new plan before generation or assembly.")
    if not (args.generate or args.assemble):
        if args.pilot or args.clips_dir or args.narration or args.captions:
            raise ValueError("Pilot and assembly options apply to a saved plan.")
        plan = make_plan(args, folder)
        save_plan(folder, plan)
        requests = requests_for(plan, folder, args.model)
        write_manifest(folder, requests)
        estimate = sum(item["estimated_media_usd"] for item in requests)
        print(f"Saved {len(requests)} shots to {folder}. Estimated media: USD {estimate:.2f}.")
        return
    plan = open_plan(folder, args.mode)
    if args.generate:
        if args.clips_dir:
            raise ValueError("--clips-dir applies only to offline assembly.")
        requests = requests_for(plan, folder, args.model)
        write_manifest(folder, requests)
        selected = requests[:1] if args.pilot else requests
        if args.regenerate:
            selected = [item for item in selected if item["shot"] == args.regenerate]
            if not selected:
                raise ValueError(f"Unknown shot {args.regenerate}.")
        estimate = sum(item["estimated_media_usd"] for item in selected)
        for item in selected:
            config = item["body"]["response_format"][0]
            print(f'{item["shot"]}  {item["body"]["model"]}  {item["operation"]}  '
                  f'{config["duration"]}  {config["aspect_ratio"]}  {config["resolution"]}')
        print(f"Estimated media for these requests: USD {estimate:.2f}. Cached clips incur no new charge.",
              flush=True)
        generate(folder, selected, args.project, args.bucket, args.allow_reference_upload, args.regenerate)
        if args.regenerate:
            print("Use --assemble to rebuild the edit from the updated clips.")
            return
    clips = args.clips_dir.resolve() if args.clips_dir else folder / "clips"
    print(assemble(plan, folder, clips, args.narration, args.captions, args.pilot))


def main():
    cli = parser()
    args = cli.parse_args()
    folder = args.run_dir.resolve()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with run_lock(folder):
            execute(args, folder)
    except (ApiError, ValueError, OSError, KeyError) as error:
        cli.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

