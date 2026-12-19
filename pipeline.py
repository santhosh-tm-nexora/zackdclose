"""ZackDClose CLI. All paid work goes through omni.Session."""
import argparse
from decimal import Decimal as D
import json
import os
from pathlib import Path
import re

from config import ROOT, RATES, cost, money, MAX_CORRECTIONS
from omni import Session, digest
from zackdclose.direction import direct, gate
from config import PLANNING_INR
from zackdclose.__main__ import run_lock
from zackdclose.timeline import build
from zackdclose.finish import assemble, inspect_clip
from zackdclose.media import probe, extract_frame
from zackdclose.planning import read_json, write_json


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    names = cli.add_mutually_exclusive_group(required=True)
    names.add_argument("--run-id")
    names.add_argument("--resume")
    for name in ("topic", "visual-brief", "pilot", "review", "approve-final", "qa", "extend"):
        cli.add_argument("--"+name)
    for name in ("ref-video", "script", "facts", "anchor", "cuts", "captions", "narration", "sfx-mix"):
        cli.add_argument("--"+name, type=Path)
    cli.add_argument("--duration", type=float)
    cli.add_argument("--res", choices=("720p","1080p"), default="720p")
    cli.add_argument("--max-usd", type=D, default=os.getenv("MAX_RUN_USD") or "0")
    for name in ("plan-only", "dry-run", "approve-planning", "approve-spend", "allow-reference-upload",
                 "motion", "boundary-frames", "sfx-only", "fresh-render"):
        cli.add_argument("--"+name, action="store_true")
    stage = cli.add_mutually_exclusive_group()
    for name in ("draft", "final", "assemble"):
        stage.add_argument("--"+name, action="store_true")
    return cli


def validate(plan: dict, folder: Path) -> None:
    for items in (plan["shots"], plan["takes"]):
        cursor = 0
        for item in items:
            if item["start"] != cursor or not isinstance(item["end"], int) or item["end"] <= cursor:
                raise ValueError("Timeline has a gap, overlap or invalid frame.")
            cursor = item["end"]
        if cursor != plan["frames"] or not cursor:
            raise ValueError("Timeline does not cover the edit.")
    for index, take in enumerate(plan["takes"], 1):
        if take["id"] != f"shot_{index:03}" or not take["prompt"].strip():
            raise ValueError("Invalid take ID or prompt.")
        seconds = take["seconds"]
        if type(seconds) is not int or not 3 <= seconds <= 15:
            raise ValueError("Generation requires 3–15 whole seconds.")
        trim = take["trim_frames"]
        if type(trim) is not int or trim < 0 or take["end"]-take["start"]+trim > seconds*24:
            raise ValueError("Invalid retained range.")
        files = [(folder / p).resolve() for p in take["assets"]]
        if any(not p.is_relative_to((folder/"refs").resolve()) or not p.is_file() for p in files):
            raise ValueError("Missing or invalid reference asset.")
        movies = [p for p in files if p.suffix == ".mp4"]
        if len(files)-len(movies)>6 or len(movies)>(1 if seconds>10 else 3):
            raise ValueError("Too many references.")
        if any(probe(p)["seconds"]>3.001 for p in movies):
            raise ValueError("Motion reference exceeds three seconds.")
        if take["operation"] == "boundary" and (seconds>10 or len(files)!=2 or movies):
            raise ValueError("Boundary generation needs two images and at most ten seconds.")


def budget(plan: dict, res: str, session: Session) -> None:
    total = 0
    for take in plan["takes"]:
        seconds = take["seconds"]
        total += seconds
        print(take["id"], "kept", round((take["end"]-take["start"])/24,3), "requested", seconds,
              "draft", money(cost(0,0,seconds*RATES["360p"])), "final", money(cost(0,0,seconds*RATES[res])))
        print(take["prompt"])
    print("Extra seconds per pass", round(total-plan["frames"]/24,3), "from whole seconds and minimum lengths")
    draft = cost(0,0,total*RATES["360p"])
    final = cost(0,0,total*RATES[res])
    inputs = sum(len(t["prompt"].encode()) + sum(17472 if p.endswith(".mp4") else 1120
                 for p in t["assets"]) for t in plan["takes"])
    for label, value in (("Draft",draft), ("Fresh final",final), ("One draft correction each",draft),
                         ("Two-pass input allowance", cost(inputs*2,0,0)), ("Committed",session.committed()),
                         ("Remaining",session.args.max_usd-session.committed())):
        print(label, money(value))
    for stage, tokens in (("Planning",3),("Optional QA",len(plan["takes"]))):
        print(stage,"illustrative estimate at 1000 text output tokens and 6 images per call",
              money(cost(6720*tokens,1000*tokens,0)))
    print("Full per-call reservation",money(cost(131072,0,260640)))
    print("Output only, both clean passes", money(draft+final))


def plan_run(args, session: Session) -> dict:
    folder = session.folder
    if args.approve_planning and args.topic and not args.script:
        request = ("Return only JSON with string fields narration and style. Write a 3D explainer with a "
                   "two-second hook, demonstration and payoff, about 2.4 spoken words per second. "
                   "Use blank lines at motivated cuts. Describe recurring objects, voice and lighting. "
                   f"Topic {args.topic}. Seconds {args.duration or (probe(args.ref_video)['seconds'] if args.ref_video else 30)}.")
        if args.facts:
            request += args.facts.read_text(encoding="utf-8-sig")
        script = folder/"author.json"
        session.call("author",request,[],script)
        authored = read_json(script)
    else:
        authored = None
    plan = build(args,folder,authored)
    validate(plan,folder)
    (folder/"narration.txt").write_bytes(plan["narration"].encode())
    write_json(folder/"plan.json",plan)
    return plan


def process(args, folder: Path) -> None:
    session = Session(folder,args)
    path = folder/"plan.json"
    if args.resume:
        plan = read_json(path)
    else:
        if path.exists():
            raise ValueError("Run exists. Use --resume.")
        plan = plan_run(args,session)
    validate(plan,folder)
    if args.approve_planning and not args.qa and plan.get("provisional", True):
        direct(plan, session)
        write_json(path, plan)
    print("Planning INR", session.planning_spend(), "of", PLANNING_INR)
    assets = {p:digest((folder/p).read_bytes()) for t in plan["takes"] for p in t["assets"]}
    fingerprint = digest([plan,assets])
    write_json(folder/"request_manifest.json",dict(plan_hash=fingerprint,assets=assets,takes=plan["takes"]))
    budget(plan,args.res,session)
    if args.plan_only or args.dry_run:
        return
    state_file = folder/"state.json"
    state = read_json(state_file) if state_file.exists() else {}
    takes = {t["id"]:t for t in plan["takes"]}
    if args.pilot and args.pilot not in takes:
        raise ValueError("Unknown pilot take.")
    for name,take in takes.items():
        row = state.setdefault(name,{})
        identity = digest([take,plan["style"],plan["narration"],[assets[p] for p in take["assets"]]])
        if row.get("identity") != identity:
            if row.get("draft"):
                row["stale"] = True
            row.update(identity=identity,approved=False,accepted=False)
    write_json(state_file,state)

    def clip(row: dict, key: str) -> Path:
        if not row.get(key) or row.get("stale"):
            raise ValueError("Missing or outdated draft. Generate or review a correction.")
        file = folder/row[key]
        if digest(file.read_bytes()) != row[key+"_hash"]:
            raise ValueError("Clip changed since review.")
        return file

    def render(name: str, action: str, instruction: str="") -> None:
        gate(plan,folder)
        take = takes[name]
        row = state[name]
        final = action=="final"
        correction = action in ("edit","regen")
        if not args.approve_spend:
            raise ValueError("Video submission needs --approve-spend.")
        if final:
            clip(row,"draft")
            if not row.get("approved") or not args.fresh_render:
                raise ValueError("Approve the draft and explicitly allow a fresh render with --fresh-render.")
        if correction and row.get("corrections",0)>=MAX_CORRECTIONS:
            raise ValueError("One shared correction already used.")
        if action=="edit" and row.get("stale"):
            raise ValueError("Changed prompts require REGEN.")
        if action=="draft" and row.get("draft"):
            clip(row,"draft")
            return
        resolution = args.res if final else "360p"
        key = "final" if final else "draft"
        if final and row.get("final") and row.get("res")==resolution and row.get("parent")==row["draft_hash"]:
            clip(row,"final")
            return
        directory = folder/("finals" if final else "drafts")
        directory.mkdir(exist_ok=True)
        output = directory/(name+".mp4")
        files = [folder/p for p in take["assets"]]
        prompt = take["prompt"]
        previous = ""
        if action=="edit":
            clip(row,"draft")
            previous = row["draft_id"]
            prompt = "Edit the previous video. "+instruction+". Keep everything else the same."
            files = []
        elif action=="draft" and not files and args.allow_reference_upload and name!="shot_001":
            prior = state[f"shot_{int(name[-3:])-1:03}"]
            if prior.get("approved"):
                clip(prior,"draft")
                files = [Path(prior["draft_review"]["frames"][-1])]
                prompt += "\nUse the previous ending frame as a continuity reference."
        elif action=="extend":
            prior = state[f"shot_{int(name[-3:])-1:03}"]
            if not prior.get("approved") or take["seconds"]>10 or prior.get("extended"):
                raise ValueError("Extension needs an approved standalone predecessor and 3–10 seconds.")
            previous = prior["draft_id"]
            files = []
            prompt = "Extend this video. "+prompt
        elif final:
            if take["operation"]=="boundary":
                files = [Path(row["draft_review"]["frames"][i]) for i in (0,-1)]
            else:
                files = [Path(p) for p in row["draft_review"]["frames"]] + files[:3]
            prompt += "\nMatch the approved draft references including all reviewed corrections."
            if row.get("instruction"):
                prompt += "\nMaintain the approved correction: "+row["instruction"]
        if final or correction:
            if output.exists():
                saved = directory/(name+"_"+digest(output.read_bytes())[:12]+".mp4")
                if not saved.exists():
                    saved.write_bytes(output.read_bytes())
        stage = f"{action}-{name}-{resolution}"
        if final:
            stage += "-" + row["draft_hash"][:12]
        if correction:
            prior_attempts = [r for r in session.rows if r["stage"] in (f"edit-{name}-360p",f"regen-{name}-360p")]
            if prior_attempts and (prior_attempts[-1]["stage"]!=stage or prior_attempts[-1]["prompt"]!=prompt):
                raise ValueError("Correction already submitted. Resume the same request.")
        row["authorization"] = dict(plan=fingerprint,stage=stage,cap=str(args.max_usd))
        write_json(state_file,state)
        raw = directory/(name+"_extension.mp4") if action=="extend" else output
        interaction = session.call(stage,prompt,files,raw,resolution,take["seconds"],previous)
        if action=="extend":
            from zackdclose.finish import command
            command(folder,"-sseof",-take["seconds"],"-i",raw,"-c:v","libx264","-c:a","aac",output)
        entry = inspect_clip(folder,output,take,key)
        row.update({key:output.relative_to(folder).as_posix(),key+"_hash":digest(output.read_bytes()),
                    key+"_id":interaction,key+"_review":entry,"accepted":False})
        if final:
            row.update(res=resolution,parent=row["draft_hash"])
        else:
            row.update(approved=False,stale=False,extended=action=="extend")
            if correction:
                row["corrections"] = 1
                row["instruction"] = instruction
                for adjacent in (int(name[-3:])-1,int(name[-3:])+1):
                    neighbor = state.get(f"shot_{adjacent:03}")
                    if neighbor:
                        neighbor.update(approved=False,accepted=False)
        write_json(state_file,state)

    if args.review:
        parts = args.review.split(maxsplit=2)
        if len(parts)<2 or parts[1] not in takes:
            raise ValueError("Use APPROVE shot_001, EDIT shot_001 instructions, or REGEN shot_001.")
        action,name = parts[0].lower(),parts[1]
        if action=="approve":
            clip(state[name],"draft")
            state[name]["approved"] = True
        elif action=="regen" or (action=="edit" and len(parts)==3):
            render(name,action,parts[2] if len(parts)==3 else "")
        else:
            raise ValueError("Invalid review command.")
    elif args.approve_final:
        row = state[args.approve_final]
        clip(row,"final")
        if not row.get("approved") or row["parent"]!=row["draft_hash"]:
            raise ValueError("Final requires current approved draft.")
        row["accepted"] = True
    elif args.qa:
        row = state[args.qa]
        key = "final" if row.get("final") and row.get("parent")==row.get("draft_hash") else "draft"
        clip(row,key)
        refs = [folder/p for p in takes[args.qa]["assets"] if p.endswith(".png")]
        images = [Path(p) for p in row[key+"_review"]["frames"]] + refs[:3]
        session.call("qa-"+args.qa,"Compare generated start, middle, end and optional source frames. "
                     "Report visible differences in identity, framing, props and lighting. Flag uncertainty. "
                     +takes[args.qa]["prompt"],images,folder/(args.qa+"_"+key+"_qa.txt"))
    elif args.extend:
        if args.extend not in takes or args.extend=="shot_001" or state[args.extend].get("draft"):
            raise ValueError("Choose a pending take after the first.")
        render(args.extend,"extend")
    elif args.draft or args.final:
        for name in ([args.pilot] if args.pilot else takes):
            if args.final and not state[name].get("approved"):
                continue
            render(name,"final" if args.final else "draft")
    elif args.assemble:
        paths = []
        for name in takes:
            row = state[name]
            if not row.get("accepted") or not row.get("approved") or row.get("res")!=args.res:
                raise ValueError("All finals need current approval at the requested resolution.")
            paths.append(clip(row,"final"))
        assemble(folder,plan,paths,args)
    write_json(state_file,state)
    for name in takes:
        row = state[name]
        print(name,"draft approved",row.get("approved",False),"final accepted",row.get("accepted",False),
              row.get("draft_review",{}).get("sheet",""),row.get("final_review",{}).get("sheet",""))


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    name = args.run_id or args.resume
    if not name or not re.fullmatch(r"[A-Za-z0-9_-]+",name):
        cli.error("Use a simple run name.")
    if args.plan_only and args.approve_planning or args.boundary_frames and (args.anchor or args.motion or not args.ref_video):
        cli.error("Conflicting planning flags.")
    if args.plan_only and args.dry_run or (args.plan_only or args.dry_run) and any(
            [args.approve_spend,args.review,args.approve_final,args.qa,args.extend,args.draft,args.final,args.assemble]):
        cli.error("Choose planning or an execution stage.")
    if args.motion and not args.ref_video or args.pilot and not (args.draft or args.final):
        cli.error("Motion requires a reference. Pilot requires draft or final.")
    if args.ref_video and args.approve_planning and not args.allow_reference_upload:
        cli.error("Online reference direction requires --allow-reference-upload.")
    if sum(map(bool,[args.review,args.approve_final,args.qa,args.extend,args.draft,args.final,args.assemble]))>1:
        cli.error("Choose one operation at a time.")
    if args.resume and any([args.topic,args.ref_video,args.script,args.facts,args.duration,args.anchor]):
        cli.error("Edit the saved plan or use a new run for changed inputs.")
    if not args.resume and not (args.topic or args.ref_video or args.script or args.facts):
        cli.error("Supply a topic, script or reference.")
    folder = ROOT/"runs"/name
    folder.mkdir(parents=True,exist_ok=True)
    try:
        with run_lock(folder):
            process(args,folder)
    except (ValueError, OSError, KeyError, TypeError) as error:
        cli.exit(1,f"Error: {error}\n")


if __name__=="__main__":
    main()
