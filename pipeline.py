"""ZackDClose CLI. All paid work goes through omni.Session."""
from __future__ import annotations

import argparse
from decimal import Decimal as D
import os
from pathlib import Path
import re

from config import (
    DEFAULT_FX_INR_OFFLINE,
    EST_IMAGE_INPUT_TOKENS,
    EST_VIDEO_TOKENS_PER_SEC,
    INPUT_RATE_USD_PER_M,
    MAX_CORRECTIONS,
    MAX_IMAGE_REFS,
    MODEL,
    PLANNING_INR,
    RATES,
    ROOT,
    TARGET_FPS,
    cost,
    live_fx,
    money,
)
from omni import (
    PNG_SIGNATURE,
    Session,
    build_budget_report as omni_build_budget_report,
    build_image_only_request_body,
    digest,
    effective_planning_inr,
)
from zackdclose.__main__ import run_lock
from zackdclose.direction import (
    build_analysis_request_payload,
    build_local_provisional_prompts,
    direct,
    gate,
    signature as direction_signature,
)
from zackdclose.finish import assemble, inspect_clip
from zackdclose.media import probe, probe_detailed
from zackdclose.planning import (
    has_consecutive_approved_pilot,
    parse_pilot_spec,
    read_json,
    sync_take_prompts,
    write_json,
    write_take_prompts,
)
from zackdclose.timeline import build

_NO_DIALOGUE_RE = re.compile(r"\bno\s+dialogue\b", re.IGNORECASE)
_VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
_STRATEGY_CHOICES = (
    "re_tornado_informed",
    "adaptive_complexity",
    "min_seconds",
    "max_fidelity",
    "six_take_baseline",
    "eight_take",
    "individual_beat",
    "dp_default",
)


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    names = cli.add_mutually_exclusive_group(required=True)
    names.add_argument("--run-id")
    names.add_argument("--resume")
    for name in ("topic", "visual-brief", "pilot", "review", "approve-final", "qa", "extend"):
        cli.add_argument("--" + name)
    for name in ("ref-video", "script", "facts", "anchor", "cuts", "captions", "narration", "sfx-mix", "overlays"):
        cli.add_argument("--" + name, type=Path)
    cli.add_argument("--duration", type=float)
    cli.add_argument("--res", choices=("720p", "1080p"), default="720p")
    cli.add_argument("--max-usd", type=D, default=os.getenv("MAX_RUN_USD") or "0")
    cli.add_argument(
        "--max-planning-inr",
        type=D,
        default=None,
        help="Explicit opt-in override for the default INR 20 per-run planning cap.",
    )
    cli.add_argument(
        "--strategy",
        choices=_STRATEGY_CHOICES,
        default=None,
        help="Take-grouping strategy for offline image-only planning.",
    )
    for name in (
        "plan-only",
        "dry-run",
        "approve-planning",
        "approve-spend",
        "allow-reference-upload",
        "motion",
        "boundary-frames",
        "sfx-only",
        "fresh-render",
        "direct-final",
        "image-only",
        "loudnorm",
    ):
        cli.add_argument("--" + name, action="store_true")
    stage = cli.add_mutually_exclusive_group()
    for name in ("draft", "final", "assemble", "evaluate"):
        stage.add_argument("--" + name, action="store_true")
    return cli


def _effective_planning_inr(args) -> D:
    return effective_planning_inr(args)


def _allowed_asset_roots(folder: Path) -> tuple[Path, ...]:
    return (
        (folder / "refs").resolve(),
        (folder / "continuity").resolve(),
    )


def validate(plan: dict, folder: Path, image_only: bool | None = None) -> None:
    if image_only is None:
        image_only = bool(plan.get("image_only", False))
    for items in (plan["shots"], plan["takes"]):
        cursor = 0
        for item in items:
            if item["start"] != cursor or not isinstance(item["end"], int) or item["end"] <= cursor:
                raise ValueError("Timeline has a gap, overlap or invalid frame.")
            cursor = item["end"]
        if cursor != plan["frames"] or not cursor:
            raise ValueError("Timeline does not cover the edit.")
    allowed_roots = _allowed_asset_roots(folder)
    for index, take in enumerate(plan["takes"], 1):
        if take["id"] != f"shot_{index:03}" or not str(take.get("prompt") or "").strip():
            raise ValueError("Invalid take ID or prompt.")
        seconds = take["seconds"]
        if type(seconds) is not int or not 3 <= seconds <= 15:
            raise ValueError("Generation requires 3–15 whole seconds.")
        trim = take["trim_frames"]
        if type(trim) is not int or trim < 0 or take["end"] - take["start"] + trim > seconds * TARGET_FPS:
            raise ValueError("Invalid retained range.")
        files = [(folder / p).resolve() for p in take["assets"]]
        if any(
            (not any(p.is_relative_to(root) for root in allowed_roots)) or not p.is_file()
            for p in files
        ):
            raise ValueError("Missing or invalid reference asset.")
        movies = [p for p in files if p.suffix.lower() in _VIDEO_SUFFIXES]
        if image_only:
            if movies or any(p.suffix.lower() != ".png" for p in files):
                raise ValueError("Image-only mode rejects .mp4/video and non-PNG reference assets.")
            for p in files:
                with p.open("rb") as handle:
                    if handle.read(len(PNG_SIGNATURE)) != PNG_SIGNATURE:
                        raise ValueError(f"Image-only mode requires valid PNG header: {p.name}")
            if take.get("operation") == "extend":
                raise ValueError("Image-only mode does not allow video extension.")
            lines = str(take.get("lines") or "").strip()
            if lines and (
                _NO_DIALOGUE_RE.search(str(take.get("prompt") or ""))
                or _NO_DIALOGUE_RE.search(str(take.get("audio") or ""))
            ):
                raise ValueError(
                    f"Contradiction in {take['id']}: 'No dialogue' appears alongside non-empty narration."
                )
        if len(files) - len(movies) > MAX_IMAGE_REFS or len(movies) > (1 if seconds > 10 else 3):
            raise ValueError("Too many references.")
        if any(probe(p)["seconds"] > 3.001 for p in movies):
            raise ValueError("Motion reference exceeds three seconds.")
        if take["operation"] == "boundary" and (seconds > 10 or len(files) != 2 or movies):
            raise ValueError("Boundary generation needs two images and at most ten seconds.")


def _money_pair(usd: D, fx_val: D) -> dict[str, float]:
    return {
        "usd": float(usd.quantize(D("0.00001"))),
        "inr": float((usd * fx_val).quantize(D("0.01"))),
    }


def _resolve_report_fx() -> tuple[D, str, str]:
    fx_val, fx_date = live_fx()
    if fx_val > 0:
        return fx_val, fx_date or "configured", "configured_env"
    return DEFAULT_FX_INR_OFFLINE, "illustrative-offline", "illustrative_offline_default"


def build_budget_report(
    plan: dict,
    folder: Path,
    session: Session | None = None,
    res: str = "720p",
    selected_frames: dict | None = None,
    pilot_plan: dict | None = None,
    planning_cap_inr: D | None = None,
) -> dict:
    """Compute a deterministic, Decimal-reconciled budget report via omni.build_budget_report."""
    fx_val, fx_date, fx_source = _resolve_report_fx()
    takes = plan.get("takes") or []
    analysis_img_count = (
        len(selected_frames.get("analysis_images") or [])
        if isinstance(selected_frames, dict)
        else None
    )
    pilot_ids: list[str] = []
    if isinstance(pilot_plan, dict):
        selected_pair = pilot_plan.get("selected_pair") or pilot_plan.get("pilot_take_ids") or []
        if isinstance(selected_pair, list):
            pilot_ids = [str(x) for x in selected_pair]
    if not pilot_ids and takes:
        pilot_ids = [t["id"] for t in takes[: min(2, len(takes))]]

    report = omni_build_budget_report(
        plan,
        fx=fx_val,
        fx_date=fx_date,
        planning_cap_inr=planning_cap_inr,
        analysis_image_count=analysis_img_count,
        pilot_take_ids=pilot_ids or None,
    )
    report["run_id"] = folder.name
    report["image_only"] = bool(plan.get("image_only", False))
    report["fx_source"] = fx_source
    report["requested_res"] = res

    # Workflow F comparison: 2-take 360p pilot + direct 720p final for all takes vs full two-pass
    draft_est = D(report["draft_360p"]["estimated_usd_exact"])
    final720_est = D(report["final_720p"]["estimated_usd_exact"])
    pilot_draft_est = D(str((report.get("pilot_budget") or {}).get("draft_360p_estimated", {}).get("usd", 0)))
    direct_after_pilot_est = pilot_draft_est + final720_est
    savings_est = max(D(0), (draft_est + final720_est) - direct_after_pilot_est)
    report["workflow_f_pilot_plus_direct_720p"] = {
        "pilot_take_ids": pilot_ids,
        "estimated": _money_pair(direct_after_pilot_est, fx_val),
        "savings_vs_full_two_pass_estimated": _money_pair(savings_est, fx_val),
    }

    committed_usd = session.committed() if session is not None else D(0)
    planning_spent_inr = session.planning_spend() if session is not None else D(0)
    report["ledger"] = {
        "committed_usd": float(committed_usd.quantize(D("0.00001"))),
        "planning_spent_inr": float(planning_spent_inr.quantize(D("0.01"))),
    }
    return report


def build_request_manifest(
    plan: dict,
    folder: Path,
    res: str = "720p",
    prompt_hashes: dict[str, str] | None = None,
) -> dict:
    """Build request_manifest.json with validated image-only bodies when image_only=True."""
    assets = {p: digest((folder / p).read_bytes()) for t in plan["takes"] for p in t["assets"]}
    fingerprint = digest([plan, assets])
    image_only = bool(plan.get("image_only", False))
    manifest: dict = {
        "mode": "image_only_offline_validated" if image_only else "standard_manifest",
        "image_only": image_only,
        "model": MODEL,
        "plan_hash": fingerprint,
        "prompt_hashes": prompt_hashes or {},
        "assets": assets,
        "takes": plan["takes"],
    }
    if image_only:
        requests = []
        for take in plan["takes"]:
            img_paths = [folder / p for p in take["assets"]]
            op = str(take.get("operation") or "reference_images")
            body = build_image_only_request_body(
                prompt=take["prompt"],
                image_paths=img_paths,
                duration_s=int(take["seconds"]),
                resolution=res,
                aspect_ratio="9:16",
                operation=op,
            )
            requests.append({
                "take_id": take["id"],
                "id": take["id"],
                "operation": op,
                "conditioning_method": take.get("conditioning_method", op),
                "duration_s": int(take["seconds"]),
                "resolution": res,
                "assets": list(take["assets"]),
                "asset_roles": take.get("asset_roles", []),
                "body": body,
            })
        manifest["zero_mp4_verified"] = True
        manifest["requests"] = requests
    return manifest


def budget(plan: dict, res: str, session: Session) -> None:
    total = 0
    for take in plan["takes"]:
        seconds = take["seconds"]
        total += seconds
        print(
            take["id"],
            "kept",
            round((take["end"] - take["start"]) / TARGET_FPS, 3),
            "requested",
            seconds,
            "draft",
            money(cost(0, 0, seconds * RATES["360p"])),
            "final",
            money(cost(0, 0, seconds * RATES[res])),
        )
        print(take["prompt"])
    print("Extra seconds per pass", round(total - plan["frames"] / TARGET_FPS, 3), "from whole seconds and minimum lengths")
    draft = cost(0, 0, total * RATES["360p"])
    final = cost(0, 0, total * RATES[res])
    inputs = sum(
        len(t["prompt"].encode())
        + sum(EST_VIDEO_TOKENS_PER_SEC * 3 if p.endswith(".mp4") else EST_IMAGE_INPUT_TOKENS for p in t["assets"])
        for t in plan["takes"]
    )
    for label, value in (
        ("Draft", draft),
        ("Fresh final", final),
        ("One draft correction each", draft),
        ("Two-pass input allowance", cost(inputs * 2, 0, 0)),
        ("Committed", session.committed()),
        ("Remaining", session.args.max_usd - session.committed()),
    ):
        print(label, money(value))
    for stage, tokens in (("Planning", 3), ("Optional QA", len(plan["takes"]))):
        print(
            stage,
            "illustrative estimate at 1000 text output tokens and 6 images per call",
            money(cost(6 * EST_IMAGE_INPUT_TOKENS * tokens, 1000 * tokens, 0)),
        )
    print(
        "Fresh video reserve: estimated inputs and output plus 25%. History or uncapped QA reserve:",
        money(cost(131072, 0, 260640)),
    )
    print("Output only, both clean passes", money(draft + final))


def _fallback_pilot_plan(plan: dict, fx_val: D) -> dict:
    takes = plan.get("takes") or []
    selected = [t["id"] for t in takes[: min(2, len(takes))]]
    pilot_s = sum(int(t["seconds"]) for t in takes[: len(selected)])
    draft_usd = cost(0, 0, pilot_s * RATES["360p"])
    final_usd = cost(0, 0, pilot_s * RATES["720p"])
    return {
        "selected_pair": selected,
        "cli_pilot_arg": ",".join(selected),
        "pilot_seconds": pilot_s,
        "draft_360p": _money_pair(draft_usd, fx_val),
        "final_720p": _money_pair(final_usd, fx_val),
        "acceptance_criteria": [
            "Zero visual identity drift or anatomy/prop warping across consecutive takes.",
            "Join continuity matches screen direction, lighting, and environment horizon.",
            "Narration clarity and pacing fit retained duration without bleed into trimmed tail.",
            "Zero unintended burned-in text, captions, HUD graphics, or watermarks.",
        ],
        "human_approval_required": True,
    }


def _fallback_conditioning_strategy(plan: dict) -> dict:
    per_take = []
    for take in plan.get("takes") or []:
        op = str(take.get("operation") or "reference_images")
        method = str(take.get("conditioning_method") or ("boundary" if op == "boundary" else "multi_image_ref"))
        assets = list(take.get("assets") or [])
        roles = take.get("asset_roles") or [
            {"index": i + 1, "path": p, "role": f"reference_plate_{i + 1}"}
            for i, p in enumerate(assets)
        ]
        per_take.append({
            "take_id": take["id"],
            "operation": op,
            "conditioning_method": method,
            "duration_s": int(take["seconds"]),
            "asset_count": len(assets),
            "assets": assets,
            "asset_roles": roles,
            "contains_video": False,
        })
    return {
        "image_only": True,
        "zero_video_references": True,
        "zero_previous_interaction_id": True,
        "takes": per_take,
    }


def _fallback_evaluation_plan(plan: dict, pilot_plan: dict | None = None) -> dict:
    return {
        "model": MODEL,
        "image_only": bool(plan.get("image_only", False)),
        "source": plan.get("source"),
        "take_count": len(plan.get("takes") or []),
        "pilot_take_ids": (pilot_plan or {}).get("selected_pair", []),
        "dimensions": [
            "temporal_alignment",
            "composition_ssim_edge",
            "subject_centroid_tracking",
            "optical_flow_camera_motion",
            "motion_energy_and_late_collapse",
            "lighting_exposure_stability",
            "color_distribution_hsv_lab",
            "cut_timing_and_hallucinated_cuts",
            "audio_narration_loudnorm_sync",
            "caption_safe_zone_alignment",
        ],
        "blocking_severity": "Critical",
        "human_approval_required": True,
    }


def emit_offline_image_only_artifacts(args, folder: Path, plan: dict, session: Session) -> dict:
    """Orchestrate full Workflow A offline artifacts across vision, timeline, direction, overlays, evaluation."""
    source_raw = plan.get("source")
    source = Path(source_raw) if source_raw else None
    fx_val, _, _ = _resolve_report_fx()
    artifacts: dict = {}

    if source and source.is_file():
        probe_data = probe_detailed(source)
        write_json(folder / "source_probe.json", probe_data)
        artifacts["source_probe"] = probe_data

    frame_analysis = None
    selected_frames = None
    if source and source.is_file():
        from zackdclose import vision

        fa_path = folder / "frame_analysis.json"
        if fa_path.is_file():
            frame_analysis = read_json(fa_path)
        else:
            frame_analysis = vision.analyze_video_frames(source)
            write_json(fa_path, frame_analysis)
        artifacts["frame_analysis"] = frame_analysis

        sampling = vision.compare_sampling_strategies(
            frame_analysis,
            token_per_image=EST_IMAGE_INPUT_TOKENS,
            input_rate_per_m=float(INPUT_RATE_USD_PER_M),
            fx_inr=float(fx_val),
        )
        beats = frame_analysis.get("action_beats") or []
        sf_path = folder / "selected_frames.json"
        if sf_path.is_file():
            selected_frames = read_json(sf_path)
            if "sampling_comparison" not in selected_frames:
                selected_frames["sampling_comparison"] = sampling
                selected_frames["zero_video_references"] = True
                write_json(sf_path, selected_frames)
        else:
            selected_frames = vision.select_frame_sets(source, frame_analysis, beats, folder)
            selected_frames["sampling_comparison"] = sampling
            selected_frames["zero_video_references"] = True
            write_json(sf_path, selected_frames)
        artifacts["selected_frames"] = selected_frames

        sheets_dir = folder / "contact_sheets"
        sheets_dir.mkdir(parents=True, exist_ok=True)
        for set_key, sheet_name in (
            ("analysis_images", "analysis_sheet.png"),
            ("generation_ref_images", "refs_sheet.png"),
            ("continuity_images", "continuity_sheet.png"),
            ("qa_images", "qa_sheet.png"),
        ):
            items = selected_frames.get(set_key) or []
            if items and not (sheets_dir / sheet_name).is_file():
                vision.build_contact_sheet(items, sheets_dir / sheet_name, cols=3, tile_width=240)

    # Timeline strategy comparison, conditioning strategy, pilot selection
    from zackdclose import timeline as tl_mod

    source_edit = {
        "source": plan.get("source"),
        "fps": plan.get("fps", TARGET_FPS),
        "edit_total_frames": plan["frames"],
        "edit_duration_s": round(plan["frames"] / float(plan.get("fps", TARGET_FPS)), 4),
        "shots": plan["shots"],
        "detected_hard_cuts_cv": (frame_analysis or {}).get("hard_cuts", []),
        "cv_action_beats": (frame_analysis or {}).get("action_beats", []),
    }
    write_json(folder / "source_edit.json", source_edit)

    compare_fn = getattr(tl_mod, "compare_generation_strategies", None)
    if callable(compare_fn):
        comparison = compare_fn(plan["shots"], plan["frames"], fps=int(plan.get("fps", TARGET_FPS)), fx_inr=float(fx_val))
    else:
        comparison = tl_mod.compare_take_strategies(
            plan["shots"], plan["frames"], fps=int(plan.get("fps", TARGET_FPS)), fx_inr=float(fx_val)
        )
    chosen_strategy = getattr(args, "strategy", None) or comparison.get("recommended", "adaptive_complexity")
    generation_plan = {
        "chosen_strategy": chosen_strategy,
        "image_only": True,
        "motion_clips_used": 0,
        "comparison": comparison,
        "takes": [
            {
                "id": t["id"],
                "start": t["start"],
                "end": t["end"],
                "seconds": t["seconds"],
                "trim_frames": t["trim_frames"],
                "operation": t["operation"],
                "asset_count": len(t["assets"]),
            }
            for t in plan["takes"]
        ],
    }
    write_json(folder / "generation_plan.json", generation_plan)

    # Motion analysis artifact (local CV + prepared offline Omni analysis payloads)
    motion_takes: dict[str, dict] = {}
    analysis_payloads: dict[str, dict] = {}
    analysis_imgs = (selected_frames or {}).get("analysis_images") or []
    fps_val = float(plan.get("fps", TARGET_FPS))
    all_frames = (frame_analysis or {}).get("frames") or []
    src_fps = float((frame_analysis or {}).get("fps") or fps_val)
    all_beats = (frame_analysis or {}).get("action_beats") or []
    for take in plan["takes"]:
        tid = take["id"]
        t0 = take["start"] / fps_val
        t1 = take["end"] / fps_val
        span_frames = [f for f in all_frames if t0 <= float(f.get("timestamp", -1)) < t1]
        non_cut_frames = [f for f in span_frames if not f.get("is_cut_frame")] or span_frames
        overlap_beats = [
            b for b in all_beats
            if float(b.get("start_time", 0.0)) < t1 and float(b.get("end_time", 0.0)) > t0
        ]
        if non_cut_frames:
            n_f = len(non_cut_frames)
            take_motion = {
                "source": "measured_locally",
                "start_frame_edit": take["start"],
                "end_frame_edit": take["end"],
                "start_time_s": round(t0, 4),
                "end_time_s": round(t1, 4),
                "flow_dx": round(sum(float(f.get("flow_dx", 0.0)) for f in non_cut_frames) / n_f, 4),
                "flow_dy": round(sum(float(f.get("flow_dy", 0.0)) for f in non_cut_frames) / n_f, 4),
                "flow_div": round(sum(float(f.get("flow_div", 0.0)) for f in non_cut_frames) / n_f, 4),
                "flow_speed": round(sum(float(f.get("flow_speed", 0.0)) for f in non_cut_frames) / n_f, 4),
                "flow_accel": round(sum(float(f.get("flow_accel", 0.0)) for f in non_cut_frames) / n_f, 4),
                "frame_samples": n_f,
            }
            for norm_key in (
                "camera_pan_px_s",
                "camera_tilt_up_px_s",
                "camera_zoom_pct_s",
                "bg_motion_speed_px_s",
                "residual_fg_speed_px_s",
            ):
                if any(norm_key in f for f in non_cut_frames):
                    take_motion[norm_key] = round(
                        sum(float(f.get(norm_key, 0.0)) for f in non_cut_frames) / n_f, 4
                    )
            if overlap_beats:
                take_motion["camera_summaries"] = [
                    b["camera_summary"] for b in overlap_beats if b.get("camera_summary")
                ]
                half_segs = [
                    seg for b in overlap_beats for seg in (b.get("half_second_segments") or [])
                ]
                if half_segs:
                    take_motion["half_second_segments"] = half_segs
            motion_takes[tid] = take_motion
        else:
            motion_takes[tid] = {
                "source": "measured_locally",
                "start_frame_edit": take["start"],
                "end_frame_edit": take["end"],
                "start_time_s": round(t0, 4),
                "end_time_s": round(t1, 4),
            }
        take_imgs = [img for img in analysis_imgs if t0 - 0.1 <= float(img.get("timestamp", -1)) <= t1 + 0.1][:MAX_IMAGE_REFS]
        if not take_imgs:
            take_imgs = [{"path": p, "source_frame": None, "timestamp": round(t0, 3), "reason": "take_ref"} for p in take["assets"][:MAX_IMAGE_REFS]]
        analysis_payloads[tid] = build_analysis_request_payload(tid, take_imgs, local_motion=motion_takes[tid])

    motion_analysis = {
        "source": "measured_locally",
        "omni_multimodal_status": "omni_multimodal_not_executed",
        "disclaimer": "Local optical-flow numbers are 2D screen-motion estimates, not 3D camera coordinates.",
        "source_fps": src_fps,
        "takes": motion_takes,
        "prepared_omni_analysis_payloads": analysis_payloads,
    }
    write_json(folder / "motion_analysis.json", motion_analysis)

    # Conditioning strategy
    cond_fn = getattr(tl_mod, "select_conditioning_strategy", None)
    apply_cond_fn = getattr(tl_mod, "apply_conditioning_to_plan", None)
    if callable(cond_fn):
        conditioning_strategy = cond_fn(
            plan["takes"],
            plan["shots"],
            continuity_anchors=(selected_frames or {}).get("continuity_images"),
            motion_analysis=motion_analysis,
            fps=int(plan.get("fps", TARGET_FPS)),
            folder=folder,
        )
        if callable(apply_cond_fn):
            apply_cond_fn(plan, conditioning_strategy)
    else:
        conditioning_strategy = _fallback_conditioning_strategy(plan)
    write_json(folder / "conditioning_strategy.json", conditioning_strategy)

    # Narration, caption, and overlay plans (computed before direction so narrator spec & overlay exclusions feed into Stage B/D)
    from zackdclose import overlays as ov_mod

    review_dir = folder / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir = folder / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    narr_fn = getattr(ov_mod, "build_narration_plan", None)
    if callable(narr_fn):
        narration_plan = narr_fn(plan, folder=folder)
    else:
        timing = ov_mod.check_narration_timing(plan["takes"])
        narration_plan = {
            "take_count": len(plan["takes"]),
            "timing_report": timing,
            "warnings": [row for row in timing if not row["ok"]],
        }
    write_json(folder / "narration_plan.json", narration_plan)

    cap_fn = getattr(ov_mod, "build_caption_plan", None)
    if callable(cap_fn):
        caption_plan = cap_fn(plan, folder=folder, fps=int(plan.get("fps", TARGET_FPS)))
        write_json(folder / "caption_plan.json", caption_plan)
    else:
        caption_plan = ov_mod.generate_timed_captions(
            plan["takes"],
            review_dir / "captions.srt",
            out_ass=review_dir / "captions.ass",
            words_per_cue=3,
            fps=int(plan.get("fps", TARGET_FPS)),
        )
        caption_plan["timing_method"] = "estimated_word_proportional"
        write_json(folder / "caption_plan.json", caption_plan)

    ov_fn = getattr(ov_mod, "build_overlay_plan", None) or getattr(ov_mod, "build_sniper_overlay_plan", None)
    if callable(ov_fn):
        overlay_plan = ov_fn(plan, folder=folder, render_assets=True)
    else:
        overlay_plan = {
            "source": "local_deterministic_pillow",
            "ai_rendered_overlays_allowed": False,
            "prompt_exclusions": [
                "No burned-in captions, subtitles, HUD numbers, arrows, reticles, or watermarks.",
            ],
            "overlays": [],
        }
    write_json(folder / "overlay_plan.json", overlay_plan)

    # 5-stage offline direction pipeline (continuity.json, 17-element prompts, Stage E verification)
    from zackdclose import direction as dir_mod

    offline_dir_fn = getattr(dir_mod, "run_offline_direction_pipeline", None)
    if callable(offline_dir_fn) and plan.get("provisional", True):
        dir_result = offline_dir_fn(
            plan,
            folder,
            motion_analysis=motion_analysis,
            selected_frames=selected_frames,
            conditioning_strategy=conditioning_strategy,
            narration_plan=narration_plan,
            overlay_plan=overlay_plan,
            write_files=True,
        )
        continuity = dir_result.get("continuity") or {}
        if not (folder / "continuity.json").is_file():
            write_json(folder / "continuity.json", continuity)
    else:
        stage_b_fn = getattr(dir_mod, "stage_b_global_continuity", None)
        if callable(stage_b_fn):
            continuity = stage_b_fn(
                plan,
                conditioning_strategy=conditioning_strategy,
                overlay_plan=overlay_plan,
            )
        else:
            continuity = {
                "source": "offline_provisional",
                "locks": plan.get("locks") or {
                    "clean_plate_policy": "Zero AI-rendered text, captions, HUD numbers, arrows, reticles, or watermarks.",
                },
                "anchor_mapping": {
                    t["id"]: {
                        "reference_pngs": list(t["assets"]),
                        "ref_count": len(t["assets"]),
                        "contains_video": False,
                        "incoming": t.get("incoming", ""),
                        "outgoing": t.get("outgoing", ""),
                    }
                    for t in plan["takes"]
                },
            }
        write_json(folder / "continuity.json", continuity)
        if plan.get("provisional", True):
            provisional_prompts = build_local_provisional_prompts(plan, motion_analysis)
            by_id = {item["take_id"]: item for item in provisional_prompts}
            for take in plan["takes"]:
                item = by_id.get(take["id"])
                if item and item.get("prompt"):
                    take["prompt"] = item["prompt"]
    if isinstance(continuity, dict) and continuity.get("locks") and not plan.get("continuity"):
        plan["continuity"] = continuity
    write_take_prompts(plan, folder)

    # Pilot plan
    pilot_fn = getattr(tl_mod, "select_consecutive_pilot", None)
    if callable(pilot_fn):
        pilot_plan = pilot_fn(
            plan["takes"],
            plan["shots"],
            conditioning_strategy=conditioning_strategy,
            motion_analysis=motion_analysis,
            fx_inr=float(fx_val),
            fps=int(plan.get("fps", TARGET_FPS)),
        )
    else:
        pilot_plan = _fallback_pilot_plan(plan, fx_val)
    write_json(folder / "pilot_plan.json", pilot_plan)

    # Evaluation plan
    try:
        from zackdclose import evaluation as eval_mod

        eval_plan_fn = getattr(eval_mod, "build_evaluation_plan", None)
        if callable(eval_plan_fn):
            evaluation_plan = eval_plan_fn(
                plan,
                source_edit=source_edit,
                conditioning_strategy=conditioning_strategy,
                motion_analysis=motion_analysis,
                caption_plan=caption_plan,
                overlay_plan=overlay_plan,
                pilot_plan=pilot_plan,
            )
        else:
            evaluation_plan = _fallback_evaluation_plan(plan, pilot_plan)
    except ImportError:
        evaluation_plan = _fallback_evaluation_plan(plan, pilot_plan)
    write_json(folder / "evaluation_plan.json", evaluation_plan)

    # Budget report
    budget_report = build_budget_report(
        plan,
        folder,
        session=session,
        res=args.res,
        selected_frames=selected_frames,
        pilot_plan=pilot_plan,
        planning_cap_inr=_effective_planning_inr(args),
    )
    write_json(folder / "budget_report.json", budget_report)

    checklist_lines = [
        f"# Offline Readiness Checklist - {folder.name}",
        "",
        "- [x] **Zero API calls / zero uploads / zero spend** performed during offline Workflow A.",
        f"- [x] **Image-only assets enforced**: `{budget_report['timeline_summary']['video_ref_clips']}` `.mp4` refs, "
        f"`{budget_report['timeline_summary']['gen_ref_image_count']}` PNG refs across `{len(plan['takes'])}` takes.",
        f"- [x] **Editable prompt files synced**: `prompts/shot_001.txt`..`prompts/shot_{len(plan['takes']):03d}.txt`.",
        f"- [x] **Recommended 2-take pilot**: `{pilot_plan.get('cli_pilot_arg', '')}`.",
        "- [x] **Deterministic local overlays & captions prepared**: `overlay_plan.json`, `caption_plan.json`, `narration_plan.json`.",
        "- [ ] **Pending explicit user authorization (live paid steps)**: Workflow B planning (`--approve-planning`), "
        "Workflow C pilot (`--draft --pilot ...`), Workflow D/E/F generation, and Workflow G final export.",
    ]
    if (budget_report.get("planning") or {}).get("warning"):
        checklist_lines.append(f"- [!] **Planning cap notice**: {budget_report['planning']['warning']}")
    (review_dir / "offline_readiness_checklist.md").write_text("\n".join(checklist_lines) + "\n", encoding="utf-8")

    artifacts.update({
        "source_edit": source_edit,
        "generation_plan": generation_plan,
        "conditioning_strategy": conditioning_strategy,
        "motion_analysis": motion_analysis,
        "continuity": continuity,
        "narration_plan": narration_plan,
        "caption_plan": caption_plan,
        "overlay_plan": overlay_plan,
        "pilot_plan": pilot_plan,
        "evaluation_plan": evaluation_plan,
        "budget_report": budget_report,
    })
    return artifacts


def select_final_assets(folder: Path, take: dict, row: dict, image_only: bool = False, direct_final: bool = False) -> tuple[list[Path], str]:
    """Select reference PNGs for final render without degrading boundary refs or scrambling bindings."""
    orig_files = [folder / p for p in take["assets"]]
    if image_only:
        orig_files = [p for p in orig_files if p.suffix.lower() == ".png"]
    op = take.get("operation", "")
    if op == "boundary":
        # Never replace crisp original first/last source PNGs with lower-res 360p draft frames.
        return orig_files[:2], ""
    if direct_final:
        return orig_files[:MAX_IMAGE_REFS], ""

    draft_frames = [Path(p) for p in (row.get("draft_review") or {}).get("frames", [])]
    if image_only:
        draft_frames = [p for p in draft_frames if p.suffix.lower() == ".png"]

    kept_orig = orig_files[:MAX_IMAGE_REFS]
    remaining = MAX_IMAGE_REFS - len(kept_orig)
    appended: list[Path] = []
    if remaining > 0 and draft_frames:
        if remaining >= len(draft_frames):
            appended = draft_frames
        elif remaining == 2 and len(draft_frames) >= 2:
            appended = [draft_frames[0], draft_frames[-1]]
        else:
            appended = [draft_frames[len(draft_frames) // 2]]
    files = kept_orig + appended

    note_parts = ["\nMatch the approved draft composition and all reviewed corrections."]
    if appended:
        start_idx = len(kept_orig) + 1
        end_idx = len(files)
        idx_label = f"Image {start_idx}" if start_idx == end_idx else f"Images {start_idx}-{end_idx}"
        note_parts.append(
            f"{idx_label} show approved 360p draft framing; preserve crisp identity from the earlier reference images."
        )
    if row.get("instruction"):
        note_parts.append("Maintain the approved correction: " + str(row["instruction"]))
    return files, "\n".join(note_parts)


def run_post_assembly_evaluation(folder: Path, plan: dict, args) -> dict | None:
    """Run multi-metric reference evaluation (Workflow G) when source footage and final clip exist."""
    source_raw = plan.get("source")
    final_video = folder / "final_short.mp4"
    if not source_raw or not Path(source_raw).is_file() or not final_video.is_file():
        return None
    try:
        from zackdclose import evaluation as eval_mod
    except ImportError:
        return None

    eval_take_fn = getattr(eval_mod, "evaluate_take", None)
    if not callable(eval_take_fn):
        return None
    fps = float(plan.get("fps") or TARGET_FPS)
    full_take = {
        "id": "final_short",
        "start": 0,
        "end": int(plan["frames"]),
        "seconds": round(plan["frames"] / fps, 3),
        "lines": plan.get("narration", ""),
    }
    report = eval_take_fn(
        Path(source_raw),
        final_video,
        full_take,
        ref_start_s=0.0,
        ref_end_s=float((plan.get("source_info") or {}).get("seconds") or (plan["frames"] / fps)),
        out_dir=folder / "review",
    )
    write_json(folder / "evaluation_report.json", report)
    return report


def _needs_planning_direction(plan: dict, folder: Path) -> bool:
    if plan.get("provisional", True):
        return True
    receipt = folder / "quality.json"
    if not receipt.is_file():
        return True
    try:
        record = read_json(receipt)
        return record.get("signature") != direction_signature(plan, folder)
    except (OSError, ValueError, KeyError):
        return True


def plan_run(args, session: Session) -> dict:
    folder = session.folder
    if args.approve_planning and args.topic and not args.script:
        request = (
            "Return only JSON with string fields narration and style. Write a 3D explainer with a "
            "two-second hook, demonstration and payoff, about 2.4 spoken words per second. "
            "Use blank lines at motivated cuts. Describe recurring objects, voice and lighting. "
            f"Topic {args.topic}. Seconds {args.duration or (probe(args.ref_video)['seconds'] if args.ref_video else 30)}."
        )
        if args.facts:
            request += args.facts.read_text(encoding="utf-8-sig")
        script = folder / "author.json"
        session.call("author", request, [], script)
        authored = read_json(script)
    else:
        authored = None
    plan = build(args, folder, authored)
    if plan.get("image_only", False) or getattr(args, "image_only", False):
        plan["image_only"] = True
        args.image_only = True
        if args.motion or args.extend:
            raise ValueError("Image-only plan cannot be combined with --motion or --extend.")
        if args.ref_video:
            emit_offline_image_only_artifacts(args, folder, plan, session)
        else:
            write_take_prompts(plan, folder)
    else:
        write_take_prompts(plan, folder)
    validate(plan, folder, image_only=bool(getattr(args, "image_only", False) or plan.get("image_only", False)))
    (folder / "narration.txt").write_bytes(plan["narration"].encode())
    write_json(folder / "plan.json", plan)
    return plan


def process(args, folder: Path) -> None:
    session = Session(folder, args)
    path = folder / "plan.json"
    if args.resume:
        plan = read_json(path)
    else:
        if path.exists():
            raise ValueError("Run exists. Use --resume.")
        plan = plan_run(args, session)

    # Synchronize editable prompts/shot_XXX.txt <-> plan.json (invalidates approvals on edits)
    sync_info = sync_take_prompts(plan, folder)
    if sync_info["changed_from_files"]:
        write_json(path, plan)

    image_only = bool(getattr(args, "image_only", False) or plan.get("image_only", False))
    if plan.get("image_only", False):
        args.image_only = True
    if image_only and (args.motion or args.extend):
        raise ValueError("Image-only plan cannot be combined with --motion or --extend.")
    validate(plan, folder, image_only=image_only)

    if args.approve_planning and not args.qa and _needs_planning_direction(plan, folder):
        direct(plan, session)
        write_json(path, plan)
        sync_info["prompt_hashes"] = write_take_prompts(plan, folder)

    effective_cap = _effective_planning_inr(args)
    print("Planning INR", session.planning_spend(), "of", effective_cap)

    manifest = build_request_manifest(plan, folder, res=args.res, prompt_hashes=sync_info["prompt_hashes"])
    fingerprint = manifest["plan_hash"]
    assets = manifest["assets"]
    write_json(folder / "request_manifest.json", manifest)

    if image_only or args.plan_only or args.dry_run:
        pilot_path = folder / "pilot_plan.json"
        sel_path = folder / "selected_frames.json"
        budget_report = build_budget_report(
            plan,
            folder,
            session=session,
            res=args.res,
            selected_frames=read_json(sel_path) if sel_path.is_file() else None,
            pilot_plan=read_json(pilot_path) if pilot_path.is_file() else None,
            planning_cap_inr=effective_cap,
        )
        write_json(folder / "budget_report.json", budget_report)
        planning_warning = (budget_report.get("planning") or {}).get("warning")
        if planning_warning:
            print("WARNING:", planning_warning)

    budget(plan, args.res, session)
    if args.plan_only or args.dry_run:
        return

    if getattr(args, "evaluate", False):
        report = run_post_assembly_evaluation(folder, plan, args)
        if report is None:
            raise ValueError("Evaluation requires a saved reference source and final_short.mp4.")
        print("Evaluation saved to", folder / "evaluation_report.json")
        return

    state_file = folder / "state.json"
    state = read_json(state_file) if state_file.exists() else {}
    takes = {t["id"]: t for t in plan["takes"]}
    ordered_ids = [t["id"] for t in plan["takes"]]

    pilot_ids: list[str] | None = None
    if args.pilot:
        pilot_ids = parse_pilot_spec(args.pilot, ordered_ids)

    for name, take in takes.items():
        row = state.setdefault(name, {})
        identity = digest([take, plan["style"], plan["narration"], [assets[p] for p in take["assets"]]])
        if row.get("identity") != identity:
            if row.get("draft") or row.get("final"):
                row["stale"] = True
            row.update(identity=identity, approved=False, accepted=False)
    write_json(state_file, state)

    def clip(row: dict, key: str) -> Path:
        if not row.get(key) or row.get("stale"):
            raise ValueError("Missing or outdated draft. Generate or review a correction.")
        file = folder / row[key]
        if not file.is_file() or digest(file.read_bytes()) != row[key + "_hash"]:
            raise ValueError("Clip changed since review.")
        return file

    def verify_direct_final_gate() -> list[str]:
        if not args.fresh_render or not args.approve_spend:
            raise ValueError("Direct 720p (--direct-final) requires --fresh-render and --approve-spend.")
        pilot_approved = has_consecutive_approved_pilot(plan["takes"], state, min_consecutive=2)
        if len(pilot_approved) < 2:
            raise ValueError(
                "Direct final (--direct-final) requires at least 2 consecutive approved pilot takes first."
            )
        for pid in pilot_approved:
            prow = state[pid]
            if prow.get("approved") and prow.get("draft"):
                clip(prow, "draft")
            else:
                clip(prow, "final")
        return pilot_approved

    def render(name: str, action: str, instruction: str = "", direct_final: bool = False) -> None:
        gate(plan, folder)
        take = takes[name]
        row = state[name]
        final = action == "final"
        correction = action in ("edit", "regen")
        if not args.approve_spend:
            raise ValueError("Video submission needs --approve-spend.")
        if action == "edit" and image_only:
            raise ValueError(
                f"Image-only mode forbids EDIT (uses previous_interaction_id). "
                f"Edit prompts/{name}.txt and run --review \"REGEN {name}\" instead."
            )
        if final:
            if not args.fresh_render:
                raise ValueError("Approve the draft and explicitly allow a fresh render with --fresh-render.")
            if direct_final and not row.get("draft"):
                verify_direct_final_gate()
            else:
                clip(row, "draft")
                if not row.get("approved"):
                    raise ValueError("Approve the draft and explicitly allow a fresh render with --fresh-render.")
        if correction and row.get("corrections", 0) >= MAX_CORRECTIONS:
            raise ValueError("One shared correction already used.")
        if action == "edit" and row.get("stale"):
            raise ValueError("Changed prompts require REGEN.")
        if action == "draft" and row.get("draft"):
            clip(row, "draft")
            return
        resolution = args.res if final else "360p"
        key = "final" if final else "draft"
        expected_parent = "direct-after-pilot" if (final and direct_final and not row.get("draft")) else row.get("draft_hash")
        if final and row.get("final") and row.get("res") == resolution and row.get("parent") == expected_parent and not row.get("stale"):
            clip(row, "final")
            return
        directory = folder / ("finals" if final else "drafts")
        directory.mkdir(exist_ok=True)
        output = directory / (name + ".mp4")
        files = [folder / p for p in take["assets"]]
        prompt = take["prompt"]
        previous = ""
        is_direct_mode = bool(final and direct_final and not row.get("draft"))
        if action == "edit":
            clip(row, "draft")
            previous = row["draft_id"]
            prompt = "Edit the previous video. " + instruction + ". Keep everything else the same."
            files = []
        elif action == "draft" and not files and args.allow_reference_upload and name != "shot_001":
            prior = state[f"shot_{int(name[-3:]) - 1:03}"]
            if prior.get("approved"):
                clip(prior, "draft")
                files = [Path(prior["draft_review"]["frames"][-1])]
                prompt += "\nUse the previous ending frame as a continuity reference."
        elif action == "extend":
            prior = state[f"shot_{int(name[-3:]) - 1:03}"]
            if not prior.get("approved") or take["seconds"] > 10 or prior.get("extended"):
                raise ValueError("Extension needs an approved standalone predecessor and 3–10 seconds.")
            previous = prior["draft_id"]
            files = []
            prompt = "Extend this video. " + prompt
        elif final:
            files, note = select_final_assets(
                folder, take, row, image_only=image_only, direct_final=is_direct_mode
            )
            if note:
                prompt += note
        if final or correction:
            if output.exists():
                saved = directory / (name + "_" + digest(output.read_bytes())[:12] + ".mp4")
                if not saved.exists():
                    saved.write_bytes(output.read_bytes())
        stage = f"{'direct-final' if is_direct_mode else action}-{name}-{resolution}"
        if final and not is_direct_mode:
            stage += "-" + row["draft_hash"][:12]
        if correction:
            prior_attempts = [
                r for r in session.rows
                if r["stage"] in (f"edit-{name}-360p", f"regen-{name}-360p")
                and not (r.get("rejected") and not r.get("id"))
            ]
            if prior_attempts and (prior_attempts[-1]["stage"] != stage or prior_attempts[-1]["prompt"] != prompt):
                raise ValueError("Correction already submitted. Resume the same request.")
        row["authorization"] = dict(plan=fingerprint, stage=stage, cap=str(args.max_usd), direct_final=is_direct_mode)
        write_json(state_file, state)
        raw = directory / (name + "_extension.mp4") if action == "extend" else output
        args._current_operation = take.get("operation", "")
        try:
            interaction = session.call(stage, prompt, files, raw, resolution, take["seconds"], previous)
        finally:
            args._current_operation = ""
        if action == "extend":
            from zackdclose.finish import command

            command(folder, "-sseof", -take["seconds"], "-i", raw, "-c:v", "libx264", "-c:a", "aac", output)
        entry = inspect_clip(folder, output, take, key)
        row.update({
            key: output.relative_to(folder).as_posix(),
            key + "_hash": digest(output.read_bytes()),
            key + "_id": interaction,
            key + "_review": entry,
            "accepted": False,
        })
        if final:
            row.update(
                res=resolution,
                parent="direct-after-pilot" if is_direct_mode else row["draft_hash"],
                direct_final=is_direct_mode,
                stale=False,
            )
        else:
            row.update(approved=False, stale=False, extended=action == "extend")
            if correction:
                row["corrections"] = 1
                row["instruction"] = instruction
                for adjacent in (int(name[-3:]) - 1, int(name[-3:]) + 1):
                    neighbor = state.get(f"shot_{adjacent:03}")
                    if neighbor:
                        neighbor.update(approved=False, accepted=False)
        write_json(state_file, state)

    if args.review:
        parts = args.review.split(maxsplit=2)
        if len(parts) < 2 or parts[1] not in takes:
            raise ValueError("Use APPROVE shot_001, EDIT shot_001 instructions, or REGEN shot_001.")
        action, name = parts[0].lower(), parts[1]
        if action == "approve":
            clip(state[name], "draft")
            state[name]["approved"] = True
        elif action == "regen" or (action == "edit" and len(parts) == 3):
            render(name, action, parts[2] if len(parts) == 3 else "")
        else:
            raise ValueError("Invalid review command.")
    elif args.approve_final:
        if args.approve_final not in takes:
            raise ValueError(f"Unknown take ID for --approve-final: {args.approve_final}")
        row = state[args.approve_final]
        clip(row, "final")
        is_valid_draft_parent = bool(row.get("approved") and row.get("parent") == row.get("draft_hash"))
        is_valid_direct_parent = bool(row.get("direct_final") and row.get("parent") == "direct-after-pilot")
        if not (is_valid_draft_parent or is_valid_direct_parent):
            raise ValueError("Final requires current approved draft or authorized direct-final render.")
        row["accepted"] = True
    elif args.qa:
        if args.qa not in takes:
            raise ValueError(f"Unknown take ID for --qa: {args.qa}")
        row = state[args.qa]
        has_current_final = bool(
            row.get("final")
            and (
                row.get("parent") == row.get("draft_hash")
                or (row.get("direct_final") and row.get("parent") == "direct-after-pilot")
            )
        )
        key = "final" if has_current_final else "draft"
        clip(row, key)
        refs = [folder / p for p in takes[args.qa]["assets"] if p.lower().endswith(".png")]
        gen_frames = [Path(p) for p in row[key + "_review"]["frames"]]
        images = (gen_frames + refs)[:MAX_IMAGE_REFS]
        session.call(
            "qa-" + args.qa,
            "Compare generated start, middle, end and optional source frames. "
            "Report visible differences in identity, framing, props and lighting. Flag uncertainty. "
            + takes[args.qa]["prompt"],
            images,
            folder / (args.qa + "_" + key + "_qa.txt"),
        )
    elif args.extend:
        if args.extend not in takes or args.extend == "shot_001" or state[args.extend].get("draft"):
            raise ValueError("Choose a pending take after the first.")
        render(args.extend, "extend")
    elif args.draft or args.final:
        target_ids = pilot_ids if pilot_ids is not None else ordered_ids
        direct_mode = bool(args.final and getattr(args, "direct_final", False))
        if direct_mode:
            verify_direct_final_gate()
        if args.final and not direct_mode:
            unapproved = [name for name in target_ids if not state[name].get("approved")]
            if pilot_ids is not None and unapproved:
                raise ValueError(
                    f"Pilot final requires approved draft(s) first: {', '.join(unapproved)}."
                )
            eligible = [name for name in target_ids if state[name].get("approved")]
            if not eligible:
                raise ValueError("No approved drafts are ready for final rendering.")
            target_ids = eligible
        for name in target_ids:
            render(name, "final" if args.final else "draft", direct_final=direct_mode)
    elif args.assemble:
        paths = []
        for name in ordered_ids:
            row = state[name]
            approved_or_direct = bool(row.get("approved") or (row.get("direct_final") and row.get("parent") == "direct-after-pilot"))
            if not row.get("accepted") or not approved_or_direct or row.get("res") != args.res:
                raise ValueError("All finals need current approval at the requested resolution.")
            paths.append(clip(row, "final"))
        assemble(folder, plan, paths, args)
        run_post_assembly_evaluation(folder, plan, args)
    write_json(state_file, state)
    for name in ordered_ids:
        row = state[name]
        print(
            name,
            "draft approved",
            row.get("approved", False),
            "final accepted",
            row.get("accepted", False),
            row.get("draft_review", {}).get("sheet", ""),
            row.get("final_review", {}).get("sheet", ""),
        )


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    name = args.run_id or args.resume
    if not name or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        cli.error("Use a simple run name.")
    if args.max_planning_inr is not None and (not args.max_planning_inr.is_finite() or args.max_planning_inr <= 0):
        cli.error("--max-planning-inr must be a positive number.")
    if args.plan_only and args.approve_planning or args.boundary_frames and (args.anchor or args.motion or not args.ref_video):
        cli.error("Conflicting planning flags.")
    if args.plan_only and args.dry_run or (args.plan_only or args.dry_run) and any(
        [args.approve_spend, args.review, args.approve_final, args.qa, args.extend, args.draft, args.final, args.assemble, args.evaluate]
    ):
        cli.error("Choose planning or an execution stage.")
    if args.image_only and (args.motion or args.extend):
        cli.error("Image-only mode cannot be combined with --motion or --extend.")
    if args.direct_final and not (args.final and args.fresh_render):
        cli.error("--direct-final requires --final and --fresh-render.")
    if args.motion and not args.ref_video or args.pilot and not (args.draft or args.final):
        cli.error("Motion requires a reference. Pilot requires draft or final.")
    if args.ref_video and args.approve_planning and not args.allow_reference_upload:
        cli.error("Online reference direction requires --allow-reference-upload.")
    if sum(map(bool, [args.review, args.approve_final, args.qa, args.extend, args.draft, args.final, args.assemble, args.evaluate])) > 1:
        cli.error("Choose one operation at a time.")
    if args.resume and any([args.topic, args.ref_video, args.script, args.facts, args.duration, args.anchor]):
        cli.error("Edit the saved plan or use a new run for changed inputs.")
    if not args.resume and not (args.topic or args.ref_video or args.script or args.facts):
        cli.error("Supply a topic, script or reference.")
    folder = ROOT / "runs" / name
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with run_lock(folder):
            process(args, folder)
    except (ValueError, OSError, KeyError, TypeError) as error:
        cli.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
