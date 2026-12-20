"""Comprehensive offline regression tests for the ZackDClose image-only workflow.

Covers omni payload guards, CLI flag guards, local CV analysis/sampling/selection,
>6-sheet batched direction + provisional prompt honesty, local overlays & captions,
4-strategy timeline math, and end-to-end validation of runs/sniper-image-only-v1.
All tests run fully offline with zero live API calls and zero network access.
"""
from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from config import FFMPEG, RATES, cost
import omni
from omni import (
    Session,
    build_image_only_request_body,
    planning_stage,
    validate_image_only_payload,
)
from pipeline import parser, process, validate
from zackdclose.direction import (
    CHECKS,
    FIELDS,
    LOCKS,
    build_analysis_request_payload,
    build_local_provisional_prompts,
    direct,
    gate,
)
from zackdclose.media import run
from zackdclose.overlays import (
    check_narration_timing,
    generate_timed_captions,
    render_distance_counter,
    render_scope_reticle,
    render_trajectory_wind_diagram,
)
from zackdclose.planning import read_json, write_json
from zackdclose.timeline import build as build_timeline
from zackdclose.timeline import compare_take_strategies
from zackdclose.vision import (
    analyze_video_frames,
    build_contact_sheet,
    compare_sampling_strategies,
    select_frame_sets,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SNIPER_RUN = REPO_ROOT / "runs" / "sniper-image-only-v1"
PER_FRAME_KEYS = {
    "index",
    "timestamp",
    "pixel_diff",
    "hist_delta",
    "flow_dx",
    "flow_dy",
    "flow_speed",
    "flow_div",
    "flow_accel",
    "fg_motion_ratio",
    "blur_score",
    "overlay_score",
}


def _write_png(path: Path, color: tuple[int, int, int] = (120, 140, 160), size: tuple[int, int] = (32, 32)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")
    return path


def _make_synthetic_clip(out_path: Path, fps: int = 20, seg_s: float = 1.0) -> Path:
    """Create a 3-segment (red -> green -> blue) 3.0s clip with 2 clear hard cuts (60 frames total)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    filter_expr = (
        f"color=c=red:s=180x320:r={fps}:d={seg_s}[c0];"
        f"color=c=lime:s=180x320:r={fps}:d={seg_s}[c1];"
        f"color=c=blue:s=180x320:r={fps}:d={seg_s}[c2];"
        "[c0][c1][c2]concat=n=3:v=1:a=0[v]"
    )
    run(
        FFMPEG,
        "-v",
        "error",
        "-y",
        "-filter_complex",
        filter_expr,
        "-map",
        "[v]",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        out_path,
    )
    return out_path


class OfflineGuardMixin:
    """Fail immediately if any test attempts a real outbound network connection."""

    def setUp(self) -> None:
        super().setUp()
        patcher = patch.object(
            socket,
            "create_connection",
            side_effect=AssertionError("Network access is disabled in offline tests."),
        )
        patcher.start()
        self.addCleanup(patcher.stop)


class ImageOnlyOmniValidationTests(OfflineGuardMixin, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        work = TemporaryDirectory(prefix="img_only_omni_")
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.pngs = [_write_png(self.folder / f"ref_{i}.png", (20 * i, 80, 150)) for i in range(7)]

    def _valid_body(self, duration: str = "4s", resolution: str = "720p", aspect_ratio: str = "9:16") -> dict:
        return {
            "model": omni.MODEL,
            "input": [
                {"type": "text", "text": "Animate the desert ridge shot cleanly."},
                {"type": "image", "mime_type": "image/png", "path": str(self.pngs[0])},
            ],
            "response_format": {
                "type": "video",
                "duration": duration,
                "resolution": resolution,
                "aspect_ratio": aspect_ratio,
            },
        }

    def test_accepts_valid_image_only_payload_and_helper(self) -> None:
        validate_image_only_payload(self._valid_body(), [self.pngs[0]], operation="reference_images", image_only=True)
        built = build_image_only_request_body(
            "Animate the rifle macro smoothly.",
            self.pngs[:2],
            duration_s=5,
            resolution="360p",
            aspect_ratio="9:16",
            operation="reference_images",
        )
        self.assertEqual(built["response_format"]["duration"], "5s")
        self.assertEqual(built["response_format"]["resolution"], "360p")
        self.assertEqual(built["response_format"]["aspect_ratio"], "9:16")
        validate_image_only_payload(built, self.pngs[:2], operation="reference_images", image_only=True)

        boundary_body = build_image_only_request_body(
            "Interpolate cleanly between start and end.",
            self.pngs[:2],
            duration_s=10,
            resolution="720p",
            operation="boundary",
        )
        validate_image_only_payload(boundary_body, self.pngs[:2], operation="boundary", image_only=True)

    def test_rejects_mp4_and_video_inputs(self) -> None:
        mp4 = self.folder / "clip.mp4"
        mp4.write_bytes(b"fake-mp4")
        with self.assertRaisesRegex(ValueError, r"(?i)\.png|video|mp4"):
            validate_image_only_payload(self._valid_body(), [mp4], image_only=True)

        for ext in (".mov", ".webm", ".mkv"):
            bad = self.folder / f"clip{ext}"
            bad.write_bytes(b"fake")
            with self.assertRaisesRegex(ValueError, r"(?i)non-png|\.png|video"):
                validate_image_only_payload(self._valid_body(), [bad], image_only=True)

        body_type_video = self._valid_body()
        body_type_video["input"].append({"type": "video", "mime_type": "video/mp4", "path": "x.mp4"})
        with self.assertRaisesRegex(ValueError, r"(?i)video"):
            validate_image_only_payload(body_type_video, [], image_only=True)

        body_mime_video = self._valid_body()
        body_mime_video["input"].append({"type": "image", "mime_type": "video/mp4", "path": "x.png"})
        with self.assertRaisesRegex(ValueError, r"(?i)video"):
            validate_image_only_payload(body_mime_video, [], image_only=True)

    def test_rejects_previous_interaction_id(self) -> None:
        body = self._valid_body()
        body["previous_interaction_id"] = "inter_123"
        with self.assertRaisesRegex(ValueError, r"(?i)previous_interaction_id"):
            validate_image_only_payload(body, [self.pngs[0]], image_only=True)

    def test_rejects_over_six_pngs_and_corrupt_png(self) -> None:
        with self.assertRaisesRegex(ValueError, r"(?i)6"):
            validate_image_only_payload(self._valid_body(), self.pngs, image_only=True)

        corrupt = self.folder / "corrupt.png"
        corrupt.write_bytes(b"not-a-png-header")
        with self.assertRaisesRegex(ValueError, r"(?i)png|signature"):
            validate_image_only_payload(self._valid_body(), [corrupt], image_only=True)

    def test_rejects_invalid_boundary_mode(self) -> None:
        with self.assertRaisesRegex(ValueError, r"(?i)2|boundary"):
            validate_image_only_payload(self._valid_body("5s"), [self.pngs[0]], operation="boundary", image_only=True)
        with self.assertRaisesRegex(ValueError, r"(?i)2|boundary"):
            validate_image_only_payload(self._valid_body("5s"), self.pngs[:3], operation="boundary", image_only=True)
        with self.assertRaisesRegex(ValueError, r"(?i)10|duration|boundary"):
            validate_image_only_payload(self._valid_body("11s"), self.pngs[:2], operation="boundary", image_only=True)

    def test_rejects_invalid_duration_resolution_aspect_ratio(self) -> None:
        for bad_dur in ("2s", "16s", "5", "4.5s", "abc"):
            with self.assertRaises(ValueError, msg=f"Expected rejection for duration={bad_dur!r}"):
                validate_image_only_payload(self._valid_body(duration=bad_dur), [self.pngs[0]], image_only=True)

        with self.assertRaisesRegex(ValueError, r"(?i)resolution"):
            validate_image_only_payload(self._valid_body(resolution="480p"), [self.pngs[0]], image_only=True)

        with self.assertRaisesRegex(ValueError, r"(?i)aspect|9:16"):
            validate_image_only_payload(self._valid_body(aspect_ratio="16:9"), [self.pngs[0]], image_only=True)

    def test_session_blocks_invalid_image_only_before_ledger_row(self) -> None:
        mp4 = self.folder / "motion.mp4"
        mp4.write_bytes(b"fake")
        args = parser().parse_args(
            ["--resume", "demo", "--image-only", "--approve-spend", "--allow-reference-upload", "--max-usd", "10"]
        )
        client = Mock()
        session = Session(self.folder, args, client)
        with self.assertRaises(ValueError):
            session.call("draft", "prompt", [mp4], self.folder / "out.mp4", "360p", 3)
        with self.assertRaises(ValueError):
            session.call("draft", "prompt", [self.pngs[0]], self.folder / "out.mp4", "360p", 3, previous="prev_1")
        client.interactions.create.assert_not_called()
        self.assertEqual(session.rows, [])

    def test_planning_stage_recognizes_batched_stages(self) -> None:
        self.assertEqual(planning_stage("analysis"), "analysis")
        self.assertEqual(planning_stage("analysis_b2"), "analysis")
        self.assertEqual(planning_stage("direction_b3"), "direction")
        self.assertEqual(planning_stage("verification_b1"), "verification")
        self.assertIsNone(planning_stage("draft"))
        self.assertIsNone(planning_stage("analysis_b0"))


class CliFlagGuardTests(OfflineGuardMixin, unittest.TestCase):
    def test_cli_rejects_image_only_with_motion_or_extend(self) -> None:
        for extra in (["--motion"], ["--extend", "shot_001"]):
            proc = subprocess.run(
                [sys.executable, "pipeline.py", "--run-id", "guard-test", "--image-only", *extra],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0, f"Expected failure for {extra}")
            combined = (proc.stdout + proc.stderr).lower()
            self.assertIn("image-only", combined)

    def test_validate_rejects_mp4_asset_in_image_only_mode(self) -> None:
        with TemporaryDirectory(prefix="cli_validate_") as tmp:
            folder = Path(tmp)
            mp4 = folder / "refs" / "motion.mp4"
            mp4.parent.mkdir(parents=True, exist_ok=True)
            mp4.write_bytes(b"fake")
            plan = {
                "title": "Test",
                "frames": 72,
                "image_only": True,
                "shots": [{"start": 0, "end": 72, "frames": []}],
                "takes": [
                    {
                        "id": "shot_001",
                        "start": 0,
                        "end": 72,
                        "seconds": 3,
                        "assets": ["refs/motion.mp4"],
                        "operation": "reference_images",
                        "prompt": "A desert ridge shot.",
                        "lines": "",
                        "audio": "No dialogue. No background music.",
                        "trim_frames": 0,
                    }
                ],
            }
            with self.assertRaisesRegex(ValueError, r"(?i)non-png|\.png|mp4|video"):
                validate(plan, folder, image_only=True)


class VisionModuleTests(OfflineGuardMixin, unittest.TestCase):
    def test_frame_analysis_sampling_selection_and_contact_sheet(self) -> None:
        with TemporaryDirectory(prefix="vision_test_") as tmp:
            folder = Path(tmp)
            clip = _make_synthetic_clip(folder / "synth_cuts.mp4", fps=20, seg_s=1.0)
            analysis = analyze_video_frames(clip, work_width=120)

            self.assertEqual(analysis["source"], "measured_locally")
            self.assertEqual(analysis["frame_count"], 60)
            self.assertEqual(len(analysis["frames"]), 60)
            self.assertIn("2D", analysis.get("disclaimer", analysis.get("motion_disclaimer", "")))
            for frame in analysis["frames"]:
                self.assertTrue(PER_FRAME_KEYS.issubset(frame.keys()))

            cut_frames = [c["frame"] for c in analysis["hard_cuts"]]
            self.assertEqual(len(cut_frames), 2, f"Expected 2 hard cuts, got {analysis['hard_cuts']}")
            self.assertTrue(any(abs(f - 20) <= 2 for f in cut_frames))
            self.assertTrue(any(abs(f - 40) <= 2 for f in cut_frames))
            self.assertGreaterEqual(len(analysis["action_beats"]), 3)

            sampling = compare_sampling_strategies(analysis, token_per_image=1120, input_rate_per_m=1.50, fx_inr=92.295)
            for key in ("uniform_2fps", "uniform_4fps", "uniform_6fps", "adaptive_motion"):
                self.assertIn(key, sampling["strategies"])
                st = sampling["strategies"][key]
                self.assertEqual(st["frame_count"], len(st["selected_indices"]))
                self.assertEqual(st["estimated_input_tokens"], st["frame_count"] * 1120)
                expected_usd = st["estimated_input_tokens"] * 1.50 / 1_000_000
                self.assertAlmostEqual(st["estimated_usd"], expected_usd, places=4)
                self.assertAlmostEqual(st["estimated_inr"], expected_usd * 92.295, places=1)
            self.assertIn(sampling["recommended"]["strategy"], sampling["strategies"])

            out_dir = folder / "frames_out"
            sets = select_frame_sets(
                clip,
                analysis,
                analysis["action_beats"],
                out_dir,
                max_analysis_frames=18,
                max_gen_refs_per_beat=2,
            )
            self.assertEqual(list(out_dir.rglob("*.mp4")), [])
            for set_name in ("analysis_images", "generation_ref_images", "qa_images"):
                items = sets[set_name]
                self.assertGreater(len(items), 0, f"{set_name} should be non-empty")
                for item in items:
                    self.assertTrue(Path(item["path"]).is_file())
                    self.assertEqual(Path(item["path"]).suffix.lower(), ".png")
                    for req in ("source_frame", "timestamp", "reason"):
                        self.assertIn(req, item)

            sheet_path = build_contact_sheet(sets["analysis_images"][:6], folder / "sheet.png", cols=3, tile_width=160)
            self.assertTrue(sheet_path.is_file())
            with Image.open(sheet_path) as img:
                self.assertEqual(img.format, "PNG")
                self.assertGreater(img.width, 400)


class DirectionBatchingAndPromptTests(OfflineGuardMixin, unittest.TestCase):
    def _make_eight_take_plan(self, folder: Path) -> dict:
        takes = []
        shots = []
        for idx in range(8):
            start = idx * 72
            end = start + 72
            frame_rel = f"refs/{idx+1:03}_mid.png"
            _write_png(folder / frame_rel, (30 * idx, 100, 180), size=(64, 114))
            shots.append({
                "start": start,
                "end": end,
                "transition": "cut" if idx else "opening",
                "frames": [frame_rel],
                "action": f"Desert ridge beat {idx+1} with tracked rifle.",
            })
            takes.append({
                "id": f"shot_{idx+1:03}",
                "start": start,
                "end": end,
                "seconds": 3,
                "assets": [frame_rel],
                "operation": "reference_images",
                "beats": f"0.000-3.000s Desert ridge beat {idx+1} with tracked rifle.",
                "lines": f"Shot {idx+1} covers one hundred yards across open desert.",
                "audio": f"Same calm, brisk narrator throughout. Say exactly: Shot {idx+1} covers one hundred yards across open desert.",
                "prompt": f"Initial prompt for shot_{idx+1:03}.",
                "trim_frames": 0,
            })
        return {
            "title": "Sniper Batch Test",
            "style": "Polished vertical 3D CGI desert explainer with natural daylight.",
            "source": str(folder / "fake_source.mp4"),
            "image_only": True,
            "fps": 24,
            "frames": 8 * 72,
            "shots": shots,
            "takes": takes,
            "provisional": True,
        }

    def test_eight_take_batching_and_single_quality_gate(self) -> None:
        with TemporaryDirectory(prefix="dir_batch_") as tmp:
            folder = Path(tmp)
            plan = self._make_eight_take_plan(folder)
            args = parser().parse_args(["--resume", "batch8", "--image-only", "--approve-planning", "--max-usd", "5"])
            session = Session(folder, args)
            observed_stages: list[str] = []
            seen_prior_locks: list[bool] = []
            notes = "Detailed tactical desert scene with a kneeling marksman under bright afternoon sunlight."

            def fake_call(stage: str, prompt: str, sheets: list[Path], out_file: Path):
                observed_stages.append(stage)
                self.assertLessEqual(len(sheets), 6)
                payload = json.loads(prompt.split("\n", 1)[1])
                if stage.startswith("analysis"):
                    seen_prior_locks.append("prior_locks" in payload)
                    ids = [t["id"] for t in payload["timeline"]]
                    result = {
                        "locks": dict.fromkeys(LOCKS, notes),
                        "observations": dict.fromkeys(ids, notes),
                    }
                elif stage.startswith("direction"):
                    ids = [t["id"] for t in payload["brief"]["timeline"]]
                    result = {
                        "takes": {
                            tid: dict(**dict.fromkeys(FIELDS, notes), beat_actions=[notes])
                            for tid in ids
                        }
                    }
                else:
                    ids = [t["id"] for t in payload["brief"]["timeline"]]
                    result = {
                        "pass": True,
                        "issues": [],
                        "approved_ids": ids,
                        "checks": dict.fromkeys(CHECKS, notes),
                    }
                write_json(out_file, result)

            with patch.object(session, "call", side_effect=fake_call):
                direct(plan, session)

            self.assertEqual(
                observed_stages,
                ["analysis_b1", "direction_b1", "verification_b1", "analysis_b2", "direction_b2", "verification_b2"],
            )
            self.assertEqual(seen_prior_locks, [False, True])
            self.assertFalse(plan["provisional"])
            quality = read_json(folder / "quality.json")
            self.assertEqual(quality["batch_count"], 2)
            self.assertEqual(len(quality["verification"]["approved_ids"]), 8)
            gate(plan, folder)

    def test_batched_planning_respects_inr_20_cap(self) -> None:
        with TemporaryDirectory(prefix="dir_cap_") as tmp, patch("omni.FX", Decimal("92")), patch("omni.FX_DATE", "2026-12-20"):
            folder = Path(tmp)
            write_json(
                folder / "cost_log.json",
                [{"stage": "analysis_b1", "key": "prior", "status": "done", "fx": "92", "reserve_usd": "0.21"}],
            )
            args = parser().parse_args(["--resume", "batchcap", "--approve-planning", "--max-usd", "10", "--max-planning-inr", "20"])
            client = Mock()
            with self.assertRaisesRegex(ValueError, "INR 20"):
                Session(folder, args, client).call("direction_b2", "prompt", [], folder / "resp.json")
            client.interactions.create.assert_not_called()

    def test_build_local_provisional_prompts_and_analysis_payload(self) -> None:
        plan = {
            "title": "Sniper Offline Prompt Test",
            "style": "Detailed vertical 3D CGI animation in bright desert light.",
            "fps": 24,
            "locks": {
                "subjects": "Marksman wearing tan combat uniform, tactical helmet, and dark goggles.",
                "props": "Long-barrel bolt-action sniper rifle mounted on a steel bipod.",
                "environment": "Dry rocky desert ridge overlooking an arid canyon under clear sky.",
                "lighting": "High-angle warm desert sunlight casting crisp short shadows.",
                "voice": "Consistent calm brisk narrator matching the explainer tone.",
            },
            "shots": [
                {"start": 0, "end": 72, "transition": "opening", "action": "Camera tracks along the steel rifle barrel toward the horizon."},
            ],
            "takes": [
                {
                    "id": "shot_001",
                    "start": 0,
                    "end": 72,
                    "seconds": 3,
                    "operation": "reference_images",
                    "lines": "This sniper shot crossed over half a mile of desert.",
                    "audio": "No dialogue. No background music.",  # Deliberate contradiction to verify sanitizer
                },
                {
                    "id": "shot_002",
                    "start": 72,
                    "end": 144,
                    "seconds": 3,
                    "operation": "reference_images",
                    "lines": "",
                    "sfx_only": True,
                },
            ],
        }
        motion = {
            "takes": {
                "shot_001": {"flow_dx": 4.2, "flow_dy": -0.5, "flow_speed": 6.5, "flow_div": 1.1, "flow_accel": 0.4},
                "shot_002": {"flow_dx": 0.0, "flow_dy": 0.0, "flow_speed": 0.5, "flow_div": 0.0, "flow_accel": 0.0},
            }
        }
        prompts = build_local_provisional_prompts(plan, motion)
        self.assertEqual(len(prompts), 2)

        narrated = prompts[0]
        self.assertTrue(narrated["provisional"])
        self.assertEqual(narrated["source"], "local_cv_heuristic")
        self.assertFalse(narrated["omni_analysis_executed"])
        self.assertIn("Camera trajectory", narrated["prompt"])
        self.assertIn("This sniper shot crossed over half a mile of desert.", narrated["prompt"])
        self.assertNotRegex(narrated["prompt"], re.compile(r"\bno\s+dialogue\b", re.I))
        self.assertIn("tan combat uniform", narrated["prompt"])

        sfx = prompts[1]
        self.assertTrue(sfx["provisional"])
        self.assertEqual(sfx["source"], "local_cv_heuristic")
        self.assertIn("No dialogue", sfx["prompt"])

        payload = build_analysis_request_payload(
            "shot_001",
            [{"path": "refs/001.png", "source_frame": 10, "timestamp": 0.33, "reason": "opening"}],
            local_motion={"flow_speed": 6.5},
        )
        self.assertFalse(payload["omni_analysis_executed"])
        self.assertEqual(payload["image_count"], 1)
        with self.assertRaisesRegex(ValueError, r"(?i)video"):
            build_analysis_request_payload("shot_001", [{"path": "refs/bad.mp4"}])


class OverlaysAndCaptionsTests(OfflineGuardMixin, unittest.TestCase):
    def test_overlay_png_renders(self) -> None:
        with TemporaryDirectory(prefix="overlays_test_") as tmp:
            folder = Path(tmp)
            outputs = [
                render_distance_counter("0.6 MILES", folder / "distance.png", size=(360, 640)),
                render_scope_reticle(folder / "reticle.png", size=(360, 640)),
                render_trajectory_wind_diagram(folder / "traj.png", size=(360, 640), wind_label="CROSSWIND"),
            ]
            for out in outputs:
                self.assertTrue(out.is_file())
                with Image.open(out) as img:
                    self.assertEqual(img.format, "PNG")
                    self.assertEqual(img.mode, "RGBA")
                    self.assertEqual(img.size, (360, 640))
                    # Ensure overlay actually draws non-transparent pixels
                    alpha_extrema = img.getchannel("A").getextrema()
                    self.assertGreater(alpha_extrema[1], 0)

    def test_captions_and_narration_timing_checks(self) -> None:
        with TemporaryDirectory(prefix="captions_test_") as tmp:
            folder = Path(tmp)
            takes = [
                {
                    "id": "shot_001",
                    "start": 0,
                    "end": 96,
                    "fps": 24,
                    "lines": "The bullet leaves the barrel at supersonic speed.",
                    "prompt": "Same calm narrator says the line clearly.",
                    "audio": "Narration + rifle crack SFX.",
                },
                {
                    "id": "shot_002",
                    "start": 96,
                    "end": 120,
                    "fps": 24,
                    "lines": "One two three four five six seven eight nine ten.",
                    "prompt": "No dialogue. No background music.",
                    "audio": "",
                },
            ]
            srt_path = folder / "captions.srt"
            ass_path = folder / "captions.ass"
            res = generate_timed_captions(takes, srt_path, out_ass=ass_path, words_per_cue=3, max_wps=2.8)
            self.assertTrue(srt_path.is_file())
            self.assertTrue(ass_path.is_file())
            self.assertEqual(res["word_count"], 18)
            self.assertEqual(res["cue_count"], 7)

            srt_text = srt_path.read_text(encoding="utf-8")
            self.assertIn("00:00:00,000 -->", srt_text)
            ass_text = ass_path.read_text(encoding="utf-8")
            self.assertIn("[Script Info]", ass_text)
            self.assertIn("Dialogue: 0,", ass_text)

            findings = check_narration_timing(takes, max_wps=2.8)
            self.assertTrue(findings[0]["ok"])
            self.assertFalse(findings[1]["ok"])
            self.assertTrue(findings[1]["too_fast"])
            self.assertTrue(findings[1]["no_dialogue_contradiction"])


class TimelineStrategyTests(OfflineGuardMixin, unittest.TestCase):
    def test_compare_take_strategies_frame_math(self) -> None:
        lengths = [16, 66, 26, 65, 41, 48, 69, 68, 51, 56, 82, 65, 28, 57, 12, 83, 19, 78]
        shots = []
        cursor = 0
        for idx, length in enumerate(lengths):
            shots.append({
                "start": cursor,
                "end": cursor + length,
                "transition": "hard cut" if idx in (5, 9, 13) else "continuous",
                "action": "Globe view tracking bullet arc" if idx in (6, 10) else f"Beat {idx+1}",
            })
            cursor += length
        self.assertEqual(cursor, 930)

        comp = compare_take_strategies(shots, total_frames=930, fps=24, fx_inr=92.295)
        self.assertEqual(comp["recommended"], "adaptive_complexity")
        expected_names = {"six_take_baseline", "eight_take", "individual_beat", "adaptive_complexity"}
        self.assertEqual(set(comp["strategies"].keys()), expected_names)

        for name, st in comp["strategies"].items():
            self.assertEqual(st["take_count"], len(st["durations_s"]), name)
            self.assertEqual(sum(st["durations_s"]), st["generated_seconds"], name)
            self.assertAlmostEqual(st["retained_seconds"], 930 / 24, places=4)
            self.assertAlmostEqual(st["wasted_seconds"], st["generated_seconds"] - 930 / 24, places=4)
            self.assertAlmostEqual(st["utilization_pct"], (930 / 24) / st["generated_seconds"] * 100.0, places=2)
            # Contiguous ranges covering entire edit timeline
            ranges = st["ranges_frames"]
            self.assertEqual(ranges[0][0], 0, name)
            self.assertEqual(ranges[-1][1], 930, name)
            for a, b in zip(ranges, ranges[1:]):
                self.assertEqual(a[1], b[0], name)

            expected_draft_usd = float(round(cost(0, 0, st["generated_seconds"] * RATES["360p"]), 5))
            self.assertAlmostEqual(st["draft_usd"], expected_draft_usd, places=5)

    def test_image_only_build_emits_zero_mp4_references(self) -> None:
        with TemporaryDirectory(prefix="timeline_img_only_") as tmp:
            folder = Path(tmp)
            clip = _make_synthetic_clip(folder / "source.mp4", fps=24, seg_s=1.0)
            script = folder / "script.txt"
            script.write_text("First desert beat.\n\nSecond desert beat.\n\nThird desert beat.", encoding="utf-8")
            cuts = folder / "cuts.json"
            write_json(cuts, [0, 1, 2, 3])
            args = parser().parse_args([
                "--run-id", "img-only-build",
                "--ref-video", str(clip),
                "--cuts", str(cuts),
                "--script", str(script),
                "--image-only",
                "--plan-only",
            ])
            plan = build_timeline(args, folder)
            self.assertTrue(plan["image_only"])
            self.assertEqual(list((folder / "refs").rglob("*.mp4")), [])
            for take in plan["takes"]:
                self.assertEqual(take["operation"], "reference_images")
                for asset in take["assets"]:
                    self.assertTrue(asset.lower().endswith(".png"), asset)
                if take["lines"].strip():
                    self.assertNotRegex(take["prompt"], re.compile(r"\bno\s+dialogue\b", re.I))


class SniperImageOnlyRunValidationTests(OfflineGuardMixin, unittest.TestCase):
    def test_required_artifacts_exist_and_zero_mp4_refs(self) -> None:
        required_files = [
            "source_probe.json",
            "source_edit.json",
            "frame_analysis.json",
            "selected_frames.json",
            "motion_analysis.json",
            "generation_plan.json",
            "plan.json",
            "continuity.json",
            "request_manifest.json",
            "budget_report.json",
        ]
        required_dirs = ["refs", "contact_sheets", "prompts", "review"]
        for name in required_files:
            self.assertTrue((SNIPER_RUN / name).is_file(), f"Missing {name}")
        for name in required_dirs:
            self.assertTrue((SNIPER_RUN / name).is_dir(), f"Missing {name}/")

        self.assertEqual(list(SNIPER_RUN.rglob("*.mp4")), [])
        self.assertEqual(list((SNIPER_RUN / "refs").rglob("*.mp4")), [])

        manifest_text = (SNIPER_RUN / "request_manifest.json").read_text(encoding="utf-8")
        self.assertNotIn(".mp4", manifest_text.lower())

        plan = read_json(SNIPER_RUN / "plan.json")
        validate(plan, SNIPER_RUN, image_only=True)

        manifest = read_json(SNIPER_RUN / "request_manifest.json")
        take_entries = (
            manifest.get("validated_requests")
            or manifest.get("requests")
            or manifest.get("takes")
            or []
        )
        self.assertGreater(len(take_entries), 0)
        for entry in take_entries:
            body = entry.get("body") or entry.get("request_body") or entry
            asset_paths = [Path(SNIPER_RUN / a) if not Path(a).is_absolute() else Path(a) for a in entry.get("assets", [])]
            validate_image_only_payload(
                body,
                asset_paths,
                operation=entry.get("operation", "reference_images"),
                image_only=True,
            )

    def test_zero_no_dialogue_contradictions_in_narrated_takes(self) -> None:
        plan = read_json(SNIPER_RUN / "plan.json")
        findings = check_narration_timing(plan["takes"], max_wps=2.8)
        for row in findings:
            self.assertFalse(row["no_dialogue_contradiction"], f"Contradiction in {row['id']}")
            self.assertTrue(row["ok"], f"Timing issue in {row['id']}: {row['issues']}")

        manifest = read_json(SNIPER_RUN / "request_manifest.json")
        take_map = {t["id"]: t for t in plan["takes"]}
        for entry in manifest.get("requests") or manifest.get("takes") or []:
            tid = entry.get("take_id") or entry.get("id")
            if tid in take_map and str(take_map[tid].get("lines") or "").strip():
                body = entry.get("body") or entry.get("request_body") or entry
                prompt_text = json.dumps(body)
                self.assertNotRegex(prompt_text, re.compile(r"\bno\s+dialogue\b", re.I), f"Bad cue in {tid}")

    def test_budget_report_arithmetic_consistency(self) -> None:
        budget = read_json(SNIPER_RUN / "budget_report.json")
        fx = Decimal(str(budget["fx_inr"]))
        rates = budget["pricing_rates_usd_per_1m"]
        vid_rates = budget["video_rates_tok_per_sec_24fps"]
        img = budget["image_only_v1"]

        self.assertEqual(img["video_ref_clips"], 0)
        self.assertAlmostEqual(img["generated_seconds"] - img["retained_seconds"], img["wasted_seconds"], places=4)
        self.assertAlmostEqual(img["retained_seconds"] / img["generated_seconds"] * 100.0, img["utilization_pct"], places=2)

        gen_input_usd = Decimal(str(img["estimated_gen_ref_input_tokens"])) * Decimal(str(rates["input"])) / Decimal(1_000_000)
        self.assertAlmostEqual(float(gen_input_usd), img["generation_ref_images_input_only"]["usd"], places=5)

        for key, res in (("draft_360p", "360p"), ("direct_final_720p", "720p"), ("final_1080p", "1080p")):
            vid_usd = (
                Decimal(str(img["generated_seconds"]))
                * Decimal(str(vid_rates[res]))
                * Decimal(str(rates["video_output"]))
                / Decimal(1_000_000)
            )
            expected_usd = gen_input_usd + vid_usd
            self.assertAlmostEqual(float(expected_usd), img[key]["usd"], places=4, msg=key)
            self.assertAlmostEqual(img[key]["usd"] * float(fx), img[key]["inr"], places=1, msg=f"{key} inr")

        rec_sum = (
            img["analysis_input_images"]["usd"]
            + img["script_and_prompt_gen"]["usd"]
            + img["draft_360p"]["usd"]
            + img["direct_final_720p"]["usd"]
            + img["automated_qa"]["usd"]
        )
        rec = img["recommended_budget_draft_plus_720p_plus_planning_qa"]
        self.assertAlmostEqual(rec_sum, rec["usd"], places=4)
        self.assertAlmostEqual(rec["usd"] * float(fx), rec["inr"], places=1)


if __name__ == "__main__":
    unittest.main()
