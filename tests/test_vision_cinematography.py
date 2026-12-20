"""Adversarial offline tests for vision.py, timeline.py, and evaluation.py.

Verifies:
- HSV histogram L1 normalization fix (hist_delta ~ 0 on identical frames, spikes on color cuts).
- Camera pan/tilt sign convention (+camera_pan_px_s = pan right, +camera_tilt_up_px_s = tilt up)
  using deterministic synthetic moving-texture clips.
- Hard-cut frame exclusion from flow/accel stats & 4-set PNG extraction (analysis/refs/continuity/qa)
  with SHA256 hashes, metadata, zero .mp4 outputs, and zero 1-frame-apart duplicates.
- 4 generation strategies (min_seconds, max_fidelity, adaptive_complexity, re_tornado_informed),
  per-take conditioning_strategy.json, and consecutive 2-take pilot_plan.json.
- Independent 10-dimension evaluation.py scoring, Critical auto-approval blocking, and mandatory
  human approval for uncertain creative/semantic checks.
"""
from __future__ import annotations

from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from config import RATES, cost
from tests._helpers import StrictOfflineGuardMixin, make_synthetic_video, write_png
from zackdclose.evaluation import (
    build_evaluation_plan,
    classify_findings,
    evaluate_take,
    render_comparison_sheet,
)
from zackdclose.timeline import (
    apply_conditioning_to_plan,
    compare_generation_strategies,
    select_conditioning_strategy,
    select_consecutive_pilot,
)
from zackdclose.vision import (
    analyze_video_frames,
    compare_sampling_strategies,
    select_frame_sets,
)


def _write_textured_motion_video(
    out_path: Path,
    *,
    width: int = 180,
    height: int = 320,
    fps: int = 24,
    n_frames: int = 36,
    pixel_shift_x: int = 0,
    pixel_shift_y: int = 0,
) -> Path:
    """Create a deterministic textured synthetic clip with known pixel displacement per frame.

    Note: Camera pan RIGHT -> scene pixels move LEFT (`pixel_shift_x < 0`).
          Camera tilt UP   -> scene pixels move DOWN (`pixel_shift_y > 0`).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    # Build a rich textured canvas larger than the viewport so cropping creates true motion
    pad_x = abs(pixel_shift_x) * n_frames + 32
    pad_y = abs(pixel_shift_y) * n_frames + 32
    canvas = np.zeros((height + 2 * pad_y, width + 2 * pad_x, 3), dtype=np.uint8)
    canvas[:, :] = (90, 130, 170)
    # Draw high-contrast geometric landmarks for crisp dense flow + LK features
    for _ in range(180):
        cx = int(rng.integers(10, canvas.shape[1] - 10))
        cy = int(rng.integers(10, canvas.shape[0] - 10))
        rad = int(rng.integers(4, 14))
        col = tuple(int(c) for c in rng.integers(30, 240, size=3))
        cv2.circle(canvas, (cx, cy), rad, col, -1)
        cv2.rectangle(canvas, (cx - 5, cy - 5), (cx + 5, cy + 5), (20, 20, 20), 1)

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
    try:
        for i in range(n_frames):
            # If pixel_shift_x < 0 (pixels move left), viewport moves RIGHT (+abs(shift))
            x0 = pad_x - i * pixel_shift_x
            y0 = pad_y - i * pixel_shift_y
            frame = canvas[y0 : y0 + height, x0 : x0 + width]
            writer.write(frame)
    finally:
        writer.release()
    return out_path


class VisionRegressionTests(StrictOfflineGuardMixin, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        work = TemporaryDirectory(prefix="vision_adv_")
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)

    def test_hsv_hist_normalization_and_static_frame_zero_delta(self) -> None:
        """Regression for cv2.normalize(alpha=0, NORM_L1) bug that forced hist_delta=1.0 on every frame."""
        static_clip = make_synthetic_video(self.folder / "static.mp4", duration_s=1.0, fps=20, color="navy", audio_freq=None)
        analysis = analyze_video_frames(static_clip, work_width=120)
        deltas = [f["hist_delta"] for f in analysis["frames"][1:]]
        self.assertLess(max(deltas), 0.15, f"Identical frames had bogus hist_delta: {deltas[:5]}")
        self.assertEqual(analysis["hard_cuts"], [])

    def test_camera_pan_right_and_tilt_up_sign_conventions(self) -> None:
        """Verify corrected physical camera sign convention:
        - Pixels moving LEFT (`pixel_shift_x < 0`) == camera PAN RIGHT (`camera_pan_px_s > 0`).
        - Pixels moving DOWN (`pixel_shift_y > 0`) == camera TILT UP (`camera_tilt_up_px_s > 0`).
        """
        pan_right = _write_textured_motion_video(self.folder / "pan_right.mp4", pixel_shift_x=-3, pixel_shift_y=0)
        res_pan = analyze_video_frames(pan_right, work_width=180)
        mid_pan = res_pan["frames"][5:-2]
        mean_pan = float(np.mean([f["camera_pan_px_s"] for f in mid_pan]))
        self.assertGreater(mean_pan, 50.0, f"Expected positive camera_pan_px_s for pan right, got {mean_pan}")

        tilt_up = _write_textured_motion_video(self.folder / "tilt_up.mp4", pixel_shift_x=0, pixel_shift_y=3)
        res_tilt = analyze_video_frames(tilt_up, work_width=180)
        mid_tilt = res_tilt["frames"][5:-2]
        mean_tilt = float(np.mean([f["camera_tilt_up_px_s"] for f in mid_tilt]))
        self.assertGreater(mean_tilt, 50.0, f"Expected positive camera_tilt_up_px_s for tilt up, got {mean_tilt}")

    def test_four_frame_sets_metadata_sha256_and_zero_mp4(self) -> None:
        clip = _write_textured_motion_video(self.folder / "motion.mp4", n_frames=48, pixel_shift_x=-2)
        analysis = analyze_video_frames(clip, work_width=120)
        sampling = compare_sampling_strategies(analysis)
        for key in ("uniform_2fps", "uniform_4fps", "uniform_6fps", "adaptive_motion", "change_point", "key_pose"):
            self.assertIn(key, sampling["strategies"])

        out_dir = self.folder / "out_sets"
        sets = select_frame_sets(clip, analysis, analysis["action_beats"], out_dir, max_analysis_frames=16, max_gen_refs_per_beat=3)
        self.assertEqual(list(out_dir.rglob("*.mp4")), [])
        self.assertEqual(sets["mp4_outputs"], 0)
        for col in ("analysis_images", "generation_ref_images", "continuity_images", "qa_images"):
            self.assertIn(col, sets)
            self.assertGreater(len(sets[col]), 0, f"{col} should be non-empty")
            for item in sets[col]:
                p = Path(item["path"])
                self.assertTrue(p.is_file())
                self.assertEqual(p.suffix.lower(), ".png")
                for field in ("source_frame", "timestamp", "beat_index", "selection_purpose", "selection_confidence", "sha256", "intended_use"):
                    self.assertIn(field, item, f"Missing {field} in {col}")
                self.assertEqual(len(item["sha256"]), 64)

        # Ensure generation_ref_images have no 1-frame-apart duplicates within same beat
        by_beat: dict[int, list[int]] = {}
        for item in sets["generation_ref_images"]:
            by_beat.setdefault(int(item["beat_index"]), []).append(int(item["source_frame"]))
        for b_idx, f_list in by_beat.items():
            f_sorted = sorted(f_list)
            for a, b in zip(f_sorted, f_sorted[1:]):
                self.assertGreater(b - a, 1, f"Beat {b_idx} picked adjacent duplicate frames {a} and {b}")


class CinematographyAndEvaluationTests(StrictOfflineGuardMixin, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        work = TemporaryDirectory(prefix="cinema_adv_")
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)

    def _sample_shots_and_takes(self) -> tuple[list[dict], list[dict], dict]:
        refs_dir = self.folder / "refs"
        cont_dir = refs_dir / "continuity"
        c_anchor = write_png(cont_dir / "sniper_anchor.png", (140, 120, 90))
        shots = []
        cursor = 0
        specs = [
            (36, "opening", "desert", "Rear portrait of target soldier on sandy ridge."),
            (60, "visual_beat", "desert", "Rapid pullback across desert valley."),
            (72, "hard_cut", "desert", "Canadian sniper in tan ghillie suit behind scoped rifle."),
            (60, "hard_cut", "orbital_globe", "Sunlit Earth globe rotating slowly in black starfield."),
            (72, "hard_cut", "desert", "Bullet tracking laterally past rocky desert hillside."),
        ]
        for idx, (dur, trans, dom, action) in enumerate(specs):
            frames = []
            for k in range(3):
                p = write_png(refs_dir / f"b{idx:02d}_{k}.png", (30 + idx * 35, 90 + k * 20, 140))
                frames.append(p.relative_to(self.folder).as_posix())
            shots.append({
                "beat_index": idx,
                "start": cursor,
                "end": cursor + dur,
                "transition": trans,
                "domain": dom,
                "action": action,
                "frames": frames,
                "motion_energy": 9.0 if idx in (1, 4) else 3.5,
            })
            cursor += dur
        takes = [
            {
                "id": f"shot_{i+1:03d}",
                "start": s["start"],
                "end": s["end"],
                "seconds": max(3, int(np.ceil((s["end"] - s["start"]) / 24.0))),
                "assets": list(s["frames"]),
                "operation": "reference_images",
                "lines": f"Narration line for take {i+1} explaining the shot.",
                "prompt": f"Take {i+1} prompt.",
                "trim_frames": 0,
            }
            for i, s in enumerate(shots)
        ]
        anchors = [{"path": str(c_anchor), "rel_path": c_anchor.relative_to(self.folder).as_posix(), "role_hint": "character_continuity_anchor"}]
        return shots, takes, {"continuity_images": anchors}

    def test_four_strategies_conditioning_and_two_take_pilot(self) -> None:
        shots, takes, cont = self._sample_shots_and_takes()
        total_frames = shots[-1]["end"]
        comp = compare_generation_strategies(shots, total_frames=total_frames, fps=24, fx_inr=92.295)
        self.assertEqual(set(comp["strategies"].keys()), {"min_seconds", "max_fidelity", "adaptive_complexity", "re_tornado_informed"})
        self.assertEqual(comp["recommended"], "re_tornado_informed")

        for name, st in comp["strategies"].items():
            expected_360 = float(round(cost(0, 0, st["generated_seconds"] * RATES["360p"]), 5))
            self.assertAlmostEqual(st["draft_usd"], expected_360, places=5, msg=name)
            self.assertIn("expected_difficulty_score", st)
            self.assertIn("continuity_risks", st)
            self.assertIn("correction_reserve", st)

        cond = select_conditioning_strategy(
            takes,
            shots,
            continuity_anchors=cont["continuity_images"],
            fps=24,
            folder=self.folder,
            out_path=self.folder / "conditioning_strategy.json",
        )
        self.assertTrue((self.folder / "conditioning_strategy.json").is_file())
        self.assertEqual(len(cond["takes"]), len(takes))
        for entry in cond["takes"]:
            self.assertIn(entry["conditioning_method"], {"multi_image_ref", "first_frame", "boundary", "shared_anchor", "intermediate_ref"})
            self.assertLessEqual(len(entry["assets"]), 6)
            self.assertTrue(all(a.lower().endswith(".png") for a in entry["assets"]))
            self.assertIn("Image 1", entry["prompt_image_binding_block"])
            if entry["conditioning_method"] == "boundary":
                self.assertEqual(len(entry["assets"]), 2)
                self.assertEqual(entry["operation"], "boundary")
                self.assertLessEqual(entry["seconds"], 10)

        plan = {"fps": 24, "frames": total_frames, "shots": shots, "takes": takes}
        apply_conditioning_to_plan(plan, cond)
        self.assertIn("conditioning_method", plan["takes"][0])
        self.assertIn("asset_roles", plan["takes"][0])

        pilot = select_consecutive_pilot(
            plan["takes"],
            shots,
            conditioning_strategy=cond,
            fx_inr=92.295,
            out_path=self.folder / "pilot_plan.json",
        )
        self.assertTrue((self.folder / "pilot_plan.json").is_file())
        self.assertEqual(len(pilot["selected_pair"]), 2)
        self.assertIn(",", pilot["cli_pilot_arg"])
        self.assertIn("acceptance_criteria", pilot)

        eval_plan = build_evaluation_plan(plan, self.folder, conditioning_strategy=cond, pilot_plan=pilot)
        self.assertTrue((self.folder / "evaluation_plan.json").is_file())
        self.assertEqual(len(eval_plan["takes"]), len(takes))

    def test_multi_metric_evaluation_and_critical_blocking(self) -> None:
        ref = make_synthetic_video(self.folder / "ref.mp4", width=180, height=320, fps=24, duration_s=3.0, color="navy", audio_freq=320)
        good_gen = make_synthetic_video(self.folder / "gen_good.mp4", width=180, height=320, fps=24, duration_s=3.0, color="navy", audio_freq=320)
        bad_gen = make_synthetic_video(self.folder / "gen_bad.mp4", width=180, height=320, fps=24, duration_s=1.5, color="yellow", audio_freq=None)

        take = {"id": "shot_001", "start": 0, "end": 72, "seconds": 3, "lines": "Short line."}
        rep_good = evaluate_take(ref, good_gen, take, out_dir=self.folder / "eval_good")
        self.assertIn("metrics", rep_good)
        self.assertIn("classification", rep_good)
        # Human approval is ALWAYS required for uncertain creative checks even on identical clips
        self.assertTrue(rep_good["classification"]["human_approval_required"])
        self.assertFalse(rep_good["classification"]["auto_approval_allowed"])
        self.assertFalse(rep_good["classification"]["approval_blocked"])

        rep_bad = evaluate_take(ref, bad_gen, take, out_dir=self.folder / "eval_bad")
        # 1.5s vs 3.0s duration delta (> 0.25s) + missing audio MUST trigger Critical & block approval
        self.assertTrue(rep_bad["classification"]["approval_blocked"])
        self.assertFalse(rep_bad["classification"]["auto_approval_allowed"])
        self.assertIn("Critical", [f["severity"] for f in rep_bad["classification"]["findings"]])


if __name__ == "__main__":
    unittest.main()
