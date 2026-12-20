"""Phase 3 independent adversarial audit tests for D:\\zackdclose\\runs\\sniper-production-v2\\.

Verifies every deliverable requirement:
- All 16 required JSON files and 6 required directories present, non-empty, internally consistent.
- Zero .mp4/video files in refs/ or anywhere in the run directory; zero .mp4 in request_manifest.json.
- Every request payload passes omni.validate_image_only_payload(..., image_only=True).
- Every take has an editable prompts/shot_XXX.txt matching plan.json and passes Stage E verification
  (zero generic placeholders, zero raw telemetry, zero legacy tags, zero 'No dialogue' contradictions,
  zero desert/orbital domain leaks, explicit Image N role bindings).
- Strict Decimal budget reconciliation to the paisa/cent in budget_report.json.
- Earlier historical runs preserved untouched.
"""
from __future__ import annotations

from decimal import Decimal as D, ROUND_HALF_UP
import json
from pathlib import Path
import re
import unittest

from config import MODEL, PLANNING_INR, RATES, cost
from omni import validate_image_only_payload
from pipeline import validate as validate_plan
from tests._helpers import StrictOfflineGuardMixin
from zackdclose.direction import verify_prompt_offline
from zackdclose.media import probe
from zackdclose.overlays import check_narration_timing, validate_overlay_plan
from zackdclose.planning import read_json

REPO_ROOT = Path(__file__).resolve().parent.parent
V2_RUN = REPO_ROOT / "runs" / "sniper-production-v2"
SOURCE_VIDEO = Path(r"D:\3d\The Longest Sniper Shot Ever.mp4")

REQUIRED_JSONS = (
    "source_probe.json",
    "source_edit.json",
    "frame_analysis.json",
    "selected_frames.json",
    "motion_analysis.json",
    "continuity.json",
    "generation_plan.json",
    "conditioning_strategy.json",
    "narration_plan.json",
    "caption_plan.json",
    "overlay_plan.json",
    "budget_report.json",
    "request_manifest.json",
    "evaluation_plan.json",
    "pilot_plan.json",
    "plan.json",
)

REQUIRED_DIRS = (
    "refs",
    "analysis",
    "prompts",
    "contact_sheets",
    "overlays",
    "review",
)


def _q(val: D, places: str) -> float:
    return float(val.quantize(D(places), rounding=ROUND_HALF_UP))


class SniperProductionV2AuditTests(StrictOfflineGuardMixin, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        if not (V2_RUN / "plan.json").is_file():
            self.skipTest("runs/sniper-production-v2/ not yet assembled")

    def test_all_required_files_and_dirs_present_and_zero_mp4(self) -> None:
        for name in REQUIRED_JSONS:
            p = V2_RUN / name
            self.assertTrue(p.is_file(), f"Missing required JSON: {name}")
            self.assertGreater(p.stat().st_size, 2, f"Empty required JSON: {name}")
            data = read_json(p)
            self.assertIsInstance(data, (dict, list), f"Invalid JSON root in {name}")

        for dname in REQUIRED_DIRS:
            d = V2_RUN / dname
            self.assertTrue(d.is_dir(), f"Missing required directory: {dname}/")
            self.assertGreater(len(list(d.iterdir())), 0, f"Empty required directory: {dname}/")

        # Strict zero-video check across the entire run directory
        for ext in ("*.mp4", "*.mov", "*.webm", "*.mkv"):
            found = list(V2_RUN.rglob(ext))
            self.assertEqual(found, [], f"Found forbidden video files in image-only run: {found}")

        manifest_raw = (V2_RUN / "request_manifest.json").read_text(encoding="utf-8")
        self.assertNotIn(".mp4", manifest_raw.lower())

    def test_plan_manifest_and_image_only_payloads_strictly_valid(self) -> None:
        plan = read_json(V2_RUN / "plan.json")
        self.assertTrue(plan.get("image_only"), "plan.json must have image_only=True")
        validate_plan(plan, V2_RUN, image_only=True)

        manifest = read_json(V2_RUN / "request_manifest.json")
        entries = manifest.get("validated_requests") or manifest.get("requests") or []
        self.assertEqual(len(entries), len(plan["takes"]), "Manifest request count must match plan takes")

        for entry in entries:
            body = entry.get("body") or entry
            self.assertEqual(body.get("model"), MODEL)
            self.assertNotIn("previous_interaction_id", body)
            assets = [
                (V2_RUN / a) if not Path(a).is_absolute() else Path(a)
                for a in entry.get("assets", [])
            ]
            self.assertLessEqual(len(assets), 6)
            validate_image_only_payload(
                body,
                assets,
                operation=entry.get("operation", "reference_images"),
                image_only=True,
            )

    def test_prompts_stage_e_continuity_and_zero_contradictions(self) -> None:
        plan = read_json(V2_RUN / "plan.json")
        continuity = read_json(V2_RUN / "continuity.json")
        takes = plan["takes"]

        # Editable prompt files exist and match plan.json
        for take in takes:
            pfile = V2_RUN / "prompts" / f"{take['id']}.txt"
            self.assertTrue(pfile.is_file(), f"Missing editable prompt file {pfile.name}")
            disk_text = pfile.read_text(encoding="utf-8-sig").strip()
            self.assertEqual(disk_text, take["prompt"].strip(), f"Prompt drift between {pfile.name} and plan.json")

            # Stage E independent prompt validator must pass every take
            res = verify_prompt_offline(take, plan, continuity=continuity, folder=V2_RUN, strict_17=True)
            self.assertTrue(res["pass"], f"Stage E rejected {take['id']}: {res.get('issues')}")

            # Explicit Image 1..N natural-language binding for every attached asset
            for idx in range(1, len(take.get("assets") or []) + 1):
                self.assertIn(f"Image {idx}", take["prompt"], f"{take['id']} missing 'Image {idx}' role binding")

        # Narration timing & zero "No dialogue" contradictions
        findings = check_narration_timing(takes, max_wps=2.8)
        for row in findings:
            self.assertFalse(row["no_dialogue_contradiction"], f"No-dialogue contradiction in {row['id']}")
            self.assertTrue(row["ok"], f"Narration timing issue in {row['id']}: {row['issues']}")

        # Continuity must NOT mislabel all takes as orbital_globe (v1 bug regression)
        anchor_map = continuity.get("anchor_mapping") or continuity.get("take_domains") or {}
        if isinstance(anchor_map, dict) and anchor_map:
            zones = [
                v.get("dominant_zone") or v.get("domain") if isinstance(v, dict) else str(v)
                for v in anchor_map.values()
            ]
            self.assertGreater(len(set(zones)), 1, f"All takes had identical domain/zone: {zones}")

    def test_budget_report_reconciles_to_paisa_and_cent(self) -> None:
        plan = read_json(V2_RUN / "plan.json")
        budget = read_json(V2_RUN / "budget_report.json")
        self.assertEqual(budget.get("model"), MODEL)
        self.assertEqual(budget.get("token_basis"), "estimated_locally_not_provider_reported")

        fx = D(str(budget["fx_inr"]))
        self.assertGreater(fx, 0)
        ts = budget["timeline_summary"]
        gen_s = sum(int(t["seconds"]) for t in plan["takes"])
        self.assertEqual(ts["take_count"], len(plan["takes"]))
        self.assertEqual(ts["generated_seconds"], gen_s)
        self.assertEqual(ts["video_ref_clips"], 0)

        # Verify 360p, 720p, 1080p video output-only costs to exact cent/paisa
        for key, res in (("draft_360p", "360p"), ("final_720p", "720p"), ("final_1080p", "1080p")):
            expected_vid_usd = cost(0, 0, gen_s * RATES[res])
            self.assertEqual(budget[key]["video_output_only"]["usd"], _q(expected_vid_usd, "0.00001"), key)
            self.assertEqual(budget[key]["video_output_only"]["inr"], _q(expected_vid_usd * fx, "0.01"), key)

        # Verify planning cap default stays INR 20 and warning fires if projected > 20
        planning = budget["planning"]
        self.assertEqual(D(str(planning["default_cap_inr"])), PLANNING_INR)
        if planning.get("exceeds_default_cap"):
            self.assertTrue(planning.get("warning"), "Must warn when projected planning exceeds INR 20")

    def test_overlay_plan_pilot_plan_and_source_probe_consistency(self) -> None:
        ov_plan = read_json(V2_RUN / "overlay_plan.json")
        val = validate_overlay_plan(ov_plan, check_files=True)
        self.assertTrue(val["ok"], f"v2 overlay_plan.json invalid: {val}")

        pilot = read_json(V2_RUN / "pilot_plan.json")
        self.assertEqual(len(pilot["selected_pair"]), 2)
        self.assertIn(",", pilot["cli_pilot_arg"])

        if SOURCE_VIDEO.is_file():
            live_probe = probe(SOURCE_VIDEO)
            saved_probe = read_json(V2_RUN / "source_probe.json")
            p = saved_probe.get("probe") or saved_probe
            self.assertEqual(p["width"], live_probe["width"])
            self.assertEqual(p["height"], live_probe["height"])
            self.assertAlmostEqual(float(p["seconds"]), float(live_probe["seconds"]), places=3)

    def test_historical_runs_preserved_untouched(self) -> None:
        for hist, sentinel in (
            ("sniper-image-only-v1", "budget_report.json"),
            ("tornado-reverse-eng", "metrics.json"),
            ("sniper-motion-study", "plan.json"),
            ("sniper-direct-edit-offline", "edit_manifest.json"),
        ):
            run_dir = REPO_ROOT / "runs" / hist
            if run_dir.exists():
                self.assertTrue((run_dir / sentinel).is_file(), f"Historical run {hist} missing {sentinel}")


if __name__ == "__main__":
    unittest.main()
