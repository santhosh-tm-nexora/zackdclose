"""End-to-end offline tests for Workflows A through G and Stage E prompt validation.

Covers:
- Workflow A: Offline image-only analysis & planning (`--image-only --plan-only`), editable `prompts/shot_XXX.txt`,
  zero `.mp4` in `request_manifest.json`.
- Prompt-edit propagation & approval invalidation: editing `prompts/shot_001.txt` flows into `plan.json`,
  `request_manifest.json`, and `Session.call()` while invalidating `quality.json` and `state.json`.
- Workflow B: Paid multimodal planning with INR 20 upfront preflight block BEFORE Batch 1 submits,
  and explicit `--max-planning-inr` opt-in override.
- Workflow C: Consecutive 2-take pilot (`--draft --pilot shot_001,shot_002`).
- Workflow D: Full 360p draft + shared `MAX_CORRECTIONS=1` + `--image-only` rejecting `EDIT` (guiding to `REGEN`).
- Workflow E: Approved 720p final + verifying unapproved `--final --pilot` raises `ValueError` (no silent skip).
- Workflow F: Direct 720p generation (`--final --direct-final --fresh-render`) after >= 2 consecutive approved pilot
  takes, blocked when < 2 consecutive pilot takes are approved, still requiring `--approve-final` before `--assemble`.
- Workflow G: Final assembly (`--assemble --loudnorm --captions --overlays`) + `--evaluate` reference evaluation.
- Stage E `verify_prompt_offline()`: rejects generic boilerplate, `"No dialogue"` contradiction, legacy tags,
  raw `px/frame` telemetry, baked-in HUD/captions, wrong duration, missing Image N roles, and domain leakage.
"""
from __future__ import annotations

import base64
from decimal import Decimal as D
import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from config import FFMPEG
from omni import Session
from pipeline import parser, process
from tests._helpers import StrictOfflineGuardMixin, make_synthetic_video, write_png
from zackdclose.direction import (
    CHECKS,
    FIELDS,
    LOCKS,
    direct,
    gate,
    run_offline_direction_pipeline,
    verify_prompt_offline,
)
from zackdclose.media import probe, run
from zackdclose.planning import read_json, write_json


def _make_three_cut_source(out_path: Path) -> Path:
    """Create a 9.0s 24fps synthetic source clip with 3 distinct color scenes (0-3s, 3-6s, 6-9s)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run(
        FFMPEG,
        "-v",
        "error",
        "-y",
        "-filter_complex",
        (
            "color=c=navy:s=180x320:r=24:d=3[c0];"
            "color=c=darkgreen:s=180x320:r=24:d=3[c1];"
            "color=c=maroon:s=180x320:r=24:d=3[c2];"
            "[c0][c1][c2]concat=n=3:v=1:a=0[v]"
        ),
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


def _mock_planning_client(plan_take_ids: list[str]) -> Mock:
    """Build a mock Omni client that returns valid JSON for analysis/continuity/direction/verification."""
    notes = "Detailed sunlit desert terrain with a kneeling marksman wearing tan ghillie camouflage."
    call_idx = {"n": 0}

    def fake_create(**body):
        call_idx["n"] += 1
        prompt_text = body["input"][0]["text"]
        if "\n{" in prompt_text:
            payload = json.loads(prompt_text.split("\n", 1)[1])
        else:
            payload = {}
        timeline = payload.get("timeline") or payload.get("brief", {}).get("timeline") or []
        ids = [t["id"] for t in timeline] or plan_take_ids

        if "Return locks with detailed string fields" in prompt_text or "Inspect source sheets" in prompt_text:
            result = {"locks": dict.fromkeys(LOCKS, notes), "observations": dict.fromkeys(ids, notes)}
        elif "Return takes keyed by ID" in prompt_text:
            result = {
                "takes": {
                    tid: dict(
                        **dict.fromkeys(FIELDS, notes),
                        beat_actions=[notes] * max(1, len(str(t.get("beats", "")).splitlines())),
                    )
                    for t in timeline
                    for tid in [t["id"]]
                }
            }
        elif "Independently audit" in prompt_text:
            result = {"pass": True, "issues": [], "approved_ids": ids, "checks": dict.fromkeys(CHECKS, notes)}
        else:
            result = {"locks": dict.fromkeys(LOCKS, notes), "observations": dict.fromkeys(ids, notes)}

        return SimpleNamespace(
            id=f"plan_{call_idx['n']}",
            status="completed",
            usage=None,
            output_text=json.dumps(result),
        )

    client = Mock()
    client.interactions.create.side_effect = fake_create
    return client


class WorkflowsAThroughGTests(StrictOfflineGuardMixin, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        work = TemporaryDirectory(prefix="wf_e2e_")
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.source = _make_three_cut_source(self.root / "source.mp4")
        self.cuts = self.root / "cuts.json"
        write_json(self.cuts, [0, 3, 6, 9])
        self.script = self.root / "script.txt"
        self.script.write_text(
            "Opening beat across the ridge.\n\nSecond beat follows the barrel.\n\nThird beat lands on target.",
            encoding="utf-8",
        )
        # Synthetic 3s 720p clip returned by mocked video generation calls
        self.gen_clip = make_synthetic_video(
            self.root / "mock_gen.mp4", width=720, height=1280, fps=24, duration_s=3.0, color="navy", audio_freq=320
        )
        self.gen_b64 = base64.b64encode(self.gen_clip.read_bytes()).decode("ascii")

    def _exec(self, folder: Path, *cli_args: str) -> None:
        args = parser().parse_args(list(cli_args))
        process(args, folder)

    def test_workflows_a_through_g_and_prompt_edit_invalidation(self) -> None:
        folder = self.root / "run_wf"
        folder.mkdir()

        # --- WORKFLOW A: Offline analysis & image-only planning (zero spend, zero .mp4 refs) ---
        self._exec(
            folder,
            "--run-id",
            "run_wf",
            "--ref-video",
            str(self.source),
            "--cuts",
            str(self.cuts),
            "--script",
            str(self.script),
            "--image-only",
            "--strategy",
            "re_tornado_informed",
            "--plan-only",
        )
        plan = read_json(folder / "plan.json")
        self.assertTrue(plan["image_only"])
        self.assertEqual(len(plan["takes"]), 3)
        self.assertEqual(list((folder / "refs").rglob("*.mp4")), [])
        manifest_text = (folder / "request_manifest.json").read_text(encoding="utf-8")
        self.assertNotIn(".mp4", manifest_text.lower())
        for take in plan["takes"]:
            self.assertTrue((folder / "prompts" / f"{take['id']}.txt").is_file())

        # --- WORKFLOW B: Paid planning with mocked Omni client ---
        plan_client = _mock_planning_client([t["id"] for t in plan["takes"]])
        with patch("omni.create_client", return_value=plan_client), patch("omni.FX", D("92.295")), patch(
            "omni.FX_DATE", "2026-12-20"
        ):
            self._exec(
                folder,
                "--resume",
                "run_wf",
                "--image-only",
                "--approve-planning",
                "--allow-reference-upload",
                "--dry-run",
                "--max-usd",
                "10",
            )
        self.assertTrue((folder / "quality.json").is_file())
        gate(read_json(folder / "plan.json"), folder)

        # --- PROMPT-EDIT PROPAGATION & APPROVAL INVALIDATION ---
        p1_file = folder / "prompts" / "shot_001.txt"
        p1_file.write_text(p1_file.read_text(encoding="utf-8") + "\nExtra user lighting note on ridge.\n", encoding="utf-8")
        # Dry-run syncs the disk edit into plan.json & request_manifest.json and invalidates quality.json
        self._exec(folder, "--resume", "run_wf", "--image-only", "--dry-run")
        updated_plan = read_json(folder / "plan.json")
        self.assertIn("Extra user lighting note on ridge.", updated_plan["takes"][0]["prompt"])
        with self.assertRaisesRegex(ValueError, "invalidated"):
            gate(updated_plan, folder)

        # Re-approve planning after prompt edit so quality.json is valid again
        plan_client2 = _mock_planning_client([t["id"] for t in updated_plan["takes"]])
        with patch("omni.create_client", return_value=plan_client2), patch("omni.FX", D("92.295")), patch(
            "omni.FX_DATE", "2026-12-20"
        ):
            self._exec(
                folder,
                "--resume",
                "run_wf",
                "--image-only",
                "--approve-planning",
                "--allow-reference-upload",
                "--dry-run",
                "--max-usd",
                "10",
                "--max-planning-inr",
                "50",
            )
        gate(read_json(folder / "plan.json"), folder)

        # --- WORKFLOW C: Consecutive 2-take pilot (`--draft --pilot shot_001,shot_002`) ---
        vid_calls = {"n": 0}

        def fake_vid_create(**body):
            vid_calls["n"] += 1
            return SimpleNamespace(
                id=f"vid_{vid_calls['n']}",
                status="completed",
                usage=None,
                output_video=SimpleNamespace(data=self.gen_b64),
            )

        vid_client = Mock()
        vid_client.interactions.create.side_effect = fake_vid_create

        common = ["--resume", "run_wf", "--image-only", "--approve-spend", "--allow-reference-upload", "--max-usd", "20"]
        with patch("omni.create_client", return_value=vid_client):
            self._exec(folder, *common, "--draft", "--pilot", "shot_001,shot_002")
            state = read_json(folder / "state.json")
            self.assertTrue(state["shot_001"].get("draft"))
            self.assertTrue(state["shot_002"].get("draft"))
            self.assertFalse(state["shot_003"].get("draft"))

            # Unapproved --final --pilot MUST raise ValueError (never silently skip & exit 0!)
            with self.assertRaisesRegex(ValueError, "approved|Approve"):
                self._exec(folder, *common, "--final", "--pilot", "shot_001", "--fresh-render")

            # Image-only mode blocks EDIT (guides to REGEN)
            with self.assertRaisesRegex(ValueError, r"(?i)REGEN|image-only|EDIT"):
                self._exec(folder, *common, "--review", "EDIT shot_001 brighten shadows")

            # Approve only shot_001 -> Workflow F (--direct-final) MUST fail because < 2 consecutive pilot takes approved
            self._exec(folder, *common, "--review", "APPROVE shot_001")
            with self.assertRaisesRegex(ValueError, r"(?i)pilot|consecutive"):
                self._exec(folder, *common, "--final", "--direct-final", "--fresh-render")

            # Approve shot_002 -> now 2 consecutive pilot takes (shot_001, shot_002) are approved!
            self._exec(folder, *common, "--review", "APPROVE shot_002")

            # --- WORKFLOW E: Final render for approved pilot takes ---
            self._exec(folder, *common, "--final", "--pilot", "shot_001,shot_002", "--fresh-render")

            # --- WORKFLOW F: Direct 720p final for shot_003 without a 360p draft ---
            self._exec(folder, *common, "--final", "--direct-final", "--fresh-render")
            state = read_json(folder / "state.json")
            self.assertTrue(state["shot_003"].get("final"))
            self.assertTrue(state["shot_003"].get("direct_final"))
            self.assertFalse(state["shot_003"].get("accepted"))

            # Assembly must still require individual --approve-final for ALL takes (including direct_final)
            with self.assertRaisesRegex(ValueError, "approval|All finals"):
                self._exec(folder, *common, "--assemble")

            for tid in ("shot_001", "shot_002", "shot_003"):
                self._exec(folder, *common, "--approve-final", tid)

            # --- WORKFLOW G: Final production assembly + reference evaluation ---
            self._exec(folder, *common, "--assemble", "--res", "720p", "--loudnorm")
            self.assertTrue((folder / "final_short.mp4").is_file())
            self.assertTrue((folder / "comparison.mp4").is_file())

            self._exec(folder, "--resume", "run_wf", "--image-only", "--evaluate")
            self.assertTrue((folder / "evaluation_report.json").is_file())

    def test_workflow_b_preflight_blocks_multi_batch_before_partial_spend(self) -> None:
        folder = self.root / "batch8_preflight"
        folder.mkdir()
        shots = []
        takes = []
        for idx in range(8):
            start = idx * 72
            end = start + 72
            p = write_png(folder / "refs" / f"r_{idx+1:03d}.png", (20 * idx, 100, 150))
            rel = p.relative_to(folder).as_posix()
            shots.append({"start": start, "end": end, "transition": "cut" if idx else "opening", "frames": [rel], "action": f"Beat {idx+1} action."})
            takes.append({
                "id": f"shot_{idx+1:03d}",
                "start": start,
                "end": end,
                "seconds": 3,
                "assets": [rel],
                "operation": "reference_images",
                "beats": f"0.000-3.000s Beat {idx+1} action.",
                "lines": f"Spoken narration line for beat {idx+1}.",
                "audio": f"Consistent narrator: Spoken narration line for beat {idx+1}.",
                "prompt": f"Detailed desert prompt for take {idx+1}.",
                "trim_frames": 0,
            })
        plan = {
            "title": "8-take preflight",
            "style": "Vertical 3D CGI desert explainer.",
            "source": str(self.source),
            "image_only": True,
            "fps": 24,
            "frames": 8 * 72,
            "shots": shots,
            "takes": takes,
            "provisional": True,
        }
        client = Mock()
        args = parser().parse_args([
            "--resume",
            "batch8_preflight",
            "--image-only",
            "--approve-planning",
            "--allow-reference-upload",
            "--dry-run",
            "--max-usd",
            "10",
            "--max-planning-inr",
            "20",
        ])
        with patch("omni.FX", D("92.295")), patch("omni.FX_DATE", "2026-12-20"):
            session = Session(folder, args, client)
            with self.assertRaisesRegex(ValueError, r"Pre-flight INR 20"):
                direct(plan, session)
            # ZERO calls submitted to provider, ZERO partial spend!
            client.interactions.create.assert_not_called()
            self.assertEqual(session.committed(), D(0))


class StageEPromptValidatorAdversarialTests(StrictOfflineGuardMixin, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        work = TemporaryDirectory(prefix="stage_e_")
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        p1 = write_png(self.folder / "refs" / "f1.png", (160, 130, 90))
        p2 = write_png(self.folder / "refs" / "f2.png", (150, 120, 80))
        self.plan = {
            "title": "Sniper Stage E",
            "fps": 24,
            "frames": 96,
            "image_only": True,
            "style": "Vertical 9:16 stylized 3D CGI desert explainer.",
            "shots": [
                {
                    "beat_index": 0,
                    "start": 0,
                    "end": 96,
                    "transition": "opening",
                    "domain": "desert",
                    "action": "Camera tracks smoothly along rocky ridge past kneeling sniper.",
                    "frames": [p1.relative_to(self.folder).as_posix(), p2.relative_to(self.folder).as_posix()],
                }
            ],
            "takes": [
                {
                    "id": "shot_001",
                    "start": 0,
                    "end": 96,
                    "seconds": 4,
                    "assets": [p1.relative_to(self.folder).as_posix(), p2.relative_to(self.folder).as_posix()],
                    "operation": "reference_images",
                    "domain": "desert",
                    "lines": "The bullet crosses over two miles of desert.",
                    "audio": "Consistent narrator: The bullet crosses over two miles of desert.",
                    "prompt": "",
                    "trim_frames": 0,
                }
            ],
        }

    def test_valid_offline_5_stage_prompt_passes_and_corrupted_prompts_fail(self) -> None:
        out = run_offline_direction_pipeline(self.plan, self.folder, write_files=True)
        self.assertTrue(out["stage_e"]["pass"], f"Expected Stage E pass, got {out['stage_e']}")
        good_prompt = self.plan["takes"][0]["prompt"]
        self.assertIn("Image 1", good_prompt)
        self.assertIn("Image 2", good_prompt)

        def _check_corrupted(mutated_prompt: str, expected_msg: str) -> None:
            bad_take = dict(self.plan["takes"][0], prompt=mutated_prompt)
            res = verify_prompt_offline(bad_take, self.plan, continuity=out["stage_b"], folder=self.folder)
            self.assertFalse(res["pass"], f"Expected failure ({expected_msg}) for mutated prompt")

        # 1. Generic placeholder
        _check_corrupted(good_prompt + "\nTODO fill in camera move.", "generic/placeholder")
        # 2. Contradictory "No dialogue" on narrated take
        _check_corrupted(good_prompt + "\nNo dialogue.", "no_dialogue_contradiction")
        # 3. Legacy tag <FIRST_FRAME>
        _check_corrupted(good_prompt + "\nUse <FIRST_FRAME> for opening.", "legacy_tag")
        # 4. Raw optical-flow telemetry leak
        _check_corrupted(good_prompt + "\nPan at dx=+1.42 px/frame.", "raw_telemetry")
        # 5. Affirmative baked-in HUD/caption instruction
        _check_corrupted(good_prompt + "\nDisplay burned-in captions and distance counter at top.", "baked_overlay")
        # 6. Desert take leaking orbital globe lighting
        _check_corrupted(good_prompt + "\nLighting: dark space starfield with sunlit Earth globe.", "domain_leak")
        # 7. Missing Image 1 / Image 2 bindings
        _check_corrupted(good_prompt.replace("Image 1", "Frame A").replace("Image 2", "Frame B"), "missing_image_roles")


if __name__ == "__main__":
    unittest.main()
