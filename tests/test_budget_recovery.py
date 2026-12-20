"""Adversarial offline tests for omni.py budget caps, Decimal accounting, validation, and recovery."""
from __future__ import annotations

import base64
from decimal import Decimal as D
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import config
from config import MODEL, PLANNING_INR, RATES, cost
import omni
from omni import (
    HISTORY_OR_UNCAPPED_RESERVE_USD,
    Session,
    amount,
    build_budget_report,
    build_image_only_request_body,
    effective_planning_inr,
    estimate_planning_budget,
    estimate_request_cost,
    metered,
    planning_stage,
    validate_image_only_payload,
)
from tests._helpers import StrictOfflineGuardMixin, write_png
from zackdclose.planning import read_json, write_json


def _make_args(**overrides) -> SimpleNamespace:
    base = dict(
        plan_only=False,
        dry_run=False,
        approve_planning=True,
        approve_spend=True,
        allow_reference_upload=True,
        image_only=True,
        max_usd=D("20"),
        max_planning_inr=None,
        _current_operation="",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class BudgetAndPreflightTests(StrictOfflineGuardMixin, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        work = TemporaryDirectory(prefix="budget_adv_")
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.png = write_png(self.folder / "ref.png", (100, 120, 140))

    def test_default_planning_cap_stays_inr_20_and_preflight_blocks_before_partial_spend(self) -> None:
        self.assertEqual(PLANNING_INR, D("20"))
        args = _make_args(max_planning_inr=None, max_usd=D("10"))
        self.assertEqual(effective_planning_inr(args), D("20"))

        # 2-batch 11-take planning sequence exceeds INR 20 at FX=92.295
        stages = [
            ("analysis_b1", 4000, 6),
            ("direction_b1", 10000, 6),
            ("verification_b1", 12000, 6),
            ("analysis_b2", 3500, 5),
            ("direction_b2", 9000, 5),
            ("verification_b2", 10000, 5),
        ]
        client = Mock()
        with patch("omni.FX", D("92.295")), patch("omni.FX_DATE", "2026-12-20"):
            session = Session(self.folder, args, client)
            with self.assertRaisesRegex(ValueError, r"Pre-flight INR 20.*--max-planning-inr"):
                session.preflight_planning_cap(stages)
            # Zero partial spend, zero requests submitted, zero ledger rows
            client.interactions.create.assert_not_called()
            self.assertEqual(session.committed(), D(0))
            self.assertEqual(session.planning_spend(), D(0))
            self.assertFalse((self.folder / "cost_log.json").exists())

    def test_explicit_max_planning_inr_override_allows_preflight_and_rejects_invalid_values(self) -> None:
        stages = [
            ("analysis_b1", 4000, 6),
            ("direction_b1", 10000, 6),
            ("verification_b1", 12000, 6),
            ("analysis_b2", 3500, 5),
            ("direction_b2", 9000, 5),
            ("verification_b2", 10000, 5),
        ]
        for bad_cap in (0, -10, "abc", "NaN", True):
            with self.assertRaises(ValueError):
                effective_planning_inr(_make_args(max_planning_inr=bad_cap))

        args = _make_args(max_planning_inr=D("35"), max_usd=D("10"))
        with patch("omni.FX", D("92.295")), patch("omni.FX_DATE", "2026-12-20"):
            session = Session(self.folder, args, Mock())
            report = session.preflight_planning_cap(stages)
            self.assertTrue(report["ok"])
            self.assertTrue(report["exceeds_default_cap"])
            self.assertEqual(report["default_cap_inr"], "20")
            self.assertEqual(report["configured_cap_inr"], "35")
            self.assertGreater(D(report["projected_planning_inr"]), D("20"))
            self.assertLessEqual(D(report["projected_planning_inr"]), D("35"))

            # Still blocks if --max-usd is below projected USD even when INR cap is raised
            tight_usd = Session(self.folder, _make_args(max_planning_inr=D("100"), max_usd=D("0.05")), Mock())
            with self.assertRaisesRegex(ValueError, r"--max-usd"):
                tight_usd.preflight_planning_cap(stages)

    def test_planning_stage_includes_continuity_and_batches(self) -> None:
        self.assertEqual(planning_stage("continuity"), "continuity")
        self.assertEqual(planning_stage("continuity_b1"), "continuity")
        self.assertEqual(planning_stage("analysis_b2"), "analysis")
        self.assertEqual(planning_stage("direction_b3"), "direction")
        self.assertEqual(planning_stage("verification_b4"), "verification")
        self.assertIsNone(planning_stage("qa-shot_001"))
        self.assertIsNone(planning_stage("draft-shot_001-360p"))

    def test_decimal_budget_report_reconciliation_and_warning(self) -> None:
        plan = {
            "fps": 24,
            "frames": 930,
            "takes": [
                {
                    "id": f"shot_{i:03d}",
                    "start": (i - 1) * 84,
                    "end": min(930, i * 84),
                    "seconds": 4,
                    "assets": [f"refs/a_{i}.png", f"refs/b_{i}.png"],
                    "prompt": f"Detailed desert shot {i} with sniper rifle and clean framing.",
                }
                for i in range(1, 12)
            ],
        }
        report = build_budget_report(
            plan,
            fx=D("92.295"),
            fx_date="2026-12-20",
            analysis_image_count=48,
            pilot_take_ids=["shot_001", "shot_002"],
        )
        self.assertEqual(report["model"], MODEL)
        self.assertEqual(report["token_basis"], "estimated_locally_not_provider_reported")
        self.assertEqual(report["timeline_summary"]["take_count"], 11)
        self.assertEqual(report["timeline_summary"]["generated_seconds"], 44)
        self.assertEqual(report["timeline_summary"]["video_ref_clips"], 0)
        self.assertTrue(report["planning"]["exceeds_default_cap"])
        self.assertIn("--max-planning-inr", report["planning"]["warning"])
        self.assertIn("pilot_budget", report)
        self.assertEqual(report["pilot_budget"]["take_ids"], ["shot_001", "shot_002"])
        self.assertEqual(report["pilot_budget"]["generated_seconds"], 8)

        # Verify exact Decimal sum of draft_360p matches individual requests
        expected_360_est = sum(
            estimate_request_cost(
                "gen",
                len(t["prompt"].encode("utf-8")),
                image_count=len(t["assets"]),
                resolution="360p",
                seconds=t["seconds"],
            )["estimate_usd"]
            for t in plan["takes"]
        )
        self.assertEqual(D(report["draft_360p"]["estimated_usd_exact"]), expected_360_est)

    def test_metered_and_zero_actual_amount(self) -> None:
        # Video + thought tokens
        usage = {
            "total_input_tokens": 1000,
            "total_output_tokens": 5000,
            "total_thought_tokens": 200,
            "output_tokens_by_modality": [{"modality": "video", "tokens": 4900}],
        }
        # text = 5000 - 4900 + 200 = 300
        self.assertEqual(metered(usage), cost(1000, 300, 4900))
        # Missing modality breakdown on video returns None (keep conservative reserve)
        self.assertIsNone(metered({"total_input_tokens": 100, "total_output_tokens": 200}, is_text_only=False))
        # Missing modality breakdown on text-only computes exact text rate
        self.assertEqual(
            metered({"total_input_tokens": 100, "total_output_tokens": 200}, is_text_only=True),
            cost(100, 200, 0),
        )
        # Zero actual_usd must NOT fall back to reserve_usd
        self.assertEqual(amount({"actual_usd": "0", "reserve_usd": "1.25"}), D("0"))


class ValidationAndRecoveryTests(StrictOfflineGuardMixin, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        work = TemporaryDirectory(prefix="recovery_adv_")
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.png1 = write_png(self.folder / "r1.png", (200, 100, 50))
        self.png2 = write_png(self.folder / "r2.png", (50, 100, 200))

    def test_image_only_hardening_rejects_model_swap_missing_file_jpeg_audio_extend(self) -> None:
        valid = build_image_only_request_body("Desert shot.", [self.png1], 4, "360p")

        wrong_model = dict(valid, model="gemini-omni-1.1-flash")
        with self.assertRaisesRegex(ValueError, "model"):
            validate_image_only_payload(wrong_model, [self.png1], image_only=True)

        missing_png = self.folder / "does_not_exist.png"
        with self.assertRaisesRegex(ValueError, "existing PNG"):
            validate_image_only_payload(valid, [missing_png], image_only=True)

        with self.assertRaisesRegex(ValueError, "extend"):
            validate_image_only_payload(valid, [self.png1], operation="extend", image_only=True)

        bad_task = dict(valid, generation_config={"video_config": {"task": "edit"}})
        with self.assertRaisesRegex(ValueError, "video_config"):
            validate_image_only_payload(bad_task, [self.png1], image_only=True)

        jpeg_body = dict(valid, input=[{"type": "image", "mime_type": "image/jpeg"}])
        with self.assertRaisesRegex(ValueError, "image/png"):
            validate_image_only_payload(jpeg_body, [], image_only=True)

        audio_body = dict(valid, input=[{"type": "audio", "mime_type": "audio/wav"}])
        with self.assertRaisesRegex(ValueError, "audio"):
            validate_image_only_payload(audio_body, [], image_only=True)

        bad_b64_body = dict(
            valid,
            input=[{"type": "image", "mime_type": "image/png", "data": base64.b64encode(b"NOTAPNGDATA12345").decode()}],
        )
        with self.assertRaisesRegex(ValueError, "PNG signature"):
            validate_image_only_payload(bad_b64_body, [], image_only=True)

    def test_non_image_only_rejects_invalid_resolution_and_duration_and_dry_run_qa(self) -> None:
        client = Mock()
        args = _make_args(image_only=False)
        session = Session(self.folder, args, client)
        with self.assertRaisesRegex(ValueError, "resolution"):
            session.call("draft", "prompt", [], self.folder / "out.mp4", "480p", 5)
        with self.assertRaisesRegex(ValueError, "range|duration"):
            session.call("draft", "prompt", [], self.folder / "out.mp4", "360p", 0)
        with self.assertRaisesRegex(ValueError, "integer"):
            session.call("draft", "prompt", [], self.folder / "out.mp4", "360p", True)

        dry_qa = Session(self.folder, _make_args(dry_run=True), client)
        with self.assertRaisesRegex(ValueError, "Offline mode"):
            dry_qa.call("qa-shot_001", "inspect", [], self.folder / "qa.txt")
        client.interactions.create.assert_not_called()

    def test_pre_id_http_rejections_release_and_retry_while_ambiguous_errors_stay_locked(self) -> None:
        # 1. Pre-ID HTTP 400 and 429 via `.response.status_code` (APIStatusError style) release reservation
        for code in (400, 429):
            sub = self.folder / f"rej_{code}"
            sub.mkdir()
            err = type("APIStatusError", (Exception,), {"response": SimpleNamespace(status_code=code)})()
            client = Mock()
            client.interactions.create.side_effect = err
            session = Session(sub, _make_args(), client)
            with self.assertRaisesRegex(ValueError, "APIStatusError"):
                session.call("draft-shot_001-360p", "prompt", [self.png1], sub / "out.mp4", "360p", 3)
            self.assertEqual(session.committed(), D(0))
            self.assertEqual(session.rows[0]["status"], "failed")
            self.assertTrue(session.rows[0]["rejected"])
            self.assertEqual(session.rows[0]["error_code"], code)

            # Explicit retry now succeeds without duplicate-key blockage
            client.interactions.create.side_effect = None
            client.interactions.create.return_value = SimpleNamespace(
                id=f"ok_{code}",
                status="completed",
                usage=None,
                output_video=SimpleNamespace(data=base64.b64encode(b"fakevid").decode()),
            )
            with patch("omni.probe"):
                res_id = Session(sub, _make_args(), client).call(
                    "draft-shot_001-360p", "prompt", [self.png1], sub / "out.mp4", "360p", 3
                )
            self.assertEqual(res_id, f"ok_{code}")
            self.assertEqual(client.interactions.create.call_count, 2)

        # 2. Ambiguous HTTP 408 / 503 / TimeoutError stay locked in `submitting`
        for label, exc in (
            ("http408", type("APIStatusError", (Exception,), {"status_code": 408})()),
            ("http503", type("APIStatusError", (Exception,), {"status_code": 503})()),
            ("timeout", TimeoutError("socket read timed out")),
        ):
            sub = self.folder / f"amb_{label}"
            sub.mkdir()
            client = Mock()
            client.interactions.create.side_effect = exc
            session = Session(sub, _make_args(), client)
            with self.assertRaises(ValueError):
                session.call("draft-shot_001-360p", "prompt", [self.png1], sub / "out.mp4", "360p", 3)
            self.assertEqual(session.rows[0]["status"], "submitting")
            self.assertGreater(session.committed(), D(0))
            self.assertTrue(session.has_unconfirmed_submissions())
            # Second call is blocked without contacting provider again
            client.interactions.create.side_effect = None
            with self.assertRaisesRegex(ValueError, "Unconfirmed"):
                Session(sub, _make_args(), client).call(
                    "draft-shot_001-360p", "prompt", [self.png1], sub / "out.mp4", "360p", 3
                )
            client.interactions.create.assert_called_once()

    def test_duplicate_charge_prevention_prompt_change_and_crash_recovery(self) -> None:
        client = Mock()
        # First attempt interrupts after receiving an interaction_id
        interrupted = type("ContinuationInterruptedError", (Exception,), {"interaction_id": "inter_99"})()
        client.interactions.create.side_effect = interrupted
        with self.assertRaises(ValueError):
            Session(self.folder, _make_args(), client).call(
                "draft-shot_001-360p", "original prompt", [self.png1], self.folder / "s1.mp4", "360p", 3
            )
        rows = read_json(self.folder / "cost_log.json")
        self.assertEqual(rows[0]["status"], "pending")
        self.assertEqual(rows[0]["id"], "inter_99")

        # Trying a DIFFERENT prompt while inter_99 is pending is blocked
        with self.assertRaisesRegex(ValueError, "Resume the pending"):
            Session(self.folder, _make_args(), client).call(
                "draft-shot_001-360p", "edited prompt", [self.png1], self.folder / "s1.mp4", "360p", 3
            )

        # Resume polls interactions.get without calling create again; simulate probe crash cleaning .partial
        client.interactions.get.return_value = SimpleNamespace(
            id="inter_99",
            status="completed",
            usage=None,
            output_video=SimpleNamespace(data=base64.b64encode(b"corrupt").decode()),
        )
        with patch("omni.probe", side_effect=ValueError("invalid mp4")):
            with self.assertRaises(ValueError):
                Session(self.folder, _make_args(), client).call(
                    "draft-shot_001-360p", "original prompt", [self.png1], self.folder / "s1.mp4", "360p", 3
                )
        self.assertFalse((self.folder / "s1.partial.mp4").exists())
        self.assertEqual(read_json(self.folder / "cost_log.json")[0]["status"], "pending")

        # Next resume succeeds, saves s1.mp4, and subsequent call reuses cached clip with 0 new API calls
        with patch("omni.probe"):
            res1 = Session(self.folder, _make_args(), client).call(
                "draft-shot_001-360p", "original prompt", [self.png1], self.folder / "s1.mp4", "360p", 3
            )
            res2 = Session(self.folder, _make_args(), client).call(
                "draft-shot_001-360p", "original prompt", [self.png1], self.folder / "s1.mp4", "360p", 3
            )
        self.assertEqual(res1, "inter_99")
        self.assertEqual(res2, "inter_99")
        client.interactions.create.assert_called_once()
        self.assertEqual(client.interactions.get.call_count, 2)

        # Tampering with cached s1.mp4 must NOT silently re-bill
        (self.folder / "s1.mp4").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "Cached media changed"):
            Session(self.folder, _make_args(), client).call(
                "draft-shot_001-360p", "original prompt", [self.png1], self.folder / "s1.mp4", "360p", 3
            )

    def test_corrupt_ledger_blocks_session_init(self) -> None:
        (self.folder / "cost_log.json").write_text("{not valid json", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Corrupt ledger"):
            Session(self.folder, _make_args(), Mock())


if __name__ == "__main__":
    unittest.main()
