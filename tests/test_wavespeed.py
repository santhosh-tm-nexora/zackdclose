"""Offline tests for WaveSpeed provider selection, payload mapping, and ledger safety."""
import base64
import json
import os
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import config
import omni
from tests._helpers import StrictOfflineGuardMixin, write_png


class WaveSpeedIntegrationTests(StrictOfflineGuardMixin, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        work = TemporaryDirectory(prefix="wavespeed_test_")
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.png1 = write_png(self.folder / "refs" / "f1.png", (100, 120, 140))
        self.png2 = write_png(self.folder / "refs" / "f2.png", (110, 130, 150))
        self.png3 = write_png(self.folder / "refs" / "f3.png", (120, 140, 160))
        self.gen_mp4 = self.folder / "synth.mp4"
        import subprocess
        subprocess.run(
            [
                config.FFMPEG, "-y", "-f", "lavfi", "-i", "color=c=black:s=360x640:r=24:d=3",
                "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "3",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(self.gen_mp4),
            ],
            check=True, capture_output=True,
        )
        self.gen_bytes = self.gen_mp4.read_bytes()

    def test_create_client_prefers_wavespeed_when_both_keys_present(self) -> None:
        with patch.dict(
            os.environ,
            {"WAVESPEED_API_KEY": "ws_test_key", "GEMINI_API_KEY": "gem_test_key", "OMNI_PROVIDER": ""},
            clear=False,
        ):
            client = omni.create_client()
            self.assertIsInstance(client, omni.WaveSpeedClient)

        with patch.dict(
            os.environ,
            {"WAVESPEED_API_KEY": "ws_test_key", "GEMINI_API_KEY": "gem_test_key", "OMNI_PROVIDER": "google"},
            clear=False,
        ):
            client = omni.create_client()
            self.assertNotIsInstance(client, omni.WaveSpeedClient)

    def test_config_env_allowlist_includes_wavespeed(self) -> None:
        text = (Path(config.ROOT) / "config.py").read_text(encoding="utf-8")
        self.assertIn("WAVESPEED_API_KEY", text)
        self.assertIn("OMNI_PROVIDER", text)

    def test_wavespeed_reference_and_boundary_payloads_and_ledger(self) -> None:
        ws = omni.WaveSpeedClient("ws_test_key")
        calls = []

        def fake_req(method, url, payload=None):
            calls.append((method, url, payload))
            if method == "POST":
                return {"data": {"id": "pred_123"}}
            return {"data": {"status": "completed", "outputs": ["https://cdn.example.com/out.mp4"]}}

        fake_resp = Mock()
        fake_resp.read.return_value = self.gen_bytes
        fake_resp.__enter__ = lambda s: fake_resp
        fake_resp.__exit__ = lambda s, *a: None

        with patch.object(ws.interactions, "_request_json", side_effect=fake_req), patch(
            "urllib.request.urlopen", return_value=fake_resp
        ):
            args = SimpleNamespace(
                plan_only=False,
                dry_run=False,
                approve_planning=False,
                approve_spend=True,
                allow_reference_upload=True,
                image_only=True,
                max_usd=D("5.00"),
                max_planning_inr=None,
            )
            session = omni.Session(self.folder, args, ws)
            out_path = self.folder / "draft_shot_002.mp4"
            with patch("omni.FX", D("92.295")), patch("omni.FX_DATE", "2026-12-20"):
                tid = session.call(
                    "draft-shot_002-360p",
                    "Desert ridge tracking shot.",
                    [self.png1, self.png2, self.png3],
                    out_path,
                    resolution="360p",
                    seconds=3,
                )
            self.assertEqual(tid, "pred_123")
            self.assertTrue(out_path.is_file())
            self.assertTrue(calls[0][1].endswith("/google/gemini-omni-1.2-flash/reference-to-video"))
            self.assertEqual(len(calls[0][2]["images"]), 3)
            ledger = json.loads((self.folder / "cost_log.json").read_text(encoding="utf-8"))
            self.assertEqual(ledger[0]["provider"], "wavespeed")
            self.assertEqual(ledger[0]["status"], "done")
