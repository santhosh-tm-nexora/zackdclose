"""Real google-genai SDK request serialization tests with intercepted HTTP/socket transport.

Proves offline that:
1. Real `omni.create_client()` disables SDK automatic retries (`max_retries == 0`).
2. Wire payloads serialized by `google-genai` Interactions API match the official schema
   for text planning, multi-image video generation, and 2-image boundary interpolation.
3. `omni.Session.call()` routes image-only PNG payloads cleanly through the real SDK
   without leaking `path` keys, video inputs, or `previous_interaction_id`.
4. Unsupported top-level SDK parameters fail locally BEFORE any HTTP transport call.
5. Zero outbound network/socket traffic occurs.
"""
from __future__ import annotations

import base64
from decimal import Decimal
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from config import MODEL, ROOT
from omni import Session, create_client
from pipeline import parser
from tests._helpers import StrictOfflineGuardMixin, write_png


class _TransportIntercepted(RuntimeError):
    """Sentinel raised inside mocked httpx2.Client.send after capturing wire request."""


def _import_sdk():
    sdk_dir = str(ROOT / ".sdk")
    if (ROOT / ".sdk").is_dir() and sdk_dir not in sys.path:
        sys.path.insert(0, sdk_dir)
    import httpx2 as httpx
    from google import genai
    return httpx, genai


def _extract_input_items(payload: dict) -> list[dict]:
    """Extract normalized content blocks from Interactions API wire payload."""
    inp = payload.get("input")
    if not isinstance(inp, list):
        return []
    items: list[dict] = []
    for elem in inp:
        if isinstance(elem, dict) and isinstance(elem.get("content"), list):
            items.extend(elem["content"])
        elif isinstance(elem, dict):
            items.append(elem)
    return items


class SDKTests(StrictOfflineGuardMixin, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        try:
            self.httpx, self.genai = _import_sdk()
        except ImportError:
            self.skipTest("Optional google-genai / httpx2 dependency missing")
        work = TemporaryDirectory(prefix="sdk_wire_")
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.png1 = write_png(self.folder / "ref_01.png", (180, 140, 90))
        self.png2 = write_png(self.folder / "ref_02.png", (90, 130, 190))

    def test_serialization_text_and_video_formats(self) -> None:
        b64_png1 = base64.b64encode(self.png1.read_bytes()).decode("ascii")
        b64_png2 = base64.b64encode(self.png2.read_bytes()).decode("ascii")

        with patch.dict(os.environ, {"GEMINI_API_KEY": "offline-test-key"}), patch.object(
            self.httpx.Client,
            "send",
            side_effect=_TransportIntercepted("intercepted"),
        ) as send:
            client = create_client()
            try:
                self.assertEqual(client.interactions.sdk_configuration.retry_config.max_retries, 0)

                cases = [
                    (
                        "planning_text_with_png",
                        {
                            "model": MODEL,
                            "input": [
                                {"type": "text", "text": "Analyze chronological contact sheet."},
                                {"type": "image", "mime_type": "image/png", "data": b64_png1},
                            ],
                            "response_format": {"type": "text"},
                            "generation_config": {"max_output_tokens": 2400},
                            "background": True,
                            "store": True,
                        },
                    ),
                    (
                        "video_360p_multi_image",
                        {
                            "model": MODEL,
                            "input": [
                                {"type": "text", "text": "Image 1 is opening frame. Image 2 is closing frame."},
                                {"type": "image", "mime_type": "image/png", "data": b64_png1},
                                {"type": "image", "mime_type": "image/png", "data": b64_png2},
                            ],
                            "response_format": {
                                "type": "video",
                                "resolution": "360p",
                                "duration": "5s",
                                "aspect_ratio": "9:16",
                            },
                            "background": True,
                            "store": True,
                        },
                    ),
                    (
                        "video_720p_boundary",
                        {
                            "model": MODEL,
                            "input": [
                                {"type": "text", "text": "Image 1 is first frame; Image 2 is last frame."},
                                {"type": "image", "mime_type": "image/png", "data": b64_png1},
                                {"type": "image", "mime_type": "image/png", "data": b64_png2},
                            ],
                            "response_format": {
                                "type": "video",
                                "resolution": "720p",
                                "duration": "10s",
                                "aspect_ratio": "9:16",
                            },
                            "background": True,
                            "store": True,
                        },
                    ),
                ]

                for label, body in cases:
                    with self.subTest(case=label):
                        send.reset_mock()
                        with self.assertRaises(_TransportIntercepted):
                            client.interactions.create(**body)
                        send.assert_called_once()
                        request = send.call_args.args[0]
                        self.assertEqual(request.method, "POST")
                        self.assertIn("/interactions", str(request.url))
                        payload = json.loads(request.content.decode("utf-8"))
                        self.assertEqual(payload["model"], MODEL)
                        self.assertEqual(payload["response_format"], body["response_format"])
                        self.assertTrue(payload["background"])
                        self.assertTrue(payload["store"])
                        self.assertNotIn("previous_interaction_id", payload)
                        if "generation_config" in body:
                            self.assertEqual(
                                payload["generation_config"]["max_output_tokens"],
                                body["generation_config"]["max_output_tokens"],
                            )
                        items = _extract_input_items(payload)
                        img_items = [it for it in items if it.get("type") == "image"]
                        vid_items = [it for it in items if it.get("type") == "video"]
                        self.assertEqual(vid_items, [])
                        self.assertGreaterEqual(len(img_items), 1)
                        for img in img_items:
                            self.assertEqual(img.get("mime_type"), "image/png")
                            self.assertNotIn("path", img)
                            raw = base64.b64decode(img["data"])
                            self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
            finally:
                client.close()

    def test_unsupported_sdk_params_rejected_before_transport(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": "offline-test-key"}), patch.object(
            self.httpx.Client,
            "send",
            side_effect=_TransportIntercepted("should not send"),
        ) as send:
            client = create_client()
            try:
                for bad_kwargs in (
                    {"model": MODEL, "prompt": "wrong key"},
                    {"model": MODEL, "input": "hi", "duration": "5s"},
                    {"model": MODEL, "input": "hi", "video_format": {"resolution": "720p"}},
                ):
                    send.reset_mock()
                    with self.assertRaises((TypeError, ValueError)):
                        client.interactions.create(**bad_kwargs)
                    send.assert_not_called()
            finally:
                client.close()

    def test_session_call_end_to_end_wire_serialization(self) -> None:
        args = parser().parse_args([
            "--resume",
            "sdk-session",
            "--image-only",
            "--approve-spend",
            "--allow-reference-upload",
            "--max-usd",
            "10",
        ])
        with patch.dict(os.environ, {"GEMINI_API_KEY": "offline-test-key"}), patch(
            "omni.FX", Decimal("92.295")
        ), patch("omni.FX_DATE", "2026-12-20"), patch.object(
            self.httpx.Client,
            "send",
            side_effect=_TransportIntercepted("captured"),
        ) as send:
            session = Session(self.folder, args)
            with self.assertRaisesRegex(ValueError, "_TransportIntercepted"):
                session.call(
                    "draft-shot_001-360p",
                    "Image 1 is the opening frame. Image 2 is the closing frame.",
                    [self.png1, self.png2],
                    self.folder / "draft.mp4",
                    "360p",
                    5,
                )
            send.assert_called_once()
            payload = json.loads(send.call_args.args[0].content.decode("utf-8"))
            self.assertEqual(payload["model"], MODEL)
            self.assertEqual(
                payload["response_format"],
                {"type": "video", "duration": "5s", "resolution": "360p", "aspect_ratio": "9:16"},
            )
            self.assertNotIn("previous_interaction_id", payload)
            items = _extract_input_items(payload)
            self.assertEqual(len([i for i in items if i.get("type") == "image"]), 2)
            self.assertEqual([i for i in items if i.get("type") == "video"], [])
            # Ambiguous transport interruption must stay locked as submitting (no silent release)
            self.assertEqual(session.rows[0]["status"], "submitting")
            if session.client is not None:
                session.client.close()


if __name__ == "__main__":
    unittest.main()
