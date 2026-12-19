"""Run real SDK request serialization with HTTP and socket traffic intercepted."""
import json
import os
import sys
import unittest
from unittest.mock import patch

from config import ROOT, MODEL
from omni import create_client


class SDKTests(unittest.TestCase):
    def test_serialization(self):
        sys.path.insert(0, str(ROOT/".sdk"))
        try:
            import httpx2 as httpx
            from google import genai
        except ImportError:
            self.skipTest("Optional google-genai dependency missing")
        with patch.dict(os.environ, {"GEMINI_API_KEY":"offline"}), patch("socket.socket.connect",
                side_effect=AssertionError("Network disabled")), patch.object(
                httpx.Client,"send",side_effect=RuntimeError("offline")) as send:
            client = create_client()
            self.assertEqual(client.interactions.sdk_configuration.retry_config.max_retries,0)
            for fmt in (dict(type="text"),dict(type="video", resolution="360p", duration="3s",aspect_ratio="9:16")):
                send.reset_mock()
                with self.assertRaises(Exception):
                    client.interactions.create(model=MODEL,input=[dict(type="text",text="local test")],
                                               response_format=fmt,background=True,store=True)
                send.assert_called_once()
                payload = json.loads(send.call_args.args[0].content)
                self.assertEqual(payload["model"],MODEL)
                self.assertEqual(payload["response_format"],fmt)
            client.close()

