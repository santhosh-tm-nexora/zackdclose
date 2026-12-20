from config import FFMPEG
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from zackdclose.media import run, probe
from omni import Session
from pipeline import parser
from zackdclose.finish import assemble
from zackdclose.planning import read_json


class RateLimitError(Exception):
    pass


class FixesTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory(prefix="fixes_test_")
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.args = parser().parse_args(["--resume", "abc", "--approve-spend", "--max-usd", "20"])
        self.client = Mock()

    def test_rate_limit_marks_failed_not_submitting(self):
        self.client.interactions.create.side_effect = RateLimitError("429")
        session = Session(self.folder, self.args, self.client)
        with self.assertRaisesRegex(ValueError, "RateLimitError"):
            session.call("draft", "sample", [], self.folder / "out.mp4", "360p", 3)
        rows = read_json(self.folder / "cost_log.json")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "failed")
        self.assertEqual(rows[0]["error"], "RateLimitError")

        self.assertEqual(session.committed(), 0)
        self.client.interactions.create.side_effect = None
        self.client.interactions.create.return_value = Mock(id="accepted", status="completed", usage=None)
        self.client.interactions.create.return_value.output_text = "accepted"
        self.client.interactions.create.return_value.output_video.data = "YWJj"
        from unittest.mock import patch
        with patch("omni.probe"):
            for _ in range(2):
                resumed = Session(self.folder, self.args, self.client)
                self.assertEqual(resumed.call("draft", "sample", [], self.folder / "out.mp4", "360p", 3), "accepted")
        self.assertEqual(self.client.interactions.create.call_count, 2)

    def test_client_timeout_stays_ambiguous(self):
        error = type("ClientError", (Exception,), {"code": 408})()
        self.client.interactions.create.side_effect = error
        session = Session(self.folder, self.args, self.client)
        with self.assertRaises(ValueError):
            session.call("draft", "sample", [], self.folder / "out.mp4", "360p", 3)
        self.assertEqual(session.rows[0]["status"], "submitting")
        self.assertGreater(session.committed(), 0)

    def test_assemble_allows_silent_clip_with_narration(self):
        clips = [self.folder / "silent.mp4", self.folder / "sound.mp4"]
        narration = self.folder / "voice.wav"
        run(FFMPEG, "-v", "error", "-f", "lavfi", "-i", "sine=frequency=300:duration=2", narration)
        for i, clip in enumerate(clips):
            audio = ["-i", narration] if i else []
            run(FFMPEG, "-v", "error", "-f", "lavfi", "-i", "color=red:s=180x320:r=24",
                *audio, "-t", 1, "-c:v", "libx264", clip)
        plan = {"frames": 48, "source": None, "shots": [],
                "takes": [dict(id=f"shot_{i+1:03}", start=i*24, end=(i+1)*24,
                               trim_frames=0, seconds=1) for i in range(2)]}
        args = parser().parse_args(["--resume", "abc", "--narration", str(narration)])
        assemble(self.folder, plan, clips, args)
        result = probe(self.folder / "final_short.mp4")
        self.assertTrue(result["audio"])
        self.assertAlmostEqual(result["seconds"], 2, delta=1/24)
        for index in (1, 2):
            audio = run(FFMPEG, "-v", "error", "-i", self.folder / f"trim_shot_{index:03}.mp4",
                        "-vn", "-f", "s16le", "-")
            self.assertTrue(audio)
            self.assertEqual(any(audio), index == 2)
