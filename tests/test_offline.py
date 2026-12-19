from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from zackdclose.media import probe, run
from zackdclose.omni import ApiError, generate
from zackdclose.planning import read_json


def cli(*args, ok=True):
    result = subprocess.run([sys.executable, "-m", "zackdclose", *map(str, args)],
                            capture_output=True, encoding="utf-8", errors="replace")
    if ok and result.returncode:
        raise AssertionError(result.stdout + result.stderr)
    return result


def make_clip(path, color, seconds, audio=False):
    args = ["-f", "lavfi", "-i", f"color={color}:s=180x320:r=30"]
    if audio:
        args += ["-f", "lavfi", "-i", "sine=frequency=700"]
    run("ffmpeg", "-v", "error", "-y", *args, "-t", seconds, "-c:v", "libx264",
        "-pix_fmt", "yuv420p", path)


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="zackdclose-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_original_authored_example_and_full_export(self):
        folder = self.root / "original example"
        cli("original", "--run-dir", folder, "--topic", "why a siphon works", "--plan-only")
        plan = read_json(folder / "plan.json")
        self.assertEqual(len(plan["shots"]), 4)
        requests = read_json(folder / "request_manifest.json")["requests"]
        self.assertTrue(all(item["body"]["model"] == "gemini-omni-1.2-flash" for item in requests))
        self.assertTrue(all(item["operation"] == "text_to_video" for item in requests))
        clips = folder / "clips"
        clips.mkdir()
        for shot in plan["shots"]:
            make_clip(clips / f'{shot["id"]}.mp4', "navy", shot["end"] - shot["start"] + 0.3, audio=True)
        audio = self.root / "narration.wav"
        run("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=330", "-t", 1, audio)
        captions = self.root / "timed.srt"
        captions.write_text("1\n00:00:00,200 --> 00:00:01,000\nA siphon starts here.\n", encoding="utf-8")
        cli("original", "--run-dir", folder, "--assemble", "--narration", audio, "--captions", captions)
        result = probe(folder / "final.mp4")
        self.assertEqual((result["width"], result["height"], result["fps"]), (1080, 1920, "30"))
        self.assertTrue(result["audio"])
        self.assertAlmostEqual(result["seconds"], plan["shots"][-1]["end"], delta=1 / 30)
        self.assertEqual(read_json(folder / "review.json")["caption_timing"], "supplied SRT")

    def test_reference_cut_frames_manifest_and_comparison(self):
        source = self.root / "source with a cut.mp4"
        run("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=180x320:r=30:d=1.1",
            "-f", "lavfi", "-i", "color=white:s=180x320:r=30:d=1.1",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]", source)
        folder = self.root / "reference example"
        cli("reference", "--run-dir", folder, "--input", source, "--plan-only", "--boundary-frames")
        plan = read_json(folder / "plan.json")
        self.assertEqual(len(plan["shots"]), 2)
        self.assertEqual(plan["shots"][1]["transition"], "hard cut")
        self.assertAlmostEqual(plan["shots"][1]["start"], 1.1, delta=1 / 30)
        manifest = read_json(folder / "request_manifest.json")["requests"]
        self.assertTrue(all(len(item["assets"]) == 2 for item in manifest))
        self.assertEqual(manifest[1]["body"]["generation_config"]["video_config"]["task"], "image_to_video")
        self.assertEqual(manifest[1]["body"]["response_format"][0]["duration"], "3s")
        rejection = cli("reference", "--run-dir", folder, "--generate", "--pilot", ok=False)
        self.assertNotEqual(rejection.returncode, 0)
        self.assertIn("--allow-reference-upload", rejection.stderr)
        clips = folder / "clips"
        clips.mkdir()
        make_clip(clips / "shot_001.mp4", "navy", 1.4, audio=True)
        make_clip(clips / "shot_002.mp4", "yellow", 0.9, audio=True)
        cli("reference", "--run-dir", folder, "--assemble")
        result = probe(folder / "final.mp4")
        self.assertFalse(result["audio"])
        self.assertAlmostEqual(result["seconds"], 2.2, delta=1 / 30)
        self.assertAlmostEqual(probe(folder / "comparison.mp4")["seconds"], 2.2, delta=1 / 30)
        self.assertTrue((folder / "review" / "shot_002_end.png").is_file())
        review = read_json(folder / "review.json")["timing_by_shot"][1]
        self.assertGreater(review["held_frame_seconds"], 0)
        self.assertEqual(set(review["reference_pixel_difference_pct"]), {"start", "middle", "end"})

    def test_supplied_script_preserved_and_offline_topic_draft(self):
        source = self.root / "script.txt"
        source.write_bytes("First, look at the pulley.\r\n\r\nNow watch the rope.".encode("utf-8"))
        folder = self.root / "from script"
        cli("original", "--run-dir", folder, "--script", source, "--plan-only")
        self.assertEqual(source.read_bytes(), (folder / "narration.txt").read_bytes())
        self.assertEqual(len(read_json(folder / "plan.json")["shots"]), 2)
        facts = self.root / "facts.txt"
        facts.write_text("A pulley can change the direction of a pull.\n"
                         "A movable pulley can trade distance for force.\n", encoding="utf-8")
        folder = self.root / "from facts"
        cli("original", "--run-dir", folder, "--topic", "pulleys", "--facts", facts, "--plan-only")
        self.assertIn("trade distance for force", (folder / "narration.txt").read_text(encoding="utf-8"))

    def test_original_shared_image_is_planned_locally(self):
        image = self.root / "anchor.png"
        run("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=180x320",
            "-frames:v", 1, "-threads", 1, image)
        folder = self.root / "anchored example"
        cli("original", "--run-dir", folder, "--topic", "why a siphon works",
            "--anchor", image, "--plan-only")
        manifest = read_json(folder / "request_manifest.json")["requests"]
        self.assertTrue(all(item["operation"] == "reference_to_video" for item in manifest))
        self.assertEqual(len({item["assets"][0]["sha256"] for item in manifest}), 1)
        refusal = cli("original", "--run-dir", folder, "--generate", "--pilot", ok=False)
        self.assertNotEqual(refusal.returncode, 0)
        self.assertIn("--allow-reference-upload", refusal.stderr)

    def test_resume_and_reuse_mock_interaction(self):
        folder = self.root
        clip = folder / "fixture.mp4"
        make_clip(clip, "green", 0.3)
        request = {"shot": "shot_001", "assets": [], "body": {"input": [{"type": "text", "text": "Test"}]}}
        with patch("zackdclose.omni.Omni") as adapter:
            client = adapter.return_value
            client.submit.return_value = {"id": "interaction-1"}
            client.poll.side_effect = ApiError("pending")
            with self.assertRaises(ApiError):
                generate(folder, [request], "project", None, False, None)
            self.assertEqual(read_json(folder / "generation.json")["shot_001"]["interaction_id"], "interaction-1")
            client.poll.side_effect = None
            client.poll.return_value = {}
            client.video_bytes.return_value = clip.read_bytes()
            generate(folder, [request], "project", None, False, None)
            generate(folder, [request], "project", None, False, None)
            client.submit.assert_called_once()
            self.assertEqual(client.poll.call_count, 2)


if __name__ == "__main__":
    unittest.main()

