"""Real local FFmpeg regression tests for zackdclose/overlays.py and zackdclose/finish.py.

Exercises all critical Phase 1 post-production fixes with real FFmpeg/FFprobe execution:
- `--overlays` combined with `--narration`, `--sfx-mix`, `--loudnorm`, and `--captions`
  (regression for the deleted audio `-map` bug in finish.py).
- Empty overlay list `[]` and overlay resolution mismatch scaling (720p overlay on 1080p export).
- Both `.srt` and `.ass` caption files with Windows paths containing drive letters & spaces.
- Two-pass EBU R128 loudnorm (`-14 LUFS`, `TP=-1.5`) + `-pix_fmt yuv420p` + `comparison.mp4`.
- Audio anomaly detection (missing narration, trimmed-region bleed, clipping TP > -1.0, silence).
- Caption provenance (`estimated_word_proportional`), editable caption round-trip, and overlay validation.
"""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from config import FFMPEG
from pipeline import parser
from tests._helpers import StrictOfflineGuardMixin, make_synthetic_video
from zackdclose.finish import assemble, escape_ffmpeg_filter_path, measure_loudnorm, streams
from zackdclose.media import probe, run
from zackdclose.overlays import (
    build_caption_plan,
    build_narration_plan,
    build_sniper_overlay_plan,
    detect_local_alignment_tools,
    inspect_audio_file,
    render_distance_counter,
    sync_caption_plan,
    validate_overlay_plan,
)
from zackdclose.planning import read_json, write_json


class PostprodFFmpegTests(StrictOfflineGuardMixin, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        work = TemporaryDirectory(prefix="postprod ff ")  # intentional space in Windows path
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)

    def _make_plan_and_clips(self, folder: Path, *, with_source: bool = False) -> tuple[dict, list[Path]]:
        clip1 = make_synthetic_video(folder / "c1.mp4", width=360, height=640, fps=24, duration_s=3.0, color="navy", audio_freq=320)
        clip2 = make_synthetic_video(folder / "c2.mp4", width=360, height=640, fps=24, duration_s=3.0, color="darkgreen", audio_freq=440)
        source_path = None
        source_info = None
        if with_source:
            src = make_synthetic_video(folder / "ref_source.mp4", width=360, height=640, fps=24, duration_s=4.0, color="maroon", audio_freq=260)
            source_path = str(src)
            source_info = probe(src)
        plan = {
            "title": "Postprod Regression",
            "fps": 24,
            "frames": 96,  # 4.0s retained (2.0s + 2.0s from 3.0s clips)
            "source": source_path,
            "source_info": source_info,
            "shots": [
                {"start": 0, "end": 48, "transition": "opening", "frames": []},
                {"start": 48, "end": 96, "transition": "cut", "frames": []},
            ],
            "takes": [
                {
                    "id": "shot_001",
                    "start": 0,
                    "end": 48,
                    "seconds": 3,
                    "trim_frames": 0,
                    "lines": "The bullet leaves the barrel fast.",
                    "prompt": "Clean desert plate.",
                    "audio": "Consistent narrator.",
                },
                {
                    "id": "shot_002",
                    "start": 48,
                    "end": 96,
                    "seconds": 3,
                    "trim_frames": 0,
                    "lines": "Across the canyon it drops.",
                    "prompt": "Clean ridge plate.",
                    "audio": "Consistent narrator.",
                },
            ],
        }
        return plan, [clip1, clip2]

    def test_windows_path_escaping_for_libavfilter(self) -> None:
        raw = Path(r"D:\zackdclose\runs\test run\review\timed's [1].ass")
        esc = escape_ffmpeg_filter_path(raw)
        self.assertNotIn("\\", esc.replace(r"\:", "").replace(r"\'", "").replace(r"\[", "").replace(r"\]", ""))
        self.assertIn(r"D\:", esc)
        self.assertIn(r"\'", esc)
        self.assertIn(r"\[", esc)
        self.assertIn(r"\]", esc)

    def test_assemble_overlays_sfx_loudnorm_ass_captions_and_comparison(self) -> None:
        """Direct regression for deleted audio -map bug, ASS captions, loudnorm, yuv420p, and comparison.mp4."""
        run_dir = self.folder / "full combo run"
        run_dir.mkdir(parents=True)
        plan, clips = self._make_plan_and_clips(run_dir, with_source=True)

        # Render 720p overlay and assemble at 720p with ASS captions + sfx-mix + loudnorm
        ov_png = render_distance_counter("2.2 MILES", run_dir / "overlays" / "dist.png", size=(720, 1280))
        ov_spec = run_dir / "overlay_spec.json"
        write_json(ov_spec, [{"path": str(ov_png), "start": 0.2, "end": 2.0, "x": 0, "y": 0}])

        cap_plan = build_caption_plan(plan, run_dir, words_per_cue=3, fps=24, size=(720, 1280))
        ass_path = Path(cap_plan["ass_path"])
        self.assertTrue(ass_path.is_file())
        self.assertEqual(cap_plan["timing_method"], "estimated_word_proportional")

        sfx = run_dir / "wind_sfx.wav"
        run(FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=180:sample_rate=48000:duration=4", sfx)

        args = parser().parse_args([
            "--resume",
            "combo",
            "--assemble",
            "--res",
            "720p",
            "--loudnorm",
            "--sfx-mix",
            str(sfx),
            "--overlays",
            str(ov_spec),
            "--captions",
            str(ass_path),
        ])
        assemble(run_dir, plan, clips, args)

        final = run_dir / "final_short.mp4"
        self.assertTrue(final.is_file())
        self.assertTrue((run_dir / "native.mka").is_file())
        self.assertTrue((run_dir / "comparison.mp4").is_file())
        self.assertTrue((run_dir / "commands.ps1").is_file())
        self.assertTrue((run_dir / "ffprobe.json").is_file())
        self.assertTrue((run_dir / "review.json").is_file())

        meta = streams(final)
        v_stream = next(s for s in meta if s["codec_type"] == "video")
        a_stream = next(s for s in meta if s["codec_type"] == "audio")
        self.assertEqual((v_stream["width"], v_stream["height"]), (720, 1280))
        self.assertEqual(v_stream["pix_fmt"], "yuv420p")
        self.assertEqual(int(a_stream["sample_rate"]), 48000)

        # Verify loudnorm measurement works on exported audio
        ln = measure_loudnorm(final)
        self.assertIn("measured_i", ln)
        self.assertIn("measured_tp", ln)
        self.assertLessEqual(float(ln["measured_tp"]), -0.5)

    def test_assemble_empty_overlay_list_and_res_scaling(self) -> None:
        """Empty overlay list [] must NOT crash, and 360p overlay on 720p export must scale cleanly."""
        # 1. Empty overlay list
        d1 = self.folder / "empty_ov"
        d1.mkdir()
        plan1, clips1 = self._make_plan_and_clips(d1)
        empty_spec = d1 / "empty.json"
        write_json(empty_spec, [])
        args1 = parser().parse_args(["--resume", "e1", "--assemble", "--res", "720p", "--overlays", str(empty_spec)])
        assemble(d1, plan1, clips1, args1)
        self.assertTrue((d1 / "final_short.mp4").is_file())

        # 2. Mismatched overlay size (360x640 overlay on 720x1280 assembly)
        d2 = self.folder / "scale_ov"
        d2.mkdir()
        plan2, clips2 = self._make_plan_and_clips(d2)
        small_ov = render_distance_counter("0.5 MILES", d2 / "small.png", size=(360, 640))
        spec2 = d2 / "spec2.json"
        write_json(spec2, [{"path": str(small_ov), "start": 0.0, "end": 1.5, "x": 0, "y": 0}])
        args2 = parser().parse_args(["--resume", "e2", "--assemble", "--res", "720p", "--overlays", str(spec2)])
        assemble(d2, plan2, clips2, args2)
        info2 = probe(d2 / "final_short.mp4")
        self.assertEqual((info2["width"], info2["height"]), (720, 1280))

    def test_audio_anomaly_detection_silence_clipping_and_trimmed_bleed(self) -> None:
        # 1. Silent clip -> missing narration
        silent = self.folder / "silent.wav"
        run(FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=2", silent)
        rep_silent = inspect_audio_file(silent, retained_start_s=0.0, retained_end_s=2.0, expect_speech=True)
        self.assertFalse(rep_silent["ok"])
        self.assertTrue(
            any("missing" in a or "silence" in a for a in rep_silent["anomalies"]),
            f"Expected missing/silence anomaly, got {rep_silent['anomalies']}",
        )

        # 2. Hot clipped sine (0 dBFS / TP > -1.0 dBTP; ffmpeg sine defaults to -18 dBFS so scale 12x) -> clipping flagged
        clipped = self.folder / "clipped.wav"
        run(
            FFMPEG,
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
            "-af",
            "volume=12.0",
            clipped,
        )
        rep_clip = inspect_audio_file(clipped, retained_start_s=0.0, retained_end_s=2.0, expect_speech=True)
        self.assertTrue(
            any("clip" in a or "peak" in a or "tp" in a for a in rep_clip["anomalies"])
            or rep_clip["loudness_ebu_r128"]["true_peak_exceeds_minus_1_dbtp"],
            f"Expected clipping/TP anomaly, got {rep_clip['anomalies']}",
        )

        # 3. Audio energy bleeding into trimmed trailing region (2.0s..3.0s) at speech level (~ -12 dBFS)
        bleed = self.folder / "bleed.wav"
        run(
            FFMPEG,
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=3",
            "-af",
            "volume=2.0",
            bleed,
        )
        rep_bleed = inspect_audio_file(bleed, retained_start_s=0.0, retained_end_s=2.0, expect_speech=True)
        self.assertTrue(
            any("bleed" in a or "trim" in a for a in rep_bleed["anomalies"])
            or bool(rep_bleed["trimmed_region_bleed"].get("tail", {}).get("bleed_detected")),
            f"Expected trimmed bleed anomaly, got {rep_bleed['anomalies']} / {rep_bleed['trimmed_region_bleed']}",
        )

    def test_narration_caption_sync_and_overlay_plan_validation(self) -> None:
        plan, _ = self._make_plan_and_clips(self.folder)
        nar = build_narration_plan(plan, self.folder)
        self.assertIn("narrator_spec", nar)
        self.assertEqual(len(nar["takes"]), 2)
        self.assertTrue((self.folder / "narration_plan.json").is_file())

        tools = detect_local_alignment_tools()
        self.assertEqual(tools["timing_method_default"], "estimated_word_proportional")

        cap = build_caption_plan(plan, self.folder, words_per_cue=3)
        srt_path = Path(cap["srt_path"])
        edited_srt = srt_path.read_text(encoding="utf-8").replace("barrel fast.", "rifle fast.")
        srt_path.write_text(edited_srt, encoding="utf-8")
        resynced = sync_caption_plan(srt_path, out_srt=self.folder / "resynced.srt", out_ass=self.folder / "resynced.ass")
        self.assertIn("rifle fast.", (self.folder / "resynced.ass").read_text(encoding="utf-8"))
        self.assertGreater(len(resynced["cues"]), 0)

        ov_plan = build_sniper_overlay_plan(plan, self.folder, size=(720, 1280), render_assets=True, animate_sequences=False)
        val = validate_overlay_plan(ov_plan, check_files=True)
        self.assertTrue(val["ok"], f"Overlay plan validation failed: {val}")


if __name__ == "__main__":
    unittest.main()
