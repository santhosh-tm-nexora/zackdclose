"""Shared offline safety guards and synthetic test fixture builders for ZackDClose tests."""
from __future__ import annotations

import socket
import urllib.request
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from config import FFMPEG
from zackdclose.media import run


class StrictOfflineGuardMixin:
    """Block ALL outbound socket / DNS / urllib connections during offline tests."""

    def setUp(self) -> None:
        super().setUp()
        self._net_patches = [
            patch.object(
                socket,
                "create_connection",
                side_effect=AssertionError("Outbound socket.create_connection is disabled in offline tests."),
            ),
            patch.object(
                socket.socket,
                "connect",
                side_effect=AssertionError("Outbound socket.connect is disabled in offline tests."),
            ),
            patch.object(
                socket.socket,
                "connect_ex",
                side_effect=AssertionError("Outbound socket.connect_ex is disabled in offline tests."),
            ),
            patch.object(
                urllib.request,
                "urlopen",
                side_effect=AssertionError("Outbound urllib.request.urlopen is disabled in offline tests."),
            ),
        ]
        for p in self._net_patches:
            p.start()
            self.addCleanup(p.stop)


def write_png(
    path: Path,
    color: tuple[int, int, int] = (120, 140, 160),
    size: tuple[int, int] = (64, 114),
    mode: str = "RGB",
) -> Path:
    """Create a valid PNG image on disk for offline tests."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "RGBA":
        fill = color if len(color) == 4 else (*color[:3], 255)
    else:
        fill = color[:3]
    Image.new(mode, size, fill).save(path, format="PNG")
    return path


def make_synthetic_video(
    out_path: Path,
    *,
    width: int = 180,
    height: int = 320,
    fps: int = 24,
    duration_s: float = 3.0,
    color: str = "navy",
    audio_freq: int | None = 300,
    audio_volume: float = 0.25,
) -> Path:
    """Render a deterministic synthetic MP4 clip locally via FFmpeg."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    args = [
        FFMPEG,
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s={width}x{height}:r={fps}:d={duration_s}",
    ]
    if audio_freq is not None:
        args.extend([
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={audio_freq}:sample_rate=48000:duration={duration_s}",
            "-af",
            f"volume={audio_volume}",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
        ])
    else:
        args.append("-an")
    args.extend([
        "-t",
        f"{duration_s}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        out_path,
    ])
    run(*args)
    return out_path
