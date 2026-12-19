"""Developer API rates checked 2026-12-18, USD per million tokens."""
import os
from decimal import Decimal as D
from pathlib import Path

ROOT = Path(__file__).resolve().parent
env = ROOT / ".env"
if env.exists():
    for row in env.read_text(encoding="utf-8-sig").splitlines():
        key, sep, value = row.partition("=")
        if sep and key.strip() in {"GEMINI_API_KEY", "FFMPEG_PATH", "FFPROBE_PATH", "USD_INR",
                                  "FX_DATE", "MAX_RUN_USD"}:
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))

MODEL = "gemini-omni-1.2-flash"
RATES = {"360p": 1931, "720p": 5792, "1080p": 8688, "4k": 17376}
MAX_CORRECTIONS = 1
PLANNING_INR = D("20")
PLANNING_LIMITS = {"author": 800, "analysis": 2400, "direction": 4800, "verification": 1400}
FX = D(os.getenv("USD_INR") or "0")
FX_DATE = os.getenv("FX_DATE", "")
FFMPEG = os.getenv("FFMPEG_PATH") or r"C:\ffmpeg\bin\ffmpeg.exe"
FFPROBE = os.getenv("FFPROBE_PATH") or r"C:\ffmpeg\bin\ffprobe.exe"


def cost(inputs: int, text: int, video: int) -> D:
    return (D("1.50") * inputs + 9 * text + 12 * video) / 1_000_000


def money(value: D) -> str:
    result = f"USD {value:.5f}"
    if FX and FX_DATE:
        return result + f" / INR {value * FX:.2f} ({FX_DATE})"
    return result + " / INR unavailable (set USD_INR and FX_DATE)"
