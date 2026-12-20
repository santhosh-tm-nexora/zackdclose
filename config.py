"""Developer API rates checked 2026-12-18, USD per million tokens."""
import os
import shutil
from decimal import Decimal as D, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parent
env = ROOT / ".env"
if env.exists():
    for row in env.read_text(encoding="utf-8-sig").splitlines():
        key, sep, value = row.partition("=")
        if sep and key.strip() in {"GEMINI_API_KEY", "WAVESPEED_API_KEY", "OMNI_PROVIDER",
                                  "FFMPEG_PATH", "FFPROBE_PATH", "USD_INR", "FX_DATE", "MAX_RUN_USD"}:
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def parse_decimal(raw: str | D | int | float | None, default: D = D("0")) -> D:
    """Safely parse a finite Decimal, returning default if empty or invalid."""
    if raw is None:
        return default
    if isinstance(raw, D):
        return raw if raw.is_finite() else default
    text = str(raw).strip()
    if not text:
        return default
    try:
        value = D(text)
    except InvalidOperation:
        return default
    return value if value.is_finite() else default


MODEL = "gemini-omni-1.2-flash"
INPUT_RATE_USD_PER_M = D("1.50")
TEXT_OUTPUT_RATE_USD_PER_M = D("9.00")
VIDEO_OUTPUT_RATE_USD_PER_M = D("12.00")
RATES = {"360p": 1931, "720p": 5792, "1080p": 8688, "4k": 17376}
ALLOWED_RESOLUTIONS = tuple(RATES.keys())
EST_IMAGE_INPUT_TOKENS = 1120
EST_VIDEO_TOKENS_PER_SEC = 5824
MAX_IMAGE_REFS = 6
TARGET_FPS = 24
MAX_CORRECTIONS = 1
PLANNING_INR = D("60")
PLANNING_LIMITS = {
    "author": 800,
    "analysis": 2400,
    "continuity": 1800,
    "direction": 4800,
    "verification": 1400,
}
DEFAULT_FX_INR_OFFLINE = D("92.295")
FX = parse_decimal(os.getenv("USD_INR"), D("0"))
FX_DATE = os.getenv("FX_DATE", "").strip()
FFMPEG = os.getenv("FFMPEG_PATH") or shutil.which("ffmpeg") or r"C:\ffmpeg\bin\ffmpeg.exe"
FFPROBE = os.getenv("FFPROBE_PATH") or shutil.which("ffprobe") or r"C:\ffmpeg\bin\ffprobe.exe"


def live_fx() -> tuple[D, str]:
    """Return configured (USD_INR, FX_DATE) preferring live env over import-time defaults."""
    env_fx = os.getenv("USD_INR")
    env_date = os.getenv("FX_DATE")
    fx_val = parse_decimal(env_fx, FX) if env_fx is not None else FX
    date_val = env_date.strip() if env_date is not None else FX_DATE
    return fx_val, date_val


def cost(inputs: int, text: int, video: int) -> D:
    return (INPUT_RATE_USD_PER_M * inputs + TEXT_OUTPUT_RATE_USD_PER_M * text + VIDEO_OUTPUT_RATE_USD_PER_M * video) / 1_000_000


def money(value: D, fx: D | None = None, fx_date: str | None = None) -> str:
    result = f"USD {value:.5f}"
    rate = FX if fx is None else fx
    date = FX_DATE if fx_date is None else fx_date
    if rate and rate > 0 and date:
        return result + f" / INR {value * rate:.2f} ({date})"
    return result + " / INR unavailable (set USD_INR and FX_DATE)"
