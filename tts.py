"""Optional premium text-to-speech (Fish Audio or ElevenLabs), proxied server-side
so the API key never reaches the browser.

Off by default: it only turns on when FISH_API_KEY or ELEVENLABS_API_KEY is set.
Both providers have small free allowances, so this is built to run out
gracefully: per-user daily and global monthly character budgets, plus a circuit
breaker that stops calling the provider for a while once it reports a quota/auth
problem. In every failure case the client falls back to a free voice.

Budgets are in-memory (they reset on restart); the provider's own quota is the
real backstop.
"""

from __future__ import annotations

import os
import time
from datetime import date
from threading import Lock

import httpx

FISH_API_KEY = os.getenv("FISH_API_KEY", "").strip()
FISH_MODEL = os.getenv("FISH_MODEL", "s3-pro-free").strip()  # free fair-use model
FISH_VOICE_ID = os.getenv("FISH_VOICE_ID", "c2623f0c075b4492ac367989aee1576f").strip()  # public "Paula": friendly, clear, conversational
# Speaking pace: 1.0 is the voice's natural speed; a little quicker feels more like a quick chat.
FISH_SPEED = float(os.getenv("FISH_SPEED", "1.12"))

ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "").strip()
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM").strip()  # premade "Rachel"
ELEVENLABS_MODEL = os.getenv("ELEVENLABS_MODEL", "eleven_flash_v2_5").strip()

_requested = os.getenv("TTS_PROVIDER", "").strip().lower()
if _requested == "fish" and FISH_API_KEY:
    PROVIDER = "fish"
elif _requested == "elevenlabs" and ELEVENLABS_API_KEY:
    PROVIDER = "elevenlabs"
elif FISH_API_KEY:
    PROVIDER = "fish"
elif ELEVENLABS_API_KEY:
    PROVIDER = "elevenlabs"
else:
    PROVIDER = ""

MAX_CHARS_PER_REQUEST = 700
USER_DAILY_CHARS = int(os.getenv("TTS_USER_DAILY_CHARS", "3000"))
MONTHLY_CHAR_BUDGET = int(os.getenv("TTS_MONTHLY_CHAR_BUDGET", "100000"))
REQUEST_TIMEOUT_SECONDS = 25.0

# Tests inject an httpx.MockTransport here; None means a real network client.
_transport: httpx.AsyncBaseTransport | None = None

_lock = Lock()
_user_usage: dict[tuple[str, str], int] = {}  # (user_id, YYYY-MM-DD) -> chars
_month_usage: dict[str, int] = {}  # YYYY-MM -> chars
_disabled_until = 0.0


class TTSError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def enabled() -> bool:
    return bool(PROVIDER) and time.time() >= _disabled_until


def _trip_breaker(seconds: float) -> None:
    global _disabled_until
    _disabled_until = time.time() + seconds


def _reserve(user_id: str, chars: int) -> None:
    today = date.today()
    day_key, month_key = (user_id, today.isoformat()), today.strftime("%Y-%m")
    with _lock:
        if _user_usage.get(day_key, 0) + chars > USER_DAILY_CHARS:
            raise TTSError(429, "Premium voice daily limit reached.")
        if _month_usage.get(month_key, 0) + chars > MONTHLY_CHAR_BUDGET:
            raise TTSError(503, "Premium voice monthly budget used up.")
        _user_usage[day_key] = _user_usage.get(day_key, 0) + chars
        _month_usage[month_key] = _month_usage.get(month_key, 0) + chars
        # Drop old per-user day counters so the dict can't grow forever.
        for key in [k for k in _user_usage if k[1] != today.isoformat()]:
            del _user_usage[key]


async def synthesize(user_id: str, text: str) -> bytes:
    """Return MP3 bytes for ``text`` or raise TTSError (callers fall back to a free voice)."""
    if not PROVIDER:
        raise TTSError(503, "Premium voice is not configured.")
    if not enabled():
        raise TTSError(503, "Premium voice is temporarily unavailable.")

    text = text.strip()[:MAX_CHARS_PER_REQUEST]
    if not text:
        raise TTSError(400, "Nothing to speak.")
    _reserve(user_id, len(text))

    if PROVIDER == "fish":
        url = "https://api.fish.audio/v1/tts"
        headers = {"Authorization": f"Bearer {FISH_API_KEY}", "Content-Type": "application/json", "model": FISH_MODEL}
        request = {
            "json": {
                "text": text,
                "reference_id": FISH_VOICE_ID,
                "format": "mp3",
                "mp3_bitrate": 64,
                "normalize": True,
                "prosody": {"speed": FISH_SPEED},
            },
            "headers": headers,
        }
    else:
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}?output_format=mp3_44100_64"
        request = {
            "json": {"text": text, "model_id": ELEVENLABS_MODEL},
            "headers": {"xi-api-key": ELEVENLABS_API_KEY, "Content-Type": "application/json", "Accept": "audio/mpeg"},
        }

    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS, transport=_transport) as client:
            response = await client.post(url, **request)
    except httpx.HTTPError:
        _trip_breaker(60)
        raise TTSError(503, "Premium voice is temporarily unavailable.")

    if response.status_code == 200 and response.content:
        return response.content

    # Auth / payment / quota problems won't fix themselves quickly: back off longer.
    if response.status_code in (401, 402, 403, 429):
        _trip_breaker(15 * 60)
    else:
        _trip_breaker(60)
    print(f"[tts] {PROVIDER} returned HTTP {response.status_code}")  # status only; never log keys/bodies
    raise TTSError(503, "Premium voice is temporarily unavailable.")
