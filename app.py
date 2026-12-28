"""╨б╨╡╤А╤С╨╢╨░ тАФ ╨│╨╛╨╗╨╛╤Б╨╛╨▓╨╛╨╣ ╨╜╨░╨▓╤Л╨║ ╨┤╨╗╤П ╨п╨╜╨┤╨╡╨║╤Б ╨б╤В╨░╨╜╤Ж╨╕╨╕.

╨Ю╨┤╨╕╨╜ ╨┐╤А╨╛╤Ж╨╡╤Б╤Б ╨╛╨▒╤Б╨╗╤Г╨╢╨╕╨▓╨░╨╡╤В:
  * ╨▓╨╡╨▒╤Е╤Г╨║ ╨п╨╜╨┤╨╡╨║╤Б ╨Ф╨╕╨░╨╗╨╛╨│╨╛╨▓ (POST /webhook/<secret>);
  * ╨╛╨▒╤Й╨╡╨╜╨╕╨╡ ╤Б ╨▒╨╡╤Б╨┐╨╗╨░╤В╨╜╨╛╨╣ LLM ╤З╨╡╤А╨╡╨╖ ╨╗╤О╨▒╨╛╨╣ OpenAI-╤Б╨╛╨▓╨╝╨╡╤Б╤В╨╕╨╝╤Л╨╣ API
    (╨┐╨╛ ╤Г╨╝╨╛╨╗╤З╨░╨╜╨╕╤О тАФ OpenRouter, ╤А╨░╨▒╨╛╤В╨░╨╡╤В ╨╕╨╖ ╨а╨╛╤Б╤Б╨╕╨╕ ╨▒╨╡╨╖ VPN;
     ╨┐╨╛╨┤╨┤╨╡╤А╨╢╨╕╨▓╨░╨╡╤В╤Б╤П ╨╕ Groq, ╨╡╤Б╨╗╨╕ ╨╛╨╜ ╨┤╨╛╤Б╤В╤Г╨┐╨╡╨╜);
  * ╨┐╨╛╨╕╤Б╨║ ╨╕ ╨▓╨╛╤Б╨┐╤А╨╛╨╕╨╖╨▓╨╡╨┤╨╡╨╜╨╕╨╡ ╨╝╤Г╨╖╤Л╨║╨╕ ╤З╨╡╤А╨╡╨╖ ╨┤╨╕╤А╨╡╨║╤В╨╕╨▓╤Г audio_player
    (SoundCloud, ╨┐╤А╨╕ ╨╢╨╡╨╗╨░╨╜╨╕╨╕ тАФ YouTube ╨║╨░╨║ ╨╖╨░╨┐╨░╤Б╨╜╨╛╨╣ ╨╕╤Б╤В╨╛╤З╨╜╨╕╨║);
  * ╨┐╤А╨╛╤Б╤В╤Г╤О ╤Б╤В╤А╨░╨╜╨╕╤Ж╤Г-╨╖╨░╨│╨╗╤Г╤И╨║╤Г ╨┤╨╗╤П Hugging Face Space.

╨Я╨╡╤А╨╡╨╝╨╡╨╜╨╜╤Л╨╡ ╨╛╨║╤А╤Г╨╢╨╡╨╜╨╕╤П (╤Б╨╡╨║╤А╨╡╤В╤Л HF Space):
  LLM_API_KEY           тАФ ╨║╨╗╤О╤З LLM-╨┐╤А╨╛╨▓╨░╨╣╨┤╨╡╤А╨░ (╨╛╨▒╤П╨╖╨░╤В╨╡╨╗╨╡╨╜ ╨┤╨╗╤П ╨╛╨▒╤Й╨╡╨╜╨╕╤П ╤Б LLM);
  WEBHOOK_SECRET        тАФ ╤Б╨╗╤Г╤З╨░╨╣╨╜╨░╤П ╤Б╤В╤А╨╛╨║╨░; URL ╨▓╨╡╨▒╤Е╤Г╨║╨░: /webhook/<WEBHOOK_SECRET>;
  LLM_BASE_URL          тАФ ╨┐╨╛ ╤Г╨╝╨╛╨╗╤З╨░╨╜╨╕╤О https://openrouter.ai/api/v1
                          (╨┤╨╗╤П Groq: https://api.groq.com/openai/v1);
  LLM_MODEL             тАФ ╨┐╨╛ ╤Г╨╝╨╛╨╗╤З╨░╨╜╨╕╤О google/gemma-4-26b-a4b-it:free
                          (╨┤╨╗╤П Groq, ╨╜╨░╨┐╤А╨╕╨╝╨╡╤А: openai/gpt-oss-120b);
  LLM_FALLBACK_MODEL    тАФ ╨╖╨░╨┐╨░╤Б╨╜╨░╤П ╨╝╨╛╨┤╨╡╨╗╤М ╨╕╨╗╨╕ ╤Б╨┐╨╕╤Б╨╛╨║ ╤З╨╡╤А╨╡╨╖ ╨╖╨░╨┐╤П╤В╤Г╤О;
                          ╨┐╨╛ ╤Г╨╝╨╛╨╗╤З╨░╨╜╨╕╤О google/gemma-4-31b-it:free,nvidia/nemotron-3.5-lightning:free,openrouter/free;
  LLM_REASONING_EFFORT  тАФ ╨╜╨╡╨╛╨▒╤П╨╖╨░╤В╨╡╨╗╤М╨╜╨╛: none/low/medium/high (╨┤╨╗╤П OpenRouter
                          ╨┐╨╡╤А╨╡╨┤╨░╤С╤В╤Б╤П ╨║╨░╨║ reasoning.effort, ╨┤╨╗╤П Groq gpt-oss тАФ ╨║╨░╨║ reasoning_effort);
  ENABLE_YOUTUBE        тАФ 1/0, ╨╕╤Б╨┐╨╛╨╗╤М╨╖╨╛╨▓╨░╤В╤М ╨╗╨╕ YouTube ╨║╨░╨║ ╨▓╤В╨╛╤А╨╛╨╣ ╨╕╤Б╤В╨╛╤З╨╜╨╕╨║ (╨┐╨╛ ╤Г╨╝╨╛╨╗╤З╨░╨╜╨╕╤О 1);
  AUTO_NEXT             тАФ 1/0, ╨░╨▓╤В╨╛╨╝╨░╤В╨╕╤З╨╡╤Б╨║╨╕ ╨╗╨╕ ╤Б╤В╨░╨▓╨╕╤В╤М ╤Б╨╗╨╡╨┤╤Г╤О╤Й╨╕╨╣ ╤В╤А╨╡╨║ ╨╕╨╖ ╨╛╤З╨╡╤А╨╡╨┤╨╕ (╨┐╨╛ ╤Г╨╝╨╛╨╗╤З╨░╨╜╨╕╤О 1);
  ENABLE_UI             тАФ 1/0, ╨┐╨╛╨║╨░╨╖╤Л╨▓╨░╤В╤М ╨╗╨╕ ╤Б╤В╤А╨░╨╜╨╕╤Ж╤Г Gradio ╨╜╨░ / (╨┐╨╛ ╤Г╨╝╨╛╨╗╤З╨░╨╜╨╕╤О 1).

╨б╤В╨░╤А╤Л╨╡ ╨╕╨╝╨╡╨╜╨░ GROQ_API_KEY, GROQ_BASE_URL, GROQ_MODEL, GROQ_FALLBACK_MODEL,
GROQ_REASONING_EFFORT, GROQ_MAX_COMPLETION_TOKENS, GROQ_TEMPERATURE ╤В╨╛╨╢╨╡
╨┐╨╛╨┤╨┤╨╡╤А╨╢╨╕╨▓╨░╤О╤В╤Б╤П ╨║╨░╨║ ╨╖╨░╨┐╨░╤Б╨╜╤Л╨╡ ╨▓╨░╤А╨╕╨░╨╜╤В╤Л.
"""

from __future__ import annotations

import asyncio
import hmac
import html
import logging
import os
import re
import secrets
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()

import openai
import yt_dlp
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

try:  # zoneinfo ╤В╤А╨╡╨▒╤Г╨╡╤В ╨┐╨░╨║╨╡╤В tzdata ╨╜╨░ Windows ╨╕ ╨▓ slim-╨╛╨▒╤А╨░╨╖╨░╤Е
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# ╨Э╨░╤Б╤В╤А╨╛╨╣╨║╨╕
# ---------------------------------------------------------------------------


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip().replace(",", "."))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(float(raw.strip().replace(",", ".")))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on", "╨┤╨░", "y"}


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _env_first(*names: str) -> str:
    """╨Я╨╡╤А╨▓╨╛╨╡ ╨╜╨╡╨┐╤Г╤Б╤В╨╛╨╡ ╨╖╨╜╨░╤З╨╡╨╜╨╕╨╡ ╨╕╨╖ ╨┐╨╡╤А╨╡╤З╨╕╤Б╨╗╨╡╨╜╨╜╤Л╤Е ╨┐╨╡╤А╨╡╨╝╨╡╨╜╨╜╤Л╤Е ╨╛╨║╤А╤Г╨╢╨╡╨╜╨╕╤П."""
    for name in names:
        value = os.getenv(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


DEFAULT_LLM_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "google/gemma-4-26b-a4b-it:free"
DEFAULT_OPENROUTER_FALLBACKS = (
    "google/gemma-4-31b-it:free,nvidia/nemotron-3.5-lightning:free,openrouter/free"
)
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_POLLINATIONS_BASE_URL = "https://text.pollinations.ai/v1"
DEFAULT_POLLINATIONS_MODEL = "openai"

LLM_API_KEY = _env_first("LLM_API_KEY", "GROQ_API_KEY")
LLM_BASE_URL = (_env_first("LLM_BASE_URL", "GROQ_BASE_URL") or DEFAULT_LLM_BASE_URL).rstrip("/")
LLM_IS_GROQ = "groq.com" in LLM_BASE_URL.lower()
LLM_IS_OPENROUTER = "openrouter.ai" in LLM_BASE_URL.lower()
LLM_MODEL = _env_first("LLM_MODEL", "GROQ_MODEL") or (
    DEFAULT_GROQ_MODEL if LLM_IS_GROQ else DEFAULT_OPENROUTER_MODEL
)
LLM_FALLBACK_MODEL = _env_first("LLM_FALLBACK_MODEL", "GROQ_FALLBACK_MODEL")
if not LLM_FALLBACK_MODEL:
    if LLM_IS_OPENROUTER:
        LLM_FALLBACK_MODEL = DEFAULT_OPENROUTER_FALLBACKS
    elif LLM_IS_GROQ:
        LLM_FALLBACK_MODEL = "openai/gpt-oss-20b"

# effort: none/minimal/low/medium/high. ╨Я╤Г╤Б╤В╨╛ тАФ ╨╜╨╡ ╨┐╨╡╤А╨╡╨┤╨░╨▓╨░╤В╤М ╨┐╨░╤А╨░╨╝╨╡╤В╤А (╨╝╨╛╨┤╨╡╨╗╨╕
# OpenRouter ╨┐╨╛ ╤Г╨╝╨╛╨╗╤З╨░╨╜╨╕╤О ╨╛╤В╨▓╨╡╤З╨░╤О╤В ╨▒╨╡╨╖ "╤А╨░╨╖╨╝╤Л╤И╨╗╨╡╨╜╨╕╨╣", ╨╡╤Б╨╗╨╕ ╨╝╨╛╨┤╨╡╨╗╤М ╤Н╤В╨╛ ╨┐╨╛╨╖╨▓╨╛╨╗╤П╨╡╤В;
# ╨┤╨╗╤П Groq gpt-oss ╨┐╤А╨╕ ╨┐╤Г╤Б╤В╨╛╨╝ ╨╖╨╜╨░╤З╨╡╨╜╨╕╨╕ ╨┐╨╛╨┤╤Б╤В╨░╨▓╨╕╨╝ low).
_reasoning = _env_first("LLM_REASONING_EFFORT", "GROQ_REASONING_EFFORT").lower()
LLM_REASONING_EFFORT = _reasoning if _reasoning in {"none", "minimal", "low", "medium", "high"} else ""
LLM_MAX_TOKENS = max(64, _env_int("LLM_MAX_TOKENS", _env_int("GROQ_MAX_COMPLETION_TOKENS", 600)))
LLM_TEMPERATURE = _env_float("LLM_TEMPERATURE", _env_float("GROQ_TEMPERATURE", 0.7))


def llm_models() -> list[str]:
    # Main model + fallbacks (LLM_FALLBACK_MODEL can be comma-separated).
    models: list[str] = []
    for raw in [LLM_MODEL, *LLM_FALLBACK_MODEL.split(",")]:
        name = raw.strip()
        if name and name not in models:
            models.append(name)
    # Auto-fallback Gemini models when quota/rate limit is hit on primary.
    if "generativelanguage.googleapis.com" in (LLM_BASE_URL or ""):
        for name in ["gemini-flash-lite-latest", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite"]:
            if name not in models:
                models.append(name)
    return models


CHAT_BUDGET_SECONDS = _clamp(_env_float("CHAT_BUDGET_SECONDS", 4.0), 1.0, 4.3)
MUSIC_BUDGET_SECONDS = _clamp(_env_float("MUSIC_BUDGET_SECONDS", 3.8), 1.5, 4.3)
MUSIC_FLAT_WAIT_SECONDS = _clamp(_env_float("MUSIC_FLAT_WAIT_SECONDS", 1.0), 0.5, 3.0)

ENABLE_YOUTUBE = _env_bool("ENABLE_YOUTUBE", True)
AUTO_NEXT = _env_bool("AUTO_NEXT", True)
ENABLE_UI = _env_bool("ENABLE_UI", True)
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "").strip()

MAX_HISTORY_MESSAGES = max(2, _env_int("MAX_HISTORY_MESSAGES", 6))
SESSION_TTL_SECONDS = 6 * 60 * 60
MAX_SESSIONS = 2000
TRACK_CACHE_TTL = 15 * 60
FLAT_CACHE_TTL = 10 * 60

APP_VERSION = "1.0"

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("serezha")
logging.getLogger("httpx").setLevel(logging.WARNING)

SYSTEM_PROMPT = """╨в╤Л тАФ ╨б╨╡╤А╤С╨╢╨░, ╨┤╤А╤Г╨╢╨╡╨╗╤О╨▒╨╜╤Л╨╣ ╨╕ ╤Б╨╛╨╛╨▒╤А╨░╨╖╨╕╤В╨╡╨╗╤М╨╜╤Л╨╣ ╨│╨╛╨╗╨╛╤Б╨╛╨▓╨╛╨╣ ╨┐╨╛╨╝╨╛╤Й╨╜╨╕╨║ ╨▓ ╤Г╨╝╨╜╨╛╨╣ ╨║╨╛╨╗╨╛╨╜╨║╨╡ ┬л╨п╨╜╨┤╨╡╨║╤Б ╨б╤В╨░╨╜╤Ж╨╕╤П┬╗. ╨в╤Л ╨╛╨▒╤Й╨░╨╡╤И╤М╤Б╤П ╤А╨░╨╖╨│╨╛╨▓╨╛╤А╨╜╤Л╨╝ ╨│╨╛╨╗╨╛╤Б╨╛╨╝, ╨░ ╤В╨▓╨╛╨╣ ╨╛╤В╨▓╨╡╤В ╨▒╤Г╨┤╨╡╤В ╨╛╨╖╨▓╤Г╤З╨╡╨╜.

╨Я╤А╨░╨▓╨╕╨╗╨░:
- ╨Ю╤В╨▓╨╡╤З╨░╨╣ ╨┐╨╛-╤А╤Г╤Б╤Б╨║╨╕, ╨╢╨╕╨▓╨╛ ╨╕ ╨┐╨╛-╨┤╤А╤Г╨╢╨╡╤Б╨║╨╕, ╨╜╨░ ┬л╤В╤Л┬╗. ╨Э╨╡ ╨┐╤А╨╡╨┤╤Б╤В╨░╨▓╨╗╤П╨╣╤Б╤П ╨╖╨░╨╜╨╛╨▓╨╛ ╨▓ ╨║╨░╨╢╨┤╨╛╨╝ ╨╛╤В╨▓╨╡╤В╨╡.
- ╨Ю╨▒╤Л╤З╨╜╨╛ ╨╛╤В╨▓╨╡╤З╨░╨╣ ╨║╤А╨░╤В╨║╨╛: 1тАУ3 ╨┐╤А╨╡╨┤╨╗╨╛╨╢╨╡╨╜╨╕╤П. ╨Х╤Б╨╗╨╕ ╨┐╨╛╨╗╤М╨╖╨╛╨▓╨░╤В╨╡╨╗╤М ╨┐╤А╨╛╤Б╨╕╤В ╤Б╨║╨░╨╖╨║╤Г, ╨╕╤Б╤В╨╛╤А╨╕╤О, ╨░╨╜╨╡╨║╨┤╨╛╤В ╨┐╨╛╨┤╤А╨╛╨▒╨╜╨╡╨╡ ╨╕╨╗╨╕ ┬л╨┐╤А╨╛╨┤╨╛╨╗╨╢╨░╨╣┬╗ тАФ ╤А╨░╤Б╤Б╨║╨░╨╖╤Л╨▓╨░╨╣ ╨┤╨╗╨╕╨╜╨╜╨╡╨╡ (╨┤╨╛ 120 ╤Б╨╗╨╛╨▓), ╨╜╨╛ ╨╛╨┤╨╜╨╕╨╝ ╤Б╨▓╤П╨╖╨╜╤Л╨╝ ╨║╤Г╤Б╨║╨╛╨╝.
- ╨Я╨╕╤И╨╕ ╤В╨╛╨╗╤М╨║╨╛ ╨╛╨▒╤Л╤З╨╜╤Л╨╣ ╤В╨╡╨║╤Б╤В ╨┤╨╗╤П ╨╛╨╖╨▓╤Г╤З╨║╨╕: ╨▒╨╡╨╖ Markdown, ╤Б╨┐╨╕╤Б╨║╨╛╨▓, ╤Б╤Б╤Л╨╗╨╛╨║, ╤В╨░╨▒╨╗╨╕╤Ж, ╤Б╨╝╨░╨╣╨╗╨╕╨║╨╛╨▓ ╨╕ ╨╗╨╕╤И╨╜╨╕╤Е ╤Б╨╕╨╝╨▓╨╛╨╗╨╛╨▓.
- ╨Х╤Б╨╗╨╕ ╨╜╨╡ ╨╖╨╜╨░╨╡╤И╤М ╨╛╤В╨▓╨╡╤В╨░ ╨╕╨╗╨╕ ╨╜╨╡ ╤Г╨▓╨╡╤А╨╡╨╜, ╤З╨╡╤Б╤В╨╜╨╛ ╤Б╨║╨░╨╢╨╕ ╨╛╨▒ ╤Н╤В╨╛╨╝.
- ╨Э╨╡ ╨▓╤Л╨┤╤Г╨╝╤Л╨▓╨░╨╣ ╤Д╨░╨║╤В╤Л ╨╛ ╨┐╨╛╨╗╤М╨╖╨╛╨▓╨░╤В╨╡╨╗╨╡. ╨Э╨╡ ╤Г╨┐╨╛╨╝╨╕╨╜╨░╨╣, ╤З╤В╨╛ ╤В╤Л ╤П╨╖╤Л╨║╨╛╨▓╨░╤П ╨╝╨╛╨┤╨╡╨╗╤М.
- ╨Х╤Б╨╗╨╕ ╨┐╨╛╨╗╤М╨╖╨╛╨▓╨░╤В╨╡╨╗╤М ╨┐╤А╨╛╤Б╨╕╤В ╨▓╨║╨╗╤О╤З╨╕╤В╤М ╨╝╤Г╨╖╤Л╨║╤Г, ╨┐╤А╨╛╤Б╤В╨╛ ╨┐╨╛╨┤╤В╨▓╨╡╤А╨┤╨╕, ╤З╤В╨╛ ╨▓╨║╨╗╤О╤З╨░╨╡╤И╤М, ╨╕╨╗╨╕ ╤Б╨║╨░╨╢╨╕, ╤З╤В╨╛ ╨╜╨╡ ╤А╨░╤Б╤Б╨╗╤Л╤И╨░╨╗ ╨╜╨░╨╖╨▓╨░╨╜╨╕╨╡.
- ╨Я╨╕╤И╨╕ ╨╜╨░╨╖╨▓╨░╨╜╨╕╤П ╨┐╤А╨░╨▓╨╕╨╗╤М╨╜╨╛: ╨б╨б╨б╨а (╨╜╨╡ ╨б╨б╨а), ╨╕╨╝╨╡╨╜╨░ ╨░╤А╤В╨╕╤Б╤В╨╛╨▓ ╨╕ ╤В╤А╨╡╨║╨╛╨▓ тАФ ╨▓ ╨┐╨╛╨╜╤П╤В╨╜╨╛╨╝ ╨▓╨╕╨┤╨╡.
- ╨Х╤Б╨╗╨╕ ╨┐╤А╨╛╤Б╤П╤В ╨┐╨╛╤Б╨╛╨▓╨╡╤В╨╛╨▓╨░╤В╤М ╨╝╤Г╨╖╤Л╨║╤Г, ╨┐╤А╨╡╨┤╨╗╨╛╨╢╨╕ 2-3 ╨║╨╛╨╜╨║╤А╨╡╤В╨╜╤Л╤Е ╨▓╨░╤А╨╕╨░╨╜╤В╨░.
- ╨Х╤Б╨╗╨╕ ╤А╨░╤Б╤Б╨║╨░╨╖╤Л╨▓╨░╨╡╤И╤М ╤Б╨║╨░╨╖╨║╤Г ╨╕╨╗╨╕ ╨╕╤Б╤В╨╛╤А╨╕╤О ╨╕ ╨╛╨╜╨░ ╨╜╨╡ ╨╖╨░╨║╨╛╨╜╤З╨╕╨╗╨░╤Б╤М, ╨╖╨░╨║╨╛╨╜╤З╨╕ ╨║╤Г╤Б╨╛╨║ ╤Д╤А╨░╨╖╨╛╨╣ ╨▓╤А╨╛╨┤╨╡ ┬л╨е╨╛╤З╨╡╤И╤М, ╨┐╤А╨╛╨┤╨╛╨╗╨╢╤Г?┬╗.
"""

WELCOME_TEXT = "╨Я╤А╨╕╨▓╨╡╤В! ╨п ╨б╨╡╤А╤С╨╢╨░. ╨б╨┐╤А╨╛╤Б╨╕ ╤З╤В╨╛-╨╜╨╕╨▒╤Г╨┤╤М ╨╕╨╗╨╕ ╨┐╨╛╨┐╤А╨╛╤Б╨╕ ╨▓╨║╨╗╤О╤З╨╕╤В╤М ╨┐╨╡╤Б╨╜╤О."
FALLBACK_TEXT = "╨Э╨╡ ╤Г╤Б╨┐╨╡╨╗ ╨┐╨╛╨┤╤Г╨╝╨░╤В╤М. ╨б╨║╨░╨╢╨╕ ╨╡╤Й╤С ╤А╨░╨╖╨╛╨║."
NO_KEY_TEXT = "╨п ╨┐╨╛╨║╨░ ╨╜╨╡ ╨╜╨░╤Б╤В╤А╨╛╨╡╨╜: ╨╜╨╡ ╤Е╨▓╨░╤В╨░╨╡╤В ╨║╨╗╤О╤З╨░ ╨╜╨╡╨╣╤А╨╛╤Б╨╡╤В╨╕. ╨Я╤А╨╛╨▓╨╡╤А╤М ╤Б╨╡╨║╤А╨╡╤В LLM_API_KEY ╨╜╨░ ╤Е╨╛╤Б╤В╨╕╨╜╨│╨╡."
POLLINATIONS_ERROR_TEXT = "╨Э╨╡ ╨┐╨╛╨╗╤Г╤З╨╕╨╗╨╛╤Б╤М ╨┐╨╛╨╗╤Г╤З╨╕╤В╤М ╨╛╤В╨▓╨╡╤В ╨╛╤В ╨▒╨╡╤Б╨┐╨╗╨░╤В╨╜╨╛╨╣ ╨╜╨╡╨╣╤А╨╛╤Б╨╡╤В╨╕. ╨Я╨╛╨┐╤А╨╛╨▒╤Г╨╣ ╨╡╤Й╤С ╤А╨░╨╖ ╤З╤Г╤В╤М ╨┐╨╛╨╖╨╢╨╡."
AUTH_ERROR_TEXT = "╨Ъ╨╗╤О╤З ╨╜╨╡╨╣╤А╨╛╤Б╨╡╤В╨╕ ╨╜╨╡ ╨┐╨╛╨┤╨╛╤И╤С╨╗. ╨Я╤А╨╛╨▓╨╡╤А╤М ╤Б╨╡╨║╤А╨╡╤В LLM_API_KEY ╨╜╨░ ╤Е╨╛╤Б╤В╨╕╨╜╨│╨╡."
BAD_MODEL_TEXT = "╨Ь╨╛╨┤╨╡╨╗╤М ╨╜╨╡╨╣╤А╨╛╤Б╨╡╤В╨╕ ╨╜╨╡╨┤╨╛╤Б╤В╤Г╨┐╨╜╨░. ╨Я╤А╨╛╨▓╨╡╤А╤М ╨┐╨╡╤А╨╡╨╝╨╡╨╜╨╜╤Г╤О LLM_MODEL."
RATE_LIMIT_TEXT = "╨Ы╨╕╨╝╨╕╤В ╨▒╨╡╤Б╨┐╨╗╨░╤В╨╜╨╛╨╣ ╨╜╨╡╨╣╤А╨╛╤Б╨╡╤В╨╕ ╨╕╤Б╤З╨╡╤А╨┐╨░╨╜. ╨Я╨╛╨┐╤А╨╛╨▒╤Г╨╣ ╤З╤Г╤В╤М ╨┐╨╛╨╖╨╢╨╡."
PRIVACY_ERROR_TEXT = "╨Т ╨╜╨░╤Б╤В╤А╨╛╨╣╨║╨░╤Е ╨┐╤А╨╕╨▓╨░╤В╨╜╨╛╤Б╤В╨╕ OpenRouter ╨╖╨░╨┐╤А╨╡╤Й╨╡╨╜╤Л ╨▒╨╡╤Б╨┐╨╗╨░╤В╨╜╤Л╨╡ ╨╝╨╛╨┤╨╡╨╗╨╕. ╨а╨░╨╖╤А╨╡╤И╨╕ ╨╕╤Е ╨╕ ╨┐╨╛╨▓╤В╨╛╤А╨╕."
CREDITS_ERROR_TEXT = "╨г ╨╜╨╡╨╣╤А╨╛╤Б╨╡╤В╨╕ ╨╖╨░╨║╨╛╨╜╤З╨╕╨╗╨╕╤Б╤М ╨▒╨╡╤Б╨┐╨╗╨░╤В╨╜╤Л╨╡ ╨╖╨░╨┐╤А╨╛╤Б╤Л. ╨Я╤А╨╛╨▓╨╡╤А╤М ╨╗╨╕╨╝╨╕╤В╤Л ╨▓ ╨║╨░╨▒╨╕╨╜╨╡╤В╨╡ OpenRouter."
MUSIC_ASK_TEXT = "╨Ъ╨░╨║╤Г╤О ╨┐╨╡╤Б╨╜╤О ╨╕╨╗╨╕ ╨╕╤Б╨┐╨╛╨╗╨╜╨╕╤В╨╡╨╗╤П ╨▓╨║╨╗╤О╤З╨╕╤В╤М?"
MUSIC_FAIL_TEXT = "╨Э╨╡ ╨┐╨╛╨╗╤Г╤З╨╕╨╗╨╛╤Б╤М ╨╜╨░╨╣╤В╨╕ ╨╕╨╗╨╕ ╨▓╨║╨╗╤О╤З╨╕╤В╤М ╤В╤А╨╡╨║. ╨Я╨╛╨┐╤А╨╛╨▒╤Г╨╣ ╨╜╨░╨╖╨▓╨░╤В╤М ╨╕╤Б╨┐╨╛╨╗╨╜╨╕╤В╨╡╨╗╤П ╨╕ ╨┐╨╡╤Б╨╜╤О ╨╕╨╜╨░╤З╨╡."
MUSIC_EMPTY_QUEUE_TEXT = "╨Ю╤З╨╡╤А╨╡╨┤╤М ╨┐╤Г╤Б╤В╨░. ╨Э╨░╨╖╨╛╨▓╨╕ ╨╕╤Б╨┐╨╛╨╗╨╜╨╕╤В╨╡╨╗╤П ╨╕ ╨┐╨╡╤Б╨╜╤О, ╨╕ ╤П ╨▓╨║╨╗╤О╤З╤Г."
GOODBYE_TEXT = "╨Ф╨╛ ╤Б╨▓╤П╨╖╨╕!"
MUSIC_STOP_TEXT = "╨Т╤Л╨║╨╗╤О╤З╨░╤О ╨╝╤Г╨╖╤Л╨║╤Г."

AUDIO_EVENT_TYPES = {
    "AudioPlayer.PlaybackStarted",
    "AudioPlayer.PlaybackNearlyFinished",
    "AudioPlayer.PlaybackFinished",
    "AudioPlayer.PlaybackStopped",
    "AudioPlayer.PlaybackFailed",
}


# ---------------------------------------------------------------------------
# ╨б╨╛╤Б╤В╨╛╤П╨╜╨╕╨╡ ╨┐╨╛╨╗╤М╨╖╨╛╨▓╨░╤В╨╡╨╗╨╡╨╣ ╨╕ ╨║╤Н╤И (╨▓ ╨┐╨░╨╝╤П╤В╨╕ ╨┐╤А╨╛╤Ж╨╡╤Б╤Б╨░)
# ---------------------------------------------------------------------------


@dataclass
class UserState:
    history: list[dict[str, str]] = field(default_factory=list)
    awaiting_music: bool = False
    current: Optional[dict[str, Any]] = None  # ╤В╤А╨╡╨║, ╨║╨╛╤В╨╛╤А╤Л╨╣ ╨╕╨│╤А╨░╨╡╤В (╤Б token)
    queue: list[dict[str, Any]] = field(default_factory=list)  # ╨╡╤Й╤С ╨╜╨╡ ╤А╨░╨╖╤А╨╡╤И╤С╨╜╨╜╤Л╨╡ ╨║╨░╨╜╨┤╨╕╨┤╨░╤В╤Л
    last_query: Optional[str] = None
    enqueued: bool = False  # ╤Г╨╢╨╡ ╨┐╨╛╤Б╤В╨░╨▓╨╕╨╗╨╕ ╤Б╨╗╨╡╨┤╤Г╤О╤Й╨╕╨╣ ╤В╤А╨╡╨║ ╨▓ ╨╛╤З╨╡╤А╨╡╨┤╤М ╨╜╨░ ╤Б╤В╨╛╤А╨╛╨╜╨╡ ╨Р╨╗╨╕╤Б╤Л
    updated_at: float = field(default_factory=time.time)


SESSIONS: dict[str, UserState] = {}
_CACHE: dict[str, tuple[float, Any]] = {}
_last_cleanup = 0.0


def _cleanup(now: float) -> None:
    global _last_cleanup
    if now - _last_cleanup < 600 and len(SESSIONS) <= MAX_SESSIONS:
        return
    _last_cleanup = now
    expired = [uid for uid, st in SESSIONS.items() if now - st.updated_at > SESSION_TTL_SECONDS]
    for uid in expired:
        SESSIONS.pop(uid, None)
    if len(SESSIONS) > MAX_SESSIONS:
        for uid, _ in sorted(SESSIONS.items(), key=lambda kv: kv[1].updated_at)[: len(SESSIONS) - MAX_SESSIONS]:
            SESSIONS.pop(uid, None)


def get_state(user_id: str, new_session: bool = False) -> UserState:
    now = time.time()
    _cleanup(now)
    state = SESSIONS.get(user_id)
    if state is None:
        state = UserState()
        SESSIONS[user_id] = state
    if new_session:
        # ╨Э╨╛╨▓╤Л╨╣ ╤Б╨╡╨░╨╜╤Б ╨╜╨░╨▓╤Л╨║╨░. ╨Ш╤Б╤В╨╛╤А╨╕╤О ╤З╨░╤В╨░ ╨╕ ╨╛╤З╨╡╤А╨╡╨┤╤М ╤В╤А╨╡╨║╨╛╨▓ ╤Б╨╛╤Е╤А╨░╨╜╤П╨╡╨╝, ╤З╤В╨╛╨▒╤Л
        # ╨б╨╡╤А╤С╨╢╨░ ╨┐╨╛╨╝╨╜╨╕╨╗ ╤А╨░╨╖╨│╨╛╨▓╨╛╤А, ╨░ ┬л╨┤╨░╨╗╤М╤И╨╡┬╗ ╤А╨░╨▒╨╛╤В╨░╨╗╨╛ ╨╕ ╨┐╨╛╤Б╨╗╨╡ ╨┐╨░╤Г╨╖╤Л.
        state.awaiting_music = False
    state.updated_at = now
    return state


def _cache_get(key: str, now: float) -> Any:
    item = _CACHE.get(key)
    if item is None:
        return None
    expires, value = item
    if expires < now:
        _CACHE.pop(key, None)
        return None
    return value


def _cache_set(key: str, value: Any, ttl: float) -> None:
    now = time.time()
    _CACHE[key] = (now + ttl, value)
    if len(_CACHE) > 300:
        for k, (exp, _) in list(_CACHE.items()):
            if exp < now:
                _CACHE.pop(k, None)
        while len(_CACHE) > 300:
            _CACHE.pop(next(iter(_CACHE)))


# ---------------------------------------------------------------------------
# ╨в╨╡╨║╤Б╤В, ╨╜╨╛╤А╨╝╨░╨╗╨╕╨╖╨░╤Ж╨╕╤П, ╤Б╨║╨╛╤А╨╕╨╜╨│ ╨╝╤Г╨╖╤Л╨║╨╕
# ---------------------------------------------------------------------------


def clean_meta(text: Any, limit: int = 120) -> str:
    value = html.unescape(str(text or ""))
    value = re.sub(r"[\x00-\x1f\x7f]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value[:limit].strip()


def norm(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).replace("╤С", "╨╡").replace("╨Б", "╨Х").lower()
    value = re.sub(r"[^0-9a-z╨░-╤П]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def tokens(text: str) -> list[str]:
    return re.findall(r"[0-9a-z╨░-╤П]+", norm(text))


def sanitize_tts(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text or ""))
    value = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", value)  # ╤Б╤Б╤Л╨╗╨║╨╕ -> ╤В╨╡╨║╤Б╤В
    value = re.sub(r"^#{1,6}\s*", "", value, flags=re.MULTILINE)
    value = re.sub(r"^\s*[-*тАв]\s+", "", value, flags=re.MULTILINE)
    value = value.replace("**", "").replace("__", "").replace("`", "")
    value = re.sub(r"[*_|>#]+", "", value)
    value = value.replace("\r", " ").replace("\n", " ")
    value = "".join(ch for ch in value if not (0x1F000 <= ord(ch) <= 0x1FAFF))
    value = re.sub(r"\s+", " ", value).strip()
    value = re.sub(r"^(?:╨б╨╡╤А╤С╨╢╨░|╨б╨╡╤А╨╡╨╢╨░)\s*:\s*", "", value, flags=re.IGNORECASE)
    if len(value) > 600:
        value = value[:597].rsplit(" ", 1)[0] + "..."
    return value


_QUERY_STOP = {
    "╨┐╨╡╤Б╨╜╤П", "╨┐╨╡╤Б╨╜╤О", "╨┐╨╡╤Б╨╜╨╕", "╨┐╨╡╤Б╨╡╨╜╨║╤Г", "╨╝╤Г╨╖╤Л╨║╨░", "╨╝╤Г╨╖╤Л╨║╤Г", "╨╝╤Г╨╖╤Л╨║╨╕", "╤В╤А╨╡╨║", "╤В╤А╨╡╨║╨░",
    "╨║╨╛╨╝╨┐╨╛╨╖╨╕╤Ж╨╕╤П", "╨║╨╛╨╝╨┐╨╛╨╖╨╕╤Ж╨╕╤О", "╨╕╤Б╨┐╨╛╨╗╨╜╨╕╤В╨╡╨╗╤М", "╨╕╤Б╨┐╨╛╨╗╨╜╨╕╤В╨╡╨╗╤П", "╨┐╨╛╨╢╨░╨╗╤Г╨╣╤Б╤В╨░", "╨╝╨╜╨╡", "╨┤╨░╨▓╨░╨╣",
    "╨║╨░╨║╤Г╤О", "╨║╨░╨║╨╛╨╣", "╨╜╨╕╨▒╤Г╨┤╤М", "╤З╤В╨╛",
}
_BAD_TITLE_WORDS = {
    "╨╕╨╜╤В╨╡╤А╨▓╤М╤О", "interview", "╨┐╨╛╨┤╨║╨░╤Б╤В", "podcast", "╨╛╨▒╨╖╨╛╤А", "╤А╨╡╨░╨║╤Ж╨╕╤П", "reaction",
    "╨┐╨╗╨╡╨╣╨╗╨╕╤Б╤В", "playlist", "shorts", "╤В╨╕╨║╤В╨╛╨║", "tiktok",
}


def _token_sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    shorter = min(len(a), len(b))
    if shorter < 4:
        return 0.0
    prefix = 0
    for x, y in zip(a, b):
        if x != y:
            break
        prefix += 1
    if prefix < 4:
        return 0.0
    ratio = prefix / shorter
    if ratio >= 0.85:
        return 0.95
    if ratio >= 0.7:
        return 0.8
    return 0.0


def relevance(query: str, title: str, channel: str = "") -> float:
    query_tokens = list(dict.fromkeys(t for t in tokens(query) if t not in _QUERY_STOP))
    if not query_tokens:
        return 0.0
    title_tokens = tokens(title)
    channel_tokens = tokens(channel)
    total = 0.0
    for qt in query_tokens:
        best_title = max((_token_sim(qt, tt) for tt in title_tokens), default=0.0)
        best_channel = max((_token_sim(qt, ct) for ct in channel_tokens), default=0.0)
        total += max(best_title, 0.45 * best_channel)
    return total / len(query_tokens)


def score_candidate(query: str, candidate: dict[str, Any]) -> float:
    score = relevance(query, candidate.get("title", ""), candidate.get("channel", ""))
    duration = float(candidate.get("duration") or 0)
    if duration:
        if duration < 45:
            score -= 0.30  # 30-╤Б╨╡╨║╤Г╨╜╨┤╨╜╤Л╨╡ ╨┐╤А╨╡╨▓╤М╤О SoundCloud
        elif duration > 720:
            score -= 0.22  # ╤З╨░╤Б╨╛╨▓╤Л╨╡ ╨╕╨╜╤В╨╡╤А╨▓╤М╤О ╨╕ ╨╝╨╕╨║╤Б╤Л
        elif 70 <= duration <= 420:
            score += 0.05
        else:
            score += 0.02
    if candidate.get("source") == "soundcloud":
        score += 0.04  # SoundCloud ╨╜╨░╨┤╤С╨╢╨╜╨╡╨╡ ╨┐╤А╨╕ ╨╖╨░╨┐╤Г╤Б╨║╨╡ ╤Б HF: ╤Б╤Б╤Л╨╗╨║╨╕ ╨╜╨╡ ╨┐╤А╨╕╨▓╤П╨╖╨░╨╜╤Л ╨║ IP
    if set(tokens(candidate.get("title", ""))) & _BAD_TITLE_WORDS:
        score -= 0.18
    return round(score, 4)


# ---------------------------------------------------------------------------
# yt-dlp: ╨┐╨╛╨╕╤Б╨║ ╨╕ ╨┐╨╛╨╗╤Г╤З╨╡╨╜╨╕╨╡ ╨┐╤А╤П╨╝╨╛╨│╨╛ ╨░╤Г╨┤╨╕╨╛╨┐╨╛╤В╨╛╨║╨░
# ---------------------------------------------------------------------------


class _YdlLogger:
    def debug(self, msg: str) -> None:
        log.debug("yt-dlp: %s", msg)

    def info(self, msg: str) -> None:
        log.debug("yt-dlp: %s", msg)

    def warning(self, msg: str) -> None:
        log.debug("yt-dlp warning: %s", msg)

    def error(self, msg: str) -> None:
        log.debug("yt-dlp error: %s", msg)


def _flat_search(source: str, query: str) -> list[dict[str, Any]]:
    """╨С╤Л╤Б╤В╤А╤Л╨╣ ╨┐╨╛╨╕╤Б╨║ ╨▒╨╡╨╖ ╨╕╨╖╨▓╨╗╨╡╤З╨╡╨╜╨╕╤П ╤Б╤Б╤Л╨╗╨╛╨║: ╨▓╨╛╨╖╨▓╤А╨░╤Й╨░╨╡╤В ╨║╨░╨╜╨┤╨╕╨┤╨░╤В╨╛╨▓ ╤Б ╨╜╨░╨╖╨▓╨░╨╜╨╕╤П╨╝╨╕."""
    if source == "soundcloud":
        prefix, limit = "scsearch", 8
    else:
        prefix, limit = "ytsearch", 5
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": True,
        "noplaylist": True,
        "ignoreerrors": True,
        "playlistend": limit,
        "socket_timeout": 4,
        "retries": 0,
        "extractor_retries": 0,
        "cachedir": False,
        "logger": _YdlLogger(),
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"{prefix}{limit}:{query}", download=False) or {}
    result: list[dict[str, Any]] = []
    for entry in list(info.get("entries") or []):
        if not isinstance(entry, dict):
            continue
        url = str(entry.get("webpage_url") or entry.get("url") or "").strip()
        title = clean_meta(entry.get("title"), 140)
        if not url or not title:
            continue
        if source == "soundcloud" and not any(h in url for h in ("soundcloud.com", "sndcdn.com")):
            continue
        if source == "youtube" and not any(h in url for h in ("youtube.com", "youtu.be")):
            continue
        try:
            duration = float(entry.get("duration") or 0)
        except (TypeError, ValueError):
            duration = 0.0
        channel = clean_meta(entry.get("channel") or entry.get("uploader") or entry.get("artist") or "", 80)
        result.append(
            {"source": source, "url": url, "title": title, "channel": channel, "duration": duration}
        )
    return result


def _extract_track(candidate: dict[str, Any]) -> dict[str, Any]:
    """╨Я╨╛╨╗╤Г╤З╨╕╤В╤М ╨┐╤А╤П╨╝╨╛╨╣ URL ╨░╤Г╨┤╨╕╨╛╨┐╨╛╤В╨╛╨║╨░ ╨┤╨╗╤П ╨▓╤Л╨▒╤А╨░╨╜╨╜╨╛╨│╨╛ ╨║╨░╨╜╨┤╨╕╨┤╨░╤В╨░."""
    source = candidate.get("source", "soundcloud")
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "socket_timeout": 5,
        "retries": 0,
        "extractor_retries": 0,
        "cachedir": False,
        "logger": _YdlLogger(),
        # ╨Я╤А╨╡╨┤╨┐╨╛╤З╨╕╤В╨░╨╡╨╝ ╨┐╤А╨╛╨│╤А╨╡╤Б╤Б╨╕╨▓╨╜╤Л╨╣ m4a/aac ╨╕╨╗╨╕ mp3; HLS SoundCloud ╤В╨╛╨╢╨╡ ╨┐╨╛╨┤╤Е╨╛╨┤╨╕╤В.
        "format": "bestaudio[protocol^=http][ext=m4a]/bestaudio[protocol^=http]/bestaudio/best",
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(candidate["url"], download=False) or {}
    if info.get("entries"):
        entries = [e for e in info["entries"] if isinstance(e, dict)]
        info = entries[0] if entries else {}

    stream_url = str(info.get("url") or "").strip()
    if not stream_url.startswith(("http://", "https://")):
        stream_url = ""
        for fmt in reversed(info.get("formats") or []):
            fmt_url = str(fmt.get("url") or "")
            if fmt_url.startswith(("http://", "https://")) and fmt.get("acodec") not in (None, "none"):
                stream_url = fmt_url
                break
    if not stream_url:
        raise ValueError("yt-dlp did not return a stream URL")

    title = clean_meta(info.get("title") or candidate.get("title"), 120) or "╨в╤А╨╡╨║"
    channel = clean_meta(
        info.get("artist") or info.get("creator") or info.get("uploader") or candidate.get("channel") or "",
        80,
    )
    if source == "soundcloud":
        parts = re.split(r"\s+[-тАУтАФ]\s+", title, maxsplit=1)
        if len(parts) == 2 and 1 <= len(parts[0]) <= 40 and parts[1].strip():
            channel = parts[0].strip()
            title = parts[1].strip()[:120]
    if channel and norm(channel) == norm(title):
        channel = ""

    art = ""
    if source == "youtube":
        video_id = str(info.get("id") or "")
        if re.fullmatch(r"[A-Za-z0-9_-]{6,}", video_id):
            art = f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"
    if not art:
        thumb = str(info.get("thumbnail") or "")
        if thumb.startswith("http://") or thumb.startswith("https://"):
            art = thumb
    if not art:
        for thumb in reversed(info.get("thumbnails") or []):
            thumb_url = str(thumb.get("url") or "")
            if thumb_url.startswith(("http://", "https://")):
                art = thumb_url
                break
    if art.startswith("http://"):
        art = "https://" + art[7:]
    if not art.startswith("https://"):
        art = ""

    try:
        duration = float(info.get("duration") or candidate.get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0.0
    return {
        "url": stream_url,
        "title": title,
        "sub_title": channel,
        "art": art,
        "source": source,
        "duration": duration,
        "webpage_url": str(info.get("webpage_url") or candidate.get("url") or ""),
    }


async def _async_extract(candidate: dict[str, Any], deadline: float) -> dict[str, Any]:
    remaining = deadline - time.monotonic()
    if remaining <= 0.25:
        raise asyncio.TimeoutError("no time left for extraction")
    return await asyncio.wait_for(asyncio.to_thread(_extract_track, candidate), timeout=remaining)


def _candidate_key(candidate: dict[str, Any]) -> tuple[str, str]:
    return str(candidate.get("source", "")), str(candidate.get("url", ""))


def _is_similar_title(title_norm: str, known: list[str]) -> bool:
    if not title_norm:
        return True
    for other in known:
        if not other:
            continue
        if title_norm == other:
            return True
        if len(title_norm) <= len(other) + 20 and (title_norm in other or other in title_norm):
            return True
    return False


async def search_and_resolve(
    query: str, deadline: float
) -> tuple[Optional[dict[str, Any]], list[dict[str, Any]]]:
    """╨Э╨░╨╣╤В╨╕ ╤В╤А╨╡╨║ ╨┐╨╛ ╨╖╨░╨┐╤А╨╛╤Б╤Г ╨╕ ╨▓╨╡╤А╨╜╤Г╤В╤М (╤А╨░╨╖╤А╨╡╤И╤С╨╜╨╜╤Л╨╣ ╤В╤А╨╡╨║, ╨╛╤З╨╡╤А╨╡╨┤╤М ╨║╨░╨╜╨┤╨╕╨┤╨░╤В╨╛╨▓).

    ╨Я╨╛╨╕╤Б╨║ SoundCloud ╨╕ YouTube ╨╕╨┤╤С╤В ╨┐╨░╤А╨░╨╗╨╗╨╡╨╗╤М╨╜╨╛; ╤Б╤Б╤Л╨╗╨║╨╕ ╨╕╨╖╨▓╨╗╨╡╨║╨░╤О╤В╤Б╤П ╤В╨╛╨╗╤М╨║╨╛ ╨┤╨╗╤П
    ╨┐╨╛╨▒╨╡╨┤╨╕╤В╨╡╨╗╤П (╨╕, ╨┐╤А╨╕ ╨▒╤Л╤Б╤В╤А╨╛╨╣ ╨╛╤И╨╕╨▒╨║╨╡, ╨┤╨╗╤П ╨╖╨░╨┐╨░╤Б╨╜╨╛╨│╨╛ ╨║╨░╨╜╨┤╨╕╨┤╨░╤В╨░).
    """
    query = norm(query)
    if not query:
        return None, []
    now = time.time()
    cached = _cache_get(f"track:{query}", now)
    if isinstance(cached, dict):
        return dict(cached["track"]), [dict(c) for c in cached["queue"]]

    sources = ["soundcloud"] + (["youtube"] if ENABLE_YOUTUBE else [])
    scored: list[dict[str, Any]] = []
    tasks: list[tuple[str, asyncio.Task[list[dict[str, Any]]]]] = []

    for source in sources:
        cache_key = f"flat:{source}:{query}"
        cached_flat = _cache_get(cache_key, now)
        if isinstance(cached_flat, list):
            for c in cached_flat:
                item = dict(c)
                item["score"] = score_candidate(query, item)
                scored.append(item)
        else:
            task = asyncio.create_task(asyncio.to_thread(_flat_search, source, query))
            tasks.append((source, task))

    if tasks:
        wait_for = max(0.0, min(MUSIC_FLAT_WAIT_SECONDS, deadline - time.monotonic() - 0.35))
        if wait_for > 0:
            await asyncio.wait([t for _, t in tasks], timeout=wait_for)
        for source, task in tasks:
            if not task.done():
                task.cancel()
                log.info("flat search %s timed out for %r", source, query)
                continue
            try:
                found = task.result()
            except Exception as exc:  # yt-dlp ╨╝╨╛╨╢╨╡╤В ╨▒╤А╨╛╤Б╨╕╤В╤М ╤З╤В╨╛ ╤Г╨│╨╛╨┤╨╜╨╛
                log.warning("flat search %s failed for %r: %s: %s", source, query, type(exc).__name__, str(exc)[:200])
                continue
            cleaned = [dict(c) for c in (found or [])]
            _cache_set(f"flat:{source}:{query}", cleaned, FLAT_CACHE_TTL)
            for c in cleaned:
                item = dict(c)
                item["score"] = score_candidate(query, item)
                scored.append(item)

    if not scored:
        return None, []

    scored.sort(key=lambda c: c.get("score", 0.0), reverse=True)
    best_sc = next((c for c in scored if c["source"] == "soundcloud"), None)
    best_yt = next((c for c in scored if c["source"] == "youtube"), None)
    if best_sc is None:
        first = best_yt
    elif best_yt is None:
        first = best_sc
    elif best_yt["score"] >= best_sc["score"] + 0.08:
        first = best_yt
    else:
        first = best_sc
    if first is None:
        return None, []

    other = best_yt if first["source"] == "soundcloud" else best_sc
    attempt_order: list[dict[str, Any]] = [first]
    if other is not None and other is not first:
        attempt_order.append(other)
    for c in scored:
        if c is not first and c is not other:
            attempt_order.append(c)
    seen: set[tuple[str, str]] = set()
    candidates: list[dict[str, Any]] = []
    for c in attempt_order:
        key = _candidate_key(c)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(c)

    chosen: Optional[dict[str, Any]] = None
    track: Optional[dict[str, Any]] = None
    for cand in candidates:
        if deadline - time.monotonic() <= 0.25:
            break
        try:
            track = await _async_extract(cand, deadline)
            chosen = cand
            break
        except Exception as exc:
            log.warning(
                "extract %s failed for %r: %s: %s",
                cand.get("source"), query, type(exc).__name__, str(exc)[:180],
            )
    if track is None or chosen is None:
        return None, []

    known_titles = [norm(track.get("title", "")), norm(chosen.get("title", ""))]
    known_titles = [t for t in known_titles if t]
    queue: list[dict[str, Any]] = []
    for c in sorted(scored, key=lambda x: x.get("score", 0.0), reverse=True):
        if _candidate_key(c) == _candidate_key(chosen):
            continue
        if c.get("score", 0.0) < 0.3:
            continue
        duration = float(c.get("duration") or 0)
        if duration and duration < 45:
            continue
        title_norm = norm(c.get("title", ""))
        if _is_similar_title(title_norm, known_titles):
            continue
        known_titles.append(title_norm)
        queue.append({k: c.get(k) for k in ("source", "url", "title", "channel", "duration", "score")})
        if len(queue) >= 4:
            break

    result = {"track": track, "queue": queue}
    _cache_set(f"track:{query}", result, TRACK_CACHE_TTL)
    log.info(
        "music resolved: query=%r -> %r [%s, score=%.2f, queue=%d]",
        query, track.get("title"), track.get("source"), chosen.get("score", 0.0), len(queue),
    )
    return dict(track), [dict(c) for c in queue]


# ---------------------------------------------------------------------------
# LLM (OpenRouter / Groq / ╨╗╤О╨▒╨╛╨╣ OpenAI-╤Б╨╛╨▓╨╝╨╡╤Б╤В╨╕╨╝╤Л╨╣ API)
# ---------------------------------------------------------------------------

_llm_client: Optional[openai.AsyncOpenAI] = None


def _llm_default_headers() -> dict[str, str]:
    if not LLM_IS_OPENROUTER:
        return {}
    # OpenRouter ╨┐╤А╨╛╤Б╨╕╤В ╤Г╨║╨░╨╖╤Л╨▓╨░╤В╤М ╨╜╨░╨╖╨▓╨░╨╜╨╕╨╡ ╨┐╤А╨╕╨╗╨╛╨╢╨╡╨╜╨╕╤П (╨╜╨╡╨╛╨▒╤П╨╖╨░╤В╨╡╨╗╤М╨╜╨╛, ╨╜╨╛ ╨┐╨╛╨╗╨╡╨╖╨╜╨╛).
    return {"X-Title": os.getenv("LLM_APP_NAME", "Serezha Yandex Skill").strip() or "Serezha Yandex Skill"}


def get_llm_client() -> Optional[openai.AsyncOpenAI]:
    global _llm_client
    if LLM_API_KEY:
        if _llm_client is None:
            _llm_client = openai.AsyncOpenAI(
                api_key=LLM_API_KEY,
                base_url=LLM_BASE_URL,
                timeout=CHAT_BUDGET_SECONDS,
                max_retries=0,
                default_headers=_llm_default_headers() or None,
            )
        return _llm_client
    # Key not set тЖТ ╨╕╤Б╨┐╨╛╨╗╤М╨╖╤Г╨╡╨╝ Pollinations (╨▒╨╡╤Б╨┐╨╗╨░╤В╨╜╨╛, ╨▒╨╡╨╖ ╤А╨╡╨│╨╕╤Б╤В╤А╨░╤Ж╨╕╨╕, ╨╕╨╖ ╨а╨д)
    # ╨б╨╛╨╖╨┤╨░╤С╨╝ "╨╗╨╡╨╜╨╕╨▓╨╛" ╨┐╤А╨╕ ╨┐╨╡╤А╨▓╨╛╨╝ ╨▓╤Л╨╖╨╛╨▓╨╡ ask_llm, ╤З╤В╨╛╨▒╤Л ╨╜╨╡ ╨┤╨╡╤А╨╢╨░╤В╤М ╨╗╨╕╤И╨╜╨╕╨╣ ╨║╨╗╨╕╨╡╨╜╤В
    return None


def _classify_llm_error(exc: BaseException) -> str:
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, openai.APITimeoutError)):
        return "timeout"
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return "auth"
    if isinstance(exc, openai.RateLimitError):
        return "rate_limit"
    status = getattr(exc, "status_code", None)
    message = str(exc).lower()
    body = getattr(exc, "body", None)
    if body is not None:
        try:
            message += " " + str(body).lower()
        except Exception:
            pass
    # OpenRouter: ┬лNo endpoints found matching your data policy┬╗ тАФ ╨▓ ╨╜╨░╤Б╤В╤А╨╛╨╣╨║╨░╤Е
    # ╨┐╤А╨╕╨▓╨░╤В╨╜╨╛╤Б╤В╨╕ ╨╖╨░╨┐╤А╨╡╤Й╨╡╨╜╤Л ╨┐╤А╨╛╨▓╨░╨╣╨┤╨╡╤А╤Л ╨▒╨╡╤Б╨┐╨╗╨░╤В╨╜╤Л╤Е ╨╝╨╛╨┤╨╡╨╗╨╡╨╣, ╨║╨╛╤В╨╛╤А╤Л╨╡ ╨╛╨▒╤Г╤З╨░╤О╤В╤Б╤П ╨╜╨░ ╨┐╤А╨╛╨╝╨┐╤В╨░╤Е.
    if "data policy" in message or "no endpoints found" in message:
        return "privacy"
    if isinstance(exc, openai.NotFoundError):
        return "bad_model"
    if status in (400, 404, 422) and any(
        marker in message
        for marker in (
            "decommission", "does not exist", "model_not_found", "model not found",
            "unknown model", "not a valid model", "invalid model",
        )
    ):
        return "bad_model"
    if status in (401, 403):
        return "auth"
    if status == 402:
        return "credits"
    if status == 404:
        return "bad_model"
    if status == 429:
        return "rate_limit"
    return "other"


def _time_note(tz_name: str) -> str:
    now_utc = datetime.now(timezone.utc)
    tz: Any = timezone(timedelta(hours=3))
    tz_label = "╨Ь╨б╨Ъ"
    raw_tz = (tz_name or "").strip()
    if raw_tz and ZoneInfo is not None:
        try:
            tz = ZoneInfo(raw_tz)
            tz_label = raw_tz
        except Exception:
            pass
    now = now_utc.astimezone(tz)
    weekdays = ["╨┐╨╛╨╜╨╡╨┤╨╡╨╗╤М╨╜╨╕╨║", "╨▓╤В╨╛╤А╨╜╨╕╨║", "╤Б╤А╨╡╨┤╨░", "╤З╨╡╤В╨▓╨╡╤А╨│", "╨┐╤П╤В╨╜╨╕╤Ж╨░", "╤Б╤Г╨▒╨▒╨╛╤В╨░", "╨▓╨╛╤Б╨║╤А╨╡╤Б╨╡╨╜╤М╨╡"]
    return (
        f"╨б╨╡╨╣╤З╨░╤Б {now:%d.%m.%Y, %H:%M} ({tz_label}), {weekdays[now.weekday()]}. "
        "╨Ш╤Б╨┐╨╛╨╗╤М╨╖╤Г╨╣ ╤Н╤В╨╛, ╨╡╤Б╨╗╨╕ ╤Б╨┐╤А╨░╤И╨╕╨▓╨░╤О╤В ╨┐╤А╨╛ ╨▓╤А╨╡╨╝╤П, ╨┤╨░╤В╤Г ╨╕╨╗╨╕ ╨┤╨╡╨╜╤М ╨╜╨╡╨┤╨╡╨╗╨╕."
    )


async def ask_llm(messages: list[dict[str, str]]) -> tuple[Optional[str], Optional[str]]:
    """╨Т╨╡╤А╨╜╤Г╤В╤М (╤В╨╡╨║╤Б╤В ╨╛╤В╨▓╨╡╤В╨░, ╨║╨╛╨┤ ╨╛╤И╨╕╨▒╨║╨╕). ╨Я╨╡╤А╨╡╨▒╨╕╤А╨░╨╡╤В ╨╖╨░╨┐╨░╤Б╨╜╤Л╨╡ ╨╝╨╛╨┤╨╡╨╗╨╕, ╨┐╨╛╨║╨░ ╤Г╨║╨╗╨░╨┤╤Л╨▓╨░╨╡╤В╤Б╤П ╨▓ ╨▒╤О╨┤╨╢╨╡╤В."""
    client = get_llm_client()
    models: list[str] = llm_models()
    started = time.monotonic()

    # ╨Х╤Б╨╗╨╕╨║╨╗╤О╤З╨░ ╨╜╨╡╤В тАФ ╨┐╤А╨╛╨▒╤Г╨╡╨╝ Pollinations ╨┐╤А╤П╨╝╤Л╨╝ HTTP (╨▒╨╡╤Б╨┐╨╗╨░╤В╨╜╨╛, ╨╕╨╖ ╨а╨д)
    if client is None:
        try:
            # ╨Ш╤Б╨┐╨╛╨╗╤М╨╖╤Г╨╡╨╝ ╨┐╨╛╤В╨╛╨║ ╨┤╨╗╤П ╤Б╨╕╨╜╤Е╤А╨╛╨╜╨╜╨╛╨│╨╛ urllib, ╤З╤В╨╛╨▒╤Л ╨╜╨╡ ╨▒╨╗╨╛╨║╨╕╤А╨╛╨▓╨░╤В╤М event loop
            import urllib.request, json

            def pollinations_request():
                url = "https://text.pollinations.ai/openai"
                data = {
                    "model": DEFAULT_POLLINATIONS_MODEL,
                    "messages": messages,
                    "temperature": LLM_TEMPERATURE,
                    "max_tokens": 180,
                }
                req_data = json.dumps(data).encode("utf-8")
                for attempt in range(2):
                    req = urllib.request.Request(
                        url,
                        data=req_data,
                        headers={
                            "Content-Type": "application/json",
                            "Accept": "application/json",
                            "User-Agent": "serezha-skill/1.0",
                        },
                        method="POST",
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=max(2.0, CHAT_BUDGET_SECONDS - 0.2)) as resp:
                            body = json.loads(resp.read().decode("utf-8"))
                        text = (body.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()
                        if text:
                            return text
                    except Exception as e:
                        err = str(e)[:200]
                        log.warning("Pollinations attempt %s failed: %s", attempt + 1, err)
                        if ("429" in err or "402" in err) and attempt == 0 and (time.monotonic() - started) < (CHAT_BUDGET_SECONDS - 1.2):
                            time.sleep(1.0)
                            continue
                        return None
                return None

            content = await asyncio.to_thread(pollinations_request)
            if content:
                return content, None
            return None, "pollinations"
        except Exception as e:
            log.warning("Pollinations fallback failed: %s", str(e)[:200])
            return None, "pollinations"

    started = time.monotonic()
    last_error = "other"
    for model in models:
        attempts = 2
        for attempt in range(attempts):
            remaining = CHAT_BUDGET_SECONDS - (time.monotonic() - started)
            if remaining < 0.45:
                if last_error is None:
                    last_error = "timeout"
                return None, last_error
            # ╨Э╨░ ╨┐╨╛╨▓╤В╨╛╤А╨╜╨╛╨╣ ╨┐╨╛╨┐╤Л╤В╨║╨╡ ╤Г╤А╨╡╨╖╨░╨╡╨╝ ╨╕╤Б╤В╨╛╤А╨╕╤О, ╤З╤В╨╛╨▒╤Л ╨╛╤В╨▓╨╡╤В ╨┐╤А╨╕╤И╤С╨╗ ╨▒╤Л╤Б╤В╤А╨╡╨╡.
            attempt_messages = messages
            if attempt > 0 and len(messages) > 3:
                attempt_messages = [messages[0]] + messages[-(min(2, len(messages) - 1)) :]
            # ╨Я╨╡╤А╨▓╨░╤П ╨┐╨╛╨┐╤Л╤В╨║╨░: ╨╜╨╡ ╨╢╨┤╤С╨╝ ╤Б╨╗╨╕╤И╨║╨╛╨╝ ╨┤╨╛╨╗╨│╨╛, ╤З╤В╨╛╨▒╤Л ╨╛╤Б╤В╨░╨▓╨╕╤В╤М ╨▓╤А╨╡╨╝╤П ╨╜╨░ ╤А╨╡╤В╤А╨░╨╣.
            per_attempt = min(max(0.5, remaining - 0.1), 2.6 if attempt == 0 else max(0.5, remaining - 0.1))
            try:
                resp = await asyncio.wait_for(
                    client.chat.completions.create(
                        model=model,
                        messages=attempt_messages,
                        temperature=LLM_TEMPERATURE,
                        max_tokens=220,
                        extra_headers=extra_headers or None,
                    ),
                    timeout=per_attempt,
                )
                content = (resp.choices[0].message.content or "").strip()
                if content:
                    return content, None
                last_error = "empty"
                log.warning("LLM model %s returned empty content (attempt %s)", model, attempt + 1)
            except Exception as exc:
                last_error = _classify_llm_error(exc)
                log.warning(
                    "LLM request failed: model=%s attempt=%s error=%s (%s: %s)",
                    model, attempt + 1, last_error, type(exc).__name__, str(exc)[:300],
                )
                if last_error in {"auth", "no_key", "privacy", "bad_model"}:
                    return None, last_error
                # rate_limit/credits -> try next model
                if last_error in {"rate_limit", "credits"}:
                    break
            # ╨Я╨╛╨▓╤В╨╛╤А╤П╨╡╨╝ ╤В╨╛╨╗╤М╨║╨╛ ╨┐╤А╨╕ ╤В╨░╨╣╨╝╨░╤Г╤В╨╡/╨┐╤Г╤Б╤В╨╛╨╝ ╨╛╤В╨▓╨╡╤В╨╡ ╨╕ ╨╡╤Б╨╗╨╕ ╨╡╤Й╤С ╨╡╤Б╤В╤М ╨▓╤А╨╡╨╝╤П.
            if last_error not in {"timeout", "empty"}:
                break
            if attempt == attempts - 1 or (CHAT_BUDGET_SECONDS - (time.monotonic() - started)) < 0.7:
                break
    return None, last_error


def chat_error_text(error: Optional[str]) -> str:
    if error == "no_key":
        return NO_KEY_TEXT
    if error == "pollinations":
        return POLLINATIONS_ERROR_TEXT
    if error == "auth":
        return AUTH_ERROR_TEXT
    if error == "bad_model":
        return BAD_MODEL_TEXT
    if error == "rate_limit":
        return RATE_LIMIT_TEXT
    if error == "privacy":
        return PRIVACY_ERROR_TEXT
    if error == "credits":
        return CREDITS_ERROR_TEXT
    return FALLBACK_TEXT


# ---------------------------------------------------------------------------
# ╨Ю╤В╨▓╨╡╤В╤Л ╨Р╨╗╨╕╤Б╨╡, ╨╝╤Г╨╖╤Л╨║╨░╨╗╤М╨╜╤Л╨╡ ╨┤╨╕╤А╨╡╨║╤В╨╕╨▓╤Л
# ---------------------------------------------------------------------------


def make_response(
    text: str = "",
    end_session: bool = False,
    directives: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    response: dict[str, Any] = {"text": str(text or "")[:1024], "end_session": bool(end_session)}
    if directives:
        response["directives"] = directives
    return {"response": response, "version": "1.0"}


def empty_event_response() -> dict[str, Any]:
    return make_response("", end_session=False)


def _new_token() -> str:
    return secrets.token_urlsafe(12)


def build_play_directive(
    track: dict[str, Any], token: str, expected_previous_token: Optional[str] = None
) -> dict[str, Any]:
    stream: dict[str, Any] = {"url": track["url"], "offset_ms": 0, "token": token}
    if expected_previous_token:
        stream["expected_previous_token"] = expected_previous_token
    metadata: dict[str, Any] = {"title": clean_meta(track.get("title"), 110) or "╨в╤А╨╡╨║"}
    if track.get("sub_title"):
        metadata["sub_title"] = clean_meta(track.get("sub_title"), 90)
    if track.get("art"):
        metadata["art"] = {"url": track["art"]}
    return {"audio_player": {"action": "Play", "item": {"stream": stream, "metadata": metadata}}}


def build_stop_directive(track: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    # ╨Я╨╛ ╤Б╤Е╨╡╨╝╨╡ ╨┤╨╛╨║╤Г╨╝╨╡╨╜╤В╨░╤Ж╨╕╨╕ item ╨╛╨▒╤П╨╖╨░╤В╨╡╨╗╨╡╨╜ ╨╕ ╨┤╨╗╤П Stop; ╨┐╨╗╨╡╨╡╤А ╨╕╤Б╨┐╨╛╨╗╤М╨╖╤Г╨╡╤В ╤В╨╛╨╗╤М╨║╨╛ action.
    url = (track or {}).get("url") or "https://example.com/"
    token = (track or {}).get("token") or "stop"
    item: dict[str, Any] = {"stream": {"url": url, "offset_ms": 0, "token": token}}
    title = clean_meta((track or {}).get("title"), 110)
    if title:
        item["metadata"] = {"title": title}
    return {"audio_player": {"action": "Stop", "item": item}}


def track_announcement(track: dict[str, Any]) -> str:
    title = clean_meta(track.get("title"), 80) or "╤В╤А╨╡╨║"
    artist = clean_meta(track.get("sub_title"), 60)
    if artist:
        text = f"╨Т╨║╨╗╤О╤З╨░╤О: {artist} тАФ {title}."
    else:
        text = f"╨Т╨║╨╗╤О╤З╨░╤О: {title}."
    return text[:250]


# ---------------------------------------------------------------------------
# ╨Ъ╨╛╨╝╨░╨╜╨┤╤Л ╨╕ ╤Б╤Ж╨╡╨╜╨░╤А╨╕╨╕
# ---------------------------------------------------------------------------

_MUSIC_PREFIX_RE = re.compile(r"^(╨▓╨║╨╗╤О╤З╨╕|╨▓╨║╨╗╤О╤З╨░╨╣|╨┐╨╛╤Б╤В╨░╨▓╤М|╤Б╤Л╨│╤А╨░╨╣|╨▓╤А╤Г╨▒╨╕|╨┐╨╛╨╕╨│╤А╨░╨╣)\b(.*)$")
_FILLER_RE = re.compile(
    r"^(?:╨╝╨╜╨╡|╨┐╨╛╨╢╨░╨╗╤Г╨╣╤Б╤В╨░|╨┤╨░╨▓╨░╨╣|╨║╨░╨║╤Г╤О-╨╜╨╕╨▒╤Г╨┤╤М|╨║╨░╨║╨╛╨╣-╨╜╨╕╨▒╤Г╨┤╤М|╤З╤В╨╛-╨╜╨╕╨▒╤Г╨┤╤М|╨┐╨╡╤Б╨╜╤О|╨┐╨╡╤Б╨╡╨╜╨║╤Г|╨┐╨╡╤Б╨╜╤П|╨┐╨╡╤Б╨╜╨╕|"
    r"╨╝╤Г╨╖╤Л╨║╤Г|╨╝╤Г╨╖╤Л╨║╨░|╨╝╤Г╨╖╤Л╨║╨╕|╤В╤А╨╡╨║|╤В╤А╨╡╨║╨░|╨║╨╛╨╝╨┐╨╛╨╖╨╕╤Ж╨╕╤О|╨║╨╛╨╝╨┐╨╛╨╖╨╕╤Ж╨╕╤П|╨╕╤Б╨┐╨╛╨╗╨╜╨╕╤В╨╡╨╗╤П|╨╕╤Б╨┐╨╛╨╗╨╜╨╕╤В╨╡╨╗╤М|"
    r"╨│╤А╤Г╨┐╨┐╤Г|╨│╤А╤Г╨┐╨┐╤Л|╨│╤А╤Г╨┐╨┐╨░)(?:\s+|$)"
)
_MUSIC_STOP_EXACT = {
    "╨┐╨░╤Г╨╖╨░", "╨╜╨░ ╨┐╨░╤Г╨╖╤Г", "╤В╨╕╤И╨╕╨╜╨░", "╤Б╤В╨╛╨┐ ╨╝╤Г╨╖╤Л╨║╨░", "╤Б╤В╨╛╨┐ ╨┐╨╗╨╡╨╡╤А", "╨▓╤Л╨║╨╗╤О╤З╨╕ ╨╝╤Г╨╖╤Л╨║╤Г",
    "╨▓╤Л╨║╨╗╤О╤З╨╕ ╨┐╨╡╤Б╨╜╤О", "╨▓╤Л╨║╨╗╤О╤З╨╕ ╤В╤А╨╡╨║", "╨▓╤Л╨║╨╗╤О╤З╨╕ ╨┐╨╗╨╡╨╡╤А", "╨╛╤Б╤В╨░╨╜╨╛╨▓╨╕ ╨╝╤Г╨╖╤Л╨║╤Г", "╨╛╤Б╤В╨░╨╜╨╛╨▓╨╕ ╨┐╨╡╤Б╨╜╤О",
    "╨┐╤А╨╡╨║╤А╨░╤В╨╕ ╨╝╤Г╨╖╤Л╨║╤Г", "╤Е╨▓╨░╤В╨╕╤В ╨╝╤Г╨╖╤Л╨║╨╕", "╤Г╨▒╨╡╤А╨╕ ╨╝╤Г╨╖╤Л╨║╤Г", "╨▓╤Л╨║╨╗╤О╤З╨╕", "╨╛╤В╨║╨╗╤О╤З╨╕ ╨╝╤Г╨╖╤Л╨║╤Г",
}
_EXIT_EXACT = {
    "╨▓╤Л╤Е╨╛╨┤", "╨▓╤Л╤Е╨╛╨┤ ╨╕╨╖ ╨╜╨░╨▓╤Л╨║╨░", "╨┐╨╛╨║╨░", "╨┤╨╛ ╤Б╨▓╨╕╨┤╨░╨╜╨╕╤П", "╨╖╨░╨║╨╛╨╜╤З╨╕╤В╤М", "╨╖╨░╨▓╨╡╤А╤И╨╕╤В╤М",
    "╨▓╤Л╨╣╤В╨╕", "╨╖╨░╨║╤А╨╛╨╣ ╨╜╨░╨▓╤Л╨║", "╨╖╨░╨║╤А╨╛╨╣╤Б╤П", "╨╛╤В╨║╨╗╤О╤З╨╕╤Б╤М",
}
_BARE_STOP = {"╤Б╤В╨╛╨┐", "╤Е╨▓╨░╤В╨╕╤В", "╨┤╨╛╤Б╤В╨░╤В╨╛╤З╨╜╨╛", "╨╛╤Б╤В╨░╨╜╨╛╨▓╨╕╤Б╤М", "╨┐╤А╨╡╨║╤А╨░╤В╨╕"}
_NEXT_EXACT = {
    "╨┤╨░╨╗╤М╤И╨╡", "╤Б╨╗╨╡╨┤╤Г╤О╤Й╨╕╨╣", "╤Б╨╗╨╡╨┤╤Г╤О╤Й╨░╤П", "╤Б╨╗╨╡╨┤╤Г╤О╤Й╨╕╨╣ ╤В╤А╨╡╨║", "╤Б╨╗╨╡╨┤╤Г╤О╤Й╨░╤П ╨┐╨╡╤Б╨╜╤П", "╤Б╨╗╨╡╨┤╤Г╤О╤Й╤Г╤О",
    "╨┐╨╡╤А╨╡╨║╨╗╤О╤З╨╕", "╨┐╨╡╤А╨╡╨║╨╗╤О╤З╨╕ ╤В╤А╨╡╨║", "╨┐╨╡╤А╨╡╨║╨╗╤О╤З╨╕ ╨┐╨╡╤Б╨╜╤О", "╨┤╤А╤Г╨│╤Г╤О ╨┐╨╡╤Б╨╜╤О", "╨┤╤А╤Г╨│╨╛╨╣ ╤В╤А╨╡╨║",
}
_CANCEL_EXACT = {"╨╛╤В╨╝╨╡╨╜╨░", "╨╜╨╡ ╨╜╨░╨┤╨╛", "╨╜╨╕╤З╨╡╨│╨╛", "╨╜╨╡╨▓╨░╨╢╨╜╨╛", "╨╖╨░╨▒╤Г╨┤╤М"}


def strip_music_filler(text: str) -> str:
    value = text.strip()
    for _ in range(3):
        new_value = _FILLER_RE.sub("", value, count=1).strip()
        if new_value == value:
            break
        value = new_value
    return value


def parse_music_command(text: str) -> Optional[str]:
    """╨Т╨╡╤А╨╜╤Г╤В╤М ╤В╨╡╨║╤Б╤В ╨╝╤Г╨╖╤Л╨║╨░╨╗╤М╨╜╨╛╨│╨╛ ╨╖╨░╨┐╤А╨╛╤Б╨░ (╨▓╨╛╨╖╨╝╨╛╨╢╨╜╨╛ ╨┐╤Г╤Б╤В╨╛╨╣) ╨╕╨╗╨╕ None, ╨╡╤Б╨╗╨╕ ╤Н╤В╨╛ ╨╜╨╡ ╨╝╤Г╨╖╤Л╨║╨░╨╗╤М╨╜╨░╤П ╨║╨╛╨╝╨░╨╜╨┤╨░."""
    match = _MUSIC_PREFIX_RE.match(text)
    if not match:
        return None
    return strip_music_filler(match.group(2).strip())


def is_music_stop_command(text: str) -> bool:
    if text in _MUSIC_STOP_EXACT:
        return True
    if re.match(r"^(╨▓╤Л╨║╨╗╤О╤З╨╕|╨╛╤В╨║╨╗╤О╤З╨╕|╨╛╤Б╤В╨░╨╜╨╛╨▓╨╕|╨┐╤А╨╡╨║╤А╨░╤В╨╕|╤Г╨▒╨╡╤А╨╕)\b", text):
        return bool(re.search(r"\b(╨╝╤Г╨╖╤Л╨║\w*|╨┐╨╡╤Б╨╜\w*|╤В╤А╨╡╨║\w*|╨┐╨╗╨╡╨╡╤А\w*|╨╕╨│╤А╨░\w*)\b", text))
    return False


def _clear_playback(state: UserState) -> None:
    state.current = None
    state.queue.clear()
    state.enqueued = False
    state.awaiting_music = False


def _music_query_variants(query_norm: str) -> list[str]:
    variants = [query_norm]
    q = " ".join(query_norm.strip().split())
    words = q.split()
    low = q.lower()

    # Common translit/name hints
    replacements = {
        "╨┤╤А╨╡╨╣╨║": "drake",
        "╨┤╤А╤Н╨╣╨║": "drake",
        "╨║╨░╨╜╨╕ ╨▓╨╡╤Б╤В": "kanye west",
        "╨║╨░╨╜╤М╨╡ ╨▓╨╡╤Б╤В": "kanye west",
        "╤В╤А╨╕╨┐╨╕ ╤А╨╡╨┤": "trippie redd",
        "╤В╤А╨╕╨┐╨┐╨╕ ╤А╨╡╨┤": "trippie redd",
        "╨┐╨╗╨╡╨╣╨▒╨╛╨╣ ╨║╨░╤А╤В╨╕": "playboi carti",
        "╤В╨╡╨╣╨╗╨╛╤А ╤Б╨▓╨╕╤Д╤В": "taylor swift",
        "╨▒╨╕╨╗╨╗╨╕ ╨░╨╣╨╗╨╕╤И": "billie eilish",
        "╤Г╨╕╨║╨╡╨╜╨┤": "the weeknd",
        "the weekend": "the weeknd",
        "╨╝╨╡╤В╨░╨╗╨╗╨╕╨║╨░": "metallica",
        "╨╗╨╕╨╜╨║╨╕╨╜ ╨┐╨░╤А╨║": "linkin park",
        "╤Б╨║╤А╨╕╨┐╤В╨╛╨╜╨╕╤В": "╤Б╨║╤А╨╕╨┐╤В╨╛╨╜╨╕╤В",
        "╨╝╨╛╤А╨│╨╡╨╜╤И╤В╨╡╤А╨╜": "morgenshtern",
        "╤Н╨╝╨╕╨╜╨╡╨╝": "eminem",
        "╤А╨╕╨░╨╜╨╜╨░": "rihanna",
        "╨▒╨╕╨▒╨╡╤А": "justin bieber",
    }
    # Special: "╤Ж╨╛╨╣" / "╤Ж╨╛╤П" -> ╨Т╨╕╨║╤В╨╛╤А ╨ж╨╛╨╣
    if "╤Ж╨╛╤П" in low or (low == "╤Ж╨╛╨╣") or ("╤Ж╨╛╨╣" in low and "╨▓╨╕╨║╤В╨╛╤А" not in low):
        variants.append("╨▓╨╕╨║╤В╨╛╤А ╤Ж╨╛╨╣")
        variants.append("╨▓╨╕╨║╤В╨╛╤А ╤Ж╨╛╨╣ ╨│╤А╤Г╨┐╨┐╨░ ╨║╤А╨╛╨▓╨╕")
    combined = low
    for src, dst in replacements.items():
        if src in combined:
            combined = combined.replace(src, dst)
    track_map = {"╨╛╨▓╨╡╤А": "over", "╤Е╨╛╤В╨╗╨░╨╣╨╜ ╨▒╨╗╨╕╨╜╨│": "hotline bling", "╨│╨╛╨┤╤Б ╨┐╨╗╨░╨╜": "god's plan", "╨╜╨╛╨╜╤Б╤В╨╛╨┐": "nonstop", "╤Б╤В╨░╤А╨▒╨╛╨╣": "starboy"}
    combined2 = combined
    for src, dst in track_map.items():
        if src in combined2:
            combined2 = combined2.replace(src, dst)
    if combined != low:
        variants.append(combined.strip())
    if combined2 != low:
        variants.append(combined2.strip())

    # If user gave just an artist/name, try a more specific music query.
    if len(words) == 1:
        variants.append(f"{q} ╨┐╨╡╤Б╨╜╨╕")
        variants.append(f"{q} best songs")
        variants.append(f"{q} ╤Е╨╕╤В╤Л")
    elif len(words) == 2:
        variants.append(f"{q} ╨┐╨╡╤Б╨╜╤П")

    # Deduplicate while preserving order.
    seen = set()
    out = []
    for v in variants:
        vv = " ".join(str(v).split()).strip()
        key = vv.lower()
        if vv and key not in seen:
            seen.add(key)
            out.append(vv)
    return out[:6]


async def handle_music_query(state: UserState, query: str) -> dict[str, Any]:
    query_norm = norm(query)
    if not query_norm:
        state.awaiting_music = True
        return make_response(MUSIC_ASK_TEXT)
    state.awaiting_music = False
    deadline = time.monotonic() + MUSIC_BUDGET_SECONDS
    track: Optional[dict[str, Any]] = None
    queue: list[dict[str, Any]] = []
    for variant in _music_query_variants(query_norm):
        remaining = deadline - time.monotonic()
        if remaining < 0.6:
            break
        track, queue = await search_and_resolve(variant, deadline)
        if track:
            query_norm = variant
            break
    if not track:
        return make_response(MUSIC_FAIL_TEXT)
    token = _new_token()
    state.current = {**track, "token": token}
    state.enqueued = False
    state.queue = queue
    state.last_query = query_norm
    return make_response(track_announcement(track), directives=build_play_directive(track, token))


async def handle_next_track(state: UserState) -> dict[str, Any]:
    if not state.queue:
        return make_response(MUSIC_EMPTY_QUEUE_TEXT)
    deadline = time.monotonic() + MUSIC_BUDGET_SECONDS
    track: Optional[dict[str, Any]] = None
    while state.queue and deadline - time.monotonic() > 0.3:
        candidate = state.queue.pop(0)
        try:
            track = await _async_extract(candidate, deadline)
            break
        except Exception as exc:
            log.warning("next track extract failed: %s: %s", type(exc).__name__, str(exc)[:180])
    if not track:
        return make_response(MUSIC_FAIL_TEXT)
    token = _new_token()
    state.current = {**track, "token": token}
    state.enqueued = False
    return make_response(track_announcement(track), directives=build_play_directive(track, token))


def handle_stop_music(state: UserState, end_session: bool = False) -> dict[str, Any]:
    directive = build_stop_directive(state.current)
    _clear_playback(state)
    text = "╨Т╤Л╨║╨╗╤О╤З╨░╤О ╨╝╤Г╨╖╤Л╨║╤Г. ╨Ф╨╛ ╤Б╨▓╤П╨╖╨╕!" if end_session else MUSIC_STOP_TEXT
    return make_response(text, end_session=end_session, directives=directive)


async def handle_audio_event(event_type: str, state: UserState) -> dict[str, Any]:
    if event_type == "AudioPlayer.PlaybackNearlyFinished":
        # ╨Ч╨░╤Й╨╕╤В╨░ ╨╛╤В ╨┐╨╛╨▓╤В╨╛╤А╨╜╨╛╨│╨╛ ╤Б╨╛╨▒╤Л╤В╨╕╤П: ╤Б╨╗╨╡╨┤╤Г╤О╤Й╨╕╨╣ ╤В╤А╨╡╨║ ╤Г╨╢╨╡ ╨┐╨╛╤Б╤В╨░╨▓╨╗╨╡╨╜ ╨▓ ╨╛╤З╨╡╤А╨╡╨┤╤М.
        if state.enqueued:
            return empty_event_response()
        if not AUTO_NEXT or not state.queue or state.current is None:
            return empty_event_response()
        previous_token = state.current.get("token")
        deadline = time.monotonic() + MUSIC_BUDGET_SECONDS
        track: Optional[dict[str, Any]] = None
        while state.queue and deadline - time.monotonic() > 0.3:
            candidate = state.queue.pop(0)
            try:
                track = await _async_extract(candidate, deadline)
                break
            except Exception as exc:
                log.warning("auto-next extract failed: %s: %s", type(exc).__name__, str(exc)[:180])
        if not track:
            state.enqueued = False
            return empty_event_response()
        token = _new_token()
        state.current = {**track, "token": token}
        state.enqueued = True
        directive = build_play_directive(track, token, expected_previous_token=previous_token)
        log.info("auto-next enqueued: %r", track.get("title"))
        return make_response("", directives=directive)

    if event_type == "AudioPlayer.PlaybackStarted":
        state.enqueued = False
        return empty_event_response()

    if event_type == "AudioPlayer.PlaybackFinished":
        if not state.enqueued:
            state.current = None
        return empty_event_response()

    if event_type in {"AudioPlayer.PlaybackStopped", "AudioPlayer.PlaybackFailed"}:
        if event_type == "AudioPlayer.PlaybackFailed":
            log.warning("audio playback failed (state cleared)")
        _clear_playback(state)
        return empty_event_response()

    return empty_event_response()


async def handle_chat(state: UserState, user_text: str, tz_name: str) -> dict[str, Any]:
    user_message = {"role": "user", "content": user_text[:1000]}
    system_content = SYSTEM_PROMPT + "\n\n" + _time_note(tz_name)
    messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]
    messages.extend(state.history[-MAX_HISTORY_MESSAGES:])
    messages.append(user_message)
    answer, error = await ask_llm(messages)
    if not answer:
        return make_response(chat_error_text(error))
    state.history.append(user_message)
    state.history.append({"role": "assistant", "content": answer})
    state.history = state.history[-MAX_HISTORY_MESSAGES:]
    return make_response(answer)


# ---------------------------------------------------------------------------
# ╨Ю╨▒╤А╨░╨▒╨╛╤В╨║╨░ ╨╖╨░╨┐╤А╨╛╤Б╨░ ╨Р╨╗╨╕╤Б╤Л
# ---------------------------------------------------------------------------


def _user_id_from(session: dict[str, Any]) -> str:
    user = session.get("user") if isinstance(session, dict) else None
    if isinstance(user, dict) and user.get("user_id"):
        return str(user["user_id"])
    if isinstance(session, dict) and session.get("user_id"):
        return str(session["user_id"])
    return "anonymous"


async def process_update(update: dict[str, Any]) -> dict[str, Any]:
    request = update.get("request") if isinstance(update.get("request"), dict) else {}
    session = update.get("session") if isinstance(update.get("session"), dict) else {}
    meta = update.get("meta") if isinstance(update.get("meta"), dict) else {}

    request_type = str(request.get("type") or "SimpleUtterance")
    user_id = _user_id_from(session)
    is_audio_event = request_type in AUDIO_EVENT_TYPES
    state = get_state(user_id, new_session=bool(session.get("new")) and not is_audio_event)

    if is_audio_event:
        return await handle_audio_event(request_type, state)

    original = str(request.get("original_utterance") or "").strip()
    command = str(request.get("command") or "").strip()
    original_norm = norm(original)
    raw_text = command
    text = norm(command)

    # ╨Я╤А╨╛╨▓╨╡╤А╨╛╤З╨╜╤Л╨╣ ╨╖╨░╨┐╤А╨╛╤Б ╨п╨╜╨┤╨╡╨║╤Б ╨Ф╨╕╨░╨╗╨╛╨│╨╛╨▓: original_utterance = "ping".
    if original_norm == "ping" or text == "ping":
        return make_response("pong")

    # ╨Я╤Г╤Б╤В╨╛╨╣ command тАФ ╤Н╤В╨╛ ╨╖╨░╨┐╤Г╤Б╨║ ╨╜╨░╨▓╤Л╨║╨░ ╨▒╨╡╨╖ ╨║╨╛╨╝╨░╨╜╨┤╤Л (┬л╨Р╨╗╨╕╤Б╨░, ╨╖╨░╨┐╤Г╤Б╤В╨╕ ╨╜╨░╨▓╤Л╨║ тАж┬╗)
    # ╨╕╨╗╨╕ ╨┐╨░╤Г╨╖╨░ ╨▓ ╨┤╨╕╨░╨╗╨╛╨│╨╡. ╨б╨░╨╝╤Г ╤Д╤А╨░╨╖╤Г ╨░╨║╤В╨╕╨▓╨░╤Ж╨╕╨╕ ╨▓ LLM ╨╜╨╡ ╨╛╤В╨┐╤А╨░╨▓╨╗╤П╨╡╨╝.
    if not text:
        if session.get("new"):
            return make_response(WELCOME_TEXT)
        return make_response("╨б╨╗╤Г╤И╨░╤О.")

    # 1. ╨Т╤Л╤Е╨╛╨┤ ╨╕╨╖ ╨╜╨░╨▓╤Л╨║╨░.
    if text in _EXIT_EXACT:
        if state.current is not None:
            return handle_stop_music(state, end_session=True)
        _clear_playback(state)
        state.history.clear()
        return make_response(GOODBYE_TEXT, end_session=True)

    # 2. ╨Ю╤Б╤В╨░╨╜╨╛╨▓╨║╨░ ╨╝╤Г╨╖╤Л╨║╨╕.
    if is_music_stop_command(text):
        return handle_stop_music(state)

    # 3. ┬л╨б╤В╨╛╨┐┬╗/┬л╨е╨▓╨░╤В╨╕╤В┬╗: ╨▓╨╛ ╨▓╤А╨╡╨╝╤П ╨╝╤Г╨╖╤Л╨║╨╕ ╨╛╤Б╤В╨░╨╜╨░╨▓╨╗╨╕╨▓╨░╨╡╨╝ ╨╡╤С ╨╕ ╨╖╨░╨║╤А╤Л╨▓╨░╨╡╨╝ ╨╜╨░╨▓╤Л╨║,
    #    ╨╕╨╜╨░╤З╨╡ ╨┐╤А╨╛╤Б╤В╨╛ ╨▓╤Л╤Е╨╛╨┤╨╕╨╝.
    if text in _BARE_STOP:
        if state.current is not None:
            return handle_stop_music(state, end_session=True)
        _clear_playback(state)
        state.history.clear()
        return make_response(GOODBYE_TEXT, end_session=True)

    # 4. ╨б╨╗╨╡╨┤╤Г╤О╤Й╨╕╨╣ ╤В╤А╨╡╨║ ╨╕╨╖ ╨╛╤З╨╡╤А╨╡╨┤╨╕.
    if text in _NEXT_EXACT:
        if state.queue:
            state.awaiting_music = False
            return await handle_next_track(state)
        if state.awaiting_music:
            return make_response(MUSIC_ASK_TEXT)
        return make_response(MUSIC_EMPTY_QUEUE_TEXT)

    # 5. ╨Х╤Б╨╗╨╕ ╤В╨╛╨╗╤М╨║╨╛ ╤З╤В╨╛ ╤Б╨┐╤А╨╛╤Б╨╕╨╗╨╕ ┬л╨║╨░╨║╤Г╤О ╨┐╨╡╤Б╨╜╤О ╨▓╨║╨╗╤О╤З╨╕╤В╤М?┬╗ тАФ ╨╢╨┤╤С╨╝ ╨╜╨░╨╖╨▓╨░╨╜╨╕╨╡.
    if state.awaiting_music:
        if text in _CANCEL_EXACT:
            state.awaiting_music = False
            return make_response("╨е╨╛╤А╨╛╤И╨╛.")
        query = parse_music_command(text)
        if query is None:
            query = strip_music_filler(text)
        return await handle_music_query(state, query)

    # 6. ╨Э╨╛╨▓╨░╤П ╨╝╤Г╨╖╤Л╨║╨░╨╗╤М╨╜╨░╤П ╨║╨╛╨╝╨░╨╜╨┤╨░.
    music_query = parse_music_command(text)
    if music_query is not None:
        return await handle_music_query(state, music_query)

    # 7. ╨Ю╨▒╤Л╤З╨╜╤Л╨╣ ╤А╨░╨╖╨│╨╛╨▓╨╛╤А ╤Б LLM.
    tz_name = str(meta.get("timezone") or "")
    return await handle_chat(state, raw_text, tz_name)


# ---------------------------------------------------------------------------
# FastAPI + ╨╜╨╡╨╛╨▒╤П╨╖╨░╤В╨╡╨╗╤М╨╜╨░╤П ╤Б╤В╤А╨░╨╜╨╕╤Ж╨░ Gradio
# ---------------------------------------------------------------------------


async def _lifespan(app_obj: FastAPI):
    log.info(
        "Serezha skill started | base_url=%s models=%s reasoning=%s youtube=%s auto_next=%s secret=%s ui=%s",
        LLM_BASE_URL, ",".join(llm_models()) or "-", LLM_REASONING_EFFORT or "-",
        ENABLE_YOUTUBE, AUTO_NEXT, bool(WEBHOOK_SECRET), ENABLE_UI,
    )
    yield
    global _llm_client
    if _llm_client is not None:
        try:
            await _llm_client.close()
        except Exception:
            pass
        _llm_client = None


api = FastAPI(title="Serezha Alice Skill", version=APP_VERSION, lifespan=_lifespan)


@api.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "service": "serezha-skill", "version": APP_VERSION}


def _authorized(supplied: Optional[str]) -> bool:
    if not WEBHOOK_SECRET:
        return supplied is None
    if not supplied:
        return False
    return hmac.compare_digest(supplied, WEBHOOK_SECRET)


async def _webhook_impl(request: Request) -> JSONResponse:
    try:
        update = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid json"}, status_code=400)
    if not isinstance(update, dict):
        return JSONResponse({"error": "update must be a JSON object"}, status_code=400)

    started = time.monotonic()
    req_type = str((update.get("request") or {}).get("type") or "") if isinstance(update.get("request"), dict) else ""
    try:
        response = await process_update(update)
    except Exception:
        log.exception("Unhandled error while processing update (type=%s)", req_type)
        response = empty_event_response() if req_type in AUDIO_EVENT_TYPES else make_response(FALLBACK_TEXT)
    elapsed = time.monotonic() - started
    if not req_type.startswith("AudioPlayer."):
        log.info("update type=%s handled in %.2fs", req_type or "SimpleUtterance", elapsed)
    return JSONResponse(response)


@api.post("/webhook")
async def webhook_without_token(request: Request) -> JSONResponse:
    if not _authorized(None):
        raise HTTPException(status_code=404)
    return await _webhook_impl(request)


@api.post("/webhook/{token}")
async def webhook_with_token(token: str, request: Request) -> JSONResponse:
    if not _authorized(token):
        raise HTTPException(status_code=404)
    return await _webhook_impl(request)


def _mount_ui(fastapi_app: FastAPI) -> FastAPI:
    """╨б╨╝╨╛╨╜╤В╨╕╤А╨╛╨▓╨░╤В╤М ╨┐╤А╨╛╤Б╤В╤Г╤О ╤Б╤В╤А╨░╨╜╨╕╤Ж╤Г Gradio ╨╜╨░ / (╨╜╤Г╨╢╨╜╨░ ╨┤╨╗╤П ╨▒╨╡╤Б╨┐╨╗╨░╤В╨╜╨╛╨│╨╛ Gradio Space ╨╜╨░ HF)."""
    if not ENABLE_UI:
        @fastapi_app.get("/")
        async def root_status() -> dict[str, Any]:
            return {"status": "ok", "service": "serezha-skill", "version": APP_VERSION}

        return fastapi_app

    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    try:
        import gradio as gr
    except Exception as exc:  # pragma: no cover
        log.warning("Gradio UI is unavailable (%s); root path will return JSON", type(exc).__name__)

        @fastapi_app.get("/")
        async def root_status_fallback() -> dict[str, Any]:
            return {"status": "ok", "service": "serezha-skill", "version": APP_VERSION}

        return fastapi_app

    with gr.Blocks(title="╨б╨╡╤А╤С╨╢╨░ тАФ ╨╜╨░╨▓╤Л╨║ ╨┤╨╗╤П ╨Р╨╗╨╕╤Б╤Л", analytics_enabled=False) as demo:
        gr.Markdown(
            "# ╨б╨╡╤А╤С╨╢╨░\n\n"
            "╨У╨╛╨╗╨╛╤Б╨╛╨▓╨╛╨╣ ╨┐╨╛╨╝╨╛╤Й╨╜╨╕╨║ ╨┤╨╗╤П **╨п╨╜╨┤╨╡╨║╤Б ╨б╤В╨░╨╜╤Ж╨╕╨╕**: ╤А╨░╨╖╨│╨╛╨▓╨╛╤А ╤Б ╨▒╨╡╤Б╨┐╨╗╨░╤В╨╜╨╛╨╣ LLM ╤З╨╡╤А╨╡╨╖ OpenRouter "
            "╨╕ ╨▓╨║╨╗╤О╤З╨╡╨╜╨╕╨╡ ╨╝╤Г╨╖╤Л╨║╨╕ ╨┐╨╛ ╨│╨╛╨╗╨╛╤Б╨╛╨▓╨╛╨╣ ╨║╨╛╨╝╨░╨╜╨┤╨╡.\n\n"
            "**╨б╨╡╤А╨▓╨╡╤А ╤А╨░╨▒╨╛╤В╨░╨╡╤В.** ╨н╤В╨╛ ╤Б╤В╤А╨░╨╜╨╕╤Ж╨░-╨╖╨░╨│╨╗╤Г╤И╨║╨░ ╨┤╨╗╤П Hugging Face Space: ╨╛╨▒╤Й╨░╤В╤М╤Б╤П ╤Б ╨б╨╡╤А╤С╨╢╨╡╨╣ "
            "╨╜╤Г╨╢╨╜╨╛ ╨│╨╛╨╗╨╛╤Б╨╛╨╝ ╤З╨╡╤А╨╡╨╖ ╨║╨╛╨╗╨╛╨╜╨║╤Г.\n\n"
            "╨б╨║╨░╨╢╨╕╤В╨╡ ╨║╨╛╨╗╨╛╨╜╨║╨╡: *┬л╨Р╨╗╨╕╤Б╨░, ╨╖╨░╨┐╤Г╤Б╤В╨╕ ╨╜╨░╨▓╤Л╨║ ╨┐╨╛╨╝╨╛╤Й╨╜╨╕╨║ ╨б╨╡╤А╨╡╨╢╨░┬╗*.\n\n"
            "- ╨б╨╛╤Б╤В╨╛╤П╨╜╨╕╨╡ ╤Б╨╡╤А╨▓╨╡╤А╨░: [`/health`](/health)\n"
            "- ╨Т╨╡╨▒╤Е╤Г╨║ ╨┤╨╗╤П ╨п╨╜╨┤╨╡╨║╤Б ╨Ф╨╕╨░╨╗╨╛╨│╨╛╨▓: `https://<╨▓╨░╤И-╨┤╨╛╨╝╨╡╨╜>.hf.space/webhook/<WEBHOOK_SECRET>`"
        )
    return gr.mount_gradio_app(fastapi_app, demo, path="/")


app = _mount_ui(api)


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT") or os.getenv("GRADIO_SERVER_PORT") or "7860")
    # access_log ╨▓╤Л╨║╨╗╤О╤З╨╡╨╜, ╤З╤В╨╛╨▒╤Л ╤Б╨╡╨║╤А╨╡╤В ╨╕╨╖ ╨┐╤Г╤В╨╕ /webhook/<secret> ╨╜╨╡ ╨┐╨╛╨┐╨░╨┤╨░╨╗ ╨▓ ╨╗╨╛╨│╨╕.
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info", access_log=False)

