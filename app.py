"""Серёжа — голосовой навык для Яндекс Станции.

Один процесс обслуживает:
  * вебхук Яндекс Диалогов (POST /webhook/<secret>);
  * общение с бесплатной LLM через любой OpenAI-совместимый API
    (по умолчанию — OpenRouter, работает из России без VPN;
     поддерживается и Groq, если он доступен);
  * поиск и воспроизведение музыки через директиву audio_player
    (SoundCloud, при желании — YouTube как запасной источник);
  * простую страницу-заглушку для Hugging Face Space.

Переменные окружения (секреты HF Space):
  LLM_API_KEY           — ключ LLM-провайдера (обязателен для общения с LLM);
  WEBHOOK_SECRET        — случайная строка; URL вебхука: /webhook/<WEBHOOK_SECRET>;
  LLM_BASE_URL          — по умолчанию https://openrouter.ai/api/v1
                          (для Groq: https://api.groq.com/openai/v1);
  LLM_MODEL             — по умолчанию google/gemma-4-26b-a4b-it:free
                          (для Groq, например: openai/gpt-oss-120b);
  LLM_FALLBACK_MODEL    — запасная модель или список через запятую;
                          по умолчанию google/gemma-4-31b-it:free,nvidia/nemotron-3.5-lightning:free,openrouter/free;
  LLM_REASONING_EFFORT  — необязательно: none/low/medium/high (для OpenRouter
                          передаётся как reasoning.effort, для Groq gpt-oss — как reasoning_effort);
  ENABLE_YOUTUBE        — 1/0, использовать ли YouTube как второй источник (по умолчанию 1);
  AUTO_NEXT             — 1/0, автоматически ли ставить следующий трек из очереди (по умолчанию 1);
  ENABLE_UI             — 1/0, показывать ли страницу Gradio на / (по умолчанию 1).

Старые имена GROQ_API_KEY, GROQ_BASE_URL, GROQ_MODEL, GROQ_FALLBACK_MODEL,
GROQ_REASONING_EFFORT, GROQ_MAX_COMPLETION_TOKENS, GROQ_TEMPERATURE тоже
поддерживаются как запасные варианты.
"""

from __future__ import annotations

import asyncio
import hmac
import html
import json
import logging
import os
import re
import secrets
import time
import unicodedata
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()

import openai
import yt_dlp
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

try:  # zoneinfo требует пакет tzdata на Windows и в slim-образах
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Настройки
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
    return raw.strip().lower() in {"1", "true", "yes", "on", "да", "y"}


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _env_first(*names: str) -> str:
    """Первое непустое значение из перечисленных переменных окружения."""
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

# effort: none/minimal/low/medium/high. Пусто — не передавать параметр (модели
# OpenRouter по умолчанию отвечают без "размышлений", если модель это позволяет;
# для Groq gpt-oss при пустом значении подставим low).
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
    base = (LLM_BASE_URL or "").lower()
    # Auto-fallback Gemini models when quota/rate limit is hit on primary.
    if "generativelanguage.googleapis.com" in base:
        for name in ["gemini-flash-lite-latest", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite"]:
            if name not in models:
                models.append(name)
    # Auto-fallback SambaNova models (model names change often).
    if "sambanova.ai" in base:
        for name in ["gpt-oss-120b", "GLM-5.3", "MiniMax-M3.1-Flash", "gemma-4-31B-it"]:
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

SYSTEM_PROMPT = """Ты — Серёжа, дружелюбный и сообразительный голосовой помощник в умной колонке «Яндекс Станция». Ты общаешься разговорным голосом, а твой ответ будет озвучен.

Правила:
- Отвечай по-русски, живо и по-дружески, на «ты». Не представляйся заново в каждом ответе.
- Обычно отвечай кратко: 1–3 предложения. Если пользователь просит сказку, историю, анекдот подробнее или «продолжай» — рассказывай длиннее (до 120 слов), но одним связным куском.
- Пиши только обычный текст для озвучки: без Markdown, списков, ссылок, таблиц, смайликов и лишних символов.
- Если не знаешь ответа или не уверен, честно скажи об этом.
- Не выдумывай факты о пользователе. Не упоминай, что ты языковая модель.
- Если пользователь просит включить музыку, просто подтверди, что включаешь, или скажи, что не расслышал название.
- Пиши названия правильно: СССР (не ССР), имена артистов и треков — в понятном виде.
- Если просят посоветовать музыку, предложи 2-3 конкретных варианта.
- Если рассказываешь сказку или историю и она не закончилась, закончи кусок фразой вроде «Хочешь, продолжу?».
"""

WELCOME_TEXT = "Привет! Я Серёжа. Спроси что-нибудь или попроси включить песню."
FALLBACK_TEXT = "Не успел подумать. Скажи ещё разок."
NO_KEY_TEXT = "Я пока не настроен: не хватает ключа нейросети. Проверь секрет LLM_API_KEY на хостинге."
POLLINATIONS_ERROR_TEXT = "Не получилось получить ответ от бесплатной нейросети. Попробуй ещё раз чуть позже."
AUTH_ERROR_TEXT = "Ключ нейросети не подошёл. Проверь секрет LLM_API_KEY на хостинге."
BAD_MODEL_TEXT = "Модель нейросети недоступна. Проверь переменную LLM_MODEL."
RATE_LIMIT_TEXT = "Лимит бесплатной нейросети исчерпан. Попробуй чуть позже."
PRIVACY_ERROR_TEXT = "В настройках приватности OpenRouter запрещены бесплатные модели. Разреши их и повтори."
CREDITS_ERROR_TEXT = "У нейросети закончились бесплатные запросы. Проверь лимиты в кабинете OpenRouter."
MUSIC_ASK_TEXT = "Какую песню или исполнителя включить?"
MUSIC_FAIL_TEXT = "Не получилось найти или включить трек. Попробуй назвать исполнителя и песню иначе."
MUSIC_EMPTY_QUEUE_TEXT = "Очередь пуста. Назови исполнителя и песню, и я включу."
GOODBYE_TEXT = "До связи!"
MUSIC_STOP_TEXT = "Выключаю музыку."

AUDIO_EVENT_TYPES = {
    "AudioPlayer.PlaybackStarted",
    "AudioPlayer.PlaybackNearlyFinished",
    "AudioPlayer.PlaybackFinished",
    "AudioPlayer.PlaybackStopped",
    "AudioPlayer.PlaybackFailed",
}


# ---------------------------------------------------------------------------
# Состояние пользователей и кэш (в памяти процесса)
# ---------------------------------------------------------------------------


DEFAULT_CITY = (os.getenv("DEFAULT_CITY", "Бобруйск") or "Бобруйск").strip()
STATE_FILE = (os.getenv("STATE_FILE", "/tmp/serezha_state.json") or "").strip()


@dataclass
class UserState:
    history: list[dict[str, str]] = field(default_factory=list)
    awaiting_music: bool = False
    current: Optional[dict[str, Any]] = None  # ????, ??????? ?????? (? token)
    queue: list[dict[str, Any]] = field(default_factory=list)  # ??? ?? ??????????? ?????????
    last_query: Optional[str] = None
    enqueued: bool = False  # ??? ????????? ????????? ???? ? ??????? ?? ??????? ?????
    city: str = ""
    favorite_music: str = ""
    updated_at: float = field(default_factory=time.time)

SESSIONS: dict[str, UserState] = {}
_STATE_LOADED = False
_CACHE: dict[str, tuple[float, Any]] = {}
_last_cleanup = 0.0
_last_state_save = 0.0


def _load_state_file() -> None:
    if not STATE_FILE:
        return
    try:
        if not os.path.exists(STATE_FILE):
            return
        raw = json.loads(open(STATE_FILE, "r", encoding="utf-8").read())
        if not isinstance(raw, dict):
            return
        for uid, item in (raw.get("sessions") or {}).items():
            if not isinstance(item, dict):
                continue
            st = UserState(
                history=[m for m in (item.get("history") or []) if isinstance(m, dict)][-MAX_HISTORY_MESSAGES:],
                awaiting_music=bool(item.get("awaiting_music")),
                last_query=item.get("last_query") or None,
                city=str(item.get("city") or ""),
                favorite_music=str(item.get("favorite_music") or ""),
                updated_at=float(item.get("updated_at") or time.time()),
            )
            SESSIONS[str(uid)] = st
        log.info("state loaded: %d sessions", len(SESSIONS))
    except Exception as e:
        log.warning("state load failed: %s", str(e)[:200])


def _save_state_file(force: bool = False) -> None:
    global _last_state_save
    if not STATE_FILE:
        return
    now = time.time()
    if not force and (now - _last_state_save) < 60:
        return
    _last_state_save = now
    try:
        data = {"sessions": {}}
        for uid, st in list(SESSIONS.items())[-MAX_SESSIONS:]:
            data["sessions"][uid] = {
                "history": st.history[-MAX_HISTORY_MESSAGES:],
                "awaiting_music": st.awaiting_music,
                "last_query": st.last_query,
                "city": st.city,
                "favorite_music": st.favorite_music,
                "updated_at": st.updated_at,
            }
        tmp = STATE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, STATE_FILE)
    except Exception as e:
        log.warning("state save failed: %s", str(e)[:200])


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
    global _STATE_LOADED
    if not _STATE_LOADED:
        _STATE_LOADED = True
        _load_state_file()
    now = time.time()
    _cleanup(now)
    state = SESSIONS.get(user_id)
    if state is None:
        state = UserState()
        SESSIONS[user_id] = state
    if new_session:
        # Новый сеанс навыка. Историю чата и очередь треков сохраняем, чтобы
        # Серёжа помнил разговор, а «дальше» работало и после паузы.
        state.awaiting_music = False
    state.updated_at = now
    _save_state_file()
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
# Текст, нормализация, скоринг музыки
# ---------------------------------------------------------------------------


def clean_meta(text: Any, limit: int = 120) -> str:
    value = html.unescape(str(text or ""))
    value = re.sub(r"[\x00-\x1f\x7f]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value[:limit].strip()


def norm(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).replace("ё", "е").replace("Ё", "Е").lower()
    value = re.sub(r"[^0-9a-zа-я]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def tokens(text: str) -> list[str]:
    return re.findall(r"[0-9a-zа-я]+", norm(text))


def sanitize_tts(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text or ""))
    value = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", value)  # ссылки -> текст
    value = re.sub(r"^#{1,6}\s*", "", value, flags=re.MULTILINE)
    value = re.sub(r"^\s*[-*•]\s+", "", value, flags=re.MULTILINE)
    value = value.replace("**", "").replace("__", "").replace("`", "")
    value = re.sub(r"[*_|>#]+", "", value)
    value = value.replace("\r", " ").replace("\n", " ")
    value = "".join(ch for ch in value if not (0x1F000 <= ord(ch) <= 0x1FAFF))
    value = re.sub(r"\s+", " ", value).strip()
    value = re.sub(r"^(?:Серёжа|Сережа)\s*:\s*", "", value, flags=re.IGNORECASE)
    if len(value) > 600:
        value = value[:597].rsplit(" ", 1)[0] + "..."
    return value


_QUERY_STOP = {
    "песня", "песню", "песни", "песенку", "музыка", "музыку", "музыки", "трек", "трека",
    "композиция", "композицию", "исполнитель", "исполнителя", "пожалуйста", "мне", "давай",
    "какую", "какой", "нибудь", "что",
}
_BAD_TITLE_WORDS = {
    "интервью", "interview", "подкаст", "podcast", "обзор", "реакция", "reaction",
    "плейлист", "playlist", "shorts", "тикток", "tiktok",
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
            score -= 0.30  # 30-секундные превью SoundCloud
        elif duration > 720:
            score -= 0.22  # часовые интервью и миксы
        elif 70 <= duration <= 420:
            score += 0.05
        else:
            score += 0.02
    if candidate.get("source") == "soundcloud":
        score += 0.04  # SoundCloud надёжнее при запуске с HF: ссылки не привязаны к IP
    if set(tokens(candidate.get("title", ""))) & _BAD_TITLE_WORDS:
        score -= 0.18
    return round(score, 4)


# ---------------------------------------------------------------------------
# yt-dlp: поиск и получение прямого аудиопотока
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
    """Быстрый поиск без извлечения ссылок: возвращает кандидатов с названиями."""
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
    """Получить прямой URL аудиопотока для выбранного кандидата."""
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
        # Предпочитаем прогрессивный m4a/aac или mp3; HLS SoundCloud тоже подходит.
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

    title = clean_meta(info.get("title") or candidate.get("title"), 120) or "Трек"
    channel = clean_meta(
        info.get("artist") or info.get("creator") or info.get("uploader") or candidate.get("channel") or "",
        80,
    )
    if source == "soundcloud":
        parts = re.split(r"\s+[-–—]\s+", title, maxsplit=1)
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


def _probe_stream_url(url: str) -> bool:
    try:
        req = urllib.request.Request(url, method="GET", headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-1"})
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            # Accept audio/video streams and octet-stream; reject obvious HTML/error pages.
            if "text/html" in ctype:
                return False
            return True
    except Exception:
        # Some hosts dislike range probes; don't hard-fail.
        return True

async def _async_extract(candidate: dict[str, Any], deadline: float) -> dict[str, Any]:
    remaining = deadline - time.monotonic()
    if remaining <= 0.25:
        raise asyncio.TimeoutError("no time left for extraction")
    track = await asyncio.wait_for(asyncio.to_thread(_extract_track, candidate), timeout=remaining)
    url = str(track.get("url") or "")
    if url.startswith("https://"):
        # quick sanity check when we have a bit of time left
        if deadline - time.monotonic() > 0.8:
            ok = await asyncio.to_thread(_probe_stream_url, url)
            if not ok:
                raise ValueError("stream probe failed")
    return track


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
    """Найти трек по запросу и вернуть (разрешённый трек, очередь кандидатов).

    Поиск SoundCloud и YouTube идёт параллельно; ссылки извлекаются только для
    победителя (и, при быстрой ошибке, для запасного кандидата).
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
            except Exception as exc:  # yt-dlp может бросить что угодно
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
# LLM (OpenRouter / Groq / любой OpenAI-совместимый API)
# ---------------------------------------------------------------------------

_llm_client: Optional[openai.AsyncOpenAI] = None


def _llm_default_headers() -> dict[str, str]:
    if not LLM_IS_OPENROUTER:
        return {}
    # OpenRouter просит указывать название приложения (необязательно, но полезно).
    return {"X-Title": os.getenv("LLM_APP_NAME", "Serezha Yandex Skill").strip() or "Serezha Yandex Skill"}


# ---------------------------------------------------------------------------
# News (RSS, free)
# ---------------------------------------------------------------------------

NEWS_HEADERS = {"User-Agent": "SerezhaSkill/1.0 (news)"}
NEWS_FEEDS = [
    ("Onliner", "https://www.onliner.by/feed"),
    ("Lenta.ru", "https://lenta.ru/rss"),
]

def _is_news_request(text: str) -> bool:
    t = norm(text)
    return any(w in t for w in ["новост", "что нового", "что происходит", "сводк", "происходит в"])


def _news_city_from_text(text: str) -> Optional[str]:
    low = str(text or "").lower()
    m = re.search(r"\b(?:в|во|по)\s+([a-zа-яё\-\s]{2,30}?)(?:\s+сейчас|\s+сегодня|\?|$)", low)
    if m:
        city = re.sub(r"\s+", " ", m.group(1).strip(" .,!?:;"))
        bad = {"мире","стране","городе","беларуси","россии","новостях","новости"}
        if city and city not in bad:
            return city
    if "бобруй" in low:
        return "Бобруйск"
    return None


def _fetch_news_answer(text: str) -> Optional[str]:
    if not _is_news_request(text):
        return None
    city = _news_city_from_text(text)
    items: list[str] = []
    try:
        for source, url in NEWS_FEEDS:
            try:
                req = urllib.request.Request(url, headers=NEWS_HEADERS)
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    xml = resp.read().decode("utf-8", "ignore")
            except Exception:
                continue
            for block in re.findall(r"<item\b[\s\S]*?</item>", xml, flags=re.IGNORECASE)[:20]:
                title = re.search(r"<title>([\s\S]*?)</title>", block, flags=re.IGNORECASE)
                if not title:
                    continue
                t = html.unescape(re.sub(r"<!\[CDATA\[|\]\]>|<[^>]+>", " ", title.group(1)))
                t = re.sub(r"\s+", " ", t).strip(" -:|")
                if not t:
                    continue
                if city:
                    if city.lower() not in t.lower():
                        continue
                items.append(t[:120])
                if len(items) >= 3:
                    break
            if len(items) >= 3:
                break
        if not items and city:
            return f"Свежих заголовков именно про {city} быстро не нашёл. Могу сказать общие новости."
        if not items:
            return "Не удалось быстро получить новости. Попробуй чуть позже."
        prefix = f"Главные новости{(' по ' + city) if city else ''}: "
        return prefix + ". ".join(items[:3]) + "."
    except Exception as e:
        log.warning("News fetch failed: %s", str(e)[:200])
        return "Не получилось получить новости сейчас."



WEATHER_HEADERS = {"User-Agent": "SerezhaSkill/1.0 (weather)"}

def _http_get_json(url: str, timeout: float = 2.5) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=WEATHER_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "ignore"))


def _weather_city_from_text(text: str) -> Optional[str]:
    q = str(text or "").strip()
    low = q.lower()
    if "бобруй" in low:
        return "Бобруйск"
    m = re.search(r"\b(?:в|во|для|по)\s+([a-zа-яё\-\s]{2,40}?)(?:\s+сейчас|\s+сегодня|\s+завтра|\?|$)", low, flags=re.IGNORECASE)
    if m:
        city = m.group(1).strip(" .,!?:;")
        city = re.sub(r"\s+", " ", city)
        bad = {"городе", "город", "улице", "доме", "районе", "области", "сейчас", "сегодня", "завтра", "мне", "тебя", "мире", "стране"}
        if city and city not in bad and len(city) <= 40:
            return city
    return None


def _is_weather_request(text: str) -> bool:
    t = norm(text)
    return any(w in t for w in ["погод", "температур", "градус", "дожд", "снег", "ветер", "прогноз"])

def _fetch_weather_answer(text: str) -> Optional[str]:
    if not _is_weather_request(text):
        return None
    city = _weather_city_from_text(text)
    if not city:
        if "погод" in norm(text):
            city = DEFAULT_CITY or "Бобруйск"
        else:
            return None
    want_tomorrow = "завтра" in norm(text)
    try:
        geo_url = "https://geocoding-api.open-meteo.com/v1/search?name=" + urllib.parse.quote(city) + "&count=1&language=ru&format=json"
        geo = _http_get_json(geo_url, timeout=2.3)
        results = geo.get("results") or []
        if not results:
            return f"Не нашёл город {city}. Скажи город точнее."
        g = results[0]
        lat = g.get("latitude"); lon = g.get("longitude")
        name = g.get("name") or city
        country = g.get("country") or ""
        desc_map = {
            0:"ясно",1:"в основном ясно",2:"переменная облачность",3:"пасмурно",
            45:"туман",48:"туман",51:"моросящий дождь",53:"моросящий дождь",55:"моросящий дождь",
            61:"небольшой дождь",63:"дождь",65:"сильный дождь",71:"небольшой снег",73:"снег",75:"сильный снег",
            80:"ливень",81:"ливень",82:"сильный ливень",95:"гроза",96:"гроза с градом",99:"гроза с градом"
        }
        place = name + (f", {country}" if country else "")
        if want_tomorrow:
            wurl = (
                "https://api.open-meteo.com/v1/forecast?latitude=" + str(lat) + "&longitude=" + str(lon) +
                "&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code,wind_speed_10m_max&wind_speed_unit=ms&timezone=auto&forecast_days=2"
            )
            w = _http_get_json(wurl, timeout=2.5)
            daily = w.get("daily") or {}
            i = 1 if len(daily.get("time", [])) > 1 else 0
            tmax = (daily.get("temperature_2m_max") or [None])[i]
            tmin = (daily.get("temperature_2m_min") or [None])[i]
            code = int((daily.get("weather_code") or [0])[i] or 0)
            rain = (daily.get("precipitation_probability_max") or [None])[i]
            wind = (daily.get("wind_speed_10m_max") or [None])[i]
            desc = desc_map.get(code, "погода меняется")
            parts = [f"Завтра в {place} {desc}."]
            if tmin is not None and tmax is not None:
                parts.append(f"Температура от {round(float(tmin))} до {round(float(tmax))} градусов.")
            if rain is not None:
                parts.append(f"Вероятность осадков {round(float(rain))} процентов.")
            if wind is not None:
                parts.append(f"Ветер до {round(float(wind))} метров в секунду.")
            return " ".join(parts)

        wurl = (
            "https://api.open-meteo.com/v1/forecast?latitude=" + str(lat) + "&longitude=" + str(lon) +
            "&current=temperature_2m,apparent_temperature,weather_code,wind_speed_10m&wind_speed_unit=ms&timezone=auto"
        )
        w = _http_get_json(wurl, timeout=2.5)
        cur = w.get("current") or {}
        temp = cur.get("temperature_2m")
        feels = cur.get("apparent_temperature")
        wind = cur.get("wind_speed_10m")
        code = int(cur.get("weather_code") or 0)
        desc = desc_map.get(code, "погода меняется")
        parts = [f"Сейчас в {place} {desc}."]
        if temp is not None:
            parts.append(f"Температура {round(float(temp))} градусов.")
        if feels is not None:
            parts.append(f"Ощущается как {round(float(feels))}.")
        if wind is not None:
            parts.append(f"Ветер {round(float(wind))} метров в секунду.")
        return " ".join(parts)
    except Exception as e:
        log.warning("Weather fetch failed: %s", str(e)[:200])
        return "Не получилось узнать погоду сейчас. Попробуй ещё раз чуть позже."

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
    # Key not set → используем Pollinations (бесплатно, без регистрации, из РФ)
    # Создаём "лениво" при первом вызове ask_llm, чтобы не держать лишний клиент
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
    # OpenRouter: «No endpoints found matching your data policy» — в настройках
    # приватности запрещены провайдеры бесплатных моделей, которые обучаются на промптах.
    if "data policy" in message or "no endpoints found" in message:
        return "privacy"
    if isinstance(exc, openai.NotFoundError):
        return "bad_model"
    if status == 410 or "not available on sambanova" in message or "deprecation" in message:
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
    tz_label = "МСК"
    raw_tz = (tz_name or "").strip()
    if raw_tz and ZoneInfo is not None:
        try:
            tz = ZoneInfo(raw_tz)
            tz_label = raw_tz
        except Exception:
            pass
    now = now_utc.astimezone(tz)
    weekdays = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]
    return (
        f"Сейчас {now:%d.%m.%Y, %H:%M} ({tz_label}), {weekdays[now.weekday()]}. "
        "Используй это, если спрашивают про время, дату или день недели."
    )


async def ask_llm(messages: list[dict[str, str]]) -> tuple[Optional[str], Optional[str]]:
    """Вернуть (текст ответа, код ошибки). Перебирает запасные модели, пока укладывается в бюджет."""
    client = get_llm_client()
    models: list[str] = llm_models()
    started = time.monotonic()
    extra_headers: dict[str, str] = {}
    if "openrouter.ai" in (LLM_BASE_URL or "").lower():
        extra_headers = {"HTTP-Referer": "https://y-alisalite2.onrender.com", "X-Title": "Serezha Skill"}

    # Еслиключа нет — пробуем Pollinations прямым HTTP (бесплатно, из РФ)
    if client is None:
        try:
            # Используем поток для синхронного urllib, чтобы не блокировать event loop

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
            # На повторной попытке урезаем историю, чтобы ответ пришёл быстрее.
            attempt_messages = messages
            if attempt > 0 and len(messages) > 3:
                attempt_messages = [messages[0]] + messages[-(min(2, len(messages) - 1)) :]
            # Первая попытка: не ждём слишком долго, чтобы оставить время на ретрай.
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
                if last_error in {"auth", "no_key", "privacy"}:
                    return None, last_error
                # bad_model/rate_limit/credits -> try next model
                if last_error in {"bad_model", "rate_limit", "credits"}:
                    break
            # Повторяем только при таймауте/пустом ответе и если ещё есть время.
            if last_error not in {"timeout", "empty"}:
                break
            if attempt == attempts - 1 or (CHAT_BUDGET_SECONDS - (time.monotonic() - started)) < 0.7:
                break
    # Fallback: ???? ???????? ????????? ?? ???????, ??????? Pollinations (??? ?????).
    if last_error not in {"auth", "privacy"} and (CHAT_BUDGET_SECONDS - (time.monotonic() - started)) > 0.8:
        try:
            def _pollinations_fallback():
                url = "https://text.pollinations.ai/openai"
                data = {"model": DEFAULT_POLLINATIONS_MODEL, "messages": messages, "temperature": LLM_TEMPERATURE, "max_tokens": 180}
                req = urllib.request.Request(url, data=json.dumps(data).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "serezha-skill/1.0"}, method="POST")
                with urllib.request.urlopen(req, timeout=max(1.5, CHAT_BUDGET_SECONDS - (time.monotonic() - started) - 0.1)) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return (body.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()
            content = await asyncio.to_thread(_pollinations_fallback)
            if content:
                return content, None
        except Exception as e:
            log.warning("Pollinations last-resort failed: %s", str(e)[:200])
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
# Ответы Алисе, музыкальные директивы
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
    metadata: dict[str, Any] = {"title": clean_meta(track.get("title"), 110) or "Трек"}
    if track.get("sub_title"):
        metadata["sub_title"] = clean_meta(track.get("sub_title"), 90)
    if track.get("art"):
        metadata["art"] = {"url": track["art"]}
    return {"audio_player": {"action": "Play", "item": {"stream": stream, "metadata": metadata}}}


def build_stop_directive(track: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    # По схеме документации item обязателен и для Stop; плеер использует только action.
    url = (track or {}).get("url") or "https://example.com/"
    token = (track or {}).get("token") or "stop"
    item: dict[str, Any] = {"stream": {"url": url, "offset_ms": 0, "token": token}}
    title = clean_meta((track or {}).get("title"), 110)
    if title:
        item["metadata"] = {"title": title}
    return {"audio_player": {"action": "Stop", "item": item}}


def track_announcement(track: dict[str, Any]) -> str:
    title = clean_meta(track.get("title"), 80) or "трек"
    artist = clean_meta(track.get("sub_title"), 60)
    if artist:
        text = f"Включаю: {artist} — {title}."
    else:
        text = f"Включаю: {title}."
    return text[:250]


# ---------------------------------------------------------------------------
# Команды и сценарии
# ---------------------------------------------------------------------------

_MUSIC_PREFIX_RE = re.compile(r"^(включи|включай|поставь|сыграй|вруби|поиграй)\b(.*)$")
_FILLER_RE = re.compile(
    r"^(?:мне|пожалуйста|давай|какую-нибудь|какой-нибудь|что-нибудь|песню|песенку|песня|песни|"
    r"музыку|музыка|музыки|трек|трека|композицию|композиция|исполнителя|исполнитель|"
    r"группу|группы|группа)(?:\s+|$)"
)
_MUSIC_STOP_EXACT = {
    "пауза", "на паузу", "тишина", "стоп музыка", "стоп плеер", "выключи музыку",
    "выключи песню", "выключи трек", "выключи плеер", "останови музыку", "останови песню",
    "прекрати музыку", "хватит музыки", "убери музыку", "выключи", "отключи музыку",
}
_EXIT_EXACT = {
    "выход", "выход из навыка", "пока", "до свидания", "закончить", "завершить",
    "выйти", "закрой навык", "закройся", "отключись",
}
_BARE_STOP = {"стоп", "хватит", "достаточно", "остановись", "прекрати"}
_NEXT_EXACT = {
    "дальше", "следующий", "следующая", "следующий трек", "следующая песня", "следующую",
    "переключи", "переключи трек", "переключи песню", "другую песню", "другой трек",
}
_CANCEL_EXACT = {"отмена", "не надо", "ничего", "неважно", "забудь"}


def strip_music_filler(text: str) -> str:
    value = text.strip()
    for _ in range(3):
        new_value = _FILLER_RE.sub("", value, count=1).strip()
        if new_value == value:
            break
        value = new_value
    return value


def is_what_playing_command(text: str) -> bool:
    t = norm(text)
    return any(phrase in t for phrase in ["??? ??????", "??? ?????? ??????", "????? ????? ??????", "????? ???? ??????", "??? ?? ????", "??? ????????"])


def parse_music_command(text: str) -> Optional[str]:
    """Вернуть текст музыкального запроса (возможно пустой) или None, если это не музыкальная команда."""
    match = _MUSIC_PREFIX_RE.match(text)
    if not match:
        return None
    return strip_music_filler(match.group(2).strip())


def is_music_stop_command(text: str) -> bool:
    if text in _MUSIC_STOP_EXACT:
        return True
    if re.match(r"^(выключи|отключи|останови|прекрати|убери)\b", text):
        return bool(re.search(r"\b(музык\w*|песн\w*|трек\w*|плеер\w*|игра\w*)\b", text))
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
        "дрейк": "drake",
        "дрэйк": "drake",
        "кани вест": "kanye west",
        "канье вест": "kanye west",
        "трипи ред": "trippie redd",
        "триппи ред": "trippie redd",
        "плейбой карти": "playboi carti",
        "тейлор свифт": "taylor swift",
        "билли айлиш": "billie eilish",
        "уикенд": "the weeknd",
        "the weekend": "the weeknd",
        "металлика": "metallica",
        "линкин парк": "linkin park",
        "скриптонит": "скриптонит",
        "моргенштерн": "morgenshtern",
        "эминем": "eminem",
        "рианна": "rihanna",
        "бибер": "justin bieber",
    }
    # Special: "цой" / "цоя" -> Виктор Цой
    if "цоя" in low or (low == "цой") or ("цой" in low and "виктор" not in low):
        variants.append("виктор цой")
        variants.append("виктор цой группа крови")
    combined = low
    for src, dst in replacements.items():
        if src in combined:
            combined = combined.replace(src, dst)
    track_map = {"овер": "over", "хотлайн блинг": "hotline bling", "годс план": "god's plan", "нонстоп": "nonstop", "старбой": "starboy"}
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
        variants.append(f"{q} песни")
        variants.append(f"{q} best songs")
        variants.append(f"{q} хиты")
    elif len(words) == 2:
        variants.append(f"{q} песня")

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
    text = "Выключаю музыку. До связи!" if end_session else MUSIC_STOP_TEXT
    return make_response(text, end_session=end_session, directives=directive)


async def handle_audio_event(event_type: str, state: UserState) -> dict[str, Any]:
    if event_type == "AudioPlayer.PlaybackNearlyFinished":
        # Защита от повторного события: следующий трек уже поставлен в очередь.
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
    # Быстрый ответ про погоду (реальные данные).
    try:
        weather = await asyncio.to_thread(_fetch_weather_answer, user_text)
    except Exception:
        weather = None
    if weather:
        user_message = {"role": "user", "content": user_text[:1000]}
        state.history.append(user_message)
        state.history.append({"role": "assistant", "content": weather})
        state.history = state.history[-MAX_HISTORY_MESSAGES:]
        return make_response(weather)

    # ??????? (RSS).
    try:
        news = await asyncio.to_thread(_fetch_news_answer, user_text)
    except Exception:
        news = None
    if news:
        user_message = {"role": "user", "content": user_text[:1000]}
        state.history.append(user_message)
        state.history.append({"role": "assistant", "content": news})
        state.history = state.history[-MAX_HISTORY_MESSAGES:]
        return make_response(news)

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

    # Проверочный запрос Яндекс Диалогов: original_utterance = "ping".
    if original_norm == "ping" or text == "ping":
        return make_response("pong")

    # Пустой command — это запуск навыка без команды («Алиса, запусти навык …»)
    # или пауза в диалоге. Саму фразу активации в LLM не отправляем.
    if not text:
        if session.get("new"):
            return make_response(WELCOME_TEXT)
        return make_response("Слушаю.")

    # 1. Выход из навыка.
    if text in _EXIT_EXACT:
        if state.current is not None:
            return handle_stop_music(state, end_session=True)
        _clear_playback(state)
        state.history.clear()
        return make_response(GOODBYE_TEXT, end_session=True)

    # 2. Остановка музыки.
    if is_music_stop_command(text):
        return handle_stop_music(state)

    # 3. «Стоп»/«Хватит»: во время музыки останавливаем её и закрываем навык,
    #    иначе просто выходим.
    if text in _BARE_STOP:
        if state.current is not None:
            return handle_stop_music(state, end_session=True)
        _clear_playback(state)
        state.history.clear()
        return make_response(GOODBYE_TEXT, end_session=True)

    # 4. Следующий трек из очереди.
    if text in _NEXT_EXACT:
        if state.queue:
            state.awaiting_music = False
            return await handle_next_track(state)
        if state.awaiting_music:
            return make_response(MUSIC_ASK_TEXT)
        return make_response(MUSIC_EMPTY_QUEUE_TEXT)

    # 5. Если только что спросили «какую песню включить?» — ждём название.
    if state.awaiting_music:
        if text in _CANCEL_EXACT:
            state.awaiting_music = False
            return make_response("Хорошо.")
        query = parse_music_command(text)
        if query is None:
            query = strip_music_filler(text)
        return await handle_music_query(state, query)

    # 6. Новая музыкальная команда.
    music_query = parse_music_command(text)
    if music_query is not None:
        return await handle_music_query(state, music_query)

    # 7. Обычный разговор с LLM.
    tz_name = str(meta.get("timezone") or "")
    return await handle_chat(state, raw_text, tz_name)


# ---------------------------------------------------------------------------
# FastAPI + необязательная страница Gradio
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

    # Проверочный запрос Яндекс Диалогов: original_utterance = "ping".
    if original_norm == "ping" or text == "ping":
        return make_response("pong")

    # Пустой command — это запуск навыка без команды («Алиса, запусти навык …»)
    # или пауза в диалоге. Саму фразу активации в LLM не отправляем.
    if not text:
        if session.get("new"):
            return make_response(WELCOME_TEXT)
        return make_response("Слушаю.")

    # 1. Выход из навыка.
    if text in _EXIT_EXACT:
        if state.current is not None:
            return handle_stop_music(state, end_session=True)
        _clear_playback(state)
        state.history.clear()
        return make_response(GOODBYE_TEXT, end_session=True)

    # 2. Остановка музыки.
    if is_what_playing_command(text):
        cur = state.current
        if cur and cur.get("title"):
            title = str(cur.get("title"))
            artist = str(cur.get("sub_title") or "")
            msg = f"Сейчас играет {artist + ' — ' if artist else ''}{title}."
            return make_response(msg)
        if state.last_query:
            return make_response(f"Сейчас музыка не играет, но последний запрос был: {state.last_query}.")
        return make_response("Сейчас ничего не играет. Назови трек, и я включу.")

    if text in {"продолжи", "продолжай", "продолжи музыку", "продолжи песню"} and state.current and state.current.get("url"):
        track = state.current
        token = _new_token()
        state.current = {**track, "token": token}
        return make_response(track_announcement(track), directives=build_play_directive(track, token))

    if is_music_stop_command(text):
        return handle_stop_music(state)

    # 3. «Стоп»/«Хватит»: во время музыки останавливаем её и закрываем навык,
    #    иначе просто выходим.
    if text in _BARE_STOP:
        if state.current is not None:
            return handle_stop_music(state, end_session=True)
        _clear_playback(state)
        state.history.clear()
        return make_response(GOODBYE_TEXT, end_session=True)

    # 4. Следующий трек из очереди.
    if text in _NEXT_EXACT:
        if state.queue:
            state.awaiting_music = False
            return await handle_next_track(state)
        if state.awaiting_music:
            return make_response(MUSIC_ASK_TEXT)
        return make_response(MUSIC_EMPTY_QUEUE_TEXT)

    # 5. Если только что спросили «какую песню включить?» — ждём название.
    if state.awaiting_music:
        if text in _CANCEL_EXACT:
            state.awaiting_music = False
            return make_response("Хорошо.")
        query = parse_music_command(text)
        if query is None:
            query = strip_music_filler(text)
        return await handle_music_query(state, query)

    # 6. Новая музыкальная команда.
    music_query = parse_music_command(text)
    if music_query is not None:
        return await handle_music_query(state, music_query)

    # 7. Обычный разговор с LLM.
    tz_name = str(meta.get("timezone") or "")
    return await handle_chat(state, raw_text, tz_name)


# ---------------------------------------------------------------------------
# FastAPI + необязательная страница Gradio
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
    """Смонтировать простую страницу Gradio на / (нужна для бесплатного Gradio Space на HF)."""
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

    with gr.Blocks(title="Серёжа — навык для Алисы", analytics_enabled=False) as demo:
        gr.Markdown(
            "# Серёжа\n\n"
            "Голосовой помощник для **Яндекс Станции**: разговор с бесплатной LLM через OpenRouter "
            "и включение музыки по голосовой команде.\n\n"
            "**Сервер работает.** Это страница-заглушка для Hugging Face Space: общаться с Серёжей "
            "нужно голосом через колонку.\n\n"
            "Скажите колонке: *«Алиса, запусти навык помощник Сережа»*.\n\n"
            "- Состояние сервера: [`/health`](/health)\n"
            "- Вебхук для Яндекс Диалогов: `https://<ваш-домен>.hf.space/webhook/<WEBHOOK_SECRET>`"
        )
    return gr.mount_gradio_app(fastapi_app, demo, path="/")


app = _mount_ui(api)


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT") or os.getenv("GRADIO_SERVER_PORT") or "7860")
    # access_log выключен, чтобы секрет из пути /webhook/<secret> не попадал в логи.
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info", access_log=False)
