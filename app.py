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
    # Можно задать запасные модели через запятую: "model-a,model-b,model-c".
    models = [m.strip() for m in (LLM_MODEL or "").split(",") if m.strip()]
    # Доп. запасные модели: LLM_FALLBACK_MODELS="m1,m2" (перебираются при лимите/ошибке).
    fallbacks = [m.strip() for m in (os.getenv("LLM_FALLBACK_MODELS", "") or "").split(",") if m.strip()]
    if not fallbacks and ("generativelanguage.googleapis.com" in (LLM_BASE_URL or "")):
        fallbacks = [
            "gemini-flash-lite-latest",
            "gemini-3.1-flash-lite",
            "gemini-2.5-flash-lite",
        ]
    for m in fallbacks:
        if m not in models:
            models.append(m)
    return models or [DEFAULT_OPENROUTER_MODEL]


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

    # Еслиключа нет — пробуем Pollinations прямым HTTP (бесплатно, из РФ)
    if client is None:
        try:
            # Используем поток для синхронного urllib, чтобы не блокировать event loop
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
                if last_error in {"auth", "no_key", "privacy", "bad_model"}:
                    return None, last_error
                # rate_limit/credits/timeout/empty -> пробуем следующую модель
                if last_error in {"rate_limit", "credits"}:
                    break
            # Повторяем только при таймауте/пустом ответе и если ещё есть время.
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
# Обработка запроса Алисы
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
