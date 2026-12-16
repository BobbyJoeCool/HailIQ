"""Audio to text through LiteLLM: the provider call, and one response shape for every provider.

Apps get the same JSON whichever model answered: `text`, `language`, `duration`, `segments`
(`id`, `start`, `end`, `text`) and `words` (`word`, `start`, `end`), plus `model`, the
models.yaml entry that answered. Audio and transcript text are never logged or stored.
"""

import math
from dataclasses import dataclass, field
from typing import Any

import litellm
from fastapi.responses import JSONResponse, PlainTextResponse

from .catalog import ModelEntry

RESPONSE_FORMATS = ("json", "verbose_json", "text")
GRANULARITIES = ("segment", "word")
OPTIONS = ("language", "prompt", "temperature")  # passed to the provider when the app sets them


@dataclass
class Audio:
    """One uploaded file and what the app asked for. Lives only for the request."""

    filename: str
    content: bytes
    response_format: str = "json"
    granularities: tuple[str, ...] = ()
    options: dict[str, Any] = field(default_factory=dict)


async def call(entry: ModelEntry, audio: Audio, api_key: str, timeout_s: float) -> Any:
    """One provider attempt. Always asks for verbose_json with segment and word timestamps,
    so every reply can be cleaned into the same shape and then trimmed to what the app wanted.

    LiteLLM refuses `timestamp_granularities` for Groq, so it goes in `extra_body`, which
    LiteLLM hands to the OpenAI SDK's form as `timestamp_granularities[]`."""
    kwargs: dict[str, Any] = {
        "model": entry.model,
        "file": (audio.filename, audio.content),
        "api_key": api_key,
        "timeout": timeout_s,
        "max_retries": 0,
        "response_format": "verbose_json",
        "extra_body": {"timestamp_granularities": list(GRANULARITIES)},
    }
    for name in OPTIONS:
        if audio.options.get(name) is not None:
            kwargs[name] = audio.options[name]
    return await litellm.atranscription(**kwargs)


def _as_dict(response: Any) -> dict[str, Any]:
    if isinstance(response, dict):
        return dict(response)
    dump = getattr(response, "model_dump", None)
    data = dump() if callable(dump) else {}
    # LiteLLM keeps provider fields it has no attribute for as extras on the object.
    for name in ("task", "language", "duration", "segments", "words"):
        if name not in data and getattr(response, name, None) is not None:
            data[name] = getattr(response, name)
    return data


def _seconds(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    value = float(value)
    return value if math.isfinite(value) and value >= 0 else None


def _duration(data: dict[str, Any], response: Any) -> float | None:
    found = _seconds(data.get("duration"))
    if found is None:
        usage = data.get("usage")
        if isinstance(usage, dict) and usage.get("type", "duration") == "duration":
            found = _seconds(usage.get("seconds"))
    if found is None:
        hidden = getattr(response, "_hidden_params", None) or {}
        found = _seconds(hidden.get("audio_transcription_duration"))
    return found


def _segments(raw: Any) -> list[dict[str, Any]]:
    out = []
    for item in raw if isinstance(raw, list) else []:
        item = _as_dict(item)
        start, end = _seconds(item.get("start")), _seconds(item.get("end"))
        if start is None or end is None:
            continue
        text = str(item.get("text") or "").strip()
        out.append({"id": len(out), "start": start, "end": end, "text": text})
    return out


def _words(raw: Any) -> list[dict[str, Any]]:
    out = []
    for item in raw if isinstance(raw, list) else []:
        item = _as_dict(item)
        start, end = _seconds(item.get("start")), _seconds(item.get("end"))
        word = str(item.get("word") or "").strip()
        if start is None or end is None or not word:
            continue
        out.append({"word": word, "start": start, "end": end})
    return out


def clean(response: Any, entry: ModelEntry) -> dict[str, Any]:
    """The provider's reply in HailIQ's one transcription shape. Nothing else is kept."""
    data = _as_dict(response)
    words = _words(data.get("words"))
    segments = _segments(data.get("segments"))
    duration = _duration(data, response)
    if duration is None and (segments or words):
        duration = max([s["end"] for s in segments] + [w["end"] for w in words])
    return {
        "task": "transcribe",
        "language": data.get("language") if isinstance(data.get("language"), str) else None,
        "duration": duration,
        "text": str(data.get("text") or "").strip(),
        "segments": segments,
        "words": words,
        "model": entry.model,
    }


def reply(data: dict[str, Any], audio: Audio, headers: dict[str, str]):
    """Trim the cleaned reply to what the app asked for, the way OpenAI does: `json` is just
    the text; `verbose_json` has segments by default and words only when asked for."""
    if audio.response_format == "text":
        return PlainTextResponse(data["text"], headers=headers)
    if audio.response_format == "json":
        return JSONResponse({"text": data["text"], "model": data["model"]}, headers=headers)
    body = {k: data[k] for k in ("task", "language", "duration", "text", "model")}
    wanted = audio.granularities or ("segment",)
    if "segment" in wanted:
        body["segments"] = data["segments"]
    if "word" in wanted:
        body["words"] = data["words"]
    return JSONResponse(body, headers=headers)
