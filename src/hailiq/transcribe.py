"""Audio to text through LiteLLM: the provider call, and one response shape for every provider.

Apps get the same JSON whichever model answered: `text`, `language`, `duration`, `segments`
(`id`, `start`, `end`, `text`) and `words` (`word`, `start`, `end`), plus `model`, the
models.yaml entry that answered. When the app asks for speakers (`diarize`) and the provider
labels them (ElevenLabs), words and segments also carry `speaker` (`speaker_0`, ...).
Audio and transcript text are never logged or stored.
"""

import io
import math
from dataclasses import dataclass, field
from typing import Any

import litellm
from fastapi.responses import JSONResponse, PlainTextResponse
from tinytag import TinyTag, TinyTagException

from .catalog import ModelEntry

RESPONSE_FORMATS = ("json", "verbose_json", "text")
GRANULARITIES = ("segment", "word")
OPTIONS = ("language", "prompt", "temperature")  # passed to the provider when the app sets them
SPEAKER_PROVIDERS = ("elevenlabs",)  # providers that label speakers
MAX_SPEAKERS = 32  # ElevenLabs' limit for num_speakers
PAUSE = 1.0  # seconds of silence between words that start a new segment (grouped providers)
MAX_SEGMENT = 30.0  # seconds after which a grouped segment ends at the next sentence end


class UnreadableAudio(ValueError):
    """HailIQ couldn't read the file's length from its headers."""


@dataclass
class Audio:
    """One uploaded file and what the app asked for. Lives only for the request."""

    filename: str
    content: bytes
    response_format: str = "json"
    granularities: tuple[str, ...] = ()
    options: dict[str, Any] = field(default_factory=dict)
    diarize: bool = False
    num_speakers: int | None = None
    _seconds: float | None = field(default=None, repr=False)

    def seconds(self) -> float:
        """The audio's length from its headers (MP3, M4A, Ogg/Opus, FLAC, WAV, AIFF). The
        format comes from the bytes, not the file name. Raises UnreadableAudio."""
        if self._seconds is None:
            try:
                tag = TinyTag.get(file_obj=io.BytesIO(self.content), tags=False)
            except (TinyTagException, OSError, ValueError, EOFError):
                raise UnreadableAudio from None
            if tag.duration is None or not math.isfinite(tag.duration) or tag.duration <= 0:
                raise UnreadableAudio
            self._seconds = float(tag.duration)
        return self._seconds


async def call(entry: ModelEntry, audio: Audio, api_key: str, timeout_s: float) -> Any:
    """One provider attempt, asking for everything the one reply shape needs; the reply is
    trimmed to what the app wanted afterwards."""
    kwargs: dict[str, Any] = {
        "model": entry.model,
        "file": (audio.filename, audio.content),
        "api_key": api_key,
        "timeout": timeout_s,
        "max_retries": 0,
    }
    if entry.provider == "elevenlabs":
        # Word timestamps always come back. Booleans go as "true"/"false": LiteLLM writes
        # each extra field into the form with str(). ElevenLabs takes no prompt.
        kwargs["diarize"] = "true" if audio.diarize else "false"
        kwargs["tag_audio_events"] = "false"
        if audio.diarize and audio.num_speakers:
            kwargs["num_speakers"] = audio.num_speakers
        options = ("language", "temperature")
    else:
        # LiteLLM refuses `timestamp_granularities` for Groq, so it goes in `extra_body`,
        # which LiteLLM hands to the OpenAI SDK's form as `timestamp_granularities[]`.
        kwargs["response_format"] = "verbose_json"
        kwargs["extra_body"] = {"timestamp_granularities": list(GRANULARITIES)}
        options = OPTIONS
    for name in options:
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


def _raw_elevenlabs_words(response: Any) -> list[dict[str, Any]]:
    """ElevenLabs' own word list. LiteLLM's conversion drops `speaker_id` and spacing, but
    keeps the full reply in the response's hidden params."""
    hidden = getattr(response, "_hidden_params", None) or {}
    raw = hidden.get("words") if isinstance(hidden, dict) else None
    if raw is None and isinstance(response, dict):
        raw = response.get("words")
    return [w for w in raw if isinstance(w, dict)] if isinstance(raw, list) else []


def speaker_words(raw: list[dict[str, Any]], diarize: bool) -> list[dict[str, Any]]:
    """ElevenLabs words (type word | spacing | audio_event) as HailIQ words, with `speaker`
    when speakers were asked for."""
    out = []
    for item in raw:
        if item.get("type", "word") != "word":
            continue
        start, end = _seconds(item.get("start")), _seconds(item.get("end"))
        word = str(item.get("text") or "").strip()
        if start is None or end is None or not word:
            continue
        entry = {"word": word, "start": start, "end": end}
        if diarize:
            speaker = item.get("speaker_id")
            entry["speaker"] = str(speaker) if speaker else "unknown"
        out.append(entry)
    return out


def group_segments(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Segments like Whisper's from a word list: a new one when the speaker changes, after a
    pause of PAUSE seconds, or at a sentence end once a segment runs past MAX_SEGMENT."""
    segments: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    parts: list[str] = []

    def close() -> None:
        if current is not None and parts:
            segments.append({**current, "id": len(segments), "text": " ".join(parts)})

    for w in words:
        sentence_done = bool(parts) and parts[-1].endswith((".", "?", "!"))
        if (
            current is None
            or w.get("speaker") != current.get("speaker")
            or w["start"] - current["end"] >= PAUSE
            or (current["end"] - current["start"] >= MAX_SEGMENT and sentence_done)
        ):
            close()
            current, parts = {"start": w["start"], "end": w["end"]}, []
            if "speaker" in w:
                current["speaker"] = w["speaker"]
        current["end"] = max(current["end"], w["end"])
        parts.append(w["word"])
    close()
    return [
        {"id": s["id"], "start": s["start"], "end": s["end"], "text": s["text"]}
        | ({"speaker": s["speaker"]} if "speaker" in s else {})
        for s in segments
    ]


def clean(response: Any, entry: ModelEntry, audio: Audio | None = None) -> dict[str, Any]:
    """The provider's reply in HailIQ's one transcription shape. Nothing else is kept."""
    data = _as_dict(response)
    if entry.provider == "elevenlabs":
        words = speaker_words(_raw_elevenlabs_words(response), bool(audio and audio.diarize))
        hidden = getattr(response, "_hidden_params", None) or {}
        language = hidden.get("language_code") if isinstance(hidden, dict) else None
        duration = audio._seconds if audio is not None else None
        if duration is None and words:
            duration = words[-1]["end"]
        return {
            "task": "transcribe",
            "language": language if isinstance(language, str) else data.get("language"),
            "duration": duration,
            "text": str(data.get("text") or "").strip(),
            "segments": group_segments(words),
            "words": words,
            "model": entry.model,
        }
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
