"""Audio to text through LiteLLM: the provider call, and one response shape for every provider.

Apps get the same JSON whichever model answered: `text`, `language`, `duration`, `segments`
(`id`, `start`, `end`, `text`) and `words` (`word`, `start`, `end`), plus `model`, the
models.yaml entry that answered. When the app asks for speakers (`diarize`) and the provider
labels them (ElevenLabs, Gemini), words and segments also carry `speaker` (`speaker_0`, ...).
Audio and transcript text are never logged or stored.
"""

import asyncio
import contextlib
import io
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, BinaryIO

import litellm
from fastapi.responses import JSONResponse, PlainTextResponse
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from tinytag import TinyTag, TinyTagException

from .catalog import ModelEntry

RESPONSE_FORMATS = ("json", "verbose_json", "text")
GRANULARITIES = ("segment", "word")
OPTIONS = ("language", "prompt", "temperature")  # passed to the provider when the app sets them
SPEAKER_PROVIDERS = ("elevenlabs", "gemini")  # providers that label speakers
# Longest recording, in seconds, a provider can label speakers on (none listed: no known limit).
# Gemini: https://ai.google.dev/gemini-api/docs/transcribe#limitations (checked Dec 26, 2026).
SPEAKER_LIMITS = {"gemini": 15 * 60.0}
# File extension -> the type name Gemini documents. LiteLLM's own guess is wrong for some of
# these (it calls .m4a "audio/x-m4a" and .webm "video/webm").
GEMINI_AUDIO_TYPES = {
    "aac": "audio/aac",
    "aif": "audio/aiff",
    "aiff": "audio/aiff",
    "flac": "audio/flac",
    "m4a": "audio/m4a",
    "mp3": "audio/mp3",
    "mp4": "audio/m4a",
    "mpeg": "audio/mpeg",
    "mpga": "audio/mpeg",
    "oga": "audio/ogg",
    "ogg": "audio/ogg",
    "opus": "audio/opus",
    "wav": "audio/wav",
    "webm": "audio/webm",
}
MAX_SPEAKERS = 32  # ElevenLabs' limit for num_speakers
PAUSE = 1.0  # seconds of silence between words that start a new segment (grouped providers)
MAX_SEGMENT = 30.0  # seconds after which a grouped segment ends at the next sentence end


class UnreadableAudio(ValueError):
    """HailIQ couldn't read the file's length from its headers."""


@dataclass
class Audio:
    """One uploaded file and what the app asked for. Lives only for the request.

    Attributes:
        filename: Sanitized upload name used in provider multipart data.
        content: Upload bytes or an open file supplied by the caller.
        response_format: Transcription format requested by the client.
        granularities: Requested word and segment timestamp granularity.
        options: Validated provider-facing speech options.
        diarize: Whether the client requested speaker labels.
        num_speakers: Optional requested speaker count for diarization.
    """

    filename: str
    content: bytes | BinaryIO
    response_format: str = "json"
    granularities: tuple[str, ...] = ()
    options: dict[str, Any] = field(default_factory=dict)
    diarize: bool = False
    num_speakers: int | None = None
    _seconds: float | None = field(default=None, repr=False)

    def required_capabilities(self) -> frozenset[str]:
        """Identify the provider features needed for explicit speech options.

        Returns:
            Names of required optional transcription capabilities.
        """
        required = set(self.options) & {"prompt"}
        if self.diarize:
            required.add("diarization")
        if self.num_speakers is not None:
            required.add("num_speakers")
        return frozenset(required)

    def seconds(self) -> float:
        """Read and cache the input duration from its audio headers and rewind file input.

        Returns:
            Duration in seconds.

        Raises:
            UnreadableAudio: Audio format or duration cannot be determined.
            OSError: The input cannot be rewound.
        """
        if self._seconds is None:
            source = io.BytesIO(self.content) if isinstance(self.content, bytes) else self.content
            try:
                source.seek(0)
                tag = TinyTag.get(file_obj=source, tags=False)
            except (TinyTagException, OSError, ValueError, EOFError):
                raise UnreadableAudio from None
            finally:
                source.seek(0)
            if tag.duration is None or not math.isfinite(tag.duration) or tag.duration <= 0:
                raise UnreadableAudio
            self._seconds = float(tag.duration)
        return self._seconds


def refusal(entry: ModelEntry, audio: Audio) -> tuple[str, str] | None:
    """Say why a provider can't honor this upload's options, before anything is sent to it.

    Reads the file's length when speaker labels are asked for, which can take a moment on a
    large file: call it from a worker thread.

    Args:
        entry: Candidate model.
        audio: Upload and requested speech options.

    Returns:
        An error code and a message for the app, or None when the provider can take it.
    """
    # 0 is what other providers use by default, so it asks for nothing special.
    if entry.provider == "gemini" and audio.options.get("temperature"):
        return "audio_options_unavailable", "Gemini transcription has no temperature setting."
    limit = SPEAKER_LIMITS.get(entry.provider)
    if not audio.diarize or limit is None:
        return None
    allowed = f"{entry.provider} only labels speakers on recordings up to {limit / 60:.0f} minutes"
    try:
        seconds = audio.seconds()
    except (UnreadableAudio, OSError):
        return (
            "audio_unreadable",
            f"{allowed}, and HailIQ couldn't read this file's length. "
            "Send MP3, M4A, Ogg/Opus, FLAC or WAV.",
        )
    if seconds > limit:
        return (
            "audio_too_long_for_speakers",
            f"{allowed}. Split the file, use another transcription alias, or leave out diarize.",
        )
    return None


class GeminiClient(AsyncHTTPHandler):
    """Correct LiteLLM's Gemini transcription request just before it is sent.

    LiteLLM asks for speaker labels whenever it asks for word timestamps, and has no option to
    turn them off. Gemini refuses labels on recordings over 15 minutes, so without this a long
    file could not be transcribed with timestamps at all.
    """

    def __init__(self, diarize: bool, mime_type: str | None, timeout_s: float):
        """Create a client for one transcription call.

        Args:
            diarize: Whether the app asked for speaker labels.
            mime_type: Audio type to declare, or None to keep LiteLLM's guess.
            timeout_s: Seconds allowed for the call.
        """
        super().__init__(timeout=timeout_s)
        self.diarize = diarize
        self.mime_type = mime_type
        self.language: str | None = None  # what Gemini detected, set by post()

    def fix(self, body: dict[str, Any]) -> dict[str, Any]:
        """Build the corrected request body.

        Args:
            body: LiteLLM's request. It is not changed: parts of it are constants that LiteLLM
                shares between requests.

        Returns:
            A copy with the audio type set, and without speaker labels unless asked for.
        """
        body = dict(body)
        if self.mime_type:
            body["input"] = [{**part, "mime_type": self.mime_type} for part in body["input"]]
        if not self.diarize:
            generation = dict(body["generation_config"])
            config = dict(generation["transcription_config"])
            config["mode"] = {k: v for k, v in config["mode"].items() if k != "diarization_mode"}
            generation["transcription_config"] = config
            body["generation_config"] = generation
        return body

    async def post(self, url: str, *args: Any, **kwargs: Any) -> Any:
        """Send LiteLLM's request to Gemini after correcting its body.

        Args:
            url: Gemini endpoint.
            *args: Positional arguments for the LiteLLM client.
            **kwargs: Keyword arguments for the LiteLLM client; `json` is the request body.

        Returns:
            The HTTP response.
        """
        if isinstance(kwargs.get("json"), dict):
            kwargs["json"] = self.fix(kwargs["json"])
        response = await super().post(url, *args, **kwargs)
        self.language = spoken_language(response)
        return response


def spoken_language(response: Any) -> str | None:
    """Read the main language from Gemini's own reply, because LiteLLM leaves it out.

    Args:
        response: Gemini's HTTP response.

    Returns:
        The language code most words are tagged with, or None if there isn't one.
    """
    try:
        found = Counter(
            word["language_code"]
            for step in response.json().get("steps", [])
            for content in step.get("content", [])
            for word in content.get("annotations", [])
            if isinstance(word.get("language_code"), str)
        )
    except (ValueError, TypeError, AttributeError):
        return None  # not the shape we expect: LiteLLM reports the real problem
    return found.most_common(1)[0][0] if found else None


async def _call_gemini(kwargs: dict[str, Any], audio: Audio, timeout_s: float) -> Any:
    """Transcribe with Gemini, always with word timestamps.

    Args:
        kwargs: Arguments every provider takes (model, file, key, timeout).
        audio: Upload and requested speech options.
        timeout_s: Time remaining to finish this attempt.

    Returns:
        LiteLLM's transcription response.
    """
    # Gemini doesn't report the length, so read it from the file's headers for the log and the
    # reply. In a thread, because a large file takes a moment. Optional: clean() has a fallback.
    with contextlib.suppress(UnreadableAudio, OSError):
        await asyncio.to_thread(audio.seconds)
    extension = audio.filename.rpartition(".")[2].lower()
    client = GeminiClient(audio.diarize, GEMINI_AUDIO_TYPES.get(extension), timeout_s)
    # `prompt` and `temperature` never get here: Gemini has neither, so refusal() and the
    # catalog's capabilities turn those requests away.
    if audio.options.get("language") is not None:
        kwargs["language"] = audio.options["language"]
    try:
        response = await litellm.atranscription(
            **kwargs,
            response_format="verbose_json",
            timestamp_granularities=["word"],
            client=client,
        )
        # The OpenAI SDK expects a string, so there is always one.
        response["language"] = client.language or audio.options.get("language") or "unknown"
        return response
    finally:
        await client.close()


async def call(entry: ModelEntry, audio: Audio, api_key: str, timeout_s: float) -> Any:
    """Send an audio attempt with the options supported by its provider adapter.

    Args:
        entry: Capability-checked model.
        audio: Original upload and requested response options.
        api_key: Selected provider credential.
        timeout_s: Time remaining to finish this attempt.

    Returns:
        Provider response to normalize.

    Raises:
        OSError: The audio file cannot be rewound for an attempt.
    """
    if not isinstance(audio.content, bytes):
        audio.content.seek(0)
    kwargs: dict[str, Any] = {
        "model": entry.model,
        "file": (audio.filename, audio.content),
        "api_key": api_key,
        "timeout": timeout_s,
        "max_retries": 0,
    }
    if entry.provider == "gemini":
        return await _call_gemini(kwargs, audio, timeout_s)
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
    """Read known transcription fields from a dictionary or SDK response.

    Args:
        response: Raw provider response or one of its timestamp records.

    Returns:
        The response as a dictionary, including supported SDK extras.
    """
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
    """Normalize provider timestamp or duration values.

    Args:
        value: Provider-supplied time value in seconds.

    Returns:
        Finite non-negative seconds, or None for an invalid value.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    value = float(value)
    return value if math.isfinite(value) and value >= 0 else None


def _duration(data: dict[str, Any], response: Any) -> float | None:
    """Extract duration from the provider result, usage data or hidden metadata.

    Args:
        data: Normalized provider response fields
        response: Original response retaining SDK metadata.

    Returns:
        Reported duration in seconds, or None if unavailable.
    """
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
    """Normalize valid segment timestamps and assign sequential IDs.

    Args:
        raw: Provider segment list with timestamps and text.

    Returns:
        OpenAI-style segment records.
    """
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
    """Normalize timestamped word records.

    Args:
        raw: Provider word list.

    Returns:
        Valid word objects with text, start and end time.
    """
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
    """Recover ElevenLabs' raw words before SDK normalization discards speaker IDs and spacing.

    Args:
        response: ElevenLabs response with hidden metadata or raw word fields.

    Returns:
        A list of raw word, spacing and audio event dictionaries.
    """
    hidden = getattr(response, "_hidden_params", None) or {}
    raw = hidden.get("words") if isinstance(hidden, dict) else None
    if raw is None and isinstance(response, dict):
        raw = response.get("words")
    return [w for w in raw if isinstance(w, dict)] if isinstance(raw, list) else []


def speaker_words(raw: list[dict[str, Any]], diarize: bool) -> list[dict[str, Any]]:
    """Convert ElevenLabs words to HailIQ's timed word records.

    Args:
        raw: Provider word, spacing and audio event records
        diarize: Whether to include speaker labels.

    Returns:
        Normalized timed words with speaker IDs when requested.
    """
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


def gemini_words(raw: Any, diarize: bool) -> list[dict[str, Any]]:
    """Convert Gemini's words to HailIQ's timed word records.

    Args:
        raw: LiteLLM's word list, where `speaker` is Gemini's own label such as `spk:0`.
        diarize: Whether to include speaker labels.

    Returns:
        Normalized timed words, with speakers named `speaker_0`, `speaker_1`, ... in the order
        they first speak, so labels look the same whichever provider answered.
    """
    names: dict[str, str] = {}
    out = []
    for item in raw if isinstance(raw, list) else []:
        # One at a time, so each word stays paired with its speaker when a bad one is dropped.
        for word in _words([item]):
            if diarize:
                label = _as_dict(item).get("speaker")
                word["speaker"] = (
                    names.setdefault(str(label), f"speaker_{len(names)}") if label else "unknown"
                )
            out.append(word)
    return out


def group_segments(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group words by speaker changes, silence gaps and sentence boundaries.

    Args:
        words: Normalized timed words in transcript order.

    Returns:
        Ordered transcription segments with timestamps.
    """
    segments: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    parts: list[str] = []

    def close() -> None:
        """Finalize the current segment and reset accumulators for the next one."""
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
    """Normalize a provider reply into HailIQ's shared transcription representation.

    Args:
        response: Provider transcription response
        entry: Catalog model and provider used for the attempt
        audio: Original audio and requested speech options.

    Returns:
        Text, duration and normalized timestamp records.
    """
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
    if entry.provider == "gemini":
        words = gemini_words(data.get("words"), bool(audio and audio.diarize))
        duration = audio._seconds if audio is not None else None
        return {
            "task": "transcribe",
            "language": data.get("language"),
            "duration": duration if duration is not None else _duration(data, response),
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
    """Build the requested transcription format and include selected timestamp granularities.

    Args:
        data: Normalized transcription fields
        audio: Original request with response format and timestamp options
        headers: Gateway headers describing the request and chosen model.

    Returns:
        The OpenAI-compatible JSON or plain-text response.
    """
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
