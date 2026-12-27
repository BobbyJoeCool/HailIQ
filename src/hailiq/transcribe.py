"""Audio to text: the provider call, and one response shape for every provider.

Apps get the same JSON whichever model answered: `text`, `language`, `duration`, `segments`
(`id`, `start`, `end`, `text`) and `words` (`word`, `start`, `end`), plus `model`, the
models.yaml entry that answered. When the app asks for speakers (`diarize`) and the provider
labels them (ElevenLabs, Gemini, Deepgram), words and segments also carry `speaker`
(`speaker_0`, ...).
Audio and transcript text are never logged or stored.
"""

import asyncio
import base64
import contextlib
import io
import json
import math
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, BinaryIO

import litellm
from fastapi.responses import JSONResponse, PlainTextResponse
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from tinytag import TinyTag, TinyTagException

from . import listen, media
from .catalog import ModelEntry
from .config import OPENAI_COMPATIBLE

RESPONSE_FORMATS = ("json", "verbose_json", "text")
GRANULARITIES = ("segment", "word")
OPTIONS = ("language", "prompt", "temperature")  # passed to the provider when the app sets them
NO_TEMPERATURE = ("cloudflare", "deepgram", "gemini")  # providers without that setting
# Longest recording, in seconds, a provider can label speakers on (none listed: no known limit).
# Gemini: https://ai.google.dev/gemini-api/docs/transcribe#limitations (checked Dec 26, 2026).
SPEAKER_LIMITS = {"gemini": 15 * 60.0}
# What a sentence ends with, Chinese and Japanese included.
SENTENCE_ENDS = (".", "?", "!", "。", "！", "？")  # noqa: RUF001
# Longest recording, in seconds, HailIQ sends at all. Gemini takes longer ones only as background
# jobs that are polled, which HailIQ doesn't do; a plain request risks timing out.
LENGTH_LIMITS = {"gemini": 60 * 60.0}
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
# Fewest bytes a second of audio takes (4 kbit/s, below any speech codec's usual rate). Bounds the
# length of a file whose headers don't give it, so a paid upload never costs more than reserved.
MIN_BYTES_PER_SECOND = 500
MAX_SPEAKERS = 32  # ElevenLabs' limit for num_speakers
PAUSE = 1.0  # seconds of silence between words that start a new segment (grouped providers)
MAX_SEGMENT = 30.0  # seconds after which a grouped segment ends at the next sentence end


def named_for_format(filename: str, head: bytes) -> str:
    """Give an upload a name whose extension matches its format.

    Providers and LiteLLM go by the extension, and LiteLLM calls anything it doesn't know WAV.
    Browser recordings often arrive as "blob" or ".weba", or as WebM named "audio.wav".

    Args:
        filename: Name the app sent, without folders.
        head: The file's first 64 bytes, or all of a shorter file.

    Returns:
        The same name, with the right extension added at the end when it was missing or wrong.
        Unchanged when the format isn't recognized.
    """
    extension = filename.rpartition(".")[2].lower() if "." in filename else ""
    known = extension in GEMINI_AUDIO_TYPES
    # Each format's usual extension first, then the others that are also right for it.
    # WebM and Matroska (.mka, .mkv) start the same; the type is spelled out a little further in.
    if head.startswith(b"\x1aE\xdf\xa3") and b"webm" in head:
        fits = ("webm",)
    # MP4, which Safari records. QuickTime and 3GP files share the layout but name themselves
    # "qt" or "3g..." right after it, and keep the name they came with.
    elif head[4:8] == b"ftyp" and not head[8:12].startswith((b"qt", b"3g")):
        fits = ("m4a", "mp4")
    elif head.startswith(b"OggS"):
        fits = ("ogg", "oga", "opus")
    elif head.startswith(b"fLaC"):
        fits = ("flac",)
    elif head[:4] in (b"RIFF", b"RF64") and head[8:12] == b"WAVE":
        fits = ("wav",)
    # The formats below only fill in a missing extension, and never overrule one the app gave.
    # An ID3 tag is nearly always an MP3 but can sit in front of other formats, two bytes are
    # weak evidence, and Groq doesn't take .aac or .aiff files by name.
    elif known:
        return filename
    elif head.startswith(b"FORM") and head[8:12] in (b"AIFF", b"AIFC"):
        fits = ("aiff",)
    elif head.startswith(b"ID3"):
        fits = ("mp3",)
    elif len(head) > 1 and head[0] == 0xFF and head[1] >= 0xE0:
        # Both start with a run of 1 bits. The two "layer" bits are 0 in AAC and never in MP3.
        fits = ("mp3",) if head[1] & 0x06 else ("aac",)
    else:
        return filename
    return filename if extension in fits else f"{filename}.{fits[0]}"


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

    def length_is_exact(self) -> bool:
        """Tell whether seconds() is the real length or an estimate.

        An MP3 without a length header is estimated from its first frames, which can be several
        times off when the bitrate varies.

        Returns:
            False for an MP3 without a length header, True for everything else.

        Raises:
            OSError: The input cannot be read or rewound.
        """
        source = io.BytesIO(self.content) if isinstance(self.content, bytes) else self.content
        try:
            source.seek(0)
            tag = source.read(10)
            # MP3s start with an ID3 tag or with a frame, whose first 11 bits are all 1. Goes by
            # content because apps can send any filename.
            frame = len(tag) > 1 and tag[0] == 0xFF and tag[1] >= 0xE0
            if tag[:3] != b"ID3" and not frame:
                return True
            # Skip an ID3 tag (often cover art). Its size is 4 bytes of 7 bits each.
            size = 0
            if tag[:3] == b"ID3" and len(tag) == 10:
                size = 10 + sum(
                    b << shift for b, shift in zip(tag[6:], (21, 14, 7, 0), strict=True)
                )
            source.seek(size)
            head = source.read(4096)  # the header is in the first frame, which is smaller
        finally:
            source.seek(0)
        return any(name in head for name in (b"Xing", b"Info", b"VBRI"))


def _headers_cover_file(audio: Audio, seconds: float, size: int) -> bool:
    """Check that the length in a file's headers accounts for all of the file.

    Joined recordings keep the first one's headers, so their real length can be much longer.

    Args:
        audio: Upload to check.
        seconds: Length its headers give.
        size: File size in bytes.

    Returns:
        Whether the length can be trusted as a maximum.

    Raises:
        OSError: The input cannot be read or rewound.
    """
    source = io.BytesIO(audio.content) if isinstance(audio.content, bytes) else audio.content
    try:
        source.seek(0)
        head = source.read(4096)
        if head[:4] == b"RIFF" and head[12:16] == b"fmt ":
            # Bytes per second are at 28. Allow a second for headers and tags.
            rate = int.from_bytes(head[28:32], "little")
            return rate > 0 and size / rate <= seconds + 1
        if head[:4] == b"OggS":
            # Walk the pages: a "first page" flag after ordinary pages starts another recording.
            started = False
            position = 0
            while position < size:
                source.seek(position)
                page = source.read(27)
                if len(page) < 27 or page[:4] != b"OggS":
                    return False
                first = bool(page[5] & 2)
                if first and started:
                    return False
                started = started or not first
                table = source.read(page[26])  # the size of each piece in the page
                position += 27 + len(table) + sum(table)
            return True
        if head[:3] == b"ID3" or (len(head) > 1 and head[0] == 0xFF and head[1] >= 0xE0):
            # An MP3's length header also says how many bytes it covers.
            start = 0
            if head[:3] == b"ID3" and len(head) >= 10:
                start = 10 + sum(
                    b << shift for b, shift in zip(head[6:10], (21, 14, 7, 0), strict=True)
                )
                source.seek(start)
                head = source.read(4096)
            covered = 0
            for name in (b"Xing", b"Info"):
                at = head.find(name)
                if at >= 0:
                    flags = int.from_bytes(head[at + 4 : at + 8], "big")
                    if flags & 2:  # a byte count is there, after the frame count if there is one
                        at += 12 if flags & 1 else 8
                        covered = int.from_bytes(head[at : at + 4], "big")
                    break
            else:
                at = head.find(b"VBRI")
                if at >= 0:
                    covered = int.from_bytes(head[at + 10 : at + 14], "big")
            # Allow for tags at the end of the file.
            return covered > 0 and size - start <= covered + 4096
        return True
    finally:
        source.seek(0)


def max_minutes(audio: Audio) -> float:
    """Find the longest an upload can be, to reserve money for it.

    Reads the file's headers: call it from a worker thread.

    Args:
        audio: Upload to measure.

    Returns:
        Its length in minutes, or an upper bound from its size when the headers don't give one
        that covers the whole file.

    Raises:
        OSError: The input cannot be read.
    """
    if isinstance(audio.content, bytes):
        size = len(audio.content)
    else:
        size = audio.content.seek(0, io.SEEK_END)
        audio.content.seek(0)
    try:
        seconds = audio.seconds()
        if audio.length_is_exact() and _headers_cover_file(audio, seconds, size):
            return seconds / 60
    except UnreadableAudio:
        pass
    return size / MIN_BYTES_PER_SECOND / 60


def billed_minutes(response: Any) -> float | None:
    """Read how many minutes a provider says it transcribed.

    Only the provider's own figure counts. The length HailIQ shows can come from the last spoken
    word, which leaves out silence that is billed too.

    Args:
        response: The provider's reply, before clean().

    Returns:
        Minutes, or None when the provider didn't say.
    """
    return (_duration(_as_dict(response), None) or 0.0) / 60 or None


def refusal(entry: ModelEntry, audio: Audio) -> tuple[str, str] | None:
    """Say why a provider can't honor this upload's options, before anything is sent to it.

    Reads the file's length, which can take a moment on a large file: call it from a worker
    thread.

    Args:
        entry: Candidate model.
        audio: Upload and requested speech options.

    Returns:
        An error code and a message for the app, or None when the provider can take it.
    """
    # 0 is what other providers use by default, so it asks for nothing special.
    if entry.provider in NO_TEMPERATURE and audio.options.get("temperature"):
        return (
            "audio_options_unavailable",
            f"{entry.provider.capitalize()} transcription has no temperature setting.",
        )
    longest = LENGTH_LIMITS.get(entry.provider)
    limit = SPEAKER_LIMITS.get(entry.provider) if audio.diarize else None
    if longest is None and limit is None:
        return None
    try:
        seconds = audio.seconds()
        if not audio.length_is_exact():
            return None  # only an estimate, so let the provider judge the real length
    except (UnreadableAudio, OSError):
        seconds = None
    if longest is not None and seconds is not None and seconds > longest:
        return (
            "audio_too_long",
            f"HailIQ sends {entry.provider} recordings up to {longest / 60:.0f} minutes. "
            "Split the file or use another transcription alias.",
        )
    if limit is None:
        return None
    allowed = f"{entry.provider} only labels speakers on recordings up to {limit / 60:.0f} minutes"
    if seconds is None:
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

    def __init__(self, audio: Audio, mime_type: str | None, timeout_s: float):
        """Create a client for one transcription call.

        Args:
            audio: Upload to send, and whether the app asked for speaker labels.
            mime_type: Audio type to declare, or None to keep LiteLLM's guess.
            timeout_s: Seconds allowed for the call.
        """
        # A redirect would hand the key and the audio to whatever host it names.
        super().__init__(timeout=timeout_s, follow_redirects=False)
        self.audio = audio
        self.mime_type = mime_type
        self.reply: Any = None  # Gemini's own JSON, set by post(): LiteLLM drops parts of it

    def fix(self, body: dict[str, Any]) -> dict[str, Any]:
        """Build the corrected request body. Reads the whole upload, so run it in a thread.

        Args:
            body: LiteLLM's request. It is not changed: parts of it are constants that LiteLLM
                shares between requests.

        Returns:
            A copy with the real audio, not stored by Gemini, and without speaker labels unless
            asked for.

        Raises:
            OSError: The upload cannot be read.
        """
        # Gemini keeps each request and reply for later retrieval unless told not to.
        body = {**body, "store": False}
        content = self.audio.content
        if not isinstance(content, bytes):
            content.seek(0)
            content = content.read()
        # LiteLLM was given a placeholder instead of the audio (see _call_gemini).
        part = {**body["input"][0], "data": base64.b64encode(content).decode()}
        if self.mime_type:
            part["mime_type"] = self.mime_type
        body["input"] = [part]
        if not self.audio.diarize:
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
            # In a thread: encoding a large file would hold up every other request.
            body = kwargs.pop("json")
            kwargs["content"] = await asyncio.to_thread(lambda: json.dumps(self.fix(body)).encode())
        response = await super().post(url, *args, **kwargs)
        with contextlib.suppress(ValueError):  # not JSON: LiteLLM reports the real problem
            self.reply = response.json()
        return response


def _texts(reply: Any) -> list[tuple[str, list[dict[str, Any]]]]:
    """List the transcript parts of Gemini's reply, each with its word annotations.

    Args:
        reply: Gemini's JSON.

    Returns:
        Pairs of text and annotations. Empty when the reply isn't in the expected shape.
    """
    try:
        return [
            (content["text"], [a for a in content.get("annotations", []) if a.get("text")])
            for step in reply.get("steps", [])
            for content in step.get("content", [])
            if isinstance(content.get("text"), str)
        ]
    except (TypeError, AttributeError):
        return []


def spoken_language(reply: Any) -> str | None:
    """Read the main language from Gemini's own reply, because LiteLLM leaves it out.

    Args:
        reply: Gemini's JSON.

    Returns:
        The language code most words are tagged with, or None if there isn't one.
    """
    found = Counter(
        word["language_code"]
        for _, words in _texts(reply)
        for word in words
        if isinstance(word.get("language_code"), str)
    )
    return found.most_common(1)[0][0] if found else None


def written_words(reply: Any) -> list[dict[str, Any]]:
    """Read Gemini's words as they are written in the transcript.

    Gemini lists bare words ("world") and says where each one is in the transcript, which has
    the punctuation and spacing ("world. "). Other providers' words include the punctuation.

    Args:
        reply: Gemini's JSON.

    Returns:
        Words with `word`, `start`, `end` and `speaker`, plus `written`: the word with whatever
        follows it in the transcript, so joining them gives the transcript back.
    """
    out = []
    for text, words in _texts(reply):
        raw = text.encode()  # positions count UTF-8 bytes, not characters
        starts = [w.get("start_index", 0) for w in words]
        if not all(isinstance(n, int) for n in starts) or starts != sorted(set(starts)):
            starts = []  # positions missing or out of order: use the bare words
        # Where to cut the transcript: the first word also takes what's before it, the last one
        # what's after it, and in between each gap is shared out by _opening().
        cuts = [0]
        for word, following in zip(words, starts[1:], strict=False):
            end = word.get("end_index")
            gap = raw[end:following].decode(errors="ignore") if isinstance(end, int) else ""
            cuts.append(following - len(_opening(gap).encode()))
        cuts.append(len(raw))
        for n, word in enumerate(words):
            written = word["text"] + " "
            if starts:
                written = raw[cuts[n] : cuts[n + 1]].decode(errors="ignore")
                if n + 1 == len(words):
                    written += " "  # LiteLLM joins transcript parts with a space
            out.append(
                {
                    "word": written.strip() or word["text"],
                    "start": _offset(word.get("start_offset")),
                    "end": _offset(word.get("end_offset")),
                    "speaker": word.get("speaker"),
                    "written": written,
                }
            )
    return out


def _opening(gap: str) -> str:
    """Find the punctuation between two words that belongs to the second one.

    Args:
        gap: Transcript text between the words, such as `. ¿`.

    Returns:
        The end of the gap that opens the next word (`¿`), or an empty string.
    """
    if any(c.isspace() for c in gap):
        return "" if gap[-1].isspace() else gap.split()[-1]
    # No space, as in Chinese: take only marks that open something. Ps and Pi are Unicode's
    # categories for opening brackets and opening quotes.
    start = len(gap)
    while start and (
        gap[start - 1] in "¿¡" or unicodedata.category(gap[start - 1]) in ("Ps", "Pi")
    ):
        start -= 1
    return gap[start:]


def _offset(value: Any) -> float | None:
    """Convert a time such as `1.500s` to seconds.

    Args:
        value: Gemini's offset.

    Returns:
        Seconds, or None when it isn't a time.
    """
    try:
        return float(value.removesuffix("s"))
    except (AttributeError, ValueError):
        return None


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
    client = GeminiClient(audio, GEMINI_AUDIO_TYPES.get(extension), timeout_s)
    # `prompt` and `temperature` never get here: Gemini has neither, so refusal() and the
    # catalog's capabilities turn those requests away.
    if audio.options.get("language") is not None:
        kwargs["language"] = audio.options["language"]
    # LiteLLM would encode the audio on the event loop, so it gets one byte and the client puts
    # the real audio in.
    kwargs["file"] = (audio.filename, b"-")
    try:
        response = await litellm.atranscription(
            **kwargs,
            response_format="verbose_json",
            timestamp_granularities=["word"],
            client=client,
        )
        # The OpenAI SDK expects a string, so there is always one.
        response["language"] = (
            spoken_language(client.reply) or audio.options.get("language") or "unknown"
        )
        response["words"] = written_words(client.reply)
        return response
    finally:
        await client.close()


async def _call_http(entry: ModelEntry, audio: Audio, caller: media.Caller) -> dict[str, Any]:
    """Transcribe with a provider HailIQ calls itself instead of through LiteLLM.

    Args:
        entry: Deepgram or Cloudflare model.
        audio: Upload and requested speech options.
        caller: Credentials, time limit and HTTP client.

    Returns:
        Transcript fields for clean().

    Raises:
        Exception: The provider refused or failed (see media.post).
        OSError: The upload cannot be read.
    """
    content = audio.content
    if not isinstance(content, bytes):
        content = await asyncio.to_thread(content.read)
    language = audio.options.get("language")
    if entry.provider == "cloudflare":
        return await listen.cloudflare(
            entry, content, language, audio.options.get("prompt"), caller
        )
    # Deepgram recognizes the format itself, so an unknown extension is fine.
    extension = audio.filename.rpartition(".")[2].lower()
    content_type = GEMINI_AUDIO_TYPES.get(extension, "application/octet-stream")
    return await listen.deepgram(entry, content, content_type, language, audio.diarize, caller)


async def call(entry: ModelEntry, audio: Audio, caller: media.Caller) -> Any:
    """Send an audio attempt with the options supported by its provider adapter.

    Args:
        entry: Capability-checked model.
        audio: Original upload and requested response options.
        caller: Credentials, time left for this attempt and HTTP client.

    Returns:
        Provider response to normalize.

    Raises:
        OSError: The audio file cannot be rewound for an attempt.
    """
    if not isinstance(audio.content, bytes):
        audio.content.seek(0)
    if entry.provider in ("cloudflare", "deepgram"):
        return await _call_http(entry, audio, caller)
    kwargs: dict[str, Any] = {
        "model": entry.model,
        "file": (audio.filename, audio.content),
        "api_key": caller.key,
        "timeout": caller.timeout_s,
        "max_retries": 0,
    }
    if entry.provider == "gemini":
        return await _call_gemini(kwargs, audio, caller.timeout_s)
    if entry.provider in OPENAI_COMPATIBLE:
        # LiteLLM's OpenAI adapter, pointed at this provider. It takes the model's own name.
        kwargs["model"] = "openai/" + entry.model.split("/", 1)[1]
        kwargs["api_base"] = OPENAI_COMPATIBLE[entry.provider]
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


def named_words(raw: Any, diarize: bool) -> list[dict[str, Any]]:
    """Convert Gemini's or Deepgram's words to HailIQ's timed word records.

    Args:
        raw: Words whose `speaker` is the provider's own label, such as `spk:0` or `0`.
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
            if written := _as_dict(item).get("written"):
                word["written"] = written  # for group_segments; clean() removes it
            out.append(word)
    return out


def group_segments(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group words by speaker changes, silence gaps and sentence boundaries.

    Args:
        words: Normalized timed words in transcript order. `written`, when present, is the word
            with the punctuation and spacing that follow it.

    Returns:
        Ordered transcription segments with timestamps.
    """
    segments: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    parts: list[str] = []

    def close() -> None:
        """Finalize the current segment and reset accumulators for the next one."""
        if current is not None and parts:
            segments.append({**current, "id": len(segments), "text": "".join(parts).strip()})

    for w in words:
        sentence_done = bool(parts) and parts[-1].rstrip().endswith(SENTENCE_ENDS)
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
        parts.append(w.get("written") or w["word"] + " ")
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
        words = named_words(data.get("words"), bool(audio and audio.diarize))
        duration = audio._seconds if audio is not None else None
        if duration is None:
            duration = _duration(data, response)
        if words:  # the file's length can be an estimate, but it can't end before the speech
            duration = max([duration or 0.0] + [w["end"] for w in words])
        return {
            "task": "transcribe",
            "language": data.get("language"),
            "duration": duration,
            "text": str(data.get("text") or "").strip(),
            "segments": group_segments(words),
            "words": [{k: v for k, v in w.items() if k != "written"} for w in words],
            "model": entry.model,
        }
    if entry.provider == "deepgram":
        words = named_words(data.get("words"), bool(audio and audio.diarize))
        segments = group_segments(words)
    else:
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
    if body["duration"] is None:
        body["duration"] = 0.0  # unknown; the OpenAI SDK requires a number. The log keeps NULL.
    wanted = audio.granularities or ("segment",)
    if "segment" in wanted:
        body["segments"] = data["segments"]
    if "word" in wanted:
        body["words"] = data["words"]
    return JSONResponse(body, headers=headers)
