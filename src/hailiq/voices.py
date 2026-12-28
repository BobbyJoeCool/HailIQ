"""Designed voices: a clip of a voice made from a description, and speech in a clip's voice.

An app designs a voice once, keeps the clip, and sends it back with every line it wants spoken.
HailIQ keeps nothing: the texts and the audio are never logged or stored, and a provider that has
to store the clip first is told to delete it again as part of the same request.
"""

import logging
import re
from dataclasses import dataclass, field, replace

import anyio

from . import media, speech
from .catalog import ModelEntry

log = logging.getLogger(__name__)

MAX_DESCRIPTION = 1000
# Longest text each provider takes, in characters, by kind of request.
MAX_TEXTS = {"design": {"deepinfra": 4000}, "clone": {"deepinfra": 5000}}
FORMATS = {"deepinfra": ("mp3", "opus", "flac", "wav", "pcm")}
# Highest `exaggeration` and `cfg` each provider takes.
MAX_SETTING = {"deepinfra": 1.0}
# Seconds spent deleting a stored clip. It comes on top of the request's own time limit, because
# a request that ran out of time has to clean up too.
DELETE_TIMEOUT_S = 10.0
# A provider's voice ID becomes part of a URL, so it may only hold plain characters.
_VOICE_ID = re.compile(r"[A-Za-z0-9_-]{1,200}")


@dataclass(frozen=True)
class Design:
    """A voice to make up. Lives only for the request.

    Attributes:
        text: Text the clip reads out.
        description: What the voice sounds like, in plain words.
        format: Audio format, a key of speech.FORMATS.
    """

    text: str
    description: str
    format: str = "wav"


@dataclass(frozen=True)
class Clone:
    """A text to read in the voice of a clip. Lives only for the request.

    Attributes:
        text: Text to speak.
        reference: The clip, a WAV or MP3 file.
        exaggeration: How expressive the reading is, or None for the model's own default.
        cfg: How closely the reading keeps to the clip's pace, or None for the model's default.
        format: Audio format, a key of speech.FORMATS.
    """

    text: str
    reference: bytes = field(repr=False)
    exaggeration: float | None = None
    cfg: float | None = None
    format: str = "wav"


def audio_type(content: bytes) -> str | None:
    """Recognize a reference clip by its first bytes.

    Args:
        content: Uploaded file.

    Returns:
        `wav` or `mp3`, or None for anything else.
    """
    if content[:4] == b"RIFF" and content[8:12] == b"WAVE":
        return "wav"
    # An MP3 starts with a tag, or straight away with a frame, whose first 11 bits are all ones.
    # The next bits name the layer; 01 is layer 3 (AAC files have 00 there).
    if content[:3] == b"ID3":
        return "mp3"
    if len(content) > 1 and content[0] == 0xFF and content[1] & 0xE6 == 0xE2:
        return "mp3"
    return None


def refusal(entry: ModelEntry, item: Design | Clone) -> tuple[str, str] | None:
    """Say why a model can't do this as asked, before anything is sent to it.

    Args:
        entry: Candidate model.
        item: The voice to design, or the text to speak.

    Returns:
        An error code and a message for the app, or None when the model can take it.
    """
    longest = MAX_TEXTS[entry.kind][entry.provider]
    if len(item.text) > longest:
        return (
            "input_too_long",
            f"{entry.provider} reads up to {longest} characters at a time. Split the text.",
        )
    if item.format not in FORMATS[entry.provider]:
        return (
            "speech_options_unavailable",
            f"{entry.provider} can't return {item.format}. "
            f"Use one of: {', '.join(FORMATS[entry.provider])}.",
        )
    if isinstance(item, Clone):
        highest = MAX_SETTING[entry.provider]
        for name in ("exaggeration", "cfg"):
            if (getattr(item, name) or 0) > highest:
                return (
                    "speech_options_unavailable",
                    f"{entry.provider} takes {name} from 0 to {highest:g}.",
                )
    return None


def units(item: Design | Clone) -> float:
    """Measure a request in the unit these models are priced by.

    Args:
        item: The voice to design, or the text to speak.

    Returns:
        Millions of characters of text.
    """
    return len(item.text) / 1e6


async def call(entry: ModelEntry, item: Design | Clone, caller: media.Caller) -> speech.Spoken:
    """Have a model make the clip or read the text.

    Args:
        entry: Model that passed refusal().
        item: The voice to design, or the text to speak.
        caller: Credentials, time limit and HTTP client.

    Returns:
        The audio.

    Raises:
        Exception: The provider refused or failed (see media.post).
    """
    make = _design if isinstance(item, Design) else _clone
    spoken = await make(entry, item, caller)
    if item.format == "wav":
        return replace(spoken, content=speech.with_real_length(spoken.content))
    return spoken


async def _design(entry: ModelEntry, item: Design, caller: media.Caller) -> speech.Spoken:
    """Design a voice at DeepInfra, whose speech endpoint takes a description as the voice.

    Args:
        entry: Model to call.
        item: The voice to design.
        caller: Credentials, time limit and HTTP client.

    Returns:
        The clip.

    Raises:
        Exception: The provider refused or failed (see media.post).
    """
    body = {
        "model": entry.model.split("/", 1)[1],
        "input": item.text,
        "voice": item.description,
        "response_format": item.format,
    }
    url = "https://api.deepinfra.com/v1/openai/audio/speech"
    return speech.Spoken(speech.audio(entry, await media.post(entry, caller, url, json_body=body)))


async def _clone(entry: ModelEntry, item: Clone, caller: media.Caller) -> speech.Spoken:
    """Speak in a clip's voice at DeepInfra, which only clones voices it has stored.

    The clip is stored, used once and deleted, whatever happens in between.

    Args:
        entry: Model to call.
        item: The text to speak and the clip.
        caller: Credentials, time limit and HTTP client.

    Returns:
        The audio.

    Raises:
        Exception: The provider refused or failed (see media.post).
    """
    voices = "https://api.deepinfra.com/v1/voices"
    kind = audio_type(item.reference)
    stored = await media.post(
        entry,
        caller,
        f"{voices}/add",
        # The name is all the account's owner would see of a clip that couldn't be deleted.
        form={"name": "hailiq-temporary", "description": "Deleted after one request"},
        files={"files": (f"reference.{kind}", item.reference, f"audio/{kind}")},
    )
    voice_id = stored.json(entry).get("voice_id")
    if not isinstance(voice_id, str) or not _VOICE_ID.fullmatch(voice_id):
        raise media.unreadable(entry)
    try:
        body = {"text": item.text, "voice_id": voice_id, "response_format": item.format}
        settings = {"exaggeration": item.exaggeration, "cfg": item.cfg}
        body |= {name: value for name, value in settings.items() if value is not None}
        name = entry.model.split("/", 1)[1]
        reply = await media.post(
            entry, caller, f"https://api.deepinfra.com/v1/inference/{name}", json_body=body
        )
    finally:
        # Shielded: a request that timed out or was given up on is cancelled, and that would
        # stop the clean-up as well.
        with anyio.CancelScope(shield=True):
            limited = replace(caller, timeout_s=DELETE_TIMEOUT_S)
            if not await media.delete(limited, f"{voices}/{voice_id}"):
                log.error(
                    "A reference clip was left at %s: delete voice %s there",
                    entry.provider,
                    voice_id,
                )
    if reply.content_type == "application/json":  # audio as base64 inside JSON
        return speech.Spoken(media.decode(reply.json(entry).get("audio"), entry))
    return speech.Spoken(speech.audio(entry, reply))
