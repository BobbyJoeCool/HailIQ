"""Text to speech: one OpenAI-shaped request, sent the way each provider wants it.

Apps name a voice from models.yaml (`voices:`), and each model maps that name to its provider's
own voice, so a fallback answers with that provider's version of the same voice. The text and the
audio are never logged or stored.
"""

import io
import math
import struct
import unicodedata
import wave
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from xml.sax.saxutils import escape, quoteattr

from . import media
from .catalog import ModelEntry

MAX_TEXT = 4096  # OpenAI's limit for one request
FORMATS = {
    "mp3": "audio/mpeg",
    "opus": "audio/ogg",  # Opus sound in an Ogg file, as OpenAI sends it
    "aac": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "audio/pcm",  # bare samples: 24 kHz, 16-bit, mono
}

# Providers that don't know a WAV's length yet write 0x7FFF0000 or 0xFFFFFFFF. A real length
# can't be this big (2 GB), because media.py refuses replies far smaller than that.
_WAV_PLACEHOLDER = 0x7FFF0000


@dataclass(frozen=True)
class Speech:
    """What the app asked to have read out. Lives only for the request.

    Attributes:
        text: Text to speak.
        voice: Voice name from models.yaml.
        format: Audio format, a key of FORMATS.
        speed: Speaking rate, where 1 is normal.
        style: Speaking style, for a voice whose provider lists it.
    """

    text: str
    voice: str
    format: str = "mp3"
    speed: float = 1.0
    style: str | None = None


@dataclass(frozen=True)
class Spoken:
    """A provider's audio.

    Attributes:
        content: Audio bytes in the requested format.
        characters: Characters the provider says it billed, when it says so.
    """

    content: bytes
    characters: int | None = None


@dataclass(frozen=True)
class Adapter:
    """How to call one provider, and what it can take.

    Attributes:
        send: Makes the call, given the model, request, provider voice name and credentials.
        formats: Audio formats it returns.
        max_text: Longest text, in characters.
        speeds: Slowest and fastest speaking rate, or None when it has no such setting.
    """

    send: Callable[[ModelEntry, Speech, str, media.Caller], Awaitable[Spoken]]
    formats: tuple[str, ...]
    max_text: int = MAX_TEXT
    speeds: tuple[float, float] | None = None


def _name(entry: ModelEntry) -> str:
    """Take the provider's own model name out of a catalog ID.

    Args:
        entry: Catalog model.

    Returns:
        The name without HailIQ's provider prefix.
    """
    return entry.model.split("/", 1)[1]


async def _openai_style(
    entry: ModelEntry, speech: Speech, voice: str, caller: media.Caller
) -> Spoken:
    """Call Venice or DeepInfra, whose speech endpoints follow OpenAI's.

    Args:
        entry: Model to call.
        speech: Text and audio options.
        voice: The provider's voice name.
        caller: Credentials, time limit and HTTP client.

    Returns:
        The audio.

    Raises:
        Exception: The provider refused or failed (see media.post).
    """
    url = {
        "venice": "https://api.venice.ai/api/v1/audio/speech",
        "deepinfra": "https://api.deepinfra.com/v1/openai/audio/speech",
    }[entry.provider]
    body = {
        "model": _name(entry),
        "input": speech.text,
        "voice": voice,
        "response_format": speech.format,
        "speed": speech.speed,
    }
    return Spoken(audio(entry, await media.post(entry, caller, url, json_body=body)))


# Deepgram's encoding options for each format. MP3 and AAC have a fixed sample rate.
_DEEPGRAM_FORMATS = {
    "mp3": {"encoding": "mp3"},
    "opus": {"encoding": "opus", "container": "ogg"},
    "aac": {"encoding": "aac"},
    "flac": {"encoding": "flac"},
    "wav": {"encoding": "linear16", "container": "wav", "sample_rate": 24000},
    "pcm": {"encoding": "linear16", "container": "none", "sample_rate": 24000},
}


async def _deepgram(entry: ModelEntry, speech: Speech, voice: str, caller: media.Caller) -> Spoken:
    """Call Deepgram, where the model name includes the voice (`aura-2` + `thalia-en`).

    Args:
        entry: Model to call.
        speech: Text and audio options.
        voice: Deepgram's voice and language, such as `thalia-en`.
        caller: Credentials, time limit and HTTP client.

    Returns:
        The audio.

    Raises:
        Exception: The provider refused or failed (see media.post).
    """
    options = {name: str(value) for name, value in _DEEPGRAM_FORMATS[speech.format].items()}
    # mip_opt_out keeps the text out of Deepgram's model improvement program.
    params = {"model": f"{_name(entry)}-{voice}", "mip_opt_out": "true", **options}
    reply = await media.post(
        entry,
        caller,
        "https://api.deepgram.com/v1/speak",
        headers={"Authorization": f"Token {caller.key}"},
        params=params,
        json_body={"text": speech.text},
    )
    return Spoken(audio(entry, reply))


async def _cloudflare(
    entry: ModelEntry, speech: Speech, voice: str, caller: media.Caller
) -> Spoken:
    """Call a Deepgram Aura model hosted by Cloudflare, which takes Deepgram's audio options.

    Args:
        entry: Model to call.
        speech: Text and audio options.
        voice: Speaker name, such as `thalia`.
        caller: Credentials, time limit and HTTP client.

    Returns:
        The audio.

    Raises:
        Exception: The provider refused or failed (see media.post).
    """
    body = {"text": speech.text, "speaker": voice, **_DEEPGRAM_FORMATS[speech.format]}
    url = media.cloudflare_url(caller, _name(entry))
    return Spoken(audio(entry, await media.post(entry, caller, url, json_body=body)))


_AZURE_FORMATS = {
    "mp3": "audio-24khz-96kbitrate-mono-mp3",
    "opus": "ogg-24khz-16bit-mono-opus",
    "wav": "riff-24khz-16bit-mono-pcm",
    "pcm": "raw-24khz-16bit-mono-pcm",
}


def _ssml(speech: Speech) -> str:
    """Write the part of Azure's markup that carries the text, its speed and its style.

    Args:
        speech: Text, speaking rate and style.

    Returns:
        The text with markup characters escaped, wrapped in a tag for a rate that isn't normal and
        one for a style.
    """
    # XML has no way to write control characters, so Azure would refuse the whole text.
    text = "".join(c for c in speech.text if c in "\t\n\r" or unicodedata.category(c) != "Cc")
    text = escape(text)
    if speech.speed != 1:
        text = f'<prosody rate="{speech.speed:g}">{text}</prosody>'
    if speech.style:
        text = f"<mstts:express-as style={quoteattr(speech.style)}>{text}</mstts:express-as>"
    return text


async def _azure(entry: ModelEntry, speech: Speech, voice: str, caller: media.Caller) -> Spoken:
    """Call Azure Speech in the key's region.

    Args:
        entry: Model to call. Azure chooses by voice, so the model name isn't sent.
        speech: Text and audio options.
        voice: Azure's voice name, such as `en-US-AvaNeural`.
        caller: Credentials (detail is the region), time limit and HTTP client.

    Returns:
        The audio.

    Raises:
        Exception: The provider refused or failed (see media.post).
    """
    locale = "-".join(voice.split("-")[:2])
    body = (
        '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
        f'xmlns:mstts="https://www.w3.org/2001/mstts" xml:lang="{locale}">'
        f'<voice name="{voice}">{_ssml(speech)}</voice></speak>'
    )
    reply = await media.post(
        entry,
        caller,
        f"https://{caller.detail}.tts.speech.microsoft.com/cognitiveservices/v1",
        headers={
            "Ocp-Apim-Subscription-Key": caller.key,
            "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": _AZURE_FORMATS[speech.format],
            "User-Agent": "HailIQ",  # Azure requires one
        },
        content=body.encode(),
    )
    return Spoken(audio(entry, reply))


_SPEECHIFY_FORMATS = {
    "mp3": "mp3_24000_128",
    "aac": "aac_24000",
    "wav": "wav_24000",
    "pcm": "pcm_24000",
}


async def _speechify(entry: ModelEntry, speech: Speech, voice: str, caller: media.Caller) -> Spoken:
    """Call Speechify, which returns the audio inside JSON.

    Args:
        entry: Model to call.
        speech: Text and audio options.
        voice: Speechify's voice ID.
        caller: Credentials, time limit and HTTP client.

    Returns:
        The audio and the characters billed.

    Raises:
        Exception: The provider refused or failed (see media.post).
    """
    text = speech.text
    if text.lstrip().startswith("<"):
        # Speechify would read this as markup. Escaped inside <speak>, it is spoken as written.
        text = f"<speak>{escape(text)}</speak>"
    body = {
        "input": text,
        "voice_id": voice,
        "model": _name(entry),
        "output_format": _SPEECHIFY_FORMATS[speech.format],
    }
    url = "https://api.speechify.ai/v1/audio/speech"
    data = (await media.post(entry, caller, url, json_body=body)).json(entry)
    billed = data.get("billable_characters_count")
    return Spoken(
        media.decode(data.get("audio_data"), entry),
        billed if type(billed) is int and billed >= 0 else None,
    )


_ELEVENLABS_FORMATS = {
    "mp3": "mp3_44100_128",
    "opus": "opus_48000_64",
    "wav": "pcm_24000",  # HailIQ adds the header
    "pcm": "pcm_24000",
}


async def _elevenlabs(
    entry: ModelEntry, speech: Speech, voice: str, caller: media.Caller
) -> Spoken:
    """Call ElevenLabs, which bills the plan's monthly credits (credits.py checks them first).

    Args:
        entry: Model to call.
        speech: Text and audio options.
        voice: ElevenLabs' voice ID.
        caller: Credentials, time limit and HTTP client.

    Returns:
        The audio.

    Raises:
        Exception: The provider refused or failed (see media.post).
    """
    reply = await media.post(
        entry,
        caller,
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice}",
        headers={"xi-api-key": caller.key},
        params={"output_format": _ELEVENLABS_FORMATS[speech.format]},
        json_body={"text": speech.text, "model_id": _name(entry)},
    )
    content = audio(entry, reply)
    return Spoken(_wav(content, 24000) if speech.format == "wav" else content)


def _wav(samples: bytes, rate: int) -> bytes:
    """Put bare samples in a WAV file.

    Args:
        samples: 16-bit mono samples.
        rate: Samples per second.

    Returns:
        The WAV file.
    """
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(samples)
    return out.getvalue()


def audio(entry: ModelEntry, reply: media.Reply) -> bytes:
    """Take the audio from a reply that should be nothing but audio.

    Args:
        entry: Model that answered.
        reply: The provider's answer.

    Returns:
        Audio bytes.

    Raises:
        litellm.APIError: The provider sent text instead, such as an error with status 200.
    """
    if reply.content_type == "application/json" or reply.content_type.startswith("text/"):
        raise media.unreadable(entry)
    return reply.content


ADAPTERS = {
    "venice": Adapter(_openai_style, tuple(FORMATS), speeds=(0.25, 4.0)),
    "deepinfra": Adapter(_openai_style, ("mp3", "opus", "flac", "wav", "pcm"), speeds=(0.25, 4.0)),
    # Deepgram's own limit; Cloudflare hosts the same models.
    "deepgram": Adapter(_deepgram, tuple(_DEEPGRAM_FORMATS), max_text=2000),
    "cloudflare": Adapter(_cloudflare, tuple(_DEEPGRAM_FORMATS), max_text=2000),
    # Azure cuts audio off at 10 minutes without saying so. This much text stays under that even
    # in Chinese or Japanese, which take the longest to read out per character.
    "azure": Adapter(_azure, tuple(_AZURE_FORMATS), max_text=2000, speeds=(0.75, 2.0)),
    "speechify": Adapter(_speechify, tuple(_SPEECHIFY_FORMATS), max_text=2000),
    # Only for voices from its own list (voicelist.py), not in models.yaml.
    "elevenlabs": Adapter(_elevenlabs, tuple(_ELEVENLABS_FORMATS)),
}


def refusal(entry: ModelEntry, speech: Speech) -> tuple[str, str] | None:
    """Say why a model can't read this text as asked, before anything is sent to it.

    Args:
        entry: Candidate model.
        speech: Text and audio options.

    Returns:
        An error code and a message for the app, or None when the model can take it.
    """
    adapter = ADAPTERS[entry.provider]
    voices = dict(entry.voices)
    if speech.voice not in voices:
        return (
            "voice_not_found",
            f"There is no voice '{speech.voice}' here. Use one of: {', '.join(voices)}.",
        )
    if speech.format not in adapter.formats:
        return (
            "speech_options_unavailable",
            f"{entry.provider} can't return {speech.format}. "
            f"Use one of: {', '.join(adapter.formats)}.",
        )
    if len(speech.text) > adapter.max_text:
        return (
            "input_too_long",
            f"{entry.provider} reads up to {adapter.max_text} characters at a time. "
            "Split the text.",
        )
    if speech.speed != 1:
        if adapter.speeds is None:
            return "speech_options_unavailable", f"{entry.provider} has no speed setting."
        slowest, fastest = adapter.speeds
        if not slowest <= speech.speed <= fastest:
            return (
                "speech_options_unavailable",
                f"{entry.provider} takes a speed from {slowest:g} to {fastest:g}.",
            )
    return None


def characters(entry: ModelEntry, speech: Speech) -> int:
    """Count the characters a provider bills for a request.

    Args:
        entry: Model that will read the text.
        speech: Text and audio options.

    Returns:
        Billed characters.
    """
    if entry.provider != "azure":
        return len(speech.text)
    # Azure also bills the markup, and counts each Chinese, Japanese or Korean character as two.
    markup = _ssml(speech)
    return len(markup) + sum(unicodedata.east_asian_width(c) in "WF" for c in markup)


def credits_needed(entry: ModelEntry, speech: Speech) -> int:
    """Count the monthly credits a request uses at a provider that has them.

    Args:
        entry: Model that will read the text.
        speech: Text and audio options.

    Returns:
        Credits, rounded up.
    """
    return math.ceil(len(speech.text) * entry.credits_per_character)


def units(entry: ModelEntry, speech: Speech, spoken: Spoken | None = None) -> float:
    """Measure a request in the unit speech is priced by.

    Args:
        entry: Model that reads the text.
        speech: Text and audio options.
        spoken: The provider's answer, once there is one.

    Returns:
        Millions of characters.
    """
    billed = spoken.characters if spoken and spoken.characters is not None else None
    return (characters(entry, speech) if billed is None else billed) / 1e6


def with_real_length(content: bytes) -> bytes:
    """Replace the placeholder length in a WAV header with the real one.

    Some providers write the header before they know how long the speech will be, and leave a
    huge number there. Code that trusts the header then misreads the length.

    Args:
        content: Audio bytes.

    Returns:
        The same audio with its real lengths. The bytes are unchanged if this isn't a WAV file or
        its length isn't a placeholder: a file that was cut short must keep saying so.
    """
    if content[:4] != b"RIFF" or content[8:12] != b"WAVE":
        return content
    # After those 12 bytes comes a list of chunks: a 4-letter name, a size (little-endian, 32-bit),
    # then that many bytes. Others, such as the encoder's name, can come before the audio.
    at = 12
    while at + 8 <= len(content):
        size = struct.unpack_from("<I", content, at + 4)[0]
        if content[at : at + 4] == b"data":
            if size < _WAV_PLACEHOLDER:
                return content
            fixed = bytearray(content)
            # Both sizes count the bytes that follow them: the whole file's, then the audio's.
            struct.pack_into("<I", fixed, 4, len(content) - 8)
            struct.pack_into("<I", fixed, at + 4, len(content) - at - 8)
            return bytes(fixed)
        at += 8 + size + size % 2  # a chunk with an odd size has one byte of padding
    return content


async def call(entry: ModelEntry, speech: Speech, caller: media.Caller) -> Spoken:
    """Have a model read the text.

    Args:
        entry: Model that passed refusal().
        speech: Text and audio options.
        caller: Credentials, time limit and HTTP client.

    Returns:
        The audio.

    Raises:
        Exception: The provider refused or failed (see media.post).
    """
    voice = dict(entry.voices)[speech.voice]
    spoken = await ADAPTERS[entry.provider].send(entry, speech, voice, caller)
    if speech.format == "wav":
        return replace(spoken, content=with_real_length(spoken.content))
    return spoken
