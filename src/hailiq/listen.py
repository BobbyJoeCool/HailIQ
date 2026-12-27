"""Transcription providers called over plain HTTP: Deepgram and Cloudflare.

Both return their answer in the shape transcribe.clean() reads: `text`, `language`, `duration`,
`words` and, from Cloudflare, `segments`.
"""

import asyncio
import base64
import json
from typing import Any

from . import media
from .catalog import ModelEntry


def _items(value: Any) -> list[dict[str, Any]]:
    """Keep the objects of a provider's list.

    Args:
        value: What should be a list of objects.

    Returns:
        Its objects, or an empty list when it is something else.
    """
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _object(value: Any) -> dict[str, Any]:
    """Read a provider's object, tolerating a missing one.

    Args:
        value: What should be an object.

    Returns:
        The object, or an empty one.
    """
    return value if isinstance(value, dict) else {}


async def deepgram(
    entry: ModelEntry,
    content: bytes,
    content_type: str,
    language: str | None,
    diarize: bool,
    caller: media.Caller,
) -> dict[str, Any]:
    """Transcribe with Deepgram, always with word timestamps.

    Args:
        entry: Model to call.
        content: Audio file.
        content_type: Its media type.
        language: Spoken language, or None to have Deepgram detect it.
        diarize: Whether to label speakers.
        caller: Credentials, time limit and HTTP client.

    Returns:
        Transcript fields for transcribe.clean(). Words carry `speaker` when labels came back.

    Raises:
        Exception: The provider refused or failed (see media.post).
    """
    # mip_opt_out keeps the audio out of Deepgram's model improvement program.
    params = {
        "model": entry.model.split("/", 1)[1],
        "smart_format": "true",
        "punctuate": "true",
        "mip_opt_out": "true",
        **({"language": language} if language else {"detect_language": "true"}),
        **({"diarize_model": "latest"} if diarize else {}),
    }
    reply = await media.post(
        entry,
        caller,
        "https://api.deepgram.com/v1/listen",
        headers={"Authorization": f"Token {caller.key}", "Content-Type": content_type},
        params=params,
        content=content,
    )
    data = reply.json(entry)
    channel = next(iter(_items(_object(data.get("results")).get("channels"))), None)
    if channel is None:
        raise media.unreadable(entry)
    best = next(iter(_items(channel.get("alternatives"))), {})
    words = [
        {
            "word": w.get("punctuated_word") or w.get("word"),
            "start": w.get("start"),
            "end": w.get("end"),
            # As text, because speaker 0 would otherwise look like no speaker.
            "speaker": str(w["speaker"]) if isinstance(w.get("speaker"), int) else None,
        }
        for w in _items(best.get("words"))
    ]
    return {
        "text": best.get("transcript"),
        # The OpenAI SDK expects a string, so there is always one.
        "language": channel.get("detected_language") or language or "unknown",
        "duration": _object(data.get("metadata")).get("duration"),
        "words": words,
    }


async def cloudflare(
    entry: ModelEntry,
    content: bytes,
    language: str | None,
    prompt: str | None,
    caller: media.Caller,
) -> dict[str, Any]:
    """Transcribe with a Whisper model on Cloudflare Workers AI.

    Args:
        entry: Model to call.
        content: Audio file.
        language: Spoken language, or None to have it detected.
        prompt: Words that help with names and spelling.
        caller: Credentials, time limit and HTTP client.

    Returns:
        Transcript fields for transcribe.clean().

    Raises:
        Exception: The provider refused or failed (see media.post).
    """

    def body() -> bytes:
        """Write the request, with the audio as base64 inside JSON.

        Returns:
            The JSON body.
        """
        fields = {"audio": base64.b64encode(content).decode(), "task": "transcribe"}
        if language:
            fields["language"] = language
        if prompt:
            fields["initial_prompt"] = prompt
        return json.dumps(fields).encode()

    reply = await media.post(
        entry,
        caller,
        media.cloudflare_url(caller, entry.model.split("/", 1)[1]),
        headers={"Authorization": f"Bearer {caller.key}", "Content-Type": "application/json"},
        # In a thread: encoding a large file would hold up every other request.
        content=await asyncio.to_thread(body),
    )
    result = reply.json(entry).get("result")
    if not isinstance(result, dict) or not isinstance(result.get("text"), str):
        raise media.unreadable(entry)
    info = _object(result.get("transcription_info"))
    segments = _items(result.get("segments"))
    return {
        "text": result["text"],
        "language": info.get("language") or language or "unknown",
        "duration": info.get("duration"),
        "segments": segments,
        "words": [w for s in segments for w in _items(s.get("words"))],
    }
