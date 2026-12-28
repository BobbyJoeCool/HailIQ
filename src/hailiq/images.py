"""Image generation and editing: OpenAI-shaped requests, and one reply shape for every provider.

An app gets one image, as base64, whichever model answered. The prompt and the images are never
logged or stored.
"""

import base64
from dataclasses import dataclass, field

from . import media
from .catalog import ModelEntry

SIZES = (
    "256x256",
    "512x512",
    "1024x1024",
    "1536x1024",
    "1024x1536",
    "1792x1024",
    "1024x1792",
)
FORMATS = ("png", "jpeg", "webp")
# Longest prompt each provider takes, in characters. DeepInfra gives no limit.
MAX_PROMPTS = {"venice": 1500, "cloudflare": 2048}
MAX_PROMPT = 4000
# Venice's edit models take a shape instead of a size. 1792x1024 (7:4) isn't one of theirs.
EDIT_RATIOS = {
    "256x256": "1:1",
    "512x512": "1:1",
    "1024x1024": "1:1",
    "1536x1024": "3:2",
    "1024x1536": "2:3",
}

# Cloudflare's edit models take pictures with both sides under this many pixels.
CLOUDFLARE_MAX_SOURCE = 512


@dataclass(frozen=True)
class Image:
    """The picture an app asked for. Lives only for the request.

    Attributes:
        prompt: Description of the image.
        size: Width and height, one of SIZES.
        format: File format the app needs, or None for whatever the provider sends.
        moderation: OpenAI's setting: `auto`, or `low` for less filtering.
        source: The picture to edit, or None to make one from the prompt alone. An edit's size can
            be `auto`: the shape of the source.
    """

    prompt: str
    size: str = "1024x1024"
    format: str | None = None
    moderation: str = "auto"
    source: bytes | None = field(default=None, repr=False)

    def megapixels(self) -> float:
        """Measure the image against a 1024x1024 one.

        Returns:
            The number of 1024x1024 images with the same area.
        """
        width, height = self.size.split("x")
        return int(width) * int(height) / (1024 * 1024)


def refusal(entry: ModelEntry, image: Image) -> tuple[str, str] | None:
    """Say why a model can't make this image as asked, before anything is sent to it.

    Args:
        entry: Candidate model.
        image: Prompt and image options.

    Returns:
        An error code and a message for the app, or None when the model can take it.
    """
    longest = MAX_PROMPTS.get(entry.provider, MAX_PROMPT)
    if len(image.prompt) > longest:
        return "input_too_long", f"{entry.provider} takes prompts up to {longest} characters."
    if image.source is None:
        if entry.provider == "cloudflare" and image.size != "1024x1024":
            return "image_options_unavailable", "cloudflare only makes 1024x1024 images."
    elif entry.provider == "cloudflare":
        # Left to itself it makes a fixed shape, not the source's, so the app has to choose.
        if image.size == "auto":
            return "image_options_unavailable", "cloudflare needs a size to edit into."
        sides = dimensions(image.source)
        # Checked here, so an alias with another model behind it goes on to that one.
        if sides is None or max(sides) >= CLOUDFLARE_MAX_SOURCE:
            limit = f"{CLOUDFLARE_MAX_SOURCE}x{CLOUDFLARE_MAX_SOURCE}"
            return "image_options_unavailable", f"cloudflare only edits pictures under {limit}."
    elif image.size not in ("auto", *EDIT_RATIOS):
        return "image_options_unavailable", f"{entry.provider} can't edit into {image.size}."
    if entry.provider != "venice":
        if image.format:
            return "image_options_unavailable", f"{entry.provider} has no output_format setting."
        if image.moderation != "auto":
            return "image_options_unavailable", f"{entry.provider} has no moderation setting."
    return None


def units(entry: ModelEntry, image: Image) -> float:
    """Measure a request in the unit images are priced by.

    Args:
        entry: Model that makes the image.
        image: Prompt and image options.

    Returns:
        How many 1024x1024 images it costs as much as.
    """
    # Venice charges the same for every size. The others charge by area, and Cloudflare's
    # smallest charge is one 1024x1024 image, so count at least that.
    return 1.0 if entry.provider == "venice" else max(1.0, image.megapixels())


async def call(entry: ModelEntry, image: Image, caller: media.Caller) -> bytes:
    """Have a model make the image, and check that it is one.

    Args:
        entry: Model that passed refusal().
        image: Prompt and image options.
        caller: Credentials, time limit and HTTP client.

    Returns:
        The image file, in one of FORMATS.

    Raises:
        litellm.APIError: The provider sent something that isn't an image.
        Exception: The provider refused or failed (see media.post).
    """
    content = await _fetch(entry, image, caller)
    if file_format(content) is None:
        raise media.unreadable(entry)
    return content


async def _fetch(entry: ModelEntry, image: Image, caller: media.Caller) -> bytes:
    """Send the request the way the provider wants it.

    Args:
        entry: Model that passed refusal().
        image: Prompt and image options.
        caller: Credentials, time limit and HTTP client.

    Returns:
        The file the provider sent, not checked yet.

    Raises:
        Exception: The provider refused or failed (see media.post).
    """
    name = entry.model.split("/", 1)[1]
    if image.source is not None and entry.provider == "cloudflare":
        width, height = image.size.split("x")
        # Its edit models take a form, with up to four pictures numbered from 0.
        reply = await media.post(
            entry,
            caller,
            media.cloudflare_url(caller, name),
            form={"prompt": image.prompt, "width": width, "height": height},
            files={
                "input_image_0": (
                    "image",
                    image.source,
                    f"image/{file_format(image.source)}",
                )
            },
        )
        return _cloudflare_image(entry, reply)
    if image.source is not None:  # Venice, the other provider in the edit section
        edit = {
            "model": name,
            "prompt": image.prompt,
            "image": base64.b64encode(image.source).decode(),
            "output_format": image.format or "png",
            # Venice's name for the filter that `moderation` sets when it makes a new image.
            "safe_mode": image.moderation != "low",
        }
        if image.size != "auto":
            edit["aspect_ratio"] = EDIT_RATIOS[image.size]
        url = "https://api.venice.ai/api/v1/image/edit"
        # The answer is the file itself, not JSON.
        return (await media.post(entry, caller, url, json_body=edit)).content
    if entry.provider == "cloudflare":
        url = media.cloudflare_url(caller, name)
        reply = await media.post(entry, caller, url, json_body={"prompt": image.prompt})
        return _cloudflare_image(entry, reply)

    body = {
        "model": name,
        "prompt": image.prompt,
        "size": image.size,
        "n": 1,
        "response_format": "b64_json",
    }
    if entry.provider == "venice":
        url = "https://api.venice.ai/api/v1/images/generations"
        body |= {"output_format": image.format or "png", "moderation": image.moderation}
    else:
        url = "https://api.deepinfra.com/v1/openai/images/generations"
    data = (await media.post(entry, caller, url, json_body=body)).json(entry).get("data")
    first = data[0] if isinstance(data, list) and data else None
    return media.decode(first.get("b64_json") if isinstance(first, dict) else None, entry)


def _cloudflare_image(entry: ModelEntry, reply: media.Reply) -> bytes:
    """Take the image out of either kind of answer Cloudflare's models give.

    Args:
        entry: Model that answered, for errors.
        reply: Its answer.

    Returns:
        The image file, not checked yet.

    Raises:
        litellm.APIError: There is no image in the answer.
    """
    if reply.content_type.startswith("image/"):  # some models send the file itself
        return reply.content
    result = reply.json(entry).get("result")
    return media.decode(result.get("image") if isinstance(result, dict) else None, entry)


def file_format(content: bytes) -> str | None:
    """Recognize an image file by its first bytes.

    Args:
        content: Image file.

    Returns:
        One of FORMATS, or None for anything else.
    """
    if content.startswith(b"\x89PNG"):
        return "png"
    if content.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return "webp"
    return None


def dimensions(content: bytes) -> tuple[int, int] | None:
    """Read an image's width and height from its header, without decoding it.

    Args:
        content: Image file.

    Returns:
        Width and height in pixels, or None when the header can't be read.
    """
    kind = file_format(content)
    if kind == "png" and content[12:16] == b"IHDR" and len(content) >= 24:
        return int.from_bytes(content[16:20], "big"), int.from_bytes(content[20:24], "big")
    if kind == "webp" and len(content) >= 30:
        # The first part's name says which of the three kinds of WebP this is.
        if content[12:16] == b"VP8X":  # stores each side minus one, in 3 bytes
            width, height = content[24:27], content[27:30]
            return int.from_bytes(width, "little") + 1, int.from_bytes(height, "little") + 1
        if content[12:16] == b"VP8L":  # each side minus one, in 14 bits after a marker byte
            bits = int.from_bytes(content[21:25], "little")
            return (bits & 0x3FFF) + 1, (bits >> 14 & 0x3FFF) + 1
        if content[12:16] == b"VP8 ":  # 14 bits each; the top two are a scaling hint
            width, height = content[26:28], content[28:30]
            return (
                int.from_bytes(width, "little") & 0x3FFF,
                int.from_bytes(height, "little") & 0x3FFF,
            )
    if kind == "jpeg":
        at = 2
        while at + 9 <= len(content) and content[at] == 0xFF:
            marker = content[at + 1]
            if marker == 0xFF:  # padding before a marker
                at += 1
                continue
            # C0 to CF start the picture and hold its size, except these three, which are tables.
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                height, width = content[at + 5 : at + 7], content[at + 7 : at + 9]
                return int.from_bytes(width, "big"), int.from_bytes(height, "big")
            at += 2 + int.from_bytes(content[at + 2 : at + 4], "big")
    return None


def reply(content: bytes, image: Image, entry: ModelEntry, created: int) -> dict:
    """Build the OpenAI-shaped answer.

    Args:
        content: Image file.
        image: Prompt and image options.
        entry: Model that answered.
        created: Unix time of the answer.

    Returns:
        The response body, with the format the file really has.
    """
    return {
        "created": created,
        "data": [{"b64_json": base64.b64encode(content).decode()}],
        "size": image.size,
        "output_format": file_format(content),
        "model": entry.model,
    }
