"""Request models for the OpenAI-compatible endpoints."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import images, speech, voices
from .config import PROVIDERS

# OpenAI chat parameters HailIQ passes through to the provider.
PASSTHROUGH_PARAMS = (
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "n",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "response_format",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning_effort",
    "user",
)

# Sampling options outside the OpenAI format that open models understand. Only providers known to
# take them get them (providers.complete); for any other they are left out, since they only tune
# the wording and a fallback must still be able to answer.
SAMPLER_PARAMS = ("min_p", "repetition_penalty")

# OpenAI parameters that change what comes back. HailIQ can't honour them across its
# providers, so it refuses them rather than quietly returning something different.
UNSUPPORTED_PARAMS = (
    "logprobs",
    "top_logprobs",
    "logit_bias",
    "modalities",
    "audio",
    "prediction",
    "store",
    "metadata",
    "service_tier",
    "web_search_options",
    "functions",
    "function_call",
)

ROLES = ("system", "developer", "user", "assistant", "tool")
TEXT_PARTS = ("text", "refusal")
MAX_N = 4


def _check_content(content: Any, where: str) -> None:
    """Validate the message content types the gateway can safely pass through.

    Args:
        content: String, null, or sequence of message content parts
        where: Path to the message content used in validation errors.

    Raises:
        ValueError: The content includes a missing or unsupported item.
    """
    if content is None or isinstance(content, str):
        return
    if not isinstance(content, list):
        raise ValueError(f"{where}.content must be a string or a list of parts")
    for i, part in enumerate(content):
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in TEXT_PARTS:
            continue
        if kind == "image_url":
            url = (part.get("image_url") or {}).get("url", "")
            # Remote URLs would make HailIQ (or a provider adapter) fetch them: only inline
            # images are accepted.
            if isinstance(url, str) and url.startswith("data:image/"):
                continue
            raise ValueError(f"{where}.content[{i}]: images must be inline data: URLs")
        raise ValueError(f"{where}.content[{i}]: part type {kind!r} is not supported")


class ChatCompletionRequest(BaseModel):
    """Model the OpenAI chat request fields and HailIQ-specific routing options."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1, max_length=100)
    messages: list[dict[str, Any]] = Field(min_length=1, max_length=2000)
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    n: int | None = Field(None, ge=1, le=MAX_N)
    max_tokens: int | None = Field(None, ge=1)
    max_completion_tokens: int | None = Field(None, ge=1)
    min_p: float | None = Field(None, ge=0, le=1)
    repetition_penalty: float | None = Field(None, gt=0, le=2)
    tools: list[dict[str, Any]] | None = Field(None, max_length=128)
    # HailIQ-specific. Fall back to the X-HailIQ-* headers, then the app's defaults.
    mode: Literal["free", "free-first", "paid"] | None = None
    privacy: Literal["open", "no-train"] | None = None
    # Send this request to this provider or to none, whatever else is behind the alias.
    only_provider: Literal[*PROVIDERS] | None = None

    @model_validator(mode="before")
    @classmethod
    def _no_unsupported(cls, data: Any) -> Any:
        """Reject Chat API fields that the gateway does not forward.

        Args:
            data: Raw request payload before model validation.

        Returns:
            Request data accepted for subsequent field validation.

        Raises:
            ValueError: The payload includes unsupported keys.
        """
        if isinstance(data, dict):
            for name in UNSUPPORTED_PARAMS:
                if data.get(name) not in (None, False):
                    raise ValueError(f"{name} is not supported by HailIQ")
        return data

    @field_validator("messages")
    @classmethod
    def _messages(cls, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Validate supported message roles and content.

        Args:
            messages: OpenAI conversation messages submitted by the caller.

        Returns:
            The validated message list.

        Raises:
            ValueError: A message violates the accepted chat schema.
        """
        for i, msg in enumerate(messages):
            if msg.get("role") not in ROLES:
                raise ValueError(f"messages[{i}].role must be one of {', '.join(ROLES)}")
            _check_content(msg.get("content"), f"messages[{i}]")
        return messages

    @field_validator("tools")
    @classmethod
    def _tools(cls, tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        """Validate function-tool declarations accepted by the gateway.

        Args:
            tools: Optional OpenAI tool definitions.

        Returns:
            The validated function tools, or None when absent.

        Raises:
            ValueError: Tool declarations are invalid or use unsupported kinds.
        """
        # Only plain function tools. Provider-hosted tools (search grounding, code execution)
        # can be billed outside the cap, so they are refused.
        for i, tool in enumerate(tools or []):
            function = tool.get("function")
            if (
                set(tool) != {"type", "function"}
                or tool.get("type") != "function"
                or not isinstance(function, dict)
                or not isinstance(function.get("name"), str)
                or not function["name"]
            ):
                raise ValueError(
                    f"tools[{i}] must be {{'type': 'function', 'function': {{'name': ...}}}}"
                )
        return tools

    @property
    def wants_usage(self) -> bool:
        """Check the request's stream usage preference.

        Returns:
            Whether to include the final usage-only chunk.
        """
        return bool((self.stream_options or {}).get("include_usage"))

    def provider_params(self) -> dict[str, Any]:
        """Pick the supported completion options for the LiteLLM call.

        Returns:
            Provider options with gateway and request framing fields removed.
        """
        data = self.model_dump(exclude_none=True)
        return {k: data[k] for k in (*PASSTHROUGH_PARAMS, *SAMPLER_PARAMS) if k in data}


class MediaRequest(BaseModel):
    """The fields every JSON request that isn't chat shares.

    Unknown fields are refused: silently ignoring an option would return something the app
    didn't ask for.
    """

    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1, max_length=100)
    # HailIQ-specific. Fall back to the X-HailIQ-* headers, then the app's defaults.
    mode: Literal["free", "free-first", "paid"] | None = None
    privacy: Literal["open", "no-train"] | None = None
    # Send this request to this provider or to none, whatever else is behind the alias.
    only_provider: Literal[*PROVIDERS] | None = None

    @model_validator(mode="before")
    @classmethod
    def _drop_nulls(cls, data: Any) -> Any:
        """Treat a null field as one that wasn't sent, as OpenAI does.

        Args:
            data: Raw request payload before model validation.

        Returns:
            The payload without null fields.
        """
        if isinstance(data, dict):
            return {name: value for name, value in data.items() if value is not None}
        return data


class _SpokenRequest(MediaRequest):
    """The text every request for spoken audio has."""

    input: str = Field(min_length=1, max_length=speech.MAX_TEXT)

    @field_validator("input")
    @classmethod
    def _something_to_say(cls, value: str) -> str:
        """Refuse text with nothing to read out, before a provider charges for it.

        Args:
            value: Text to speak.

        Returns:
            The text, unchanged.

        Raises:
            ValueError: The text is only spaces.
        """
        if not value.strip():
            raise ValueError("input has no text")
        return value


class SpeechRequest(_SpokenRequest):
    """Model the OpenAI speech request fields and HailIQ-specific routing options."""

    voice: str = Field(min_length=1, max_length=100)
    response_format: Literal[*speech.FORMATS] = "mp3"
    speed: float = Field(1.0, ge=0.25, le=4.0)
    stream_format: Literal["audio"] = "audio"
    # HailIQ-specific: a speaking style of a voice from GET /v1/audio/voices.
    style: str | None = Field(None, min_length=1, max_length=60)

    def item(self) -> speech.Speech:
        """Pick the fields a provider call needs.

        Returns:
            The text and audio options.
        """
        return speech.Speech(self.input, self.voice, self.response_format, self.speed, self.style)


class DesignRequest(_SpokenRequest):
    """Model a request for a clip of a voice made up from a description.

    WAV unless asked otherwise, because the clip is kept and copied from.
    """

    description: str = Field(min_length=1, max_length=voices.MAX_DESCRIPTION, pattern=r"\S")
    response_format: Literal[*speech.FORMATS] = "wav"

    def item(self) -> voices.Design:
        """Pick the fields a provider call needs.

        Returns:
            The text, the description and the audio format.
        """
        return voices.Design(self.input, self.description, self.response_format)


class CloneRequest(_SpokenRequest):
    """Model the text fields of a request to speak in the voice of an uploaded clip."""

    # Longer than OpenAI's limit for speech; voices.refusal() knows each provider's own.
    input: str = Field(min_length=1, max_length=max(voices.MAX_TEXTS["clone"].values()))
    # The widest range any model takes; voices.refusal() knows each provider's own.
    exaggeration: float | None = Field(None, ge=0, le=2)
    cfg: float | None = Field(None, ge=0, le=1)
    response_format: Literal[*speech.FORMATS] = "wav"

    def item(self, reference: bytes) -> voices.Clone:
        """Pick the fields a provider call needs.

        Args:
            reference: The uploaded clip.

        Returns:
            The text, the clip and the audio options.
        """
        return voices.Clone(
            self.input, reference, self.exaggeration, self.cfg, self.response_format
        )


class ImageRequest(MediaRequest):
    """Model the OpenAI image request fields and HailIQ-specific routing options.

    Fields with one allowed value are there because apps send that value explicitly.
    """

    prompt: str = Field(min_length=1, max_length=images.MAX_PROMPT)
    size: Literal["auto", *images.SIZES] = "auto"
    output_format: Literal[*images.FORMATS] | None = None
    moderation: Literal["auto", "low"] = "auto"
    n: Literal[1] = 1
    # A link would have to be stored somewhere, and HailIQ keeps no images.
    response_format: Literal["b64_json"] = "b64_json"
    quality: Literal["auto"] = "auto"
    background: Literal["auto"] = "auto"
    stream: Literal[False] = False
    user: str | None = None  # accepted and dropped: providers don't need to know who asked

    def item(self) -> images.Image:
        """Pick the fields a provider call needs.

        Returns:
            The prompt and image options.
        """
        size = "1024x1024" if self.size == "auto" else self.size
        return images.Image(self.prompt, size, self.output_format, self.moderation)
