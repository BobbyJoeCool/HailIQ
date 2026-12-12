"""Request models for the OpenAI-compatible endpoints."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# OpenAI chat parameters HailIQ passes through to the provider. Anything else is ignored.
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


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    messages: list[dict[str, Any]] = Field(min_length=1)
    stream: bool = False
    # HailIQ-specific. Fall back to the X-HailIQ-* headers, then the app's defaults.
    mode: Literal["free", "free-first", "paid"] | None = None
    privacy: Literal["open", "no-train"] | None = None

    def provider_params(self) -> dict[str, Any]:
        data = self.model_dump(exclude_none=True)
        return {k: data[k] for k in PASSTHROUGH_PARAMS if k in data}
