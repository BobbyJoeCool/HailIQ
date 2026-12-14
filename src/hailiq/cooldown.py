"""In-memory cooldowns: skip a model (or a whole provider) for a while after it fails.

A restart clears them, which is fine: the worst case is one wasted attempt per model.
"""

import time
from collections.abc import Callable


class Cooldowns:
    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._until: dict[str, float] = {}

    def block(self, key: str, seconds: float) -> None:
        if seconds > 0:
            self._until[key] = self._clock() + seconds

    def blocked(self, key: str) -> bool:
        until = self._until.get(key)
        if until is None:
            return False
        if self._clock() >= until:
            del self._until[key]
            return False
        return True

    def clear(self, key: str) -> None:
        self._until.pop(key, None)

    def active(self) -> dict[str, float]:
        """Keys still cooling down, with seconds remaining."""
        now = self._clock()
        return {k: round(u - now) for k, u in self._until.items() if u > now}


def model_key(model: str) -> str:
    return f"model:{model}"


def provider_key(provider: str) -> str:
    return f"provider:{provider}"
