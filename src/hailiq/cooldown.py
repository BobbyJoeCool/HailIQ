"""In-memory cooldowns: skip a model (or a whole provider) for a while after it fails.

A restart clears them, which is fine: the worst case is one wasted attempt per model.
"""

import time
from collections.abc import Callable


class Cooldowns:
    """Track temporary provider and per-model blocks against a monotonic clock."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        """Start with no active cooldowns.

        Args:
            clock: Monotonic clock returning seconds.
        """
        self._clock = clock
        self._until: dict[str, float] = {}

    def block(self, key: str, seconds: float) -> None:
        """Set an expiry for a positive cooldown duration.

        Args:
            key: Namespaced model or provider identifier
            seconds: Duration of the temporary block.
        """
        if seconds > 0:
            self._until[key] = self._clock() + seconds

    def blocked(self, key: str) -> bool:
        """Check for a current cooldown and remove expired entries.

        Args:
            key: Namespaced model or provider identifier.

        Returns:
            Whether the key is still cooling down.
        """
        until = self._until.get(key)
        if until is None:
            return False
        if self._clock() >= until:
            del self._until[key]
            return False
        return True

    def clear(self, key: str) -> None:
        """Remove a cooldown immediately.

        Args:
            key: Namespaced model or provider identifier.
        """
        self._until.pop(key, None)

    def clear_provider(self, slot: str) -> None:
        """Clear a key's cooldown, and its provider's model cooldowns, after the key changes.

        Args:
            slot: Key slot that changed, such as `openrouter` or `openrouter__paid`.
        """
        self.clear(provider_key(slot))
        prefix = model_key(f"{slot.partition('__')[0]}/")
        for key in tuple(self._until):
            if key.startswith(prefix):
                self.clear(key)

    def active(self) -> dict[str, float]:
        """List active cooldowns without including expired blocks.

        Returns:
            Remaining seconds by namespaced key.
        """
        now = self._clock()
        return {k: round(u - now) for k, u in self._until.items() if u > now}


def model_key(model: str) -> str:
    """Build the cooldown key for one model.

    Args:
        model: Provider-qualified model ID.

    Returns:
        A string in the model cooldown namespace.
    """
    return f"model:{model}"


def provider_key(slot: str) -> str:
    """Build the cooldown key for all models that use one provider key.

    A provider's free and paid keys cool down separately, so a bad paid key doesn't stop the
    free models.

    Args:
        slot: Key slot, such as `openrouter` or `openrouter__paid`.

    Returns:
        A string in the provider cooldown namespace.
    """
    return f"provider:{slot}"
