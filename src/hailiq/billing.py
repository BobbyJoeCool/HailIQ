"""Resolve the exact credential a route may use under its catalog billing policy.

Also reports free profiles whose zero-overage approval is missing, incomplete or about to
expire, so the alert job, the startup log and the dashboard can warn before free routes stop.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from .catalog import VOICE_PROVIDERS, Catalog, ModelEntry
from .config import Settings

# Warn this many days before an approval expires: enough time to re-check the provider's
# console on a weekly alert, well inside the 30-day approval lifetime.
VERIFICATION_WARN_DAYS = 7


@dataclass(frozen=True)
class VerificationIssue:
    """Describe one free credential profile whose routes are, or soon will be, skipped.

    Attributes:
        profile: Catalog credential profile name, e.g. ``groq_free``.
        state: ``missing`` (no approval for the current key), ``incomplete`` (approval doesn't
            cover every free model of the profile), ``expired`` or ``expiring``.
        expires_at: When the approval expires or expired, if there is one.
    """

    profile: str
    state: str
    expires_at: datetime | None = None

    def message(self) -> str:
        """Phrase the issue as one line for an alert, a log or the dashboard.

        Returns:
            A sentence naming the profile, what is wrong and the command that fixes it.
        """
        fix = (
            "tick Free on its card on the Provider keys page, or run "
            f"hailiq-check-models --confirm-zero-overage {self.profile}"
        )
        when = self.expires_at.strftime("%Y-%m-%d") if self.expires_at else ""
        if self.state == "expiring":
            return f"{self.profile}: free-route approval expires {when}; {fix}."
        if self.state == "expired":
            return (
                f"{self.profile}: free-route approval expired {when}, "
                f"its free models are skipped; {fix}."
            )
        if self.state == "incomplete":
            return (
                f"{self.profile}: approval doesn't cover every free model it serves "
                f"(those are skipped); {fix}."
            )
        return f"{self.profile}: free models are skipped until approved; {fix}."


def verification_issues(
    catalog: Catalog,
    settings: Settings,
    *,
    now: datetime | None = None,
    warn_days: int = VERIFICATION_WARN_DAYS,
) -> list[VerificationIssue]:
    """List free profiles whose zero-overage approval is missing, incomplete or expiring.

    Only profiles that need an approval, serve at least one free catalog entry, and have a key
    in their slot are checked: a profile without a key is already skipped as ``no_key`` and
    shows as "not set" on the keys page.

    Args:
        catalog: Active catalog with credential profiles and aliases.
        settings: Settings with the provider key store attached.
        now: Current time, for tests; defaults to the current UTC time.
        warn_days: Report an approval as expiring when it ends within this many days.

    Returns:
        One issue per affected profile, in catalog order. Empty when no key store is attached.
    """
    store = settings.keystore
    if store is None:
        return []
    now = now or datetime.now(UTC)
    # Collect each profile's free models, so an approval can be checked for full coverage.
    free_models: dict[str, set[str]] = {}
    # Walk every alias (not the de-duplicated model list): the same model ID can appear
    # under different tiers or profiles in different aliases.
    for entries in catalog.all_aliases().values():
        for entry in entries:
            if entry.tier == "free" and entry.credential:
                free_models.setdefault(entry.credential, set()).add(entry.model)
    issues = []
    for name, profile in catalog.credentials.items():
        models = free_models.get(name)
        if not profile.require_hard_zero_overage or not models:
            continue
        if not settings.key_for(profile.secret_ref):
            continue
        proof = store.free_verification(profile.secret_ref, name)
        if proof is None:
            issues.append(VerificationIssue(name, "missing"))
            continue
        expires = datetime.fromisoformat(proof["expires_at"])
        if expires <= now:
            issues.append(VerificationIssue(name, "expired", expires))
        elif not models <= set(proof["models"]):
            issues.append(VerificationIssue(name, "incomplete", expires))
        elif expires - now <= timedelta(days=warn_days):
            issues.append(VerificationIssue(name, "expiring", expires))
    return issues


def key_slot(entry: ModelEntry, catalog: Catalog) -> str:
    """Name the key slot a model's calls use.

    Args:
        entry: Catalog model.
        catalog: Catalog declaring the entry's credential profile.

    Returns:
        The profile's slot, or the provider's main slot without a profile.
    """
    profile = catalog.credentials.get(entry.credential) if entry.credential else None
    return profile.secret_ref if profile else entry.provider


def voices_route(provider: str) -> str:
    """Name a provider's ready-made voices in a Free confirmation.

    They aren't in models.yaml, so they get one line of their own. A confirmation from before
    HailIQ listed voices doesn't have it, and so doesn't cover them.

    Args:
        provider: Provider identifier.

    Returns:
        The line, which can't be a real model ID.
    """
    return f"{provider}/*"


def free_routes(slot: str, catalog: Catalog) -> dict[str, list[str]]:
    """List the free models a confirmation for one key has to cover.

    Args:
        slot: Key slot being confirmed as free.
        catalog: Active catalog.

    Returns:
        Exact free model IDs by credential profile, and voices_route() for a provider with
        ready-made voices. Empty when nothing free can use the key.
    """
    routes: dict[str, set[str]] = {}
    for entries in catalog.all_aliases().values():
        for entry in entries:
            if entry.tier != "free" or not entry.credential:
                continue
            profile = catalog.credentials[entry.credential]
            if profile.secret_ref == slot and profile.require_hard_zero_overage:
                routes.setdefault(entry.credential, set()).add(entry.model)
    for name, profile in catalog.credentials.items():
        listed = profile.provider in VOICE_PROVIDERS and profile.require_hard_zero_overage
        if listed and profile.secret_ref == slot:
            routes.setdefault(name, set()).add(voices_route(profile.provider))
    return {name: sorted(models) for name, models in routes.items()}


def route_key(entry: ModelEntry, settings: Settings, catalog: Catalog) -> tuple[str | None, str]:
    """Resolve a route's credential and enforce its free billing eligibility.

    Args:
        entry: Candidate model and its billing tier.
        settings: Active provider key store.
        catalog: Catalog declaring the entry's credential profile.

    Returns:
        The key and an empty outcome, or None and a safe skip outcome.
    """
    profile = catalog.credentials.get(entry.credential) if entry.credential else None
    if entry.credential and (profile is None or profile.provider != entry.provider):
        return None, "billing_unverified"
    ref = profile.secret_ref if profile else entry.provider
    key = settings.key_for(ref)
    if not key:
        return None, "no_key"
    if entry.tier == "free":
        if not profile or not profile.require_hard_zero_overage or settings.keystore is None:
            return None, "billing_unverified"
        # Only this exact model, on this exact key, for as long as the confirmation lasts. The
        # provider's ready-made voices are confirmed together, under a name of their own.
        approved = entry.approved_as or entry.model
        verified = settings.keystore.verified_free_key(ref, entry.credential, approved)
        if verified != key:
            return None, "billing_unverified"
    elif settings.keystore is not None and settings.keystore.is_free(ref):
        return None, "key_is_free"  # the operator said this key must never be charged
    return key, ""
