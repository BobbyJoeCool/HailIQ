"""Model catalog: aliases -> ordered model lists, with cost tier and data policy (models.yaml).

Chat aliases live under `aliases:`, transcription aliases under `transcription:`. The two never
mix: a chat alias can't be sent audio, and a transcription alias can't be sent messages."""

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import KEY_ONLY_PROVIDERS, PROVIDER_KEY_FIELDS

TIERS = ("free", "paid")
DATA_POLICIES = ("no-train", "may-train")
KINDS = ("chat", "transcription")
# Providers whose remaining monthly credits HailIQ can read (credits.py). A transcription model
# from one of these needs a credit plan under providers:, so every upload is checked first.
CREDIT_PROVIDERS = ("elevenlabs",)
AUDIO_CAPABILITIES = {
    "elevenlabs": frozenset({"diarization", "num_speakers"}),
    "gemini": frozenset({"diarization"}),
}
WHISPER_CAPABILITIES = frozenset({"prompt"})
PROFILE_NAME = re.compile(r"[a-z][a-z0-9_-]{0,63}")


@dataclass(frozen=True)
class CredentialProfile:
    """Bind a route to a provider, its secret slot and the required billing policy.

    Attributes:
        provider: Provider for which the credential is valid.
        secret_ref: Named secret slot in the private provider key store.
        require_hard_zero_overage: Whether the profile requires verification of a provider-enforced
            no-overage limit.
    """

    provider: str
    secret_ref: str
    require_hard_zero_overage: bool = False


@dataclass(frozen=True)
class CreditPlan:
    """Describe per-minute credit consumption and the reserve kept for future transcription use.

    Attributes:
        credits_per_minute: Credit rate used to estimate an upload cost.
        reserve_minutes: Audio minutes' worth of credits to leave available.
    """

    credits_per_minute: float  # what one minute of audio costs in the provider's credits
    reserve_minutes: float = 0.0  # always keep this much audio's worth of credits unspent


class CatalogError(ValueError):
    """Indicate a catalog shape, model or provider configuration error."""

    pass


@dataclass(frozen=True)
class ModelEntry:
    """Describe a provider model's billing tier, privacy policy and endpoint capabilities.

    Attributes:
        model: Provider-qualified model identifier used by LiteLLM.
        tier: Free or paid billing classification.
        data: Provider data policy used for request privacy filtering.
        tools: Whether tool calls are supported.
        kind: Endpoint served by this entry, either chat or transcription.
        credential: Named profile for billing eligibility and secret lookup.
        transcription_capabilities: Optional speech features this model can honor.
        price: Dollars per million input and output tokens, or None to use LiteLLM's prices.
    """

    model: str  # LiteLLM model name, e.g. groq/openai/gpt-oss-120b
    tier: str
    data: str
    tools: bool = False  # passed hailiq-check-models --tools; only these get requests with tools
    kind: str = "chat"  # chat | transcription: which section of models.yaml it is listed in

    credential: str | None = None
    transcription_capabilities: frozenset[str] = frozenset()
    price: tuple[float, float] | None = None

    @property
    def provider(self) -> str:
        """Extract the provider prefix from this model's LiteLLM ID.

        Returns:
            The provider identifier.
        """
        return self.model.split("/", 1)[0]


@dataclass(frozen=True)
class Catalog:
    """Store ordered chat and transcription aliases and gateway-wide operational limits.

    Attributes:
        aliases: Ordered chat fallback model entries by alias.
        transcription: Ordered audio fallback model entries by alias.
        credit_plans: Subscription credit settings by provider.
        cooldown_seconds: Time a failed model or provider stays blocked.
        request_timeout_seconds: Timeout for an individual chat provider call.
        monthly_paid_cap_usd: Maximum admitted paid spending per UTC month.
        total_timeout_seconds: Gateway deadline for chat attempts and streams.
        paid_max_output_tokens: Output ceiling used to bound paid reservations.
        transcription_timeout_seconds: Gateway deadline across transcription attempts.
        credentials: Named profiles available to catalog entries.
    """

    aliases: dict[str, tuple[ModelEntry, ...]]
    transcription: dict[str, tuple[ModelEntry, ...]] = field(default_factory=dict)
    credit_plans: dict[str, CreditPlan] = field(default_factory=dict)
    cooldown_seconds: float = 300.0
    request_timeout_seconds: float = 60.0
    monthly_paid_cap_usd: float = 10.0
    total_timeout_seconds: float = 120.0  # one deadline across every fallback attempt
    paid_max_output_tokens: int = 8192  # output limit sent with paid calls that set none
    # Audio takes longer than chat: one deadline per transcription request, all attempts.
    transcription_timeout_seconds: float = 300.0
    credentials: dict[str, CredentialProfile] = field(default_factory=dict)

    def section(self, kind: str) -> dict[str, tuple[ModelEntry, ...]]:
        """Select the alias mapping for an endpoint.

        Args:
            kind: Endpoint kind, either chat or transcription.

        Returns:
            The ordered model entries by alias.
        """
        return self.transcription if kind == "transcription" else self.aliases

    def all_aliases(self) -> dict[str, tuple[ModelEntry, ...]]:
        """Combine the disjoint alias mappings for chat and audio.

        Returns:
            Every configured alias and its ordered entries.
        """
        return {**self.aliases, **self.transcription}

    def models(self) -> list[ModelEntry]:
        """Collect distinct models in first-seen alias order.

        Returns:
            One entry per model ID, including transcription models.
        """
        seen: dict[str, ModelEntry] = {}
        for entries in self.all_aliases().values():
            for e in entries:
                seen.setdefault(e.model, e)
        return list(seen.values())


class _UniqueKeyLoader(yaml.SafeLoader):
    """safe_load, but a key given twice is an error instead of the last one silently winning."""


def _unique_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False):
    """Construct safe YAML mappings and reject duplicate keys.

    Args:
        loader: Safe loader decoding this document
        node: The YAML mapping node
        deep: Whether to construct child values immediately.

    Returns:
        The decoded mapping.

    Raises:
        CatalogError: A mapping defines the same key twice.
        yaml.YAMLError: YAML cannot construct the mapping.
    """
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise CatalogError(f"duplicate key {key!r} (line {key_node.start_mark.line + 1})")
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def load_yaml(text: str):
    """Decode YAML with duplicate-key checks and safe constructors.

    Args:
        text: YAML document contents.

    Returns:
        The decoded document.

    Raises:
        CatalogError: A key is repeated.
        yaml.YAMLError: The document cannot be parsed.
    """
    return yaml.load(text, Loader=_UniqueKeyLoader)  # noqa: S506 - a SafeLoader subclass


def load_catalog(path: Path) -> Catalog:
    """Read the model catalog and validate routing configuration.

    Args:
        path: Path to the model catalog.

    Returns:
        The catalog used by gateway and probe commands.

    Raises:
        CatalogError: The file is missing or violates catalog rules.
        OSError: The file cannot be read.
        yaml.YAMLError: The file is malformed YAML.
    """
    return read_catalog(path)[0]


def read_catalog(path: Path) -> tuple[Catalog, str]:
    """Read the model catalog, and identify the exact file contents it came from.

    Args:
        path: Path to the model catalog.

    Returns:
        The catalog, and the first 16 characters of the file's SHA-256 digest, which
        deploy/push-models.sh looks for in the log.

    Raises:
        CatalogError: The file is missing or violates catalog rules.
        OSError: The file cannot be read.
        UnicodeDecodeError: The file is not UTF-8 text.
        yaml.YAMLError: The file is malformed YAML.
    """
    if not path.exists():
        raise CatalogError(
            f"Model catalog not found: {path}. Copy config/models.example.yaml to "
            "config/models.yaml and edit it."
        )
    # Read once, so the digest always describes the catalog that was parsed, even if the file is
    # replaced meanwhile.
    raw = path.read_bytes()
    try:
        data = load_yaml(raw.decode()) or {}
    except CatalogError as exc:
        raise CatalogError(f"models.yaml: {exc}") from None
    if not isinstance(data, dict):
        raise CatalogError("models.yaml: expected a mapping at the top level")
    return parse_catalog(data), hashlib.sha256(raw).hexdigest()[:16]


def _number(data: dict, key: str, default: float, minimum: float = 0.0) -> float:
    """Validate a finite numeric setting against its configured minimum.

    Args:
        data: Mapping containing the setting
        key: Name of the numeric option
        default: Value used when the option is absent
        minimum: Inclusive minimum permitted value.

    Returns:
        The configured value or its default as a float.

    Raises:
        CatalogError: The value is not a number or falls below the minimum.
    """
    value = data.get(key, default)
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < minimum
    ):
        raise CatalogError(f"models.yaml: {key} must be a finite number >= {minimum}")
    return float(value)


def secret_provider(ref: str) -> str | None:
    """Resolve a legacy provider slot or a named slot in its namespace.

    Args:
        ref: Secret name used in the private key store.

    Returns:
        The owning provider, if the slot name is valid.
    """
    provider, sep, suffix = ref.partition("__")
    known = provider in PROVIDER_KEY_FIELDS or provider in KEY_ONLY_PROVIDERS
    if known and (not sep or PROFILE_NAME.fullmatch(suffix)):
        return provider
    return None


def _parse_credentials(raw: object) -> dict[str, CredentialProfile]:
    """Validate named credential profiles before parsing their model references.

    Args:
        raw: The credentials mapping from the catalog.

    Returns:
        Profiles by name.

    Raises:
        CatalogError: A profile or its secret reference is invalid.
    """
    if not isinstance(raw, dict):
        raise CatalogError("models.yaml: credentials must be a mapping")
    credentials = {}
    for name, item in raw.items():
        if not isinstance(name, str) or not PROFILE_NAME.fullmatch(name):
            raise CatalogError("models.yaml: invalid credential profile name")
        where = f"models.yaml: credential {name!r}"
        fields = {"provider", "secret_ref", "require_hard_zero_overage"}
        if not isinstance(item, dict) or set(item) - fields:
            raise CatalogError(f"{where}: invalid profile settings")
        provider, ref = item.get("provider"), item.get("secret_ref")
        required = item.get("require_hard_zero_overage", False)
        if not isinstance(ref, str) or secret_provider(ref) != provider or provider is None:
            raise CatalogError(f"{where}: secret_ref must belong to its provider")
        if provider in KEY_ONLY_PROVIDERS:
            raise CatalogError(f"{where}: HailIQ can't send requests to {provider} yet")
        if not isinstance(required, bool):
            raise CatalogError(f"{where}: require_hard_zero_overage must be true or false")
        credentials[name] = CredentialProfile(provider, ref, required)
    return credentials


def parse_catalog(data: dict) -> Catalog:
    """Validate the model catalog and construct its runtime configuration.

    Args:
        data: Parsed YAML mapping.

    Returns:
        Validated catalog for chat, transcription and provider credentials.

    Raises:
        CatalogError: The catalog violates a configuration rule.
    """
    credentials = _parse_credentials(data.get("credentials", {}))
    defaults: dict[str, str] = {}
    credit_plans: dict[str, CreditPlan] = {}
    providers = data.get("providers") or {}
    if not isinstance(providers, dict):
        raise CatalogError("models.yaml: providers must be a mapping")
    for provider, conf in providers.items():
        if provider not in PROVIDER_KEY_FIELDS:
            raise CatalogError(f"models.yaml: unknown provider {provider!r}")
        policy = conf.get("data") if isinstance(conf, dict) else None
        if policy not in DATA_POLICIES:
            raise CatalogError(
                f"models.yaml: provider {provider!r} data must be one of {DATA_POLICIES}"
            )
        defaults[provider] = policy
        extra = set(conf) - {"data", "credits_per_minute", "reserve_minutes"}
        if extra:
            raise CatalogError(f"models.yaml: provider {provider!r}: unknown {sorted(extra)}")
        if "credits_per_minute" in conf or "reserve_minutes" in conf:
            if provider not in CREDIT_PROVIDERS:
                raise CatalogError(
                    f"models.yaml: provider {provider!r}: HailIQ can't read its credits, so "
                    "credits_per_minute and reserve_minutes don't apply"
                )
            where = f"providers.{provider}"
            if "credits_per_minute" not in conf:
                raise CatalogError(f"models.yaml: {where} needs credits_per_minute")
            rate = _number(conf, "credits_per_minute", 0.0)
            if rate <= 0:
                raise CatalogError(f"models.yaml: {where}.credits_per_minute must be above 0")
            credit_plans[provider] = CreditPlan(rate, _number(conf, "reserve_minutes", 0.0))

    raw_aliases = data.get("aliases") or {}
    if not raw_aliases or not isinstance(raw_aliases, dict):
        raise CatalogError("models.yaml: no aliases defined")
    raw_transcription = data.get("transcription") or {}
    if not isinstance(raw_transcription, dict):
        raise CatalogError("models.yaml: transcription must be a mapping of aliases")
    seen: dict[str, ModelEntry] = {}
    aliases = _parse_section(raw_aliases, "chat", defaults, seen, credentials)
    transcription = _parse_section(raw_transcription, "transcription", defaults, seen, credentials)
    for name in aliases.keys() & transcription.keys():
        raise CatalogError(f"models.yaml: alias {name!r} is under both aliases: and transcription:")
    for entries in transcription.values():
        for e in entries:
            if e.provider in CREDIT_PROVIDERS and e.provider not in credit_plans:
                raise CatalogError(
                    f"models.yaml: {e.model} needs a credit plan (credits_per_minute, "
                    f"reserve_minutes) under providers.{e.provider}, so uploads are checked "
                    "against the month's credits"
                )

    return Catalog(
        aliases=aliases,
        transcription=transcription,
        credit_plans=credit_plans,
        credentials=credentials,
        cooldown_seconds=_number(data, "cooldown_seconds", 300.0),
        request_timeout_seconds=_number(data, "request_timeout_seconds", 60.0, minimum=1.0),
        monthly_paid_cap_usd=_number(data, "monthly_paid_cap_usd", 10.0),
        total_timeout_seconds=_number(data, "total_timeout_seconds", 120.0, minimum=1.0),
        paid_max_output_tokens=int(_number(data, "paid_max_output_tokens", 8192, minimum=1)),
        transcription_timeout_seconds=_number(
            data, "transcription_timeout_seconds", 300.0, minimum=1.0
        ),
    )


def _parse_price(item: dict, tier: str, kind: str, where: str) -> tuple[float, float] | None:
    """Read a paid chat model's own price, for models LiteLLM prices wrongly or not at all.

    Args:
        item: Raw model entry.
        tier: The entry's billing tier.
        kind: Endpoint the entry serves.
        where: Entry description for error messages.

    Returns:
        Dollars per million input and output tokens, or None when the entry gives no price.

    Raises:
        CatalogError: The price is malformed, not above zero, not on a paid chat model, or
            missing for a paid OpenRouter model.
    """
    if "price" not in item:
        # OpenRouter's hosts charge different prices. Without a ceiling to send along, a call
        # could cost more than the spending cap reserved for it.
        if tier == "paid" and str(item["model"]).startswith("openrouter/"):
            raise CatalogError(f"{where}: a paid OpenRouter model needs a price")
        return None
    if tier != "paid" or kind != "chat":
        raise CatalogError(f"{where}: price only applies to paid chat models")
    price = item["price"]
    if not isinstance(price, dict) or set(price) != {"input", "output"}:
        raise CatalogError(f"{where}: price needs input and output, in dollars per million tokens")
    for value in price.values():
        # Zero would let calls through after the spending cap is reached.
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise CatalogError(f"{where}: price input and output must be numbers above 0")
    return float(price["input"]), float(price["output"])


def _parse_section(
    raw: dict,
    kind: str,
    defaults: dict[str, str],
    seen: dict[str, ModelEntry],
    credentials: dict[str, CredentialProfile],
) -> dict[str, tuple[ModelEntry, ...]]:
    """Validate aliases and record each model's consistent routing metadata.

    Args:
        raw: Mapping of alias names to model entries.
        kind: Endpoint served by the aliases.
        defaults: Default privacy tag per provider.
        seen: Entries already seen, updated in place.
        credentials: Declared credential profiles.

    Returns:
        Validated model entries by alias.

    Raises:
        CatalogError: An alias has invalid or inconsistent entries.
    """
    section = "transcription" if kind == "transcription" else "aliases"
    out: dict[str, tuple[ModelEntry, ...]] = {}
    for alias, items in raw.items():
        where = f"models.yaml: {section}: alias {alias!r}"
        if not items or not isinstance(items, list):
            raise CatalogError(f"{where} has no models")
        entries = []
        for item in items:
            if not isinstance(item, dict) or not item.get("model") or "/" not in str(item["model"]):
                raise CatalogError(f"{where}: each entry needs model: <provider>/<name>")
            model = str(item["model"])
            if model.split("/", 1)[0] not in PROVIDER_KEY_FIELDS:
                raise CatalogError(
                    f"{where}: {model} uses an unknown provider "
                    f"(known: {', '.join(PROVIDER_KEY_FIELDS)})"
                )
            tier = item.get("tier")
            if tier not in TIERS:
                raise CatalogError(f"{where}: {model} tier must be one of {TIERS}")
            # Paid audio needs a cost estimate specific to the transcription adapter.
            if kind == "transcription" and tier == "paid":
                raise CatalogError(f"{where}: {model}: paid transcription models aren't supported")
            data_policy = item.get("data") or defaults.get(model.split("/", 1)[0])
            if data_policy not in DATA_POLICIES:
                raise CatalogError(
                    f"{where}: {model} needs a data tag ({' or '.join(DATA_POLICIES)}), "
                    "on the entry or under providers:"
                )
            tools = item.get("tools", False)
            if not isinstance(tools, bool):
                raise CatalogError(f"{where}: {model} tools must be true or false")
            if kind == "transcription" and tools:
                raise CatalogError(f"{where}: {model}: tools doesn't apply to transcription")
            credential = item.get("credential")
            if credential is not None:
                profile = credentials.get(credential) if isinstance(credential, str) else None
                if profile is None or profile.provider != model.split("/", 1)[0]:
                    raise CatalogError(f"{where}: {model} needs a credential for its own provider")
                if tier == "free" and not profile.require_hard_zero_overage:
                    raise CatalogError(f"{where}: free credential must require hard zero overage")
            caps = item.get("capabilities", [])
            adapter_caps = AUDIO_CAPABILITIES.get(model.split("/", 1)[0], WHISPER_CAPABILITIES)
            if (
                not isinstance(caps, list)
                or any(not isinstance(cap, str) or cap not in adapter_caps for cap in caps)
                or (kind == "chat" and "capabilities" in item)
                or ("num_speakers" in caps and "diarization" not in caps)
            ):
                raise CatalogError(f"{where}: {model} has invalid transcription capabilities")
            entry = ModelEntry(
                model,
                tier,
                data_policy,
                tools,
                kind,
                credential,
                frozenset(caps),
                _parse_price(item, tier, kind, f"{where}: {model}"),
            )
            if model in seen and seen[model] != entry:
                raise CatalogError(
                    f"{where}: {model} is described differently in another alias (tier, data, "
                    "tools, credential, price, capabilities or endpoint); "
                    "a model must be described the same way everywhere"
                )
            if entry in entries:
                raise CatalogError(f"{where}: {model} is listed twice")
            seen[model] = entry
            entries.append(entry)
        out[str(alias)] = tuple(entries)
    return out
