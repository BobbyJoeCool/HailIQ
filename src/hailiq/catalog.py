"""Model catalog: aliases -> ordered model lists, with cost tier and data policy (models.yaml).

Each kind of request has its own section: chat under `aliases:`, then `transcription:`, `speech:`,
`image:` (a picture from a description), `edit:` (a picture from another picture), `design:` (a
voice from a description) and `clone:` (speech in the voice of a clip). They never mix: a chat
alias can't be sent audio, and a transcription alias can't be sent messages.
"""

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import PROVIDERS

TIERS = ("free", "paid")
DATA_POLICIES = ("no-train", "may-train")
KINDS = ("chat", "transcription", "speech", "image", "edit", "design", "clone")
# Which providers HailIQ can call for each kind of request.
KIND_PROVIDERS = {
    "chat": frozenset(PROVIDERS) - {"azure", "deepgram", "speechify"},
    "transcription": frozenset(PROVIDERS) - {"azure", "speechify", "venice"},
    "speech": frozenset({"azure", "cloudflare", "deepgram", "deepinfra", "speechify", "venice"}),
    "image": frozenset({"cloudflare", "deepinfra", "venice"}),
    "edit": frozenset({"cloudflare", "venice"}),
    "design": frozenset({"deepinfra"}),
    "clone": frozenset({"deepinfra"}),
}
# What a paid model's `price` counts, for the kinds that aren't priced per token: the key it is
# given under in models.yaml, and what it means.
PRICE_UNITS = {
    "transcription": ("minute", "dollars per minute of audio"),
    "speech": ("characters", "dollars per million characters"),
    "image": ("image", "dollars per 1024x1024 image"),
    "edit": ("image", "dollars per edited image"),
    "design": ("characters", "dollars per million characters"),
    "clone": ("characters", "dollars per million characters"),
}
# Providers whose remaining monthly credits HailIQ can read (credits.py). A transcription model
# from one of these needs a credit plan under providers:, so every upload is checked first.
CREDIT_PROVIDERS = ("elevenlabs",)
# Providers whose ready-made voices HailIQ can list (voicelist.py has a reader for each).
VOICE_PROVIDERS = (
    "azure",
    "cloudflare",
    "deepgram",
    "deepinfra",
    "elevenlabs",
    "speechify",
    "venice",
)
AUDIO_CAPABILITIES = {
    "elevenlabs": frozenset({"diarization", "num_speakers"}),
    "gemini": frozenset({"diarization"}),
    "deepgram": frozenset({"diarization"}),
}
WHISPER_CAPABILITIES = frozenset({"prompt"})
PROFILE_NAME = re.compile(r"[a-z][a-z0-9_-]{0,63}")
VOICE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_:-]{0,99}")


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
        kind: Endpoint served by this entry, one of KINDS.
        credential: Named profile for billing eligibility and secret lookup.
        transcription_capabilities: Optional speech features this model can honor.
        price: Dollars per million input and output tokens, or None to use LiteLLM's prices.
        unit_price: Dollars per unit (PRICE_UNITS) of a paid model that isn't priced by token.
        voices: For speech, pairs of the voice name apps ask for and the provider's own name.
        approved_as: For a free listed voice (voicelist.py), the line of the key's Free
            confirmation that covers it, instead of the model itself (billing.voices_route).
        credits_per_character: For speech at a provider with monthly credits, what a character uses.
    """

    model: str  # LiteLLM model name, e.g. groq/openai/gpt-oss-120b
    tier: str
    data: str
    tools: bool = False  # passed hailiq-check-models --tools; only these get requests with tools
    kind: str = "chat"  # which section of models.yaml it is listed in (KINDS)

    credential: str | None = None
    transcription_capabilities: frozenset[str] = frozenset()
    price: tuple[float, float] | None = None
    unit_price: float | None = None
    voices: tuple[tuple[str, str], ...] = ()
    approved_as: str | None = None
    credits_per_character: float = 1.0

    @property
    def provider(self) -> str:
        """Extract the provider prefix from this model's LiteLLM ID.

        Returns:
            The provider identifier.
        """
        return self.model.split("/", 1)[0]


@dataclass(frozen=True)
class Catalog:
    """Store the ordered aliases of each kind and gateway-wide operational limits.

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
        speech: Ordered text-to-speech model entries by alias.
        image: Ordered image generation model entries by alias.
        edit: Ordered image editing model entries by alias.
        design: Ordered voice design model entries by alias.
        clone: Ordered model entries that speak in a clip's voice, by alias.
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
    speech: dict[str, tuple[ModelEntry, ...]] = field(default_factory=dict)
    image: dict[str, tuple[ModelEntry, ...]] = field(default_factory=dict)
    edit: dict[str, tuple[ModelEntry, ...]] = field(default_factory=dict)
    design: dict[str, tuple[ModelEntry, ...]] = field(default_factory=dict)
    clone: dict[str, tuple[ModelEntry, ...]] = field(default_factory=dict)

    def section(self, kind: str) -> dict[str, tuple[ModelEntry, ...]]:
        """Select the alias mapping for an endpoint.

        Args:
            kind: Endpoint kind, one of KINDS.

        Returns:
            The ordered model entries by alias.
        """
        return {
            "chat": self.aliases,
            "transcription": self.transcription,
            "speech": self.speech,
            "image": self.image,
            "edit": self.edit,
            "design": self.design,
            "clone": self.clone,
        }[kind]

    def all_aliases(self) -> dict[str, tuple[ModelEntry, ...]]:
        """Combine the disjoint alias mappings of every kind.

        Returns:
            Every configured alias and its ordered entries.
        """
        return {alias: es for kind in KINDS for alias, es in self.section(kind).items()}

    def models(self) -> list[ModelEntry]:
        """Collect distinct models in first-seen alias order.

        Returns:
            One entry per model ID, of every kind.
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
    if provider in PROVIDERS and (not sep or PROFILE_NAME.fullmatch(suffix)):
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
        if not isinstance(required, bool):
            raise CatalogError(f"{where}: require_hard_zero_overage must be true or false")
        credentials[name] = CredentialProfile(provider, ref, required)
    return credentials


def parse_catalog(data: dict) -> Catalog:
    """Validate the model catalog and construct its runtime configuration.

    Args:
        data: Parsed YAML mapping.

    Returns:
        Validated catalog for every kind of request and provider credentials.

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
        if provider not in PROVIDERS:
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
    seen: dict[str, ModelEntry] = {}
    sections: dict[str, dict[str, tuple[ModelEntry, ...]]] = {}
    owner: dict[str, str] = {}  # alias -> the section it is in
    for kind in KINDS:
        section = "aliases" if kind == "chat" else kind
        raw = raw_aliases if kind == "chat" else data.get(section) or {}
        if not isinstance(raw, dict):
            raise CatalogError(f"models.yaml: {section} must be a mapping of aliases")
        sections[kind] = _parse_section(raw, kind, defaults, seen, credentials)
        for name in sections[kind]:
            if name in owner:
                raise CatalogError(
                    f"models.yaml: alias {name!r} is under both {owner[name]}: and {section}:"
                )
            owner[name] = section
    for entries in sections["transcription"].values():
        for e in entries:
            if e.provider in CREDIT_PROVIDERS and e.provider not in credit_plans:
                raise CatalogError(
                    f"models.yaml: {e.model} needs a credit plan (credits_per_minute, "
                    f"reserve_minutes) under providers.{e.provider}, so uploads are checked "
                    "against the month's credits"
                )

    return Catalog(
        aliases=sections["chat"],
        transcription=sections["transcription"],
        speech=sections["speech"],
        image=sections["image"],
        edit=sections["edit"],
        design=sections["design"],
        clone=sections["clone"],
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


def _parse_price(item: dict, tier: str, kind: str, where: str) -> dict[str, float] | None:
    """Read a paid model's own price.

    Optional for chat, where LiteLLM knows most prices. Required for the other kinds.

    Args:
        item: Raw model entry.
        tier: The entry's billing tier.
        kind: Endpoint the entry serves.
        where: Entry description for error messages.

    Returns:
        Dollars by unit: `input` and `output` for chat, else the kind's PRICE_UNITS name. None
        when the entry gives no price.

    Raises:
        CatalogError: The price is missing, malformed, not above zero, or on a free model.
    """
    unit, meaning = PRICE_UNITS.get(kind, (None, None))
    if "price" not in item:
        # Chat prices can come from LiteLLM. Nothing else knows what these cost.
        if tier == "paid" and unit:
            raise CatalogError(f"{where}: a paid {kind} model needs price: {{ {unit}: {meaning} }}")
        return None
    if tier != "paid":
        raise CatalogError(f"{where}: price only applies to paid models")
    price = item["price"]
    wanted = {unit} if unit else {"input", "output"}
    if not isinstance(price, dict) or set(price) != wanted:
        names, meaning = (
            (unit, meaning) if unit else ("input and output", "dollars per million tokens")
        )
        raise CatalogError(f"{where}: price needs {names}, in {meaning}")
    for value in price.values():
        # Zero would let calls through after the spending cap is reached.
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise CatalogError(f"{where}: price {' and '.join(price)} must be numbers above 0")
    return {name: float(value) for name, value in price.items()}


def _parse_voices(item: dict, kind: str, where: str) -> tuple[tuple[str, str], ...]:
    """Read which voices a speech model offers.

    Apps ask for a voice by the name on the left, so a fallback to another provider can answer
    with its closest voice.

    Args:
        item: Raw model entry.
        kind: Endpoint the entry serves.
        where: Entry description for error messages.

    Returns:
        Pairs of app voice name and provider voice name. Empty for other kinds.

    Raises:
        CatalogError: The voices are missing, malformed, or not on a speech model.
    """
    if kind != "speech":
        if "voices" in item:
            raise CatalogError(f"{where}: voices only applies to speech models")
        return ()
    voices = item.get("voices")
    if not isinstance(voices, dict) or not voices:
        raise CatalogError(f"{where}: a speech model needs voices: {{ name: provider voice }}")
    for name, voice in voices.items():
        # The provider's name can end up in a URL or in SSML, so it may only hold plain characters.
        if not isinstance(name, str) or not name.strip() or not isinstance(voice, str):
            raise CatalogError(f"{where}: voices must map names to provider voice names")
        if not VOICE_NAME.fullmatch(voice):
            raise CatalogError(f"{where}: voice {voice!r} has characters HailIQ doesn't allow")
    return tuple(voices.items())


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
    section = "aliases" if kind == "chat" else kind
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
            provider = model.split("/", 1)[0]
            if provider not in PROVIDERS:
                raise CatalogError(
                    f"{where}: {model} uses an unknown provider (known: {', '.join(PROVIDERS)})"
                )
            if provider not in KIND_PROVIDERS[kind]:
                raise CatalogError(
                    f"{where}: {model}: HailIQ can't use {provider} for {kind} "
                    f"(it can use: {', '.join(sorted(KIND_PROVIDERS[kind]))})"
                )
            tier = item.get("tier")
            if tier not in TIERS:
                raise CatalogError(f"{where}: {model} tier must be one of {TIERS}")
            # A credit plan and a price per minute would count the same upload twice.
            # Cloudflare also bills the picture sent in, which a price per finished picture misses.
            if kind == "edit" and tier == "paid" and provider == "cloudflare":
                raise CatalogError(f"{where}: {model} can only edit images on the free tier")
            if kind == "transcription" and tier == "paid" and provider in CREDIT_PROVIDERS:
                raise CatalogError(
                    f"{where}: {model}: {provider} is used through its monthly credits, not as paid"
                )
            data_policy = item.get("data") or defaults.get(provider)
            if data_policy not in DATA_POLICIES:
                raise CatalogError(
                    f"{where}: {model} needs a data tag ({' or '.join(DATA_POLICIES)}), "
                    "on the entry or under providers:"
                )
            tools = item.get("tools", False)
            if not isinstance(tools, bool):
                raise CatalogError(f"{where}: {model} tools must be true or false")
            if kind != "chat" and tools:
                raise CatalogError(f"{where}: {model}: tools doesn't apply to {kind}")
            credential = item.get("credential")
            if credential is not None:
                profile = credentials.get(credential) if isinstance(credential, str) else None
                if profile is None or profile.provider != provider:
                    raise CatalogError(f"{where}: {model} needs a credential for its own provider")
                if tier == "free" and not profile.require_hard_zero_overage:
                    raise CatalogError(f"{where}: free credential must require hard zero overage")
            caps = item.get("capabilities", [])
            adapter_caps = AUDIO_CAPABILITIES.get(provider, WHISPER_CAPABILITIES)
            if (
                not isinstance(caps, list)
                or any(not isinstance(cap, str) or cap not in adapter_caps for cap in caps)
                or (kind != "transcription" and "capabilities" in item)
                or ("num_speakers" in caps and "diarization" not in caps)
            ):
                raise CatalogError(f"{where}: {model} has invalid transcription capabilities")
            price = _parse_price(item, tier, kind, f"{where}: {model}")
            entry = ModelEntry(
                model,
                tier,
                data_policy,
                tools,
                kind,
                credential,
                frozenset(caps),
                (price["input"], price["output"]) if price and kind == "chat" else None,
                price[PRICE_UNITS[kind][0]] if price and kind != "chat" else None,
                _parse_voices(item, kind, f"{where}: {model}"),
            )
            if model in seen and seen[model] != entry:
                raise CatalogError(
                    f"{where}: {model} is described differently in another alias (tier, data, "
                    "tools, credential, price, capabilities, voices or endpoint); "
                    "a model must be described the same way everywhere"
                )
            if entry in entries:
                raise CatalogError(f"{where}: {model} is listed twice")
            seen[model] = entry
            entries.append(entry)
        out[str(alias)] = tuple(entries)
    return out
