"""Model catalog: aliases -> ordered model lists, with cost tier and data policy (models.yaml).

Chat aliases live under `aliases:`, transcription aliases under `transcription:`. The two never
mix: a chat alias can't be sent audio, and a transcription alias can't be sent messages."""

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import PROVIDER_KEY_FIELDS

TIERS = ("free", "paid")
DATA_POLICIES = ("no-train", "may-train")
KINDS = ("chat", "transcription")


class CatalogError(ValueError):
    pass


@dataclass(frozen=True)
class ModelEntry:
    model: str  # LiteLLM model name, e.g. groq/openai/gpt-oss-120b
    tier: str
    data: str
    tools: bool = False  # passed hailiq-check-models --tools; only these get requests with tools
    kind: str = "chat"  # chat | transcription: which section of models.yaml it is listed in

    @property
    def provider(self) -> str:
        return self.model.split("/", 1)[0]


@dataclass(frozen=True)
class Catalog:
    aliases: dict[str, tuple[ModelEntry, ...]]
    transcription: dict[str, tuple[ModelEntry, ...]] = field(default_factory=dict)
    cooldown_seconds: float = 300.0
    request_timeout_seconds: float = 60.0
    monthly_paid_cap_usd: float = 10.0
    total_timeout_seconds: float = 120.0  # one deadline across every fallback attempt
    paid_max_output_tokens: int = 8192  # output limit sent with paid calls that set none
    # Audio takes longer than chat: one deadline per transcription request, all attempts.
    transcription_timeout_seconds: float = 300.0

    def section(self, kind: str) -> dict[str, tuple[ModelEntry, ...]]:
        return self.transcription if kind == "transcription" else self.aliases

    def all_aliases(self) -> dict[str, tuple[ModelEntry, ...]]:
        """Chat and transcription aliases together (their names never overlap)."""
        return {**self.aliases, **self.transcription}

    def models(self) -> list[ModelEntry]:
        """Every distinct model, chat and transcription, in first-seen order."""
        seen: dict[str, ModelEntry] = {}
        for entries in self.all_aliases().values():
            for e in entries:
                seen.setdefault(e.model, e)
        return list(seen.values())


class _UniqueKeyLoader(yaml.SafeLoader):
    """safe_load, but a key given twice is an error instead of the last one silently winning."""


def _unique_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False):
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise CatalogError(f"duplicate key {key!r} (line {key_node.start_mark.line + 1})")
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def load_yaml(text: str):
    return yaml.load(text, Loader=_UniqueKeyLoader)  # noqa: S506 - a SafeLoader subclass


def load_catalog(path: Path) -> Catalog:
    if not path.exists():
        raise CatalogError(f"Model catalog not found: {path}")
    try:
        data = load_yaml(path.read_text()) or {}
    except CatalogError as exc:
        raise CatalogError(f"models.yaml: {exc}") from None
    if not isinstance(data, dict):
        raise CatalogError("models.yaml: expected a mapping at the top level")
    return parse_catalog(data)


def _number(data: dict, key: str, default: float, minimum: float = 0.0) -> float:
    value = data.get(key, default)
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < minimum
    ):
        raise CatalogError(f"models.yaml: {key} must be a finite number >= {minimum}")
    return float(value)


def parse_catalog(data: dict) -> Catalog:
    defaults: dict[str, str] = {}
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

    raw_aliases = data.get("aliases") or {}
    if not raw_aliases or not isinstance(raw_aliases, dict):
        raise CatalogError("models.yaml: no aliases defined")
    raw_transcription = data.get("transcription") or {}
    if not isinstance(raw_transcription, dict):
        raise CatalogError("models.yaml: transcription must be a mapping of aliases")
    seen: dict[str, ModelEntry] = {}
    aliases = _parse_section(raw_aliases, "chat", defaults, seen)
    transcription = _parse_section(raw_transcription, "transcription", defaults, seen)
    for name in aliases.keys() & transcription.keys():
        raise CatalogError(f"models.yaml: alias {name!r} is under both aliases: and transcription:")

    return Catalog(
        aliases=aliases,
        transcription=transcription,
        cooldown_seconds=_number(data, "cooldown_seconds", 300.0),
        request_timeout_seconds=_number(data, "request_timeout_seconds", 60.0, minimum=1.0),
        monthly_paid_cap_usd=_number(data, "monthly_paid_cap_usd", 10.0),
        total_timeout_seconds=_number(data, "total_timeout_seconds", 120.0, minimum=1.0),
        paid_max_output_tokens=int(_number(data, "paid_max_output_tokens", 8192, minimum=1)),
        transcription_timeout_seconds=_number(
            data, "transcription_timeout_seconds", 300.0, minimum=1.0
        ),
    )


def _parse_section(
    raw: dict, kind: str, defaults: dict[str, str], seen: dict[str, ModelEntry]
) -> dict[str, tuple[ModelEntry, ...]]:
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
            # Paid audio has no reservation path yet (see router.SpendGuard): refuse it here
            # rather than let a paid call skip the cap.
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
            entry = ModelEntry(model, tier, data_policy, tools, kind)
            if model in seen and seen[model] != entry:
                raise CatalogError(
                    f"{where}: {model} is described differently in another alias (tier, data, "
                    "tools, or chat vs transcription); a model must be described the same way "
                    "everywhere"
                )
            if entry in entries:
                raise CatalogError(f"{where}: {model} is listed twice")
            seen[model] = entry
            entries.append(entry)
        out[str(alias)] = tuple(entries)
    return out
