"""Model catalog: aliases -> ordered model lists, with cost tier and data policy (models.yaml)."""

from dataclasses import dataclass
from pathlib import Path

import yaml

TIERS = ("free", "paid")
DATA_POLICIES = ("no-train", "may-train")


class CatalogError(ValueError):
    pass


@dataclass(frozen=True)
class ModelEntry:
    model: str  # LiteLLM model name, e.g. groq/openai/gpt-oss-120b
    tier: str
    data: str
    tools: bool = False  # passed hailiq-check-models --tools; only these get requests with tools

    @property
    def provider(self) -> str:
        return self.model.split("/", 1)[0]


@dataclass(frozen=True)
class Catalog:
    aliases: dict[str, tuple[ModelEntry, ...]]
    cooldown_seconds: float = 300.0
    request_timeout_seconds: float = 60.0
    monthly_paid_cap_usd: float = 10.0

    def models(self) -> list[ModelEntry]:
        """Every distinct model, in first-seen order."""
        seen: dict[str, ModelEntry] = {}
        for entries in self.aliases.values():
            for e in entries:
                seen.setdefault(e.model, e)
        return list(seen.values())


def load_catalog(path: Path) -> Catalog:
    if not path.exists():
        raise CatalogError(f"Model catalog not found: {path}")
    return parse_catalog(yaml.safe_load(path.read_text()) or {})


def _number(data: dict, key: str, default: float, minimum: float = 0.0) -> float:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float) or value < minimum:
        raise CatalogError(f"models.yaml: {key} must be a number >= {minimum}")
    return float(value)


def parse_catalog(data: dict) -> Catalog:
    defaults: dict[str, str] = {}
    for provider, conf in (data.get("providers") or {}).items():
        policy = (conf or {}).get("data")
        if policy not in DATA_POLICIES:
            raise CatalogError(
                f"models.yaml: provider {provider!r} data must be one of {DATA_POLICIES}"
            )
        defaults[provider] = policy

    raw_aliases = data.get("aliases") or {}
    if not raw_aliases:
        raise CatalogError("models.yaml: no aliases defined")
    aliases: dict[str, tuple[ModelEntry, ...]] = {}
    for alias, items in raw_aliases.items():
        if not items:
            raise CatalogError(f"models.yaml: alias {alias!r} has no models")
        entries = []
        for item in items:
            where = f"models.yaml: alias {alias!r}"
            if not isinstance(item, dict) or not item.get("model") or "/" not in str(item["model"]):
                raise CatalogError(f"{where}: each entry needs model: <provider>/<name>")
            model = str(item["model"])
            tier = item.get("tier")
            if tier not in TIERS:
                raise CatalogError(f"{where}: {model} tier must be one of {TIERS}")
            data_policy = item.get("data") or defaults.get(model.split("/", 1)[0])
            if data_policy not in DATA_POLICIES:
                raise CatalogError(
                    f"{where}: {model} needs a data tag ({' or '.join(DATA_POLICIES)}), "
                    "on the entry or under providers:"
                )
            tools = item.get("tools", False)
            if not isinstance(tools, bool):
                raise CatalogError(f"{where}: {model} tools must be true or false")
            entries.append(ModelEntry(model, tier, data_policy, tools))
        aliases[str(alias)] = tuple(entries)

    return Catalog(
        aliases=aliases,
        cooldown_seconds=_number(data, "cooldown_seconds", 300.0),
        request_timeout_seconds=_number(data, "request_timeout_seconds", 60.0, minimum=1.0),
        monthly_paid_cap_usd=_number(data, "monthly_paid_cap_usd", 10.0),
    )
