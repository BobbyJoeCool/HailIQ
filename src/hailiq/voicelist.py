"""The ready-made voices each provider offers, read live from the provider's own API.

`GET /v1/audio/voices` lists them all, and an app speaks with one by sending its exact `model` and
`voice` to `POST /v1/audio/speech`. These voices don't have to be in models.yaml. Nobody has
checked the data terms of every model a provider hosts, so all of them count as `may-train`.
What they may cost follows the same rules as everything else: a key marked Free is never charged,
and a paid voice needs a price HailIQ knows.

Each list is kept for a day. Only provider names, counts and outcomes are logged.
"""

import asyncio
import json
import logging
import math
import re
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import anyio
import httpx

from . import speech
from .apps import App
from .billing import route_key, voices_route
from .catalog import Catalog, ModelEntry
from .errors import GatewayError

if TYPE_CHECKING:
    from .router import Gateway

log = logging.getLogger("hailiq.voicelist")

DATA_POLICY = "may-train"
KEEP_SECONDS = 24 * 3600
RETRY_SECONDS = 60  # after a failed read, so a provider that is down isn't asked on every request
READ_SECONDS = 25  # for one provider's whole list, however many pages it has
CALL_SECONDS = 10  # for one call, so one that hangs leaves time for the rest
MAX_LIST_BYTES = 16 * 1024 * 1024
MAX_PAGES = 50
# Names go back to the provider in a URL, JSON or markup, so odd ones are left out of the list.
VOICE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_:. -]{0,99}")
MODEL_ID = re.compile(r"[@A-Za-z0-9][A-Za-z0-9_./@:-]{0,79}")


class ListError(Exception):
    """A provider's list couldn't be read.

    Attributes:
        status: Safe outcome shown to apps: `rejected`, `unreachable` or `unexpected`.
    """

    def __init__(self, status: str):
        """Keep the outcome, never the provider's own text.

        Args:
            status: Safe outcome.
        """
        super().__init__(status)
        self.status = status


@dataclass(frozen=True)
class Voice:
    """One voice of one model, described the same way whichever provider has it.

    Attributes:
        model: Catalog-style model ID, such as `azure/neural`.
        voice: The provider's own voice name or ID.
        name: Name to show.
        language: Main language, such as `en-US` or `en`, if the provider says.
        multilingual: Whether it also speaks other languages.
        gender: `female`, `male`, `neutral`, or None when unknown.
        styles: Speaking styles a request may ask for.
        tags: The provider's words for how it sounds or what it suits.
        description: The provider's description, shortened.
        preview_url: Address of a sample the provider hosts.
        formats: Audio formats, or None for every format HailIQ can ask this provider for.
        price: Dollars per million characters, if the provider lists it.
        credits_per_character: Subscription credits a character uses, at a provider with credits.
    """

    model: str
    voice: str
    name: str
    language: str | None = None
    multilingual: bool = False
    gender: str | None = None
    styles: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    description: str | None = None
    preview_url: str | None = None
    formats: tuple[str, ...] | None = None
    price: float | None = None
    credits_per_character: float = 1.0


class Reader:
    """Reads JSON from one provider with its key."""

    def __init__(self, client: httpx.AsyncClient, headers: dict[str, str], detail: str | None):
        """Keep what every call to this provider needs.

        Args:
            client: HTTP client.
            headers: Headers with the provider's key.
            detail: Extra value stored with the key (Azure's region, Cloudflare's account ID).
        """
        self.client = client
        self.headers = headers
        self.detail = detail
        self.partial = False  # whether each() had to leave something out

    async def each(self, requests: list[tuple[str, dict[str, Any]]]) -> list[Any]:
        """Read several documents at once, doing without the ones that fail.

        Args:
            requests: Address and query parameters of each.

        Returns:
            Each decoded document, or None for one that couldn't be read. Sets `partial` then.

        Raises:
            ListError: None of them could be read.
            httpx.HTTPError: None of them could be reached.
        """
        answers = await asyncio.gather(
            *(self.get(url, **params) for url, params in requests), return_exceptions=True
        )
        failed = [a for a in answers if isinstance(a, BaseException)]
        # Anything else that goes wrong is a mistake in HailIQ, and mustn't be hidden.
        broken = next((e for e in failed if not isinstance(e, ListError | httpx.HTTPError)), None)
        if broken or (failed and len(failed) == len(answers)):
            raise broken or failed[0]
        self.partial = self.partial or bool(failed)
        return [None if isinstance(a, BaseException) else a for a in answers]

    async def get(self, url: str, **params: Any) -> Any:
        """Read one JSON document.

        Args:
            url: Address to read.
            **params: Query parameters.

        Returns:
            The decoded JSON.

        Raises:
            ListError: The provider refused, or sent something that is too large or isn't JSON.
            httpx.HTTPError: The provider couldn't be reached.
        """
        async with self.client.stream(
            "GET", url, headers=self.headers, params=params or None, timeout=CALL_SECONDS
        ) as reply:
            if reply.status_code != 200:
                refused = reply.status_code in (401, 403)
                raise ListError("rejected" if refused else "unexpected")
            data = bytearray()
            async for chunk in reply.aiter_bytes():
                data += chunk
                if len(data) > MAX_LIST_BYTES:
                    raise ListError("unexpected")
        try:
            return json.loads(data)
        except ValueError:
            raise ListError("unexpected") from None


def _text(value: Any, limit: int = 200) -> str | None:
    """Tidy a provider's text for an app to show.

    Args:
        value: Whatever the provider sent.
        limit: Longest text to keep.

    Returns:
        One line of text, or None when there is none.
    """
    return " ".join(value.split())[:limit] or None if isinstance(value, str) else None


def _words(values: Any) -> tuple[str, ...]:
    """Tidy a provider's list of tags or styles.

    Args:
        values: Whatever the provider sent.

    Returns:
        The texts in it, without repeats.
    """
    found = (_text(v, 60) for v in values) if isinstance(values, list) else ()
    return tuple(dict.fromkeys(v for v in found if v))


def _gender(value: Any) -> str | None:
    """Read a gender label.

    Args:
        value: Whatever the provider sent.

    Returns:
        `female`, `male` or `neutral`, or None for anything else.
    """
    value = value.lower() if isinstance(value, str) else None
    return value if value in ("female", "male", "neutral") else None


def _link(value: Any) -> str | None:
    """Accept only an ordinary web address as a preview.

    Args:
        value: Whatever the provider sent.

    Returns:
        The address, or None.
    """
    good = isinstance(value, str) and value.startswith("https://") and len(value) <= 1000
    return value if good else None


def _amount(value: Any) -> float | None:
    """Accept only a real, positive number as a price or a rate.

    Args:
        value: Whatever the provider sent.

    Returns:
        The number, or None for anything else: zero isn't a price HailIQ can count with.
    """
    number = isinstance(value, int | float) and not isinstance(value, bool)
    return value if number and math.isfinite(value) and value > 0 else None


async def _azure(read: Reader) -> list[Voice]:
    """List Azure's voices in the key's region. The voice alone decides the model there.

    Args:
        read: Reads from the provider.

    Returns:
        Every voice that isn't being retired.
    """
    host = f"https://{read.detail}.tts.speech.microsoft.com"
    found = []
    for v in await read.get(f"{host}/cognitiveservices/voices/list"):
        if v.get("Status") == "Deprecated":
            continue
        about = v.get("VoiceTag") or {}
        found.append(
            Voice(
                "azure/neural",
                v["ShortName"],
                v.get("DisplayName") or v["ShortName"],
                language=v.get("Locale"),
                multilingual=bool(v.get("SecondaryLocaleList")),
                gender=_gender(v.get("Gender")),
                styles=_words(v.get("StyleList")),
                tags=_words([*about.get("VoicePersonalities", []), *about.get("Scenarios", [])]),
                preview_url=v.get("PreviewUrl"),
            )
        )
    return found


async def _speechify(read: Reader) -> list[Voice]:
    """List Speechify's voices, once for each model that has them.

    Args:
        read: Reads from the provider.

    Returns:
        Every voice, page by page.
    """
    found, cursor = [], {}
    for _ in range(MAX_PAGES):
        page = await read.get("https://api.speechify.ai/v1/voices", limit=200, **cursor)
        for v in page["voices"]:
            for m in v["models"]:
                spoken = m.get("languages") or []
                found.append(
                    Voice(
                        f"speechify/{m['name']}",
                        v["id"],
                        v.get("display_name") or v["id"],
                        language=v.get("locale"),
                        multilingual=len(spoken) > 1,
                        gender=_gender(v.get("gender")),
                        tags=_words(v.get("tags")),
                        preview_url=v.get("preview_audio"),
                    )
                )
        if not page.get("has_more"):
            return found
        cursor = {"cursor": page["next_cursor"]}
    raise ListError("unexpected")  # half a list would look like the whole one


async def _cloudflare(read: Reader) -> list[Voice]:
    """List the speakers of Cloudflare's speech models, which are in each model's schema.

    Args:
        read: Reads from the provider.

    Returns:
        Every speaker. A model without speakers can't be used through HailIQ and isn't listed.
    """
    base = f"https://api.cloudflare.com/client/v4/accounts/{read.detail}/ai/models"
    models = await read.get(f"{base}/search", task="Text-to-Speech", per_page=100)
    found = []
    schemas = await read.each([(f"{base}/schema", {"model": m["name"]}) for m in models["result"]])
    for m, schema in zip(models["result"], schemas, strict=True):
        if schema is None:
            continue
        speakers = schema["result"]["input"].get("properties", {}).get("speaker", {}).get("enum")
        prices = [p["value"] for p in m.get("properties", []) if p.get("property_id") == "price"]
        price = next(
            (p["price"] * 1000 for p in (prices or [[]])[0] if p["unit"] == "per 1k characters"),
            None,
        )
        language = "es" if m["name"].endswith("-es") else "en"  # the only two Aura has there
        for speaker in speakers or ():
            found.append(
                Voice(
                    f"cloudflare/{m['name']}",
                    speaker,
                    speaker.title(),
                    language=language,
                    price=price,
                )
            )
    return found


async def _deepgram(read: Reader) -> list[Voice]:
    """List Deepgram's voices, which it calls models.

    Args:
        read: Reads from the provider.

    Returns:
        Every voice.
    """
    found = []
    for v in (await read.get("https://api.deepgram.com/v1/models"))["tts"]:
        # `aura-2-thalia-en` is the voice `thalia-en` of the model `aura-2`.
        family = v["architecture"]
        if not v["canonical_name"].startswith(f"{family}-"):
            continue
        about = v.get("metadata") or {}
        tags = [str(t) for t in about.get("tags") or []]
        gender = {"feminine": "female", "masculine": "male"}
        languages = v.get("languages") or []
        found.append(
            Voice(
                f"deepgram/{family}",
                v["canonical_name"].removeprefix(f"{family}-"),
                about.get("display_name") or v["name"].title(),
                language=max(languages, key=len, default=None),  # `fr-FR` says more than `fr`
                multilingual=len({code.split("-")[0] for code in languages}) > 1,
                gender=next((gender[t] for t in tags if t in gender), None),
                tags=_words([t for t in tags if t not in gender] + (about.get("use_cases") or [])),
                preview_url=about.get("sample"),
            )
        )
    return found


# Kokoro's voice names say the language and gender: `bf_emma` is a British woman.
_KOKORO = {
    "a": "en-US",
    "b": "en-GB",
    "e": "es",
    "f": "fr",
    "h": "hi",
    "i": "it",
    "j": "ja",
    "p": "pt-BR",
    "z": "zh",
}


def _plain_voice(model: str, name: str, **extra: Any) -> Voice:
    """Describe a voice of which the provider gives only the name.

    Args:
        model: Catalog-style model ID.
        name: Voice name.
        **extra: Other Voice fields.

    Returns:
        The voice, with what a Kokoro name reveals.
    """
    start = re.match(r"([a-z])([fm])_(.+)", name) if "kokoro" in model.lower() else None
    if start is None:
        return Voice(model, name, name.replace("_", " "), **extra)
    language, gender, shown = start.groups()
    return Voice(
        model,
        name,
        shown.replace("_", " ").title(),
        language=_KOKORO.get(language),
        gender="female" if gender == "f" else "male",
        **extra,
    )


async def _deepinfra(read: Reader) -> list[Voice]:
    """List the preset voices of DeepInfra's speech models, which are in each model's schema.

    Args:
        read: Reads from the provider.

    Returns:
        Every preset voice of the models that have any and aren't retired.
    """
    listed = await read.get("https://api.deepinfra.com/models/list")
    models = [
        m
        for m in listed
        if m.get("type") == "text-to-speech"
        and MODEL_ID.fullmatch(m["model_name"])
        and not (m.get("deprecated") and m["deprecated"] <= time.time())
    ]
    schemas = await read.each(
        [(f"https://api.deepinfra.com/models/{m['model_name']}", {}) for m in models]
    )
    found = []
    for m, schema in zip(models, schemas, strict=True):
        if schema is None:
            continue
        cents = (m.get("pricing") or {}).get("cents_per_input_chars")
        for kind, values in ((schema.get("in_schema") or {}).get("definitions") or {}).items():
            if not kind.endswith("Voice"):
                continue
            for name in values.get("enum", []):
                price = cents * 1e6 / 100 if _amount(cents) else None
                found.append(_plain_voice(f"deepinfra/{m['model_name']}", name, price=price))
    return found


async def _venice(read: Reader) -> list[Voice]:
    """List the voices of Venice's speech models.

    Args:
        read: Reads from the provider.

    Returns:
        Every voice of the models that are up.
    """
    found = []
    for m in (await read.get("https://api.venice.ai/api/v1/models", type="tts"))["data"]:
        about = m["model_spec"]
        if about.get("offline"):
            continue
        price = about.get("pricing", {}).get("input", {}).get("usd")
        formats = tuple(f for f in about.get("supported_formats") or () if f in speech.FORMATS)
        for name in about.get("voices", []):
            found.append(
                _plain_voice(f"venice/{m['id']}", name, price=price, formats=formats or None)
            )
    return found


async def _elevenlabs(read: Reader) -> list[Voice]:
    """List the voices in the ElevenLabs account, once for each model that can speak.

    The public library isn't included: it has tens of thousands of voices, and one has to be added
    to the account before the API can use it.

    Args:
        read: Reads from the provider.

    Returns:
        Every voice in the account, page by page.
    """
    api = "https://api.elevenlabs.io"
    models = [m for m in await read.get(f"{api}/v1/models") if m.get("can_do_text_to_speech")]
    found, cursor = [], {}
    for _ in range(MAX_PAGES):
        page = await read.get(f"{api}/v2/voices", page_size=100, **cursor)
        for v in page["voices"]:
            about = v.get("labels") or {}
            for m in models:
                rate = _amount((m.get("model_rates") or {}).get("character_cost_multiplier"))
                found.append(
                    Voice(
                        f"elevenlabs/{m['model_id']}",
                        v["voice_id"],
                        v["name"],
                        language=about.get("language"),
                        multilingual=len(m.get("languages") or []) > 1,
                        gender=_gender(about.get("gender")),
                        tags=_words(
                            [about.get(k) for k in ("accent", "age", "descriptive", "use_case")]
                        ),
                        description=v.get("description"),
                        preview_url=v.get("preview_url"),
                        # Never count less than the provider might: an unknown rate is a full one.
                        credits_per_character=rate or 1.0,
                    )
                )
        if not page.get("has_more"):
            return found
        cursor = {"next_page_token": page["next_page_token"]}
    raise ListError("unexpected")


def _bearer(key: str) -> dict[str, str]:
    """Send a key the usual way.

    Args:
        key: Provider credential.

    Returns:
        The header.
    """
    return {"Authorization": f"Bearer {key}"}


@dataclass(frozen=True)
class Source:
    """How to read one provider's voices.

    Attributes:
        read: Lists the voices.
        headers: Turns the key into request headers.
    """

    read: Callable[[Reader], Awaitable[list[Voice]]]
    headers: Callable[[str], dict[str, str]] = _bearer


SOURCES = {
    "azure": Source(_azure, lambda key: {"Ocp-Apim-Subscription-Key": key}),
    "cloudflare": Source(_cloudflare),
    "deepgram": Source(_deepgram, lambda key: {"Authorization": f"Token {key}"}),
    "deepinfra": Source(_deepinfra),
    "elevenlabs": Source(_elevenlabs, lambda key: {"xi-api-key": key}),
    "speechify": Source(_speechify),
    "venice": Source(_venice),
}


def _tidy(voices: Iterable[Voice]) -> dict[tuple[str, str], Voice]:
    """Drop names HailIQ can't safely send back, and shorten what is only shown.

    Args:
        voices: What the provider listed.

    Returns:
        The usable voices by model and voice name, in the provider's order.
    """
    kept = {}
    for v in voices:
        ok = VOICE_ID.fullmatch(v.voice) and MODEL_ID.fullmatch(v.model) and ".." not in v.model
        if not ok:
            continue
        kept[v.model, v.voice] = replace(
            v,
            name=_text(v.name, 100) or v.voice,
            language=_text(v.language, 20),
            description=_text(v.description, 300),
            preview_url=_link(v.preview_url),
            price=_amount(v.price),
        )
    return kept


@dataclass
class Listing:
    """One provider's voices, and how the last try to read them went.

    Attributes:
        provider: Provider identifier.
        status: `ok`, `partial` (some models couldn't be read), `no_key`, or a ListError status.
        voices: Voices by model and name. After a failed read, the ones from the read before.
        fetched_at: When the voices were read, in Unix time.
    """

    provider: str
    status: str
    voices: dict[tuple[str, str], Voice] = field(default_factory=dict)
    fetched_at: float | None = None

    @property
    def current(self) -> bool:
        """Tell whether the voices come from the last try, so their prices still hold.

        Returns:
            False for voices kept from an earlier read.
        """
        return self.status in ("ok", "partial")


def _account(catalog: Catalog, provider: str, model: str | None = None) -> tuple[str, str | None]:
    """Decide which of a provider's keys a listed voice uses, and whether it is free there.

    Follows what models.yaml says about the same speech model, else about another speech model,
    else about anything else from the provider. Free comes first where both are listed.

    Args:
        catalog: Active catalog.
        provider: Provider identifier.
        model: The voice's model; None asks for the provider in general.

    Returns:
        The tier, and the credential profile or None for the provider's own key slot.
    """
    mine = [e for es in catalog.all_aliases().values() for e in es if e.provider == provider]
    # False sorts before True.
    best = min(
        mine,
        key=lambda e: (
            e.kind != "speech" or e.model != model,
            e.kind != "speech",
            e.tier != "free",
        ),
        default=None,
    )
    if best:
        return best.tier, best.credential
    # Nothing in the catalog uses the provider, but a free credential profile is enough.
    for name, profile in catalog.credentials.items():
        if profile.provider == provider and profile.require_hard_zero_overage:
            return "free", name
    return "paid", None


def entry_for(catalog: Catalog, voice: Voice, *, current: bool = True) -> ModelEntry:
    """Describe a listed voice as a model the router can send a request to.

    Args:
        catalog: Active catalog, which decides the key and whether it is free.
        voice: Listed voice.
        current: Whether the voice comes from the last read. The provider's price may have changed
            since an older one, so only the operator's own price counts then.

    Returns:
        An entry with this one voice.
    """
    provider = voice.model.split("/", 1)[0]
    tier, credential = _account(catalog, provider, voice.model)
    free = tier == "free"
    known = next(
        (
            e.unit_price
            for es in catalog.speech.values()
            for e in es
            if e.model == voice.model and e.unit_price
        ),
        None,
    )
    return ModelEntry(
        voice.model,
        tier,
        DATA_POLICY,
        kind="speech",
        credential=credential,
        # The operator's own price wins over the provider's list.
        unit_price=None if free else known or (voice.price if current else None),
        voices=((voice.voice, voice.voice),),
        approved_as=voices_route(provider) if free else None,
        credits_per_character=voice.credits_per_character,
    )


def obstacle(gw: "Gateway", app: App, entry: ModelEntry) -> str | None:
    """Say why an app can't use a listed voice right now.

    Args:
        gw: Active gateway.
        app: App asking.
        entry: The voice, from entry_for().

    Returns:
        A short code, or None when it can.
    """
    if entry.model in gw.catalog.speech:
        return "alias_has_this_name"  # a request with this name goes to the alias
    if app.min_privacy == "no-train":
        return "privacy_below_app_minimum"
    if entry.tier == "paid" and not app.paid_allowed:
        return "paid_not_allowed"
    key, why = route_key(entry, gw.settings, gw.catalog)
    if key is None:
        return why
    if entry.provider == "elevenlabs" and entry.provider not in gw.catalog.credit_plans:
        return "no_credit_plan"
    return "no_price" if entry.tier == "paid" and not entry.unit_price else None


class VoiceLists:
    """Keeps each provider's voices for a day, and reads them again when its key changes."""

    def __init__(self, clock: Callable[[], float] = time.time):
        """Start with nothing read.

        Args:
            clock: Current Unix time; tests swap in their own.
        """
        self.clock = clock
        self._kept: dict[str, tuple[Any, float, Listing]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def get(self, gw: "Gateway", provider: str) -> Listing:
        """Return a provider's voices, reading them if they aren't known or are too old.

        Args:
            gw: Active gateway.
            provider: A key of SOURCES.

        Returns:
            The voices and how reading them went. Never raises for a provider that fails.
        """
        # One read at a time: requests that arrive meanwhile wait for it and share the answer.
        async with self._locks.setdefault(provider, asyncio.Lock()):
            _, credential = _account(gw.catalog, provider)
            profile = gw.catalog.credentials.get(credential) if credential else None
            slot = profile.secret_ref if profile else provider
            key, detail = gw.settings.key_for(slot), gw.settings.detail_for(slot)
            if not key:
                self._kept.pop(provider, None)
                return Listing(provider, "no_key")
            identity = (slot, key, detail)
            kept = self._kept.get(provider)
            if kept and kept[0] == identity and self.clock() < kept[1]:
                return kept[2]
            listing = await self._read(gw, provider, key, detail)
            if not listing.current and kept and kept[0] == identity:
                # An old list is better than none; its date and the status tell the app.
                listing.voices, listing.fetched_at = kept[2].voices, kept[2].fetched_at
            wait = KEEP_SECONDS if listing.status == "ok" else RETRY_SECONDS
            self._kept[provider] = (identity, self.clock() + wait, listing)
            return listing

    async def _read(self, gw: "Gateway", provider: str, key: str, detail: str | None) -> Listing:
        """Read one provider's voices over HTTP.

        Args:
            gw: Active gateway, for its HTTP client.
            provider: A key of SOURCES.
            key: Provider credential.
            detail: Extra value stored with the key.

        Returns:
            The voices, or an empty listing with what went wrong.
        """
        source = SOURCES[provider]
        try:
            with anyio.fail_after(READ_SECONDS):
                async with gw.http() as client:
                    reader = Reader(client, source.headers(key), detail)
                    found = await source.read(reader)
            voices = _tidy(found)
            if not voices:
                raise ListError("unexpected")
        except (httpx.HTTPError, TimeoutError):
            status = "unreachable"
        except ListError as exc:
            status = exc.status
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            status = "unexpected"  # the reply doesn't have the shape it had when this was written
        else:
            log.info("Read %d voices from %s", len(voices), provider)
            status = "partial" if reader.partial else "ok"
            return Listing(provider, status, voices, self.clock())
        log.warning("Couldn't read the voices from %s: %s", provider, status)
        return Listing(provider, status)


async def report(gw: "Gateway", app: App, providers: Iterable[str]) -> dict[str, Any]:
    """List voices for an app, with whether it can use each one.

    Args:
        gw: Active gateway.
        app: App asking.
        providers: Which providers to list.

    Returns:
        The body of `GET /v1/audio/voices`.
    """
    listings = await asyncio.gather(*(gw.voice_lists.get(gw, name) for name in providers))
    data = []
    for listing in listings:
        # Voices of one model share everything the check looks at, so it runs once per model.
        checked: dict[str, tuple[ModelEntry, str | None]] = {}
        for v in listing.voices.values():
            if v.model not in checked:
                entry = entry_for(gw.catalog, v, current=listing.current)
                checked[v.model] = entry, obstacle(gw, app, entry)
            entry, why = checked[v.model]
            adapter = speech.ADAPTERS[listing.provider]
            data.append(
                {
                    "model": v.model,
                    "voice": v.voice,
                    "name": v.name,
                    "provider": listing.provider,
                    "language": v.language,
                    "multilingual": v.multilingual,
                    "gender": v.gender,
                    "styles": v.styles,
                    "tags": v.tags,
                    "description": v.description,
                    "preview_url": v.preview_url,
                    "formats": v.formats or adapter.formats,
                    "max_characters": adapter.max_text,
                    "tier": entry.tier,
                    "uses_credits": listing.provider in gw.catalog.credit_plans,
                    "price_per_million_characters": entry.unit_price,
                    "data": entry.data,
                    "usable": why is None,
                    "reason": why,
                }
            )
    return {
        "object": "list",
        "providers": [
            {
                "provider": listing.provider,
                "status": listing.status,
                "voices": len(listing.voices),
                "fetched_at": int(listing.fetched_at) if listing.fetched_at else None,
            }
            for listing in listings
        ],
        "data": data,
    }


async def resolve(gw: "Gateway", item: speech.Speech, model: str) -> ModelEntry:
    """Find the listed voice a speech request names.

    Args:
        gw: Active gateway.
        item: Text and audio options.
        model: The listed model, such as `azure/neural`.

    Returns:
        The one model entry to use.

    Raises:
        GatewayError: The voice isn't listed, can't do what was asked, or the list can't be read.
    """
    provider = model.split("/", 1)[0]

    def refuse(message: str, code: str, param: str) -> GatewayError:
        """Build the error for a request that can't work as sent.

        Args:
            message: What is wrong.
            code: Machine-readable code.
            param: Field that is wrong.

        Returns:
            A 400 for the app.
        """
        return GatewayError(400, message, "invalid_request_error", code, extra={"param": param})

    if provider not in SOURCES:
        names = ", ".join(SOURCES)
        raise refuse(f"HailIQ lists voices from: {names}.", "model_not_found", "model")
    listing = await gw.voice_lists.get(gw, provider)
    if not listing.voices:
        raise GatewayError(
            503,
            f"HailIQ couldn't read the voices of {provider} ({listing.status}), so nothing was "
            "sent.",
            "api_error",
            "voice_list_unavailable",
        )
    voice = listing.voices.get((model, item.voice))
    if voice is None and listing.status == "partial":
        raise GatewayError(
            503,
            f"HailIQ couldn't read all voices of {provider}, and this one is not among those it "
            "did, so nothing was sent.",
            "api_error",
            "voice_list_unavailable",
        )
    if voice is None:
        raise refuse(
            f"{provider} lists no such voice for this model. See GET /v1/audio/voices.",
            "voice_not_found",
            "voice",
        )
    if item.style and item.style not in voice.styles:
        styles = ", ".join(voice.styles) or "none"
        raise refuse(
            f"This voice doesn't have that style. It has: {styles}.",
            "speech_options_unavailable",
            "style",
        )
    if voice.formats and item.format not in voice.formats:
        raise refuse(
            f"This model can't return {item.format}. Use one of: {', '.join(voice.formats)}.",
            "speech_options_unavailable",
            "response_format",
        )
    if provider == "elevenlabs" and provider not in gw.catalog.credit_plans:
        raise GatewayError(
            503,
            "ElevenLabs needs a credit plan under providers: in models.yaml, so its monthly "
            "credits can be checked first.",
            "api_error",
            "no_credit_plan",
        )
    return entry_for(gw.catalog, voice, current=listing.current)
