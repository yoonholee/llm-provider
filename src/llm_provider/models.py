"""Model table: per-route list prices (USD per 1M tokens), default max_tokens, reasoning and flex flags.

`models.csv` holds one row per (provider, model id).
Prices are list prices; `default_max_tokens` is about twice the observed p99 output length,
at least 16384 for reasoning models, and is sent to the provider as the real output limit.
`flex` marks OpenAI models that accept `service_tier="flex"`, which OpenAI prices at batch rates
with cached input at half the standard cached price.
`long_context_input` is the input size past which OpenAI bills the whole request at 2x input and cached input and
1.5x output (blank: no long-context tier).
`cache_writes` marks OpenAI models (GPT-5.6 and later) that bill prompt-cache writes at 1.25x input for the default
30-minute lifetime and 2.5x input for the 12-hour one; on other models written tokens are ordinary input.
A model missing from the table has no price, so paid calls to it are refused.
"""

import csv
import re
from dataclasses import dataclass
from pathlib import Path

_CSV_PATH = Path(__file__).parent / "models.csv"


@dataclass(frozen=True)
class Model:
    provider: str
    model: str
    input: float
    output: float
    cached_input: float | None
    batch_input: float | None
    batch_output: float | None
    default_max_tokens: int
    reasoning: bool
    flex: bool
    long_context_input: int | None = None
    cache_writes: bool = False


def _opt(value: str) -> float | None:
    return float(value) if value else None


def _load() -> dict[str, Model]:
    table: dict[str, Model] = {}
    with open(_CSV_PATH) as f:
        for row in csv.DictReader(f):
            table[row["model"]] = Model(
                provider=row["provider"],
                model=row["model"],
                input=float(row["input"]),
                output=float(row["output"]),
                cached_input=_opt(row["cached_input"]),
                batch_input=_opt(row["batch_input"]),
                batch_output=_opt(row["batch_output"]),
                default_max_tokens=int(row["default_max_tokens"]),
                reasoning=row["reasoning"] == "1",
                flex=row["flex"] == "1",
                long_context_input=int(row["long_context_input"])
                if row["long_context_input"]
                else None,
                cache_writes=row["cache_writes"] == "1",
            )
    return table


MODELS: dict[str, Model] = _load()


def is_free(model_id: str) -> bool:
    """OpenRouter `:free` routes and `openrouter/free` cost nothing."""
    return model_id.endswith(":free") or model_id == "openrouter/free"


_SNAPSHOT = re.compile(r"-\d{4}-\d{2}-\d{2}$")


def _alias_maps() -> tuple[dict[str, str], dict[tuple[str, str], str]]:
    """Map exact route names (`modal/glm-5-3`) and provider-scoped upstream API IDs
    (`("modal", "zai-org/GLM-5.3")`) to table keys."""
    from llm_provider.providers._registry import PROVIDERS

    route_aliases: dict[str, str] = {}
    api_aliases: dict[tuple[str, str], str] = {}
    for route, prov in PROVIDERS.items():
        if prov.exact and prov.api_model is not None:
            prov_name = getattr(prov, "name", None) or route.split("/", 1)[0]
            slug = route.removeprefix(f"{prov_name}/")
            route_aliases[route] = slug
            api_aliases[(prov_name, prov.api_model)] = slug
    return route_aliases, api_aliases


_ROUTE_ALIASES, _API_ALIASES = _alias_maps()
_BARE_API_ALIASES: dict[str, str] = {
    api_model: slug for (_, api_model), slug in _API_ALIASES.items()
}


def lookup(model_id: str, provider: str | None = None) -> Model | None:
    """The table row of `model_id`; a dated snapshot (`gpt-4.1-2025-04-14`) without its own row is priced as its base
    model. When `provider` is given, only rows belonging to that provider (and its upstream API aliases) match."""
    if is_free(model_id) and provider in (None, "openrouter"):
        return Model("free", model_id, 0.0, 0.0, 0.0, None, None, 4096, False, False)
    if model_id in _ROUTE_ALIASES:
        key = _ROUTE_ALIASES[model_id]
    elif provider is not None:
        key = _API_ALIASES.get((provider, model_id), model_id)
    else:
        key = (
            model_id
            if model_id in MODELS
            else _BARE_API_ALIASES.get(model_id, model_id)
        )
    m = MODELS.get(key) or MODELS.get(_SNAPSHOT.sub("", key))
    if m is not None and provider is not None and m.provider != provider:
        return None
    return m


def get_model(model_id: str, provider: str | None = None) -> Model | None:
    """Alias for `lookup(model_id, provider)`."""
    return lookup(model_id, provider=provider)


LONG_CONTEXT = (
    2.0,
    1.5,
)  # input (and cached input), output multipliers past `long_context_input`


def _rates(
    m: Model, tier: str, input_tokens: int = 0
) -> tuple[float, float, float | None]:
    """(input, output, cached input) per 1M tokens on a service tier, for a request of `input_tokens`."""
    if tier != "flex":
        rate_in, rate_out, rate_cached = m.input, m.output, m.cached_input
    elif not m.flex or m.batch_input is None or m.batch_output is None:
        raise ValueError(f"{m.model} has no flex tier in the model table")
    else:
        cached = m.cached_input / 2 if m.cached_input is not None else None
        rate_in, rate_out, rate_cached = m.batch_input, m.batch_output, cached
    if m.long_context_input is not None and input_tokens > m.long_context_input:
        f_in, f_out = LONG_CONTEXT
        rate_in, rate_out = rate_in * f_in, rate_out * f_out
        rate_cached = rate_cached * f_in if rate_cached is not None else None
    return rate_in, rate_out, rate_cached


CACHE_WRITE = (1.25, 2.5)  # input multipliers for 30-minute and 12-hour cache writes


def cost(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    batch: bool = False,
    tier: str = "default",
    cache_write_tokens: int = 0,
    cache_write_12h_tokens: int = 0,
    provider: str | None = None,
) -> float | None:
    """Cost in USD, with cached input tokens at the cached price when the table has one, and cache writes at
    `CACHE_WRITE` times input on models that bill them.

    `input_tokens` includes the cached and written ones; `cache_write_tokens` includes the 12-hour writes;
    `output_tokens` includes reasoning tokens.
    Returns None when the model has no price.
    """
    m = lookup(model_id, provider=provider)
    if m is None:
        return None
    if batch:
        if m.batch_input is None or m.batch_output is None:
            return None
        return (input_tokens * m.batch_input + output_tokens * m.batch_output) / 1e6
    rate_in, rate_out, rate_cached = _rates(m, tier, input_tokens)
    cached = min(cached_tokens, input_tokens) if rate_cached is not None else 0
    writes = min(cache_write_tokens, input_tokens - cached) if m.cache_writes else 0
    writes_12h = min(cache_write_12h_tokens, writes)
    w30, w12 = CACHE_WRITE
    return (
        (input_tokens - cached - writes) * rate_in
        + cached * (rate_cached if rate_cached is not None else rate_in)
        + (writes - writes_12h) * rate_in * w30
        + writes_12h * rate_in * w12
        + output_tokens * rate_out
    ) / 1e6


def worst_case(
    model_id: str,
    input_bytes: int,
    max_tokens: int,
    n: int = 1,
    tier: str = "default",
    provider: str | None = None,
) -> float | None:
    """Upper bound on one call's cost: every request byte as an uncached input token, plus
    `max_tokens` of output for each of `n` completions, at list price on `tier`."""
    m = lookup(model_id, provider=provider)
    if m is None:
        return None
    rate_in, rate_out, _ = _rates(m, tier, input_bytes)
    return (input_bytes * rate_in * n + max_tokens * rate_out * n) / 1e6
