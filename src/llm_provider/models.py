"""Model table: per-route list prices (USD per 1M tokens), default max_tokens, and reasoning flag.

`models.csv` holds one row per (provider, model id).
Prices are list prices; `default_max_tokens` is about twice the observed p99 output length,
at least 16384 for reasoning models, and is sent to the provider as the real output limit.
A model missing from the table has no price, so paid calls to it are refused.
"""

import csv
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
            )
    return table


MODELS: dict[str, Model] = _load()


def is_free(model_id: str) -> bool:
    """OpenRouter `:free` routes and `openrouter/free` cost nothing."""
    return model_id.endswith(":free") or model_id == "openrouter/free"


def lookup(model_id: str) -> Model | None:
    if is_free(model_id):
        return Model("free", model_id, 0.0, 0.0, 0.0, None, None, 4096, False)
    return MODELS.get(model_id)


def cost(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    batch: bool = False,
) -> float | None:
    """Cost in USD, with cached input tokens at the cached price when the table has one.

    `input_tokens` includes the cached ones; `output_tokens` includes reasoning tokens.
    Returns None when the model has no price.
    """
    m = lookup(model_id)
    if m is None:
        return None
    if batch:
        if m.batch_input is None or m.batch_output is None:
            return None
        return (input_tokens * m.batch_input + output_tokens * m.batch_output) / 1e6
    cached = min(cached_tokens, input_tokens) if m.cached_input is not None else 0
    cached_price = m.cached_input if m.cached_input is not None else m.input
    return (
        (input_tokens - cached) * m.input
        + cached * cached_price
        + output_tokens * m.output
    ) / 1e6


def worst_case(
    model_id: str, input_bytes: int, max_tokens: int, n: int = 1
) -> float | None:
    """Upper bound on one call's cost: every request byte as an uncached input token, plus
    `max_tokens` of output for each of `n` completions, at list price."""
    m = lookup(model_id)
    if m is None:
        return None
    return (input_bytes * m.input * n + max_tokens * m.output * n) / 1e6
