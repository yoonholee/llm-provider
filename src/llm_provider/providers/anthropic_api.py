"""Anthropic provider via the direct anthropic SDK (Messages API)."""

from llm_provider import caps
from llm_provider.providers._pool import ClientPool

PREFIX = "anthropic/"
# anthropic-version 2026-10-21 rejects temperature, top_p, and top_k with a 400, so they are dropped.
_PASSTHROUGH = ("stop_sequences", "thinking", "metadata", "service_tier", "output_config")


def api_keys() -> list[str]:
    keys_str = caps.secret("ANTHROPIC_KEYS") or caps.secret("ANTHROPIC_API_KEY")
    if not keys_str:
        raise ValueError(
            "ANTHROPIC_API_KEY or ANTHROPIC_KEYS required for Anthropic models"
        )
    return [k.strip() for k in keys_str.split(",") if k.strip()]


def create_async_client(keys: list[str], max_retries: int = 2):
    from anthropic import AsyncAnthropic

    return ClientPool(
        [AsyncAnthropic(api_key=k, max_retries=max_retries) for k in keys]
    )


def create_sync_client(keys: list[str], max_retries: int = 2):
    from anthropic import Anthropic

    return ClientPool([Anthropic(api_key=k, max_retries=max_retries) for k in keys])


def model_id(model: str) -> str:
    """'anthropic/claude-opus-5' -> 'claude-opus-5'"""
    return model.removeprefix(PREFIX)


def _split_system(messages: list[dict]) -> tuple[str | None, list[dict]]:
    system = (
        "\n\n".join(m["content"] for m in messages if m["role"] == "system") or None
    )
    return system, [m for m in messages if m["role"] != "system"]


def _params(kwargs: dict) -> dict:
    params = {k: kwargs[k] for k in _PASSTHROUGH if kwargs.get(k) is not None}
    if "stop" in kwargs and kwargs["stop"] is not None:
        stop = kwargs["stop"]
        params["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)
    return params


def _parse(message) -> tuple[str, dict]:
    text = "".join(
        block.text
        for block in message.content
        if getattr(block, "type", None) == "text"
    ).strip()
    u = message.usage
    cache_read = getattr(u, "cache_read_input_tokens", None) or 0
    cache_write = getattr(u, "cache_creation_input_tokens", None) or 0
    usage = {
        "input_tokens": (u.input_tokens or 0) + cache_read + cache_write,
        "output_tokens": u.output_tokens or 0,
        "cached_tokens": cache_read,
    }
    return text, usage


def _add(a: dict, b: dict) -> dict:
    return {k: a.get(k, 0) + b.get(k, 0) for k in set(a) | set(b)}


async def call(pool, model: str, prompt: str, system_prompt: str = "", **kwargs):
    """Returns (texts: list[str], usage: dict). n > 1 makes n independent calls."""
    import asyncio

    n = kwargs.get("n", 1) or 1
    req = {
        "model": model_id(model),
        "max_tokens": kwargs["max_tokens"],
        "messages": [{"role": "user", "content": prompt}],
        **({"system": system_prompt} if system_prompt else {}),
        **_params(kwargs),
    }

    async def _one():
        return _parse(await pool.messages.create(**req))

    results = await asyncio.gather(*[_one() for _ in range(n)])
    usage: dict = {}
    for _, u in results:
        usage = _add(usage, u)
    return [t for t, _ in results], usage


def call_messages_sync(pool, model: str, messages: list, **kwargs):
    """Sync Messages call with OpenAI-style messages. Returns (texts, usage)."""
    system, rest = _split_system(messages)
    message = pool.messages.create(
        model=model_id(model),
        max_tokens=kwargs["max_tokens"],
        messages=rest,
        **({"system": system} if system else {}),
        **_params(kwargs),
    )
    text, usage = _parse(message)
    return [text], usage
