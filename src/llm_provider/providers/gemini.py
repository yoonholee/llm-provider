"""Gemini provider via the native google.genai SDK with streaming."""

from llm_provider import caps
from llm_provider.providers._pool import ClientPool


def api_keys() -> list[str]:
    keys_str = caps.secret("GEMINI_KEYS") or caps.secret("GEMINI_API_KEY")
    if not keys_str:
        raise ValueError("GEMINI_API_KEY or GEMINI_KEYS required for Gemini models")
    return [k.strip() for k in keys_str.split(",") if k.strip()]


def create_client(keys: list[str]):
    import google.genai as genai

    return ClientPool([genai.Client(api_key=k) for k in keys])


def model_id(model: str) -> str:
    """'gemini/gemini-3-flash-preview' -> 'gemini-3-flash-preview'"""
    return model.removeprefix("gemini/")


# These models answer a zero thinking budget with a 400, so thinking is turned down by level instead.
_NO_ZERO_BUDGET_PREFIXES = ("gemini-3.5-flash-lite",)


def _config(mid: str, system_instruction, kwargs: dict):
    import google.genai.types as types

    kwargs = dict(kwargs)
    thinking_config = kwargs.pop("thinking_config", None)
    if thinking_config is None:
        if mid.startswith(_NO_ZERO_BUDGET_PREFIXES):
            thinking_config = types.ThinkingConfig(thinking_level="minimal")
        else:
            thinking_config = types.ThinkingConfig(thinking_budget=0)
    max_tokens = kwargs.pop("max_tokens", None)
    if max_tokens is None:
        max_tokens = kwargs.pop("max_output_tokens", None)
    temperature = kwargs.pop("temperature", None)
    top_p = kwargs.pop("top_p", None)
    return types.GenerateContentConfig(
        system_instruction=system_instruction or None,
        thinking_config=thinking_config,
        **({"max_output_tokens": max_tokens} if max_tokens is not None else {}),
        **({"temperature": temperature} if temperature is not None else {}),
        **({"top_p": top_p} if top_p is not None else {}),
    )


def _usage(meta) -> dict:
    """Billed usage: thinking tokens bill as output, cached content counts inside the prompt."""
    if meta is None:
        return {}
    return {
        "input_tokens": meta.prompt_token_count or 0,
        "output_tokens": (meta.candidates_token_count or 0)
        + (getattr(meta, "thoughts_token_count", None) or 0),
        "cached_tokens": getattr(meta, "cached_content_token_count", None) or 0,
    }


def _add(a: dict, b: dict) -> dict:
    return {k: a.get(k, 0) + b.get(k, 0) for k in set(a) | set(b)}


async def call(pool, model: str, prompt: str, system_prompt: str = "", **kwargs):
    """Returns (texts: list[str], usage: dict). n > 1 makes n independent calls."""
    import asyncio

    kwargs = dict(kwargs)
    n = kwargs.pop("n", 1)
    mid = model_id(model)
    config = _config(mid, system_prompt, kwargs)

    async def _single_call():
        chunks: list[str] = []
        last_chunk = None
        async for chunk in await pool.current.aio.models.generate_content_stream(
            model=mid, contents=prompt, config=config
        ):
            if chunk.text:
                chunks.append(chunk.text)
            last_chunk = chunk
        return "".join(chunks), _usage(
            last_chunk.usage_metadata if last_chunk else None
        )

    results = await asyncio.gather(*[_single_call() for _ in range(n)])
    usage: dict = {}
    for _, u in results:
        usage = _add(usage, u)
    return [t for t, _ in results], usage


def call_messages_sync(pool, model: str, messages: list, **kwargs):
    """Sync Gemini call with OpenAI-style messages. Returns (texts, usage).

    System messages become system_instruction and assistant turns become role="model".
    """
    import google.genai.types as types

    system_instruction = None
    contents = []
    for msg in messages:
        if msg["role"] == "system":
            system_instruction = msg["content"]
        else:
            role = "model" if msg["role"] == "assistant" else "user"
            contents.append(
                types.Content(role=role, parts=[types.Part(text=msg["content"])])
            )
    response = pool.current.models.generate_content(
        model=model_id(model),
        contents=contents,
        config=_config(model_id(model), system_instruction, kwargs),
    )
    return [response.text or ""], _usage(response.usage_metadata)
