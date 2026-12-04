"""OpenAI provider via direct SDK with HTTP/2.

Also used by Together and local (OpenAI-compatible API).
Client creation is handled by _registry.py; this module provides
call() and call_messages_sync() on Chat Completions, their Responses API
counterparts, and shared response helpers.
"""

import re


_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks (and unclosed <think>) from model output."""
    text = _THINK_RE.sub("", text)
    text = _THINK_UNCLOSED_RE.sub("", text)
    return text.strip()


def model_id(model: str) -> str:
    """'openai/gpt-4.1-nano' -> 'gpt-4.1-nano'"""
    return model.removeprefix("openai/")


# --- Shared helpers for call() and call_messages_sync() ---

_REASONING_PREFIXES = ("o1", "o3", "o4")
_MAX_COMPLETION_PREFIXES = ("gpt-5", "gpt-6", "o1", "o3", "o4")

# Qwen3.5 recommended sampling parameters (model thinks by default)
# Thinking general:           temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5  [DEFAULT]
# Thinking coding (WebDev):   temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0
# Instruct (non-thinking) general:  temperature=0.7, top_p=0.8,  top_k=20, min_p=0.0, presence_penalty=1.5
# Instruct (non-thinking) reasoning: temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5
# All modes: repetition_penalty=1.0, max_tokens=32768 (81920 for hard math/code)
# <think>...</think> stripping already handled by strip_thinking()
_QWEN35_DEFAULTS = {
    "temperature": 1.0,
    "top_p": 0.95,
    "presence_penalty": 1.5,
    "max_tokens": 32768,
}
_QWEN35_EXTRA_DEFAULTS = {
    "top_k": 20,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
}


def _is_qwen35(mid: str) -> bool:
    return "qwen3.5" in mid.lower()


def _prepare_kwargs(mid: str, kwargs: dict) -> dict:
    """Normalize kwargs for reasoning model compatibility."""
    kwargs = dict(kwargs)

    # Newer OpenAI models require max_completion_tokens instead of max_tokens.
    # The caller's limit is passed through unchanged; reasoning tokens count
    # toward it, so small limits can yield empty output on reasoning models.
    if any(mid.startswith(p) for p in _MAX_COMPLETION_PREFIXES):
        if "max_completion_tokens" in kwargs:
            kwargs.pop("max_tokens", None)
        elif "max_tokens" in kwargs:
            kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")

    # Reasoning models reject temperature
    if any(mid.startswith(p) for p in _REASONING_PREFIXES):
        kwargs.pop("temperature", None)

    # Qwen3.5: inject recommended defaults (user-provided values take precedence)
    if _is_qwen35(mid):
        for k, v in _QWEN35_DEFAULTS.items():
            kwargs.setdefault(k, v)
        extra = kwargs.get("extra_body") or {}
        for k, v in _QWEN35_EXTRA_DEFAULTS.items():
            if k not in kwargs and k not in extra:
                extra[k] = v
        if extra:
            kwargs["extra_body"] = extra

    return kwargs


def _parse_response(mid: str, response) -> tuple[list[str], dict]:
    """Extract texts and usage from OpenAI API response."""
    texts = [c.message.content or "" for c in response.choices]
    if not texts:
        texts = [""]

    # Strip <think> blocks when server hasn't already parsed them into
    # reasoning_content (i.e. vLLM without --enable-reasoning).
    has_reasoning_field = any(
        getattr(c.message, "reasoning_content", None) for c in response.choices
    )
    if not has_reasoning_field:
        texts = [strip_thinking(t) if "<think>" in t else t for t in texts]
    else:
        texts = [t.strip() for t in texts]

    usage: dict = {}
    if response.usage:
        usage["input_tokens"] = response.usage.prompt_tokens or 0
        usage["output_tokens"] = response.usage.completion_tokens or 0
        details = getattr(response.usage, "prompt_tokens_details", None)
        if details:
            usage["cached_tokens"] = getattr(details, "cached_tokens", 0) or 0
            _add_cache_writes(usage, details)
        out_details = getattr(response.usage, "completion_tokens_details", None)
        reasoning = (
            getattr(out_details, "reasoning_tokens", None) if out_details else None
        )
        if isinstance(reasoning, int):
            usage["reasoning_tokens"] = reasoning
        _add_tier(usage, response)

    return texts, usage


def _add_cache_writes(usage: dict, details) -> None:
    """Prompt-cache writes: `cache_write_tokens` (all lifetimes) and, on the Responses API, the 12-hour part."""
    writes = getattr(details, "cache_write_tokens", None)
    if isinstance(writes, int) and writes:
        usage["cache_write_tokens"] = writes
    by_ttl = getattr(details, "cache_write_tokens_details", None)
    writes_12h = getattr(by_ttl, "ttl_12h_tokens", None) if by_ttl else None
    if isinstance(writes_12h, int) and writes_12h:
        usage["cache_write_12h_tokens"] = writes_12h


def _add_tier(usage: dict, response) -> None:
    """Record the service tier the response reports it ran on (OpenAI only).

    Called only beside token counts: a usage dict holding just the tier would read as a priced success.
    """
    tier = getattr(response, "service_tier", None)
    if isinstance(tier, str):
        usage["service_tier"] = tier


# --- Responses API ---

_PART_TYPES = {"user": "input_text", "system": "input_text", "assistant": "output_text"}


def _text_of(content) -> str:
    """Plain text of a chat message's content: a string or a list of text parts."""
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if p.get("type") == "text")


def _responses_message(m: dict) -> dict:
    """A chat message as a Responses input item; chat `text` parts become input or output text parts."""
    content = m.get("content")
    if not isinstance(content, list):
        return m
    kind = _PART_TYPES.get(m.get("role"), "input_text")
    parts = [{**p, "type": kind} if p.get("type") == "text" else p for p in content]
    return {**m, "content": parts}


def _responses_kwargs(mid: str, messages: list[dict], kwargs: dict) -> dict:
    """Translate Chat Completions-style arguments to one Responses API request.

    System messages become `instructions`; the rest is `input`. Responses returns one
    completion, so n > 1 is refused. Nothing is stored server-side unless `store` is given.
    """
    kwargs = dict(kwargs)
    if (kwargs.pop("n", None) or 1) > 1:
        raise ValueError(
            "the Responses API returns one completion; use n=1 or api='chat'"
        )
    for key in ("max_tokens", "max_completion_tokens"):
        if key in kwargs:
            kwargs["max_output_tokens"] = kwargs.pop(key)
    if (effort := kwargs.pop("reasoning_effort", None)) is not None:
        kwargs["reasoning"] = {**kwargs.get("reasoning", {}), "effort": effort}
    if (fmt := kwargs.pop("response_format", None)) is not None:
        if fmt.get("type") == "json_schema":
            fmt = {"type": "json_schema", **fmt["json_schema"]}
        kwargs["text"] = {**kwargs.get("text", {}), "format": fmt}
    if any(mid.startswith(p) for p in _REASONING_PREFIXES):
        kwargs.pop("temperature", None)
    kwargs.setdefault("store", False)
    system = [_text_of(m["content"]) for m in messages if m.get("role") == "system"]
    if system:
        kwargs["instructions"] = "\n\n".join(system)
    kwargs["input"] = [
        _responses_message(m) for m in messages if m.get("role") != "system"
    ]
    return kwargs


def _parse_responses(response) -> tuple[list[str], dict]:
    usage: dict = {}
    u = response.usage
    if u:
        usage["input_tokens"] = u.input_tokens or 0
        usage["output_tokens"] = u.output_tokens or 0
        details = getattr(u, "input_tokens_details", None)
        if details:
            usage["cached_tokens"] = getattr(details, "cached_tokens", 0) or 0
            _add_cache_writes(usage, details)
        out_details = getattr(u, "output_tokens_details", None)
        reasoning = (
            getattr(out_details, "reasoning_tokens", None) if out_details else None
        )
        if isinstance(reasoning, int):
            usage["reasoning_tokens"] = reasoning
        _add_tier(usage, response)
    return [response.output_text or ""], usage


async def call_responses(client, model_id: str, messages: list[dict], **kwargs):
    """Async Responses API call. Returns (texts, usage)."""
    response = await client.responses.create(
        model=model_id, **_responses_kwargs(model_id, messages, kwargs)
    )
    return _parse_responses(response)


def call_responses_sync(client, model_id: str, messages: list[dict], **kwargs):
    """Sync Responses API call. Returns (texts, usage, response)."""
    response = client.responses.create(
        model=model_id, **_responses_kwargs(model_id, messages, kwargs)
    )
    return *_parse_responses(response), response


# --- Public API ---


async def call(
    client,
    model_id: str,
    prompt: str,
    system_prompt: str = "",
    **kwargs,
):
    """Returns (texts: list[str], usage: dict)."""
    kwargs = _prepare_kwargs(model_id, kwargs)

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    response = await client.chat.completions.create(
        model=model_id, messages=messages, **kwargs
    )

    return _parse_response(model_id, response)


def call_messages_sync(client, model_id: str, messages: list, **kwargs):
    """Sync chat completion with pre-built messages. Returns (texts, usage, response)."""
    kwargs = _prepare_kwargs(model_id, kwargs)
    response = client.chat.completions.create(
        model=model_id, messages=messages, **kwargs
    )
    return *_parse_response(model_id, response), response
