"""OpenAI provider via direct SDK with HTTP/2.

Also used by Together and local (OpenAI-compatible API).
Client creation is handled by _registry.py; this module provides
call(), call_messages_sync(), and shared response helpers.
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
_MAX_COMPLETION_PREFIXES = ("gpt-5", "o1", "o3", "o4")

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
    if "max_tokens" in kwargs and "max_completion_tokens" not in kwargs:
        if any(mid.startswith(p) for p in _MAX_COMPLETION_PREFIXES):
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
        out_details = getattr(response.usage, "completion_tokens_details", None)
        reasoning = (
            getattr(out_details, "reasoning_tokens", None) if out_details else None
        )
        if isinstance(reasoning, int):
            usage["reasoning_tokens"] = reasoning

    return texts, usage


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
    """Sync chat completion with pre-built messages. Returns (texts, usage)."""
    kwargs = _prepare_kwargs(model_id, kwargs)
    response = client.chat.completions.create(
        model=model_id, messages=messages, **kwargs
    )

    return _parse_response(model_id, response)
