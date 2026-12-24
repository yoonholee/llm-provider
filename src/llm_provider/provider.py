"""LLM class: per-provider routing, async batching, and capped, ledgered calls."""

import asyncio
import functools
import json
import logging
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_provider import caps, models
from llm_provider.providers import (
    _registry as registry,
    anthropic_api,
    gemini,
    openai_api,
)

log = logging.getLogger(__name__)

# --- Adaptive concurrency ---

_MIN_CONCURRENCY = 4
_MAX_RETRIES = 5
_BASE_DELAY = 2.0  # seconds
# Back off when remaining requests drops below this fraction of the limit.
# At 10%, with 30k RPM limit, that's 3000 left -- enough for ~50 RPS.
# Below this threshold, scale window proportionally to remaining/threshold.
_HEADER_BACKOFF_THRESHOLD = 0.10


class _AdaptiveSemaphore:
    """Semaphore with header-aware early warning + AIMD fallback.

    When rate-limit headers are available (OpenAI):
      - on_headers(remaining, limit): preemptive backoff when remaining < 10% of limit.
        Above threshold -> AIMD grow as normal. Below -> scale proportionally.
    When no headers (Gemini, Together, etc.):
      - on_success(): window += 1 (AIMD additive increase)
    Always:
      - on_rate_limit(): window //= 2 (hard 429 overrides everything)
    """

    def __init__(self, initial: int):
        self._max = initial
        self._window = initial
        self._sem = asyncio.Semaphore(initial)
        self._has_header_signal = False

    def rebind(self):
        """Recreate the inner Semaphore for the current event loop.

        asyncio.Semaphore binds to a loop on first contended acquire().
        Since generate() uses asyncio.run() (new loop each call), the old
        semaphore becomes unusable. This preserves adaptive state (window,
        max, header flag) while creating a fresh semaphore.
        """
        self._sem = asyncio.Semaphore(self._window)

    async def acquire(self):
        await self._sem.acquire()

    def release(self):
        self._sem.release()

    def on_headers(self, remaining: int, limit: int):
        """Header-based early warning. Only backs off when remaining is scarce."""
        if limit <= 0:
            return
        self._has_header_signal = True
        ratio = remaining / limit
        if ratio >= _HEADER_BACKOFF_THRESHOLD:
            # Plenty of headroom -- let AIMD grow normally
            if self._window < self._max:
                self._window = min(self._window + 1, self._max)
                self._sem.release()
        else:
            # Scarce: scale proportionally within the danger zone
            # ratio=0.10 -> full max, ratio=0 -> MIN_CONCURRENCY
            scale = ratio / _HEADER_BACKOFF_THRESHOLD
            target = int(_MIN_CONCURRENCY + scale * (self._max - _MIN_CONCURRENCY))
            self._adjust_window(target)

    def on_success(self):
        """AIMD additive increase -- only when no header signals are flowing."""
        if self._has_header_signal:
            return
        if self._window < self._max:
            self._window = min(self._window + 1, self._max)
            self._sem.release()

    def on_rate_limit(self):
        """Hard 429 signal -- always halves, overrides headers."""
        new = max(self._window // 2, _MIN_CONCURRENCY)
        self._adjust_window(new)

    def _adjust_window(self, target: int):
        """Shared grow/shrink logic. Centralizes _value mutation."""
        target = max(target, _MIN_CONCURRENCY)
        target = min(target, self._max)
        if target == self._window:
            return
        if target > self._window:
            # Grow: release extra permits
            grow = target - self._window
            for _ in range(grow):
                self._sem.release()
        else:
            # Shrink: drain permits
            shrink = self._window - target
            for _ in range(shrink):
                if self._sem._value > 0:  # noqa: SLF001
                    self._sem._value -= 1  # noqa: SLF001
            # If we couldn't drain enough (permits in flight), at least track the target
        self._window = target

    @property
    def window(self):
        return self._window


# --- Provider detection ---

_OPENAI_PREFIXES = registry._OPENAI_PREFIXES


def _is_gemini(model: str) -> bool:
    return model.startswith("gemini/")


def _is_anthropic(model: str) -> bool:
    return model.startswith(anthropic_api.PREFIX)


def _is_openai(model: str) -> bool:
    m = model.removeprefix("openai/")
    return any(m.startswith(p) for p in _OPENAI_PREFIXES)


def _status(exc: BaseException) -> int | None:
    """HTTP status of an SDK error: .status_code (OpenAI, Anthropic), .code (google.genai), or .status."""
    for attr in ("status_code", "status", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    return None


def _is_rate_limit(exc: BaseException) -> bool:
    return type(exc).__name__ == "RateLimitError" or _status(exc) == 429


def _parse_retry_after(exc: Exception) -> float | None:
    """Parse server-suggested retry delay from error message.

    Gemini errors include 'Please retry in 27.39s' in the message.
    """
    msg = getattr(exc, "message", None) or str(exc)
    m = re.search(r"retry in ([\d.]+)s", msg)
    return float(m.group(1)) if m else None


def _run_async(coro):
    """Run a coroutine from sync code, including inside an already running loop (notebooks)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import nest_asyncio

    nest_asyncio.apply()
    return asyncio.get_event_loop().run_until_complete(coro)


def _billed(exc: BaseException) -> bool | None:
    """False when the provider cannot have billed the request; None when unknown.

    Rate limits, client errors, and server errors come back as an error response with no
    completion, and a connection that never opened sent nothing. A timeout (408, a 504 from a
    gateway, or a client timeout) or a dropped connection may have been billed, so it stays unknown.
    """
    if _is_rate_limit(exc):
        return False
    status = _status(exc)
    if status is not None and 400 <= status < 600 and status not in (408, 504):
        return False
    cause = exc
    while cause is not None:
        if type(cause).__name__ in ("ConnectError", "ConnectTimeout"):
            return False
        cause = cause.__cause__ or cause.__context__
    return None


_TRANSIENT_ERRORS = (
    "APIConnectionError",
    "APITimeoutError",
    "ConnectError",
    "ConnectTimeout",
    "ReadError",
    "ReadTimeout",
    "RemoteProtocolError",
)


def _is_transient(exc: BaseException) -> bool:
    """Worth retrying besides a 429: a timeout, conflict, or server error status, or a failed connection."""
    status = _status(exc)
    if status is not None:
        return status in (408, 409) or 500 <= status < 600
    cause = exc
    while cause is not None:
        if type(cause).__name__ in _TRANSIENT_ERRORS:
            return True
        cause = cause.__cause__ or cause.__context__
    return False


def _is_flex_capacity(exc: BaseException) -> bool:
    """OpenAI's 429 `resource_unavailable`: flex had no capacity and nothing was billed."""
    if _status(exc) != 429:
        return False
    text = f"{getattr(exc, 'code', '')} {exc}".lower()
    return "resource_unavailable" in text or "resource unavailable" in text


_FLEX_TIMEOUT_S = 900.0  # OpenAI's flex guide asks for a 15 minute timeout
_MAX_TOKEN_KEYS = ("max_tokens", "max_completion_tokens", "max_output_tokens")
_IN_FLIGHT_WAIT_S = 0.05
_warned_untagged = False


@dataclass
class Completion:
    """One call's reply: its text, billed usage, the tier it ran on, its cost, and the raw SDK response
    (None on the Gemini and Anthropic routes). `cache_write_tokens` counts prompt-cache writes of every lifetime."""

    text: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    tier: str
    cost: float | None
    response: Any = None
    cache_write_tokens: int = 0


def _default_run() -> str:
    global _warned_untagged
    run = os.environ.get("LLM_RUN")
    if run:
        return run
    run = f"untagged/{Path(sys.argv[0]).stem or 'python'}"
    if not _warned_untagged:
        _warned_untagged = True
        log.warning("no run tag (LLM_RUN or run=); ledger rows go under %r", run)
    return run


class LLM:
    """Thin wrapper with async batching, per-key caps, and a per-machine call ledger.

    Routes to the optimal SDK per provider:
      - Gemini (gemini/*): native google.genai SDK with streaming
      - Anthropic (anthropic/*): native anthropic SDK
      - OpenAI (gpt-*, o1*, etc.): direct SDK with HTTP/2
      - xAI (xai/*), Meta Muse (meta/*), Together (together_ai/*), SambaNova (sambanova/*),
        OpenRouter (openrouter/*): OpenAI-compatible APIs
      - Local (local/*): OpenAI-compatible API on localhost, unmetered

    `api="responses"` sends OpenAI calls to the Responses API instead of Chat Completions.
    `service_tier="flex"` on a call bills at flex prices, waits up to 15 minutes, and resends
    once on the default tier when flex has no capacity.
    Calls are retried on 429s, 5xx, 408, 409, and failed connections.

    Every metered call books its worst-case cost against the key's daily cap and the run's cap
    before it is sent, and settles to the billed cost afterwards (see caps.py).
    Token counts and cost are also accumulated on the instance.
    """

    def __init__(
        self,
        model: str,
        max_concurrent: int = 32,
        max_retries: int = 2,
        run: str | None = None,
        run_cap_usd: float | None = None,
        api: str = "chat",
    ):
        if api not in ("chat", "responses"):
            raise ValueError(f"unknown api {api!r}; one of 'chat', 'responses'")
        if api == "responses" and not _is_openai(model):
            raise ValueError(f"{model}: the Responses API is only on OpenAI models")
        self.model = model
        self.api = api
        self.max_concurrent = max_concurrent
        self.max_retries = max_retries
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cached_tokens = 0
        self.total_cost = 0.0
        self.unpriced_calls = 0
        self._sync_client = None
        self._sem = _AdaptiveSemaphore(max_concurrent)
        self._provider = None
        self._native = None  # gemini or anthropic_api module for native-SDK routes

        if _is_gemini(model):
            self._native = gemini
            self._keys = gemini.api_keys()
            self._route_id = gemini.model_id(model)
            self._provider_name: str | None = "gemini"
            self.metered = True
        elif _is_anthropic(model):
            self._native = anthropic_api
            self._keys = anthropic_api.api_keys()
            self._route_id = anthropic_api.model_id(model)
            self._provider_name = "anthropic"
            self.metered = True
        else:
            self._provider = registry.detect(model)
            if self._provider is None:
                raise ValueError(f"no provider route for model {model!r}")
            self._keys = self._provider.api_keys()
            self._route_id = self._provider.model_id(model)
            self._provider_name = getattr(self._provider, "name", None)
            self.metered = self._provider.metered

        self._client = self._new_async_client()
        self._client_loop = (
            None  # the event loop the async client's connections belong to
        )

        self.run = run or _default_run()
        env_cap = os.environ.get("LLM_RUN_CAP_USD")
        self.run_cap_usd = (
            run_cap_usd
            if run_cap_usd is not None
            else (float(env_cap) if env_cap else None)
        )

    def _new_async_client(self):
        if self._native is gemini:
            return gemini.create_client(self._keys)
        if self._native is anthropic_api:
            return anthropic_api.create_async_client(self._keys, self.max_retries)
        return self._provider.create_async_client(
            self._keys,
            max_retries=self.max_retries,
            on_headers=self._sem.on_headers if self._provider.http2 else None,
        )

    def _bind_async_client(self):
        """generate() runs each batch in a new event loop, and pooled connections from a closed
        loop fail with "Event loop is closed", so each new loop gets a fresh async client."""
        loop = asyncio.get_running_loop()
        if self._client_loop is not None and self._client_loop is not loop:
            self._client = self._new_async_client()
        self._client_loop = loop

    def close(self):
        """Close underlying HTTP clients to prevent connection leaks."""
        from llm_provider.providers._pool import ClientPool

        async_client = getattr(self, "_client", None)
        if isinstance(async_client, ClientPool):
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                asyncio.run(async_client.aclose_all())
            else:
                loop.create_task(async_client.aclose_all())
        if isinstance(self._sync_client, ClientPool):
            self._sync_client.close_all()
        self._sync_client = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # --- Metering ---

    def _with_max_tokens(self, kwargs: dict) -> tuple[dict, int | None]:
        """Set one canonical max_tokens (the caller's, else the model table's default)."""
        kwargs = dict(kwargs)
        given = [kwargs.pop(k) for k in _MAX_TOKEN_KEYS if kwargs.get(k) is not None]
        if given:
            kwargs["max_tokens"] = given[0]
        elif self.metered:
            m = models.lookup(self._route_id, provider=self._provider_name)
            if m is not None:
                kwargs["max_tokens"] = m.default_max_tokens
        return kwargs, kwargs.get("max_tokens")

    def _with_tier(self, kwargs: dict) -> tuple[dict, str]:
        """The requested service tier; flex is refused before sending on a model without it,
        and gets OpenAI's recommended 15 minute timeout unless the caller set one."""
        if kwargs.get("service_tier") != "flex":
            return kwargs, "default"
        m = models.lookup(self._route_id, provider=self._provider_name)
        if not _is_openai(self.model) or m is None or not m.flex:
            raise ValueError(f"{self.model}: no flex tier in the model table")
        return {"timeout": _FLEX_TIMEOUT_S, **kwargs}, "flex"

    def _key_value(self, client) -> str | None:
        from llm_provider.providers._pool import ClientPool

        if not self.metered:
            return None
        if isinstance(client, ClientPool):
            return self._keys[client.index]
        return self._keys[0]

    def _worst(
        self, request: dict, max_tokens: int | None, n: int, tier: str = "default"
    ) -> float:
        if max_tokens is None:
            raise caps.BudgetExceeded(
                f"{self.model}: no max_tokens and no model-table default"
            )
        nbytes = len(json.dumps(request, ensure_ascii=False).encode())
        extra = self._provider.uncapped_reasoning_tokens if self._provider else 0
        worst = models.worst_case(
            self._route_id,
            nbytes,
            max_tokens + extra,
            n,
            tier=tier,
            provider=self._provider_name,
        )
        if worst is None:
            raise caps.BudgetExceeded(f"{self.model}: no price in the model table")
        return worst

    def _try_book(self, key_value: str | None, worst: float) -> "caps.Booking | None":
        """A booking, or None while the key is at its in-flight limit (callers wait and retry)."""
        return caps.book(
            key_value=key_value,
            run=self.run,
            worst_usd=worst,
            run_cap_usd=self.run_cap_usd,
        )

    def _book_sync(self, key_value: str | None, worst: float) -> "caps.Booking":
        while (b := self._try_book(key_value, worst)) is None:
            time.sleep(_IN_FLIGHT_WAIT_S * (1 + random.random()))
        return b

    async def _book(self, key_value: str | None, worst: float) -> "caps.Booking":
        while (b := await asyncio.to_thread(self._try_book, key_value, worst)) is None:
            await asyncio.sleep(_IN_FLIGHT_WAIT_S * (1 + random.random()))
        return b

    def _cooldown_s(self, key_value: str | None) -> float:
        if key_value is None:
            return 0.0
        return max(
            0.0, (caps.cooldown_until(caps.key_id(key_value)) - caps.now_ms()) / 1000
        )

    def _normalize(self, usage: dict) -> dict:
        """Billed output tokens include reasoning; xAI reports reasoning outside completion_tokens."""
        usage = dict(usage)
        reasoning = usage.pop("reasoning_tokens", 0)
        if (
            self._provider is not None
            and self._provider.uncapped_reasoning_tokens
            and reasoning
        ):
            usage["output_tokens"] = usage.get("output_tokens", 0) + reasoning
        return usage

    def _account(self, usage: dict, tier: str = "default") -> float | None:
        """Add a call's usage to the totals; cost is at the tier the response reports, else `tier`."""
        if "service_tier" in usage:
            tier = "flex" if usage["service_tier"] == "flex" else "default"
        self.total_input_tokens += usage.get("input_tokens", 0)
        self.total_output_tokens += usage.get("output_tokens", 0)
        self.total_cached_tokens += usage.get("cached_tokens", 0)
        if not self.metered:
            return None
        c = models.cost(
            self._route_id,
            usage.get("input_tokens", 0),
            usage.get("output_tokens", 0),
            usage.get("cached_tokens", 0),
            tier=tier,
            cache_write_tokens=usage.get("cache_write_tokens", 0),
            cache_write_12h_tokens=usage.get("cache_write_12h_tokens", 0),
            provider=self._provider_name,
        )
        if c is None:
            if usage:
                self.unpriced_calls += 1
        else:
            self.total_cost += c
        return c

    def _settle_kwargs(
        self, request, usage=None, texts=None, cost=None, error=None
    ) -> dict:
        """Arguments for caps.settle. A success without a priced usage report settles at the worst case."""
        return dict(
            model=self.model,
            cost=cost if usage else None,
            usage=usage,
            error=error,
            billed=None if error is None else _billed(error),
            request=request,
            response=None if texts is None else {"texts": texts},
        )

    def _print_usage(self, before: tuple, t0: float, silent: bool) -> None:
        """One line of tokens, cost, and throughput for the calls since `before` was taken."""
        d_in, d_out, d_cached = (
            self.total_input_tokens - before[0],
            self.total_output_tokens - before[1],
            self.total_cached_tokens - before[2],
        )
        d_cost = self.total_cost - before[3]
        if silent or d_out <= 0:
            return
        elapsed = time.monotonic() - t0
        tps = d_out / elapsed if elapsed > 0 else 0
        cost_str = f" ${d_cost:.4f}" if d_cost > 0 else ""
        cache_str = f" ({d_cached} cached)" if d_cached > 0 else ""
        print(f"  {d_in} in{cache_str} | {d_out} out |{cost_str} {tps:.0f} tok/s")

    def _totals(self) -> tuple:
        return (
            self.total_input_tokens,
            self.total_output_tokens,
            self.total_cached_tokens,
            self.total_cost,
        )

    # --- generate() ---

    def generate(
        self,
        prompts: str | list[str],
        system_prompt: str | None = None,
        silent: bool = False,
        n: int = 1,
        **kwargs: Any,
    ) -> list[list[str]]:
        """Generate completions. Returns list of response lists (one per prompt).

        Args:
            n: Number of completions per prompt (default 1).
        """
        prompt_list = [prompts] if isinstance(prompts, str) else prompts
        if n > 1:
            kwargs["n"] = n

        before, t0 = self._totals(), time.monotonic()
        results = _run_async(self._batch(prompt_list, system_prompt or "", **kwargs))
        self._print_usage(before, t0, silent)
        return results

    async def _batch(
        self, prompts: list[str], system_prompt: str, **kwargs
    ) -> list[list[str]]:
        self._sem.rebind()
        self._bind_async_client()
        sem = self._sem

        async def run_one(prompt: str) -> list[str]:
            call_kwargs = dict(
                kwargs
            )  # a flex fallback drops service_tier for later retries
            for attempt in range(_MAX_RETRIES + 1):
                await sem.acquire()
                try:
                    result = await self._call(prompt, system_prompt, call_kwargs)
                    sem.on_success()
                    return result
                except Exception as e:
                    rate_limited = _is_rate_limit(e)
                    if rate_limited:
                        sem.on_rate_limit()
                        if hasattr(self._client, "rotate") and self._client.rotate():
                            log.info("429 [%s] rotated to next API key", self.model)
                    if rate_limited or _is_transient(e):
                        if attempt < _MAX_RETRIES:
                            server_delay = _parse_retry_after(e)
                            backoff = _BASE_DELAY * (2**attempt)
                            delay = max(server_delay or 0, backoff) + random.uniform(
                                1, 5
                            )
                            log.warning(
                                "%s [%s] attempt %d/%d (window=%d) waiting %.0fs | %s",
                                _status(e) or type(e).__name__,
                                self.model,
                                attempt + 1,
                                _MAX_RETRIES,
                                sem.window,
                                delay,
                                getattr(e, "message", str(e))[:120],
                            )
                            await asyncio.sleep(delay)
                            continue
                    raise
                finally:
                    sem.release()

        return await asyncio.gather(*[run_one(p) for p in prompts])

    async def _send(self, prompt: str, system_prompt: str, kwargs: dict):
        if self.api == "responses":
            messages = (
                [{"role": "system", "content": system_prompt}] if system_prompt else []
            )
            messages.append({"role": "user", "content": prompt})
            return await openai_api.call_responses(
                self._client, self._route_id, messages, **kwargs
            )
        if self._native is not None:
            return await self._native.call(
                self._client, self.model, prompt, system_prompt, **kwargs
            )
        kw = (
            self._provider.inject_kwargs(kwargs)
            if self._provider.inject_kwargs
            else kwargs
        )
        return await openai_api.call(
            self._client, self._route_id, prompt, system_prompt, **kw
        )

    async def _call(
        self, prompt: str, system_prompt: str, call_kwargs: dict
    ) -> list[str]:
        """One call; on flex with no capacity, removes service_tier from `call_kwargs` and resends."""
        try:
            return await self._call_once(prompt, system_prompt, **call_kwargs)
        except Exception as e:
            if not self._drop_flex(call_kwargs, e):
                raise
            return await self._call_once(prompt, system_prompt, **call_kwargs)

    def _drop_flex(self, call_kwargs: dict, error: Exception) -> bool:
        """True after removing service_tier when `error` says flex had no capacity."""
        if call_kwargs.get("service_tier") != "flex" or not _is_flex_capacity(error):
            return False
        log.warning(
            "flex [%s] has no capacity; resending on the default tier", self.model
        )
        del call_kwargs["service_tier"]
        return True

    async def _call_once(self, prompt: str, system_prompt: str, **kwargs) -> list[str]:
        kwargs, max_tokens = self._with_max_tokens(kwargs)
        kwargs, tier = self._with_tier(kwargs)
        if not self.metered:
            texts, usage = await self._send(prompt, system_prompt, kwargs)
            self._account(self._normalize(usage), tier)
            return texts

        client = self._client
        key_value = self._key_value(client)
        request = {
            "model": self.model,
            "system": system_prompt,
            "prompt": prompt,
            "params": kwargs,
        }
        b = await self._book(
            key_value, self._worst(request, max_tokens, kwargs.get("n", 1) or 1, tier)
        )
        try:
            wait = self._cooldown_s(key_value)
            if wait:
                await asyncio.sleep(wait)
            texts, usage = await self._send(prompt, system_prompt, kwargs)
            usage = self._normalize(usage)
        except BaseException as e:
            if (
                isinstance(e, Exception)
                and _is_rate_limit(e)
                and not _is_flex_capacity(e)
                and key_value
            ):
                delay = _parse_retry_after(e) or _BASE_DELAY
                await asyncio.to_thread(
                    caps.set_cooldown, caps.key_id(key_value), delay
                )
            settle_kw = self._settle_kwargs(request, error=e)
            await asyncio.to_thread(functools.partial(caps.settle, b, **settle_kw))
            raise
        cost = self._account(usage, tier)
        settle_kw = self._settle_kwargs(request, usage, texts, cost)
        await asyncio.to_thread(functools.partial(caps.settle, b, **settle_kw))
        return texts

    # --- chat() — sync, messages-based ---

    def chat(
        self,
        messages: list[dict[str, str]],
        silent: bool = False,
        **kwargs: Any,
    ) -> str:
        """Chat completion with full message history. Returns response string.

        Retries `complete` on 429s, 5xx, 408, 409, and failed connections.
        Fully synchronous: no asyncio/nest_asyncio needed.

        Args:
            messages: List of {"role": ..., "content": ...} dicts.
            silent: If False, prints usage stats.
        """
        before, t0 = self._totals(), time.monotonic()
        call_kwargs = dict(
            kwargs
        )  # a flex fallback drops service_tier for later retries
        for attempt in range(_MAX_RETRIES + 1):
            try:
                reply = self._complete(messages, call_kwargs)
                break
            except Exception as e:
                rate_limited = _is_rate_limit(e)
                if (rate_limited or _is_transient(e)) and attempt < _MAX_RETRIES:
                    client = self._sync_client or self._client
                    if rate_limited and hasattr(client, "rotate") and client.rotate():
                        log.info("429 [%s] rotated to next API key", self.model)
                    server_delay = _parse_retry_after(e)
                    backoff = _BASE_DELAY * (2**attempt)
                    delay = max(server_delay or 0, backoff) + random.uniform(1, 5)
                    log.warning(
                        "%s [%s] chat attempt %d/%d waiting %.0fs | %s",
                        _status(e) or type(e).__name__,
                        self.model,
                        attempt + 1,
                        _MAX_RETRIES,
                        delay,
                        getattr(e, "message", str(e))[:120],
                    )
                    time.sleep(delay)
                    continue
                raise

        self._print_usage(before, t0, silent)
        return reply.text

    def _get_sync_client(self):
        """Lazy-create the sync client on first chat() call (Gemini reuses its pool)."""
        if self._sync_client is not None:
            return self._sync_client
        if _is_gemini(self.model):
            return self._client
        if _is_anthropic(self.model):
            self._sync_client = anthropic_api.create_sync_client(
                self._keys, self.max_retries
            )
        else:
            self._sync_client = self._provider.create_sync_client(
                self._keys,
                max_retries=self.max_retries,
                on_headers=self._sem.on_headers if self._provider.http2 else None,
            )
        return self._sync_client

    def _send_messages_sync(self, client, messages: list[dict], kwargs: dict):
        if self.api == "responses":
            return openai_api.call_responses_sync(
                client, self._route_id, messages, **kwargs
            )
        if self._native is not None:
            return *self._native.call_messages_sync(
                client, self.model, messages, **kwargs
            ), None
        kw = (
            self._provider.inject_kwargs(kwargs)
            if self._provider.inject_kwargs
            else kwargs
        )
        return openai_api.call_messages_sync(client, self._route_id, messages, **kw)

    def complete(self, messages: list[dict], **kwargs: Any) -> Completion:
        """One booked attempt, with no retries at this level, returning the reply with its usage and cost.

        On flex with no capacity, the attempt is resent once on the default tier (`Completion.tier` says
        which tier billed). Callers that keep their own per-attempt records use this instead of `chat`;
        pass `max_retries=0` to `LLM` to turn off the SDK's own retries too.
        """
        return self._complete(messages, kwargs)

    def _complete(self, messages: list[dict], call_kwargs: dict) -> Completion:
        """`complete`; a flex fallback removes service_tier from `call_kwargs` so later retries stay on default."""
        try:
            return self._chat_attempt(messages, **call_kwargs)
        except Exception as e:
            if not self._drop_flex(call_kwargs, e):
                raise
            return self._chat_attempt(messages, **call_kwargs)

    def _chat_attempt(self, messages: list[dict], **kwargs) -> Completion:
        kwargs, max_tokens = self._with_max_tokens(kwargs)
        kwargs, tier = self._with_tier(kwargs)
        client = self._get_sync_client()
        if not self.metered:
            texts, usage, response = self._send_messages_sync(client, messages, kwargs)
            usage = self._normalize(usage)
            cost = self._account(usage, tier)
            return self._completion(texts, usage, tier, cost, response)
        key_value = self._key_value(client)
        request = {"model": self.model, "messages": messages, "params": kwargs}
        b = self._book_sync(
            key_value, self._worst(request, max_tokens, kwargs.get("n", 1) or 1, tier)
        )
        try:
            wait = self._cooldown_s(key_value)
            if wait:
                time.sleep(wait)
            texts, usage, response = self._send_messages_sync(client, messages, kwargs)
            usage = self._normalize(usage)
        except BaseException as e:
            if (
                isinstance(e, Exception)
                and _is_rate_limit(e)
                and not _is_flex_capacity(e)
                and key_value
            ):
                caps.set_cooldown(
                    caps.key_id(key_value), _parse_retry_after(e) or _BASE_DELAY
                )
            caps.settle(b, **self._settle_kwargs(request, error=e))
            raise
        cost = self._account(usage, tier)
        caps.settle(b, **self._settle_kwargs(request, usage, texts, cost))
        return self._completion(texts, usage, tier, cost, response)

    @staticmethod
    def _completion(texts, usage: dict, tier: str, cost, response) -> Completion:
        if "service_tier" in usage:
            tier = "flex" if usage["service_tier"] == "flex" else "default"
        return Completion(
            texts[0],
            usage.get("input_tokens", 0),
            usage.get("output_tokens", 0),
            usage.get("cached_tokens", 0),
            tier,
            cost,
            response,
            usage.get("cache_write_tokens", 0),
        )

    # --- Batch API ---
    # A batch books the worst case of all its requests at batch prices when submitted, and is
    # charged that worst case when retrieved (per-request usage is not parsed yet). If the
    # submitting process exits first, the booking is settled at the same worst case.

    @staticmethod
    def _encode_batch_id(
        provider: str, n_prompts: int, booking: str, raw_id: str
    ) -> str:
        return f"{provider}:{n_prompts}:{booking}:{raw_id}"

    @staticmethod
    def _decode_batch_id(batch_id: str) -> tuple[str, int, str, str]:
        parts = batch_id.split(":", 3)
        return parts[0], int(parts[1]), parts[2], parts[3]

    def _batch_provider(self) -> str:
        if _is_openai(self.model):
            return "openai"
        if _is_gemini(self.model):
            return "gemini"
        if _is_anthropic(self.model):
            return "anthropic"
        raise NotImplementedError(
            f"Batch API not supported for model '{self.model}'. "
            "Supported: gpt-*, o3-*, o4-* (OpenAI), anthropic/* (Anthropic), gemini/* (Gemini)."
        )

    def _batch_client(self):
        from llm_provider.providers._pool import ClientPool

        client = self._get_sync_client()
        return client.current if isinstance(client, ClientPool) else client

    def batch_submit(
        self,
        prompts: str | list[str],
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Submit a batch job. Returns an encoded batch ID."""
        from llm_provider.providers import _batch

        prompt_list = [prompts] if isinstance(prompts, str) else prompts
        provider = self._batch_provider()
        kwargs, max_tokens = self._with_max_tokens(kwargs)
        m = models.lookup(self._route_id, provider=self._provider_name)
        if (
            m is None
            or m.batch_input is None
            or m.batch_output is None
            or max_tokens is None
        ):
            raise caps.BudgetExceeded(
                f"{self.model}: no batch price or max_tokens in the model table"
            )
        nbytes = sum(len(p.encode()) for p in prompt_list) + len(
            (system_prompt or "").encode()
        ) * len(prompt_list)
        worst = (
            nbytes * m.batch_input + max_tokens * len(prompt_list) * m.batch_output
        ) / 1e6
        client = self._batch_client()
        b = self._book_sync(self._key_value(self._get_sync_client()), worst)
        try:
            if provider == "openai":
                kw = openai_api._prepare_kwargs(self._route_id, kwargs)
                raw_id = _batch.openai_submit(
                    client, self._route_id, prompt_list, system_prompt or "", **kw
                )
            elif provider == "anthropic":
                raw_id = _batch.anthropic_submit(
                    client, self._route_id, prompt_list, system_prompt or "", **kwargs
                )
            else:
                raw_id = _batch.gemini_submit(
                    client, self._route_id, prompt_list, system_prompt or "", **kwargs
                )
        except BaseException as e:
            caps.settle(b, model=self.model, cost=None, error=e, billed=_billed(e))
            raise
        return self._encode_batch_id(provider, len(prompt_list), b.id, raw_id)

    def batch_status(self, batch_id: str) -> dict:
        """Check batch job status. Returns {"status": str, "counts": dict}."""
        from llm_provider.providers import _batch

        provider, _, _, raw_id = self._decode_batch_id(batch_id)
        return getattr(_batch, f"{provider}_status")(self._batch_client(), raw_id)

    def batch_retrieve(self, batch_id: str) -> list[list[str]] | None:
        """Retrieve batch results. Returns None if not done, list[list[str]] if done."""
        from llm_provider.providers import _batch

        provider, n_prompts, booking, raw_id = self._decode_batch_id(batch_id)
        results = getattr(_batch, f"{provider}_retrieve")(
            self._batch_client(), raw_id, n_prompts
        )
        if results is not None:
            caps.settle_open(booking, model=self.model)
        return results

    def batch(
        self,
        prompts: str | list[str],
        system_prompt: str | None = None,
        poll_interval: float = 60,
        timeout: float = 86400,
        **kwargs: Any,
    ) -> list[list[str]]:
        """Submit batch, poll until done, retrieve results.

        Batch prices are about half of generate() for supported providers.
        """
        from llm_provider.providers import _batch as _batch_mod

        batch_id = self.batch_submit(prompts, system_prompt, **kwargs)
        _batch_mod.poll_until_done(
            lambda: self.batch_status(batch_id),
            poll_interval=poll_interval,
            timeout=timeout,
        )
        results = self.batch_retrieve(batch_id)
        if results is None:
            raise RuntimeError(f"Batch {batch_id} completed but results unavailable")
        return results


# --- Multi-model parallel ---


def multi_generate(
    models: list[str],
    prompts: str | list[str],
    system_prompt: str | None = None,
    **kwargs: Any,
) -> dict[str, list[list[str]]]:
    """Query multiple models in parallel on the same prompts.

    Returns {model: generate_result} dict.
    Each LLM.generate() handles its own internal batching/concurrency.

    Args:
        models: List of model identifiers.
        prompts: Single prompt or list of prompts (shared across all models).
        system_prompt: Optional system prompt (shared across all models).
        **kwargs: Passed to each LLM.generate().
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    silent = kwargs.pop("silent", False)

    def _run(model: str):
        with LLM(model) as llm:
            result = llm.generate(
                prompts, system_prompt=system_prompt, silent=True, **kwargs
            )
            return model, result, llm.total_cost

    results = {}
    total_cost = 0.0
    t0 = time.monotonic()

    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        futures = {pool.submit(_run, m): m for m in models}
        for future in as_completed(futures):
            model, result, cost = future.result()
            results[model] = result
            total_cost += cost

    if not silent:
        elapsed = time.monotonic() - t0
        cost_str = f" ${total_cost:.4f}" if total_cost > 0 else ""
        print(f"  {len(models)} models |{cost_str} {elapsed:.1f}s")

    return results


def multi_chat(
    models: list[str],
    messages: list[dict[str, str]],
    **kwargs: Any,
) -> dict[str, str]:
    """Query multiple models in parallel with the same messages.

    Returns {model: response_string} dict.

    Args:
        models: List of model identifiers.
        messages: Message history (shared across all models).
        **kwargs: Passed to each LLM.chat().
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    silent = kwargs.pop("silent", False)

    def _run(model: str):
        with LLM(model) as llm:
            result = llm.chat(messages, silent=True, **kwargs)
            return model, result, llm.total_cost

    results = {}
    total_cost = 0.0
    t0 = time.monotonic()

    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        futures = {pool.submit(_run, m): m for m in models}
        for future in as_completed(futures):
            model, result, cost = future.result()
            results[model] = result
            total_cost += cost

    if not silent:
        elapsed = time.monotonic() - t0
        cost_str = f" ${total_cost:.4f}" if total_cost > 0 else ""
        print(f"  {len(models)} models |{cost_str} {elapsed:.1f}s")

    return results
