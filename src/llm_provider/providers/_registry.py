"""Provider registry -- config + client factory for OpenAI-compatible providers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable

_OPENAI_PREFIXES = ("gpt-", "o1", "o3", "o4", "chatgpt-")

_OPENROUTER_DEFAULT_PROVIDER = {"sort": "price"}


def _inject_openrouter_kwargs(kwargs: dict) -> dict:
    """Merge default provider config into extra_body if not already set."""
    kwargs = dict(kwargs)
    extra = kwargs.get("extra_body") or {}
    if "provider" not in extra:
        extra = {**extra, "provider": _OPENROUTER_DEFAULT_PROVIDER}
        kwargs["extra_body"] = extra
    return kwargs


@dataclass(frozen=True)
class OpenAICompatProvider:
    """Configuration for an OpenAI-compatible API provider."""

    name: str
    prefix: str
    base_url: str | None = None
    keys_env: str | None = None  # env var for comma-separated key list
    single_key_envs: tuple[str, ...] = ()
    http2: bool = False
    default_api_key: str | None = None  # e.g. "unused" for local
    error_msg: str = ""
    inject_kwargs: Callable[[dict], dict] | None = None
    base_url_env: str | None = None  # env var to override base_url
    # xAI bills reasoning tokens outside completion_tokens and max_tokens does not cap them,
    # so the worst case adds this many reasoning tokens and settling adds the reported ones.
    uncapped_reasoning_tokens: int = 0
    api_model: str | None = None  # explicit upstream model ID when slug differs from API model
    exact: bool = False  # require exact model == prefix match (per-endpoint routes)

    def model_id(self, model: str) -> str:
        """Upstream API model identifier for this route."""
        if self.api_model is not None:
            return self.api_model
        return model.removeprefix(self.prefix)

    @property
    def metered(self) -> bool:
        """Local servers have no key and no price, so their calls skip caps and the ledger."""
        return self.default_api_key is None

    def api_keys(self) -> list[str]:
        """Key values from the secrets file (environment as fallback), in pool order."""
        from llm_provider import caps

        if self.keys_env:
            keys_str = caps.secret(self.keys_env)
            if keys_str:
                keys = [k.strip() for k in keys_str.split(",") if k.strip()]
                if keys:
                    return keys
        for env in self.single_key_envs:
            val = caps.secret(env)
            if val:
                return [val]
        if self.default_api_key is not None:
            return [self.default_api_key]
        raise ValueError(self.error_msg or f"no API key found for {self.name}")

    def _get_base_url(self) -> str | None:
        if self.base_url_env:
            return os.environ.get(self.base_url_env, self.base_url)
        return self.base_url

    def _http_client_kwargs(self, on_headers: Any, is_async: bool) -> dict:
        """Build httpx client kwargs for HTTP/2 and optional header hooks."""
        if not self.http2:
            return {}
        import httpx

        event_hooks: dict = {}
        if on_headers:
            from llm_provider.providers._headers import parse_openai_headers

            if is_async:

                async def _hook(response: httpx.Response) -> None:
                    info = parse_openai_headers(response.headers)
                    if info:
                        on_headers(info["remaining"], info["limit"])
            else:

                def _hook(response: httpx.Response) -> None:  # type: ignore[misc]
                    info = parse_openai_headers(response.headers)
                    if info:
                        on_headers(info["remaining"], info["limit"])

            event_hooks["response"] = [_hook]

        if is_async:
            return {
                "http_client": httpx.AsyncClient(http2=True, event_hooks=event_hooks)
            }
        return {"http_client": httpx.Client(http2=True, event_hooks=event_hooks)}

    def create_async_client(
        self, keys: list[str], max_retries: int = 2, on_headers: Any = None
    ):
        from openai import AsyncOpenAI

        from llm_provider.providers._pool import ClientPool

        base_url = self._get_base_url()

        def _make(api_key: str) -> AsyncOpenAI:
            kw: dict[str, Any] = {
                "max_retries": max_retries,
                **self._http_client_kwargs(on_headers, is_async=True),
            }
            if base_url is not None:
                kw["base_url"] = base_url
            kw["api_key"] = api_key
            return AsyncOpenAI(**kw)

        return ClientPool([_make(k) for k in keys])

    def create_sync_client(
        self, keys: list[str], max_retries: int = 2, on_headers: Any = None
    ):
        from openai import OpenAI

        from llm_provider.providers._pool import ClientPool

        base_url = self._get_base_url()

        def _make(api_key: str) -> OpenAI:
            kw: dict[str, Any] = {
                "max_retries": max_retries,
                **self._http_client_kwargs(on_headers, is_async=False),
            }
            if base_url is not None:
                kw["base_url"] = base_url
            kw["api_key"] = api_key
            return OpenAI(**kw)

        return ClientPool([_make(k) for k in keys])


# --- Provider configs ---

PROVIDERS: dict[str, OpenAICompatProvider] = {
    "openai": OpenAICompatProvider(
        name="openai",
        prefix="openai/",
        keys_env="OPENAI_KEYS",
        single_key_envs=("OPENAI_API_KEY",),
        http2=True,
        error_msg="OPENAI_API_KEY or OPENAI_KEYS required for OpenAI models",
    ),
    "xai": OpenAICompatProvider(
        name="xai",
        prefix="xai/",
        base_url="https://api.x.ai/v1",
        single_key_envs=("XAI_API_KEY_ALLEN", "XAI_API_KEY"),
        error_msg="XAI_API_KEY_ALLEN or XAI_API_KEY required for xAI models",
        uncapped_reasoning_tokens=128_000,
    ),
    "meta": OpenAICompatProvider(
        name="meta",
        prefix="meta/",
        base_url="https://api.meta.ai/v1",
        single_key_envs=("MUSE_SPARK_API_KEY",),
        error_msg="MUSE_SPARK_API_KEY required for Meta Muse models",
    ),
    "together": OpenAICompatProvider(
        name="together",
        prefix="together_ai/",
        base_url="https://api.together.xyz/v1",
        keys_env="TOGETHER_KEYS",
        single_key_envs=("TOGETHER_API_KEY", "TOGETHERAI_API_KEY"),
        error_msg="TOGETHER_API_KEY or TOGETHER_KEYS required for Together models",
    ),
    "sambanova": OpenAICompatProvider(
        name="sambanova",
        prefix="sambanova/",
        base_url="https://api.sambanova.ai/v1",
        keys_env="SAMBANOVA_KEYS",
        single_key_envs=("SAMBANOVA_API_KEY",),
        error_msg="SAMBANOVA_API_KEY or SAMBANOVA_KEYS required for SambaNova models",
    ),
    "openrouter": OpenAICompatProvider(
        name="openrouter",
        prefix="openrouter/",
        base_url="https://openrouter.ai/api/v1",
        keys_env="OPENROUTER_KEYS",
        single_key_envs=("OPENROUTER_API_KEY", "OPENROUTER_API_KEY_PERSONAL_FREE"),
        error_msg="OPENROUTER_API_KEY or OPENROUTER_KEYS required for OpenRouter models",
        inject_kwargs=_inject_openrouter_kwargs,
    ),
    "local": OpenAICompatProvider(
        name="local",
        prefix="local/",
        base_url="http://localhost:30000/v1",
        default_api_key="unused",
        base_url_env="LOCAL_BASE_URL",
    ),
}

_MODAL_ENDPOINTS: dict[str, tuple[str, str]] = {
    "glm-5-3-flash": (
        "https://cre-main--ep-glm-5-3-flash-server.us-west.modal.direct/v1",
        "zai-org/GLM-5.3-Flash",
    ),
    "glm-5-3": (
        "https://cre-main--ep-glm-5-3-server.us-west.modal.direct/v1",
        "zai-org/GLM-5.3",
    ),
    "kimi-k3-1-pro": (
        "https://cre-main--ep-kimi-k3-1-pro-server.us-west.modal.direct/v1",
        "moonshotai/Kimi-K3.1-Pro",
    ),
    "kimi-k3": (
        "https://cre-main--ep-kimi-k3-server.us-west.modal.direct/v1",
        "moonshotai/Kimi-K3",
    ),
    "qwen3-8-2-4t-a95b": (
        "https://cre-main--ep-qwen3-8-2-4t-a95b-server.us-west.modal.direct/v1",
        "Qwen/Qwen3.8-2.4T-A95B",
    ),
}

for _slug, (_base_url, _api_model) in _MODAL_ENDPOINTS.items():
    _route = f"modal/{_slug}"
    PROVIDERS[_route] = OpenAICompatProvider(
        name="modal",
        prefix=_route,
        base_url=_base_url,
        single_key_envs=("MODAL_PROXY_TOKEN",),
        error_msg="MODAL_PROXY_TOKEN required for Modal shared endpoints",
        api_model=_api_model,
        exact=True,
    )


def detect(model: str) -> OpenAICompatProvider | None:
    """Detect which OpenAI-compatible provider handles this model.

    Returns None for Gemini and Anthropic, which use their native SDKs.
    """
    # OpenAI: special prefix-based detection (gpt-*, o1*, o3*, o4*, chatgpt-*)
    m = model.removeprefix("openai/")
    if any(m.startswith(p) for p in _OPENAI_PREFIXES):
        return PROVIDERS["openai"]
    # Exact-slug routes (e.g. per-endpoint Modal shared servers) before prefix matching
    if (prov := PROVIDERS.get(model)) is not None and prov.exact:
        return prov
    # Others: simple prefix match
    for name, prov in PROVIDERS.items():
        if name != "openai" and not prov.exact and model.startswith(prov.prefix):
            return prov
    return None
