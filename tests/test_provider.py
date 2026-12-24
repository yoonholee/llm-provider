"""Tests for llm_provider (no API keys needed)."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from llm_provider.provider import (
    LLM,
    _AdaptiveSemaphore,
    _MIN_CONCURRENCY,
    _is_gemini,
    _is_openai,
    _is_rate_limit,
    multi_chat,
    multi_generate,
)
from llm_provider.caps import BudgetExceeded
from llm_provider.providers import (
    _registry as registry,
    anthropic_api,
    gemini,
    openai_api,
)
from llm_provider.providers._headers import parse_openai_headers


# --- Header parsing ---


class TestHeaderParsing:
    def test_openai_headers_present(self):
        headers = {
            "x-ratelimit-remaining-requests": "450",
            "x-ratelimit-limit-requests": "500",
        }
        result = parse_openai_headers(headers)
        assert result == {"remaining": 450, "limit": 500}

    def test_openai_headers_missing(self):
        assert parse_openai_headers({}) is None

    def test_openai_headers_partial(self):
        headers = {"x-ratelimit-remaining-requests": "450"}
        assert parse_openai_headers(headers) is None

    def test_openai_headers_zero_limit(self):
        headers = {
            "x-ratelimit-remaining-requests": "0",
            "x-ratelimit-limit-requests": "0",
        }
        assert parse_openai_headers(headers) is None

    def test_openai_headers_non_numeric(self):
        headers = {
            "x-ratelimit-remaining-requests": "abc",
            "x-ratelimit-limit-requests": "500",
        }
        assert parse_openai_headers(headers) is None


# --- Adaptive semaphore ---


class TestAdaptiveSemaphore:
    def test_aimd_additive_increase(self):
        """Without headers, on_success should +1 (AIMD)."""
        sem = _AdaptiveSemaphore(10)
        # Start at max, on_success should be no-op
        assert sem.window == 10
        sem.on_success()
        assert sem.window == 10

    def test_aimd_increase_from_below_max(self):
        """AIMD should grow window by 1 when below max."""
        sem = _AdaptiveSemaphore(10)
        # Force window down
        sem.on_rate_limit()  # 10 -> 5
        assert sem.window == 5
        sem.on_success()
        assert sem.window == 6

    def test_rate_limit_halves(self):
        """on_rate_limit should halve the window."""
        sem = _AdaptiveSemaphore(32)
        sem.on_rate_limit()
        assert sem.window == 16
        sem.on_rate_limit()
        assert sem.window == 8
        sem.on_rate_limit()
        assert sem.window == _MIN_CONCURRENCY

    def test_rate_limit_floor(self):
        """Window should never go below _MIN_CONCURRENCY."""
        sem = _AdaptiveSemaphore(8)
        for _ in range(10):
            sem.on_rate_limit()
        assert sem.window == _MIN_CONCURRENCY

    def test_header_above_threshold_grows(self):
        """With plenty of headroom (>10%), headers should grow like AIMD."""
        sem = _AdaptiveSemaphore(32)
        sem.on_rate_limit()  # Drop to 16
        assert sem.window == 16
        # 50% remaining -> above threshold -> should grow +1
        sem.on_headers(250, 500)
        assert sem.window == 17

    def test_header_above_threshold_grows_to_max(self):
        """Repeated above-threshold headers should grow to max."""
        sem = _AdaptiveSemaphore(10)
        sem.on_rate_limit()  # Drop to 5
        for _ in range(10):
            sem.on_headers(400, 500)  # 80% remaining
        assert sem.window == 10

    def test_header_below_threshold_backs_off(self):
        """When remaining < 10% of limit, window should drop proportionally."""
        sem = _AdaptiveSemaphore(32)
        # 5% remaining -> scale = 0.5 -> target = 4 + 0.5*28 = 18
        sem.on_headers(25, 500)
        assert sem.window == 18

    def test_header_near_zero_hits_floor(self):
        """Near-zero remaining should drop to MIN_CONCURRENCY."""
        sem = _AdaptiveSemaphore(32)
        sem.on_headers(1, 500)  # 0.2% remaining
        assert sem.window == _MIN_CONCURRENCY

    def test_header_suppresses_plain_aimd(self):
        """Once headers arrive, on_success should be a no-op."""
        sem = _AdaptiveSemaphore(10)
        sem.on_rate_limit()  # Drop to 5
        assert sem.window == 5
        sem.on_headers(450, 500)  # Header signal (above threshold, grows +1)
        w_after_header = sem.window
        assert w_after_header == 6
        sem.on_success()
        assert sem.window == w_after_header  # No additional AIMD change

    def test_429_overrides_headers(self):
        """on_rate_limit should halve regardless of header state."""
        sem = _AdaptiveSemaphore(32)
        # Feed above-threshold headers to grow to max
        for _ in range(5):
            sem.on_headers(480, 500)
        assert sem.window == 32  # Still at max
        sem.on_rate_limit()
        assert sem.window == 16

    def test_recovery_after_backoff(self):
        """After header-triggered backoff, above-threshold headers should recover fast."""
        sem = _AdaptiveSemaphore(32)
        # Drop via low remaining
        sem.on_headers(5, 500)  # 1% -> target = 4 + 0.1*28 = 6
        low = sem.window
        assert low < 10
        # Recover: 10 above-threshold signals should grow by 10
        for _ in range(10):
            sem.on_headers(400, 500)  # 80% remaining
        assert sem.window == low + 10


# --- Rate limit detection ---


class TestIsRateLimit:
    def test_status_code_429(self):
        e = Exception()
        e.status_code = 429
        assert _is_rate_limit(e)

    def test_code_429_gemini(self):
        """google.genai.errors.ClientError uses .code for HTTP status."""
        e = Exception()
        e.code = 429
        assert _is_rate_limit(e)

    def test_rate_limit_error_by_name(self):
        class RateLimitError(Exception):
            pass

        assert _is_rate_limit(RateLimitError())

    def test_non_429(self):
        e = Exception()
        e.status_code = 500
        assert not _is_rate_limit(e)

    def test_real_gemini_client_error_429(self):
        """Regression: real google.genai ClientError with code=429 must be detected."""
        from google.genai.errors import ClientError as GeminiClientError

        e = GeminiClientError(429, "Resource exhausted")
        assert _is_rate_limit(e)

    def test_real_gemini_client_error_non_429(self):
        from google.genai.errors import ClientError as GeminiClientError

        e = GeminiClientError(400, "Bad request")
        assert not _is_rate_limit(e)


# --- Provider detection ---


class TestProviderDetection:
    def test_gemini(self):
        assert _is_gemini("gemini/gemini-3-flash-preview")
        assert not _is_gemini("gpt-4.1-nano")

    def test_openai(self):
        assert _is_openai("gpt-4.1-nano")
        assert _is_openai("o3-mini")
        assert _is_openai("openai/gpt-4.1-nano")
        assert not _is_openai("gemini/gemini-3-flash-preview")
        assert not _is_openai("anthropic/claude-sonnet-4-6")

    @pytest.mark.parametrize(
        "model,name",
        [
            ("together_ai/meta-llama/Llama-3-8b", "together"),
            ("local/Qwen/Qwen3-4B", "local"),
            ("openrouter/anthropic/claude-sonnet-4", "openrouter"),
            ("sambanova/DeepSeek-R1", "sambanova"),
            ("xai/grok-4.7", "xai"),
            ("meta/muse-spark-1.3", "meta"),
        ],
    )
    def test_registry_routes(self, model, name):
        assert registry.detect(model).name == name

    def test_native_routes_not_in_registry(self):
        assert registry.detect("gemini/gemini-3-flash-preview") is None
        assert registry.detect("anthropic/claude-opus-5") is None


# --- Model ID extraction ---


class TestModelId:
    def test_gemini_flash_lite_gets_no_zero_thinking_budget(self):
        lite = gemini._config("gemini-3.5-flash-lite", "", {}).thinking_config
        assert lite.thinking_budget is None and lite.thinking_level is not None
        assert gemini._config("gemini-3.8-flash", "", {}).thinking_config.thinking_budget == 0

    def test_gemini_model_id(self):
        assert (
            gemini.model_id("gemini/gemini-3-flash-preview") == "gemini-3-flash-preview"
        )

    def test_openai_model_id(self):
        assert openai_api.model_id("openai/gpt-4.1-nano") == "gpt-4.1-nano"
        assert openai_api.model_id("gpt-4.1-nano") == "gpt-4.1-nano"

    def test_together_model_id(self):
        assert (
            registry.PROVIDERS["together"].model_id("together_ai/meta-llama/Llama-3-8b")
            == "meta-llama/Llama-3-8b"
        )

    def test_local_model_id(self):
        assert (
            registry.PROVIDERS["local"].model_id("local/Qwen/Qwen3-4B")
            == "Qwen/Qwen3-4B"
        )
        assert (
            registry.PROVIDERS["local"].model_id("local/meta-llama/Llama-3-8b")
            == "meta-llama/Llama-3-8b"
        )

    def test_openrouter_model_id(self):
        assert (
            registry.PROVIDERS["openrouter"].model_id(
                "openrouter/anthropic/claude-sonnet-4"
            )
            == "anthropic/claude-sonnet-4"
        )
        assert (
            registry.PROVIDERS["openrouter"].model_id("openrouter/openai/gpt-4.1-nano")
            == "openai/gpt-4.1-nano"
        )


# --- Cache key ---


class TestStripThinking:
    """Test strip_thinking with common reasoning model output formats."""

    def test_qwen3_closed(self):
        """Qwen3 style: <think>reasoning</think>answer"""
        raw = "<think>\nThe capital of France is Paris.\n</think>\n\nParis"
        assert openai_api.strip_thinking(raw) == "Paris"

    def test_deepseek_r1_closed(self):
        """DeepSeek-R1 also uses <think> tags."""
        raw = "<think>\nLet me reason step by step.\n1. First...\n2. Then...\n</think>\nThe answer is 42."
        assert openai_api.strip_thinking(raw) == "The answer is 42."

    def test_unclosed_think_truncated(self):
        """Model hit token limit during thinking — no closing tag."""
        raw = "<think>\nI need to think about this carefully. Let me consider"
        assert openai_api.strip_thinking(raw) == ""

    def test_no_think_tags_passthrough(self):
        """Non-thinking model output passes through unchanged."""
        raw = "The capital of France is Paris."
        assert openai_api.strip_thinking(raw) == raw

    def test_empty_think_block(self):
        """Edge case: empty thinking block."""
        raw = "<think></think>answer"
        assert openai_api.strip_thinking(raw) == "answer"

    def test_multiline_answer(self):
        """Answer after thinking can be multi-line."""
        raw = "<think>\nreasoning\n</think>\n\nLine 1\nLine 2\nLine 3"
        assert openai_api.strip_thinking(raw) == "Line 1\nLine 2\nLine 3"

    def test_whitespace_only_after_strip(self):
        """If thinking consumed everything and only whitespace remains."""
        raw = "<think>\nall thinking no answer\n</think>\n   \n"
        assert openai_api.strip_thinking(raw) == ""


class TestPrepareKwargs:
    """Test _prepare_kwargs handles model-specific defaults."""

    def test_qwen35_injects_defaults(self):
        """Qwen3.5 models get recommended sampling defaults."""
        kwargs = openai_api._prepare_kwargs("Qwen/Qwen3.5-27B", {})
        assert kwargs["temperature"] == 1.0
        assert kwargs["top_p"] == 0.95
        assert kwargs["presence_penalty"] == 1.5
        assert kwargs["max_tokens"] == 32768
        assert kwargs["extra_body"]["top_k"] == 20
        assert kwargs["extra_body"]["min_p"] == 0.0
        assert kwargs["extra_body"]["repetition_penalty"] == 1.0

    def test_qwen35_user_overrides(self):
        """User-provided values take precedence over Qwen3.5 defaults."""
        kwargs = openai_api._prepare_kwargs(
            "Qwen/Qwen3.5-27B", {"temperature": 0.6, "extra_body": {"top_k": 50}}
        )
        assert kwargs["temperature"] == 0.6
        assert kwargs["extra_body"]["top_k"] == 50
        # Non-overridden defaults still applied
        assert kwargs["top_p"] == 0.95
        assert kwargs["extra_body"]["min_p"] == 0.0

    def test_qwen35_case_insensitive(self):
        """Detection works regardless of casing in model path."""
        kwargs = openai_api._prepare_kwargs("qwen/qwen3.5-35b-a3b", {})
        assert kwargs["temperature"] == 1.0

    def test_non_qwen35_untouched(self):
        """Non-Qwen3.5 models don't get defaults injected."""
        kwargs = openai_api._prepare_kwargs("Qwen/Qwen3-4B", {})
        assert "temperature" not in kwargs
        assert "extra_body" not in kwargs

    def test_reasoning_model_strips_temperature(self):
        """Reasoning models still strip temperature."""
        kwargs = openai_api._prepare_kwargs("o3-mini", {"temperature": 0.5})
        assert "temperature" not in kwargs


class TestCallThinkingIntegration:
    """Test that openai_api.call() correctly handles thinking in responses."""

    @staticmethod
    def _make_response(content, reasoning_content=None):
        """Build a mock OpenAI response."""
        msg = MagicMock()
        msg.content = content
        msg.reasoning_content = reasoning_content
        choice = MagicMock()
        choice.message = msg
        resp = MagicMock()
        resp.choices = [choice]
        resp.usage.prompt_tokens = 10
        resp.usage.completion_tokens = 5
        resp.usage.prompt_tokens_details = None
        return resp

    @staticmethod
    def _run(coro):
        import asyncio

        return asyncio.run(coro)

    def _call_with_mock_cache(self, client, model_id, prompt):
        return self._run(openai_api.call(client, model_id, prompt))

    def test_server_parsed_reasoning(self):
        """When server sets reasoning_content, content is stripped of whitespace only."""
        client = AsyncMock()
        resp = self._make_response(
            content="\n\nParis",
            reasoning_content="The capital of France is Paris.",
        )
        client.chat.completions.create = AsyncMock(return_value=resp)

        texts, usage = self._call_with_mock_cache(client, "Qwen/Qwen3-4B", "test")
        assert texts == ["Paris"]

    def test_client_side_strip(self):
        """When server doesn't parse reasoning, strip <think> tags client-side."""
        client = AsyncMock()
        resp = self._make_response(
            content="<think>\nreasoning here\n</think>\n\nParis",
            reasoning_content=None,
        )
        client.chat.completions.create = AsyncMock(return_value=resp)

        texts, usage = self._call_with_mock_cache(client, "Qwen/Qwen3-4B", "test")
        assert texts == ["Paris"]

    def test_no_thinking_passthrough(self):
        """Non-thinking model output passes through unchanged."""
        client = AsyncMock()
        resp = self._make_response(content="Hello world")
        client.chat.completions.create = AsyncMock(return_value=resp)

        texts, usage = self._call_with_mock_cache(client, "gpt-4.1-nano", "test")
        assert texts == ["Hello world"]


# --- LLM class (mocked) ---


def _mock_completion(content="ok", prompt_tokens=10, completion_tokens=5, n=1):
    choices = []
    for i in range(n):
        choice = MagicMock()
        choice.message.content = content if n == 1 else f"{content}{i + 1}"
        choice.message.reasoning_content = None
        choices.append(choice)
    response = MagicMock()
    response.choices = choices
    response.usage.prompt_tokens = prompt_tokens
    response.usage.completion_tokens = completion_tokens
    response.usage.prompt_tokens_details = None
    return response


def _mock_anthropic_message(text="ok", input_tokens=10, output_tokens=5):
    block = MagicMock()
    block.type = "text"
    block.text = text
    message = MagicMock()
    message.content = [block]
    message.usage.input_tokens = input_tokens
    message.usage.output_tokens = output_tokens
    message.usage.cache_read_input_tokens = 0
    message.usage.cache_creation_input_tokens = 0
    return message


class TestLLMInit:
    def test_openai_creates_client(self):
        llm = LLM("gpt-4.1-nano")
        assert hasattr(llm, "_client")

    @pytest.mark.parametrize(
        "model,needs",
        [
            ("gemini/gemini-3-flash-preview", "GEMINI_API_KEY"),
            ("anthropic/claude-opus-5", "ANTHROPIC_API_KEY"),
            ("together_ai/meta-llama/Llama-3-8b", "TOGETHER_API_KEY"),
            ("sambanova/Meta-Llama-3.3-70B-Instruct", "SAMBANOVA_API_KEY"),
            ("openrouter/anthropic/claude-sonnet-4", "OPENROUTER_API_KEY"),
        ],
    )
    def test_missing_key_raises(self, model, needs):
        with patch.dict("os.environ", {}, clear=False) as env:
            for name in list(env):
                if name.endswith(("_API_KEY", "_KEYS")):
                    del env[name]
            with pytest.raises(ValueError, match=needs):
                LLM(model)

    def test_key_read_from_secrets_file(self, isolated_store, monkeypatch):
        monkeypatch.delenv("TOGETHER_API_KEY", raising=False)
        (isolated_store / "secrets.env").write_text(
            "export TOGETHER_API_KEY='from-file'\n"
        )
        llm = LLM("together_ai/meta-llama/Llama-3-8b")
        assert llm._keys == ["from-file"]


class TestLLMGenerate:
    def test_string_input_wraps_to_list(self):
        llm = LLM("gpt-4.1-nano")
        llm._client.chat.completions.create = AsyncMock(
            return_value=_mock_completion("response")
        )
        assert llm.generate("single prompt", silent=True) == [["response"]]

    def test_n_returns_multiple(self):
        llm = LLM("gpt-4.1-nano")
        llm._client.chat.completions.create = AsyncMock(
            return_value=_mock_completion("resp", n=3)
        )
        assert llm.generate("test", n=3, silent=True) == [["resp1", "resp2", "resp3"]]

    def test_default_max_tokens_comes_from_model_table(self):
        from llm_provider import models

        llm = LLM("gpt-5-nano")
        create = AsyncMock(return_value=_mock_completion())
        llm._client.chat.completions.create = create
        llm.generate("hi", silent=True)
        assert (
            create.call_args.kwargs["max_completion_tokens"]
            == models.MODELS["gpt-5-nano"].default_max_tokens
        )


class TestRetryOn429:
    def test_retries_on_rate_limit(self):
        llm = LLM("gpt-4.1-nano")
        rate_err = Exception("rate limit")
        rate_err.status_code = 429
        create = AsyncMock(side_effect=[rate_err, _mock_completion()])
        llm._client.chat.completions.create = create
        with (
            patch("llm_provider.provider._BASE_DELAY", 0.0),
            patch("random.uniform", return_value=0.0),
        ):
            assert llm.generate("test", silent=True) == [["ok"]]
        assert create.call_count == 2

    def test_non_429_errors_raise_immediately(self):
        llm = LLM("gpt-4.1-nano")
        llm._client.chat.completions.create = AsyncMock(
            side_effect=ValueError("bad input")
        )
        with pytest.raises(ValueError, match="bad input"):
            llm.generate("test", silent=True)
        assert llm._client.chat.completions.create.call_count == 1


class TestOpenRouterProvider:
    def test_model_id(self):
        assert (
            registry.PROVIDERS["openrouter"].model_id(
                "openrouter/anthropic/claude-sonnet-4"
            )
            == "anthropic/claude-sonnet-4"
        )

    def test_inject_default_provider(self):
        result = registry.PROVIDERS["openrouter"].inject_kwargs({})
        assert result["extra_body"]["provider"]["sort"] == "price"

    def test_inject_preserves_existing_provider(self):
        result = registry.PROVIDERS["openrouter"].inject_kwargs(
            {"extra_body": {"provider": {"sort": "throughput"}}}
        )
        assert result["extra_body"]["provider"]["sort"] == "throughput"

    def test_inject_preserves_other_extra_body(self):
        result = registry.PROVIDERS["openrouter"].inject_kwargs(
            {"extra_body": {"transforms": ["middle-out"]}}
        )
        assert result["extra_body"]["transforms"] == ["middle-out"]
        assert result["extra_body"]["provider"]["sort"] == "price"

    def test_inject_does_not_mutate_input(self):
        original = {"temperature": 0.7}
        result = registry.PROVIDERS["openrouter"].inject_kwargs(original)
        assert "extra_body" not in original
        assert "extra_body" in result


class TestAnthropicDirect:
    def test_generate_sends_messages_request(self):
        llm = LLM("anthropic/claude-opus-5")
        create = AsyncMock(return_value=_mock_anthropic_message("hi there"))
        llm._client.messages.create = create
        assert llm.generate("hello", system_prompt="Be brief.", silent=True) == [
            ["hi there"]
        ]
        kw = create.call_args.kwargs
        assert kw["model"] == "claude-opus-5"
        assert kw["system"] == "Be brief."
        assert kw["messages"] == [{"role": "user", "content": "hello"}]
        assert kw["max_tokens"] > 0

    def test_sampling_parameters_are_dropped(self):
        llm = LLM("anthropic/claude-opus-5")
        create = AsyncMock(return_value=_mock_anthropic_message())
        llm._client.messages.create = create
        llm.generate("x", temperature=0.3, top_p=0.9, silent=True)
        assert "temperature" not in create.call_args.kwargs
        assert "top_p" not in create.call_args.kwargs

    def test_chat_splits_system_and_tracks_cost(self):
        from llm_provider import models

        llm = LLM("anthropic/claude-opus-5")
        sync = MagicMock()
        sync.messages.create.return_value = _mock_anthropic_message(
            "6", input_tokens=20, output_tokens=10
        )
        llm._sync_client = sync
        messages = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4"},
            {"role": "user", "content": "And 3+3?"},
        ]
        assert llm.chat(messages, silent=True) == "6"
        kw = sync.messages.create.call_args.kwargs
        assert kw["system"] == "Be concise."
        assert len(kw["messages"]) == 3
        assert llm.total_cost == pytest.approx(models.cost("claude-opus-5", 20, 10))

    def test_cache_read_tokens_count_as_cached_input(self):
        msg = _mock_anthropic_message(input_tokens=5, output_tokens=1)
        msg.usage.cache_read_input_tokens = 100
        _, usage = anthropic_api._parse(msg)
        assert usage == {"input_tokens": 105, "output_tokens": 1, "cached_tokens": 100}

    def test_output_config_passthrough_and_claude_5_6_models(self):
        from llm_provider import models

        params = anthropic_api._params({"output_config": {"effort": "high"}})
        assert params == {"output_config": {"effort": "high"}}
        opus = models.get_model("claude-opus-5-6")
        sonnet = models.get_model("claude-sonnet-5-6")
        assert (opus.input, opus.output, opus.reasoning) == (4.0, 20.0, True)
        assert (sonnet.input, sonnet.output, sonnet.reasoning) == (2.0, 10.0, True)


class TestLLMChat:
    def test_openai_multi_turn(self):
        llm = LLM("gpt-4.1-nano")
        sync_client = MagicMock()
        sync_client.chat.completions.create.return_value = _mock_completion("6", 50, 1)
        llm._sync_client = sync_client
        messages = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4"},
            {"role": "user", "content": "And 3+3?"},
        ]
        assert llm.chat(messages, silent=True) == "6"
        assert (
            sync_client.chat.completions.create.call_args.kwargs["messages"] == messages
        )

    def test_retry_on_429(self):
        llm = LLM("gpt-4.1-nano")
        rate_err = Exception("rate limit")
        rate_err.status_code = 429
        sync_client = MagicMock()
        sync_client.chat.completions.create.side_effect = [rate_err, _mock_completion()]
        llm._sync_client = sync_client
        with patch("time.sleep"):
            assert llm.chat([{"role": "user", "content": "test"}], silent=True) == "ok"
        assert sync_client.chat.completions.create.call_count == 2


# --- Multi-model parallel ---


class TestMultiGenerate:
    def test_returns_dict_keyed_by_model(self):
        with patch(
            "llm_provider.providers.openai_api.call",
            AsyncMock(
                return_value=(["Hello!"], {"input_tokens": 1, "output_tokens": 1})
            ),
        ):
            results = multi_generate(
                ["gpt-4.1-nano", "gpt-4.1-mini"], "Hi", silent=True
            )
        assert results == {"gpt-4.1-nano": [["Hello!"]], "gpt-4.1-mini": [["Hello!"]]}


class TestMultiChat:
    def test_returns_dict_of_strings(self):
        with patch(
            "llm_provider.providers.openai_api.call_messages_sync",
            return_value=(["response"], {"input_tokens": 1, "output_tokens": 1}, None),
        ):
            results = multi_chat(
                ["gpt-4.1-nano", "gpt-4.1-mini"],
                [{"role": "user", "content": "Hello"}],
                silent=True,
            )
        assert results == {"gpt-4.1-nano": "response", "gpt-4.1-mini": "response"}


# --- Resource cleanup ---


class TestLLMClose:
    def test_close_twice_is_safe(self):
        llm = LLM("gpt-4.1-nano")
        llm.close()
        llm.close()

    def test_context_manager_closes_sync_client(self):
        with LLM("gpt-4.1-nano") as llm:
            assert llm._get_sync_client() is not None
        assert llm._sync_client is None

    def test_close_client_pool(self):
        from llm_provider.providers._pool import ClientPool

        mock_clients = [MagicMock() for _ in range(3)]
        ClientPool(mock_clients).close_all()
        for c in mock_clients:
            c.close.assert_called_once()

    def test_aclose_client_pool(self):
        from llm_provider.providers._pool import ClientPool

        mock_clients = [AsyncMock() for _ in range(2)]
        asyncio.run(ClientPool(mock_clients).aclose_all())
        for c in mock_clients:
            c.close.assert_called_once()


class TestExplicitTokenLimit:
    def test_small_max_tokens_reaches_request_unchanged(self):
        llm = LLM("gpt-5-nano")
        create = AsyncMock(return_value=_mock_completion())
        llm._client.chat.completions.create = create
        llm.generate("hi", max_tokens=100, silent=True)
        assert create.call_args.kwargs["max_completion_tokens"] == 100


class TestUnpricedCalls:
    def test_unknown_model_is_refused_before_sending(self):
        llm = LLM("gpt-99-unpriced")
        create = AsyncMock(return_value=_mock_completion())
        llm._client.chat.completions.create = create
        with pytest.raises(BudgetExceeded):
            llm.generate("hi", max_tokens=10, silent=True)
        create.assert_not_called()

    def test_known_model_is_priced(self):
        llm = LLM("gpt-4.1-nano")
        llm._client.chat.completions.create = AsyncMock(return_value=_mock_completion())
        llm.generate("hi", silent=True)
        assert llm.unpriced_calls == 0
        assert llm.total_cost > 0


class TestXaiReasoning:
    def test_reasoning_outside_completion_tokens_is_billed(self, monkeypatch):
        from llm_provider import models

        monkeypatch.setenv("XAI_API_KEY", "test-xai")
        llm = LLM("xai/grok-4.7")
        response = _mock_completion(prompt_tokens=10, completion_tokens=5)
        response.usage.completion_tokens_details.reasoning_tokens = 100
        llm._client.chat.completions.create = AsyncMock(return_value=response)
        llm.generate("hi", silent=True)
        assert llm.total_output_tokens == 105
        assert llm.total_cost == pytest.approx(models.cost("grok-4.7", 10, 105))

    def test_worst_case_covers_uncapped_reasoning(self, monkeypatch):
        from llm_provider import models

        monkeypatch.setenv("XAI_API_KEY", "test-xai")
        llm = LLM("xai/grok-4.7")
        worst = llm._worst({"prompt": ""}, 1000, 1)
        assert worst >= models.cost("grok-4.7", 0, 1000 + 128_000)


class TestRepeatedGenerate:
    def test_each_generate_call_gets_a_client_for_its_event_loop(self):
        llm = LLM("gpt-4.1-nano")
        llm._client.chat.completions.create = AsyncMock(return_value=_mock_completion())
        llm.generate("a", silent=True)
        first = llm._client
        llm._new_async_client = MagicMock(return_value=first)
        llm.generate("b", silent=True)
        llm._new_async_client.assert_called_once()


class TestChatBooking:
    def test_chat_with_n_books_every_completion(self, isolated_store):
        (isolated_store / "caps.toml").write_text(
            "[keys.OPENAI_API_KEY]\ndaily_usd = 0.05\n"
        )
        llm = LLM("gpt-4.1")
        sync = MagicMock()
        sync.chat.completions.create.return_value = _mock_completion(
            "ok", prompt_tokens=10, completion_tokens=2000, n=2
        )
        llm._sync_client = sync
        llm.chat([{"role": "user", "content": "hi"}], n=2, max_tokens=1000, silent=True)
        from llm_provider import store

        worst, cost = (
            store.connect().execute("SELECT worst_usd, cost_usd FROM calls").fetchone()
        )
        assert cost <= worst


# --- Responses API, flex tier, transient retries ---


def _mock_response(text="ok", input_tokens=10, output_tokens=5, tier=None):
    response = MagicMock()
    response.output_text = text
    response.usage.input_tokens = input_tokens
    response.usage.output_tokens = output_tokens
    response.usage.input_tokens_details.cached_tokens = 0
    response.usage.output_tokens_details.reasoning_tokens = 2
    response.service_tier = tier
    return response


def _status_error(status, message="error"):
    err = Exception(message)
    err.status_code = status
    return err


def _ledger():
    from llm_provider import store

    return (
        store.connect()
        .execute("SELECT status, settled_as, cost_usd FROM calls ORDER BY rowid")
        .fetchall()
    )


class TestResponsesAPI:
    def test_generate_maps_chat_arguments_to_a_responses_request(self):
        llm = LLM("gpt-5.4-nano", api="responses")
        create = AsyncMock(return_value=_mock_response("{}"))
        llm._client.responses.create = create
        out = llm.generate(
            "hi",
            system_prompt="Be brief.",
            reasoning_effort="low",
            response_format={"type": "json_object"},
            max_tokens=100,
            silent=True,
        )
        assert out == [["{}"]]
        kw = create.call_args.kwargs
        assert kw["model"] == "gpt-5.4-nano"
        assert kw["instructions"] == "Be brief."
        assert kw["input"] == [{"role": "user", "content": "hi"}]
        assert kw["max_output_tokens"] == 100
        assert kw["reasoning"] == {"effort": "low"}
        assert kw["text"] == {"format": {"type": "json_object"}}
        assert kw["store"] is False
        assert "messages" not in kw and "max_tokens" not in kw

    def test_chat_sends_system_messages_as_instructions(self):
        from llm_provider import models

        llm = LLM("gpt-5.4-nano", api="responses")
        sync = MagicMock()
        sync.responses.create.return_value = _mock_response("4", 20, 10)
        llm._sync_client = sync
        messages = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "2+2?"},
        ]
        assert llm.chat(messages, silent=True) == "4"
        kw = sync.responses.create.call_args.kwargs
        assert kw["instructions"] == "Be concise."
        assert kw["input"] == [{"role": "user", "content": "2+2?"}]
        assert llm.total_cost == pytest.approx(models.cost("gpt-5.4-nano", 20, 10))

    def test_n_above_one_is_refused(self):
        llm = LLM("gpt-5.4-nano", api="responses")
        llm._client.responses.create = AsyncMock(return_value=_mock_response())
        with pytest.raises(ValueError, match="one completion"):
            llm.generate("hi", n=2, silent=True)

    def test_non_openai_route_is_refused(self):
        with pytest.raises(ValueError, match="only on OpenAI"):
            LLM("anthropic/claude-opus-5", api="responses")


class TestFlexTier:
    def test_flex_price_is_batch_price_with_half_cached_input(self):
        from llm_provider import models

        m = models.MODELS["gpt-5.4-mini"]
        got = models.cost("gpt-5.4-mini", 1_000_000, 1_000_000, 400_000, tier="flex")
        want = 0.6 * m.batch_input + 0.4 * m.cached_input / 2 + m.batch_output
        assert got == pytest.approx(want)

    def test_flex_on_a_model_without_it_is_refused_before_sending(self):
        llm = LLM("gpt-4.1-nano")
        create = AsyncMock(return_value=_mock_completion())
        llm._client.chat.completions.create = create
        with pytest.raises(ValueError, match="no flex tier"):
            llm.generate("hi", service_tier="flex", silent=True)
        assert create.call_count == 0

    def test_flex_call_is_billed_at_flex_with_a_long_timeout(self):
        from llm_provider import models

        llm = LLM("gpt-5.4-nano", api="responses")
        create = AsyncMock(return_value=_mock_response(tier="flex"))
        llm._client.responses.create = create
        llm.generate("hi", service_tier="flex", silent=True)
        kw = create.call_args.kwargs
        assert kw["service_tier"] == "flex" and kw["timeout"] == 900
        assert llm.total_cost == pytest.approx(
            models.cost("gpt-5.4-nano", 10, 5, tier="flex")
        )

    def test_flex_served_on_default_is_billed_at_default(self):
        from llm_provider import models

        llm = LLM("gpt-5.4-nano")
        response = _mock_completion()
        response.service_tier = "default"
        llm._client.chat.completions.create = AsyncMock(return_value=response)
        llm.generate("hi", service_tier="flex", silent=True)
        assert llm.total_cost == pytest.approx(models.cost("gpt-5.4-nano", 10, 5))

    def test_no_capacity_resends_once_on_the_default_tier(self):
        llm = LLM("gpt-5.4-nano", api="responses")
        busy = _status_error(429, "Resource unavailable: flex capacity")
        busy.code = "resource_unavailable"
        create = AsyncMock(side_effect=[busy, _mock_response("done", tier="default")])
        llm._client.responses.create = create
        assert llm.generate("hi", service_tier="flex", silent=True) == [["done"]]
        assert create.call_count == 2
        assert "service_tier" not in create.call_args_list[1].kwargs
        assert [r[:2] for r in _ledger()] == [("error", "zero"), ("ok", "actual")]


class TestRetryOnServerError:
    def test_generate_retries_a_503_and_charges_it_nothing(self):
        llm = LLM("gpt-4.1-nano")
        create = AsyncMock(side_effect=[_status_error(503), _mock_completion()])
        llm._client.chat.completions.create = create
        with (
            patch("llm_provider.provider._BASE_DELAY", 0.0),
            patch("random.uniform", return_value=0.0),
        ):
            assert llm.generate("test", silent=True) == [["ok"]]
        assert create.call_count == 2
        assert [r[:2] for r in _ledger()] == [("error", "zero"), ("ok", "actual")]

    def test_a_504_is_retried_and_settles_at_worst_case(self):
        llm = LLM("gpt-4.1-nano")
        create = AsyncMock(side_effect=[_status_error(504), _mock_completion()])
        llm._client.chat.completions.create = create
        with (
            patch("llm_provider.provider._BASE_DELAY", 0.0),
            patch("random.uniform", return_value=0.0),
        ):
            assert llm.generate("test", silent=True) == [["ok"]]
        assert [r[:2] for r in _ledger()] == [("error", "worst"), ("ok", "actual")]

    def test_chat_retries_a_500(self):
        llm = LLM("gpt-4.1-nano")
        sync = MagicMock()
        sync.chat.completions.create.side_effect = [
            _status_error(500),
            _mock_completion("fine"),
        ]
        llm._sync_client = sync
        with (
            patch("llm_provider.provider._BASE_DELAY", 0.0),
            patch("random.uniform", return_value=0.0),
        ):
            assert llm.chat([{"role": "user", "content": "x"}], silent=True) == "fine"
        assert sync.chat.completions.create.call_count == 2

    def test_a_400_is_not_retried(self):
        llm = LLM("gpt-4.1-nano")
        create = AsyncMock(side_effect=_status_error(400, "bad request"))
        llm._client.chat.completions.create = create
        with pytest.raises(Exception, match="bad request"):
            llm.generate("test", silent=True)
        assert create.call_count == 1


class TestAttackRegressions:
    def test_tier_without_usage_settles_at_worst_case(self):
        llm = LLM("gpt-5.4-nano", api="responses")
        response = _mock_response(tier="flex")
        response.usage = None
        llm._client.responses.create = AsyncMock(return_value=response)
        llm.generate("hi", service_tier="flex", silent=True)
        assert [r[:2] for r in _ledger()] == [("ok", "worst")]

    def test_retry_after_fallback_stays_on_default_tier(self):
        llm = LLM("gpt-5.4-nano", api="responses")
        busy = _status_error(429, "resource_unavailable")
        sync = MagicMock()
        sync.responses.create.side_effect = [busy, _status_error(503), _mock_response()]
        llm._sync_client = sync
        with (
            patch("llm_provider.provider._BASE_DELAY", 0.0),
            patch("random.uniform", return_value=0.0),
        ):
            llm.chat(
                [{"role": "user", "content": "x"}], service_tier="flex", silent=True
            )
        tiers = [
            c.kwargs.get("service_tier", "default")
            for c in sync.responses.create.call_args_list
        ]
        assert tiers == ["flex", "default", "default"]

    def test_text_parts_map_to_instructions_and_input_text(self):
        kw = openai_api._responses_kwargs(
            "gpt-5.4-nano",
            [
                {"role": "system", "content": [{"type": "text", "text": "Be brief."}]},
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            ],
            {},
        )
        assert kw["instructions"] == "Be brief."
        assert kw["input"] == [
            {"role": "user", "content": [{"type": "input_text", "text": "hi"}]}
        ]


class TestComplete:
    def test_returns_usage_tier_cost_and_raw_response(self):
        from llm_provider import models

        llm = LLM("gpt-5.4-nano", api="responses")
        response = _mock_response("4", 20, 10, tier="flex")
        sync = MagicMock()
        sync.responses.create.return_value = response
        llm._sync_client = sync
        reply = llm.complete([{"role": "user", "content": "x"}], service_tier="flex")
        assert (reply.text, reply.input_tokens, reply.output_tokens, reply.tier) == (
            "4",
            20,
            10,
            "flex",
        )
        assert reply.cost == pytest.approx(
            models.cost("gpt-5.4-nano", 20, 10, tier="flex")
        )
        assert reply.response is response

    def test_makes_one_attempt_and_settles_it(self):
        llm = LLM("gpt-5.4-nano", api="responses")
        sync = MagicMock()
        sync.responses.create.side_effect = [_status_error(504), _mock_response()]
        llm._sync_client = sync
        with pytest.raises(Exception, match="error"):
            llm.complete([{"role": "user", "content": "x"}])
        assert sync.responses.create.call_count == 1
        assert [row[0] for row in _ledger()] == ["error"]

    def test_flex_without_capacity_reports_the_default_tier(self):
        llm = LLM("gpt-5.4-nano", api="responses")
        sync = MagicMock()
        sync.responses.create.side_effect = [
            _status_error(429, "resource_unavailable"),
            _mock_response(),
        ]
        llm._sync_client = sync
        reply = llm.complete([{"role": "user", "content": "x"}], service_tier="flex")
        assert reply.tier == "default"
        assert sync.responses.create.call_count == 2


def test_a_dated_snapshot_is_priced_as_its_base_model():
    from llm_provider import models

    assert models.cost("gpt-4.1-2025-04-14", 1000, 100) == models.cost(
        "gpt-4.1", 1000, 100
    )
    assert models.cost("gpt-4.1-2099-01-01x", 1000, 100) is None


def test_long_context_bills_the_whole_request_at_the_long_rates():
    from llm_provider import models

    assert models.cost("gpt-5.6-sol", 272_000, 1000) == pytest.approx(
        (272_000 * 5 + 1000 * 30) / 1e6
    )
    assert models.cost("gpt-5.6-sol", 300_000, 1000, 100_000) == pytest.approx(
        (200_000 * 10 + 100_000 * 1.0 + 1000 * 45) / 1e6
    )
    assert models.cost("gpt-5.4-nano", 300_000, 0) == pytest.approx(
        300_000 * 0.2 / 1e6
    )  # no long tier


def test_cache_writes_are_billed_at_their_lifetime_rate_on_models_that_charge_them():
    from llm_provider import models

    # OpenAI's prompt-caching guide example: 1000 ordinary, 4000 read, 3000 30-minute and 4000 12-hour writes.
    got = models.cost(
        "gpt-5.6-terra",
        12_000,
        0,
        4000,
        cache_write_tokens=7000,
        cache_write_12h_tokens=4000,
    )
    assert got == pytest.approx((1000 * 2 + 4000 * 0.2 + 3000 * 2.5 + 4000 * 5) / 1e6)
    # Older models report writes as ordinary input.
    assert models.cost(
        "gpt-5.4", 12_000, 0, 4000, cache_write_tokens=7000
    ) == models.cost("gpt-5.4", 12_000, 0, 4000)


def test_responses_cache_writes_reach_the_completion_and_the_ledger():
    from llm_provider import models, store

    llm = LLM("gpt-5.6-terra", api="responses")
    response = _mock_response("ok", 12_000, 100)
    details = response.usage.input_tokens_details
    details.cached_tokens = 4000
    details.cache_write_tokens = 7000
    details.cache_write_tokens_details.ttl_12h_tokens = 4000
    sync = MagicMock()
    sync.responses.create.return_value = response
    llm._sync_client = sync
    reply = llm.complete([{"role": "user", "content": "x"}])
    want = models.cost(
        "gpt-5.6-terra",
        12_000,
        100,
        4000,
        cache_write_tokens=7000,
        cache_write_12h_tokens=4000,
    )
    assert reply.cache_write_tokens == 7000
    assert reply.cost == pytest.approx(want) and want > models.cost(
        "gpt-5.6-terra", 12_000, 100, 4000
    )
    assert store.connect().execute("SELECT cost_usd FROM calls").fetchone()[
        0
    ] == pytest.approx(want)


def test_chat_completions_cache_writes_are_billed():
    from llm_provider import models

    llm = LLM("gpt-5.6-terra")
    response = _mock_completion("ok", 10_000, 50)
    response.usage.prompt_tokens_details = MagicMock(
        cached_tokens=2000, cache_write_tokens=8000
    )
    sync = MagicMock()
    sync.chat.completions.create.return_value = response
    llm._sync_client = sync
    reply = llm.complete([{"role": "user", "content": "x"}])
    assert reply.cache_write_tokens == 8000
    assert reply.cost == pytest.approx(
        models.cost("gpt-5.6-terra", 10_000, 50, 2000, cache_write_tokens=8000)
    )


_MODAL_CASES = [
    (
        "modal/glm-5-3-flash",
        "https://cre-main--ep-glm-5-3-flash-server.us-west.modal.direct/v1",
        "zai-org/GLM-5.3-Flash",
        0.45,
        1.50,
    ),
    (
        "modal/glm-5-3",
        "https://cre-main--ep-glm-5-3-server.us-west.modal.direct/v1",
        "zai-org/GLM-5.3",
        1.40,
        4.40,
    ),
    (
        "modal/kimi-k3-1-pro",
        "https://cre-main--ep-kimi-k3-1-pro-server.us-west.modal.direct/v1",
        "moonshotai/Kimi-K3.1-Pro",
        2.00,
        10.00,
    ),
    (
        "modal/kimi-k3",
        "https://cre-main--ep-kimi-k3-server.us-west.modal.direct/v1",
        "moonshotai/Kimi-K3",
        3.00,
        15.00,
    ),
    (
        "modal/qwen3-8-2-4t-a95b",
        "https://cre-main--ep-qwen3-8-2-4t-a95b-server.us-west.modal.direct/v1",
        "Qwen/Qwen3.8-2.4T-A95B",
        2.00,
        6.00,
    ),
]


class TestModalRoutes:
    @pytest.mark.parametrize("route,base_url,api_model,p_in,p_out", _MODAL_CASES)
    def test_detect_and_model_table(self, route, base_url, api_model, p_in, p_out):
        from llm_provider import models

        prov = registry.detect(route)
        assert prov is not None
        assert prov.name == "modal"
        assert prov.single_key_envs == ("MODAL_PROXY_TOKEN",)
        assert prov.base_url == base_url
        assert prov.model_id(route) == api_model
        assert prov.metered is True

        m_route = models.get_model(route)
        m_api = models.lookup(api_model)
        m_slug = models.lookup(route.removeprefix("modal/"))
        assert m_route is not None and m_route == m_api == m_slug
        assert m_route.provider == "modal"
        assert m_route.input == p_in
        assert m_route.output == p_out
        assert m_route.default_max_tokens == 16384
        assert m_route.reasoning is True

    def test_unknown_modal_route_returns_none(self):
        assert registry.detect("modal/unknown") is None
        assert registry.detect("modal/glm-5-3-nonexistent") is None

    def test_missing_modal_proxy_token_raises(self, monkeypatch):
        monkeypatch.delenv("MODAL_PROXY_TOKEN", raising=False)
        with pytest.raises(ValueError, match="MODAL_PROXY_TOKEN"):
            LLM("modal/glm-5-3-flash")

    def test_modal_llm_sends_api_model_and_bills_cost(self, monkeypatch):
        from llm_provider import models

        monkeypatch.setenv("MODAL_PROXY_TOKEN", "test-modal-token")
        llm = LLM("modal/glm-5-3-flash", run_cap_usd=1.0)
        create = AsyncMock(return_value=_mock_completion("ok", prompt_tokens=100, completion_tokens=50))
        llm._client.chat.completions.create = create
        assert llm.generate("hi", silent=True) == [["ok"]]
        kw = create.call_args.kwargs
        assert kw["model"] == "zai-org/GLM-5.3-Flash"
        assert kw["max_tokens"] == 16384
        assert llm.total_cost == pytest.approx(models.cost("modal/glm-5-3-flash", 100, 50))

    def test_modal_upstream_id_alias_is_scoped_to_modal_provider(self):
        from llm_provider import models

        assert models.lookup("zai-org/GLM-5.3", provider="modal") == models.lookup(
            "modal/glm-5-3"
        )
        assert models.lookup("zai-org/GLM-5.3", provider="local") is None
        assert models.lookup("zai-org/GLM-5.3", provider="together") is None
        assert models.cost("zai-org/GLM-5.3", 1_000_000, 1_000_000, provider="together") is None
        assert models.worst_case("zai-org/GLM-5.3", 100, 100, provider="together") is None

    def test_local_route_with_modal_upstream_id_is_not_billed(self):
        llm = LLM("local/zai-org/GLM-5.3")
        response = _mock_completion("ok", prompt_tokens=1_000_000, completion_tokens=1_000_000)
        sync = MagicMock()
        sync.chat.completions.create.return_value = response
        llm._sync_client = sync
        llm._client.chat.completions.create = AsyncMock(return_value=response)

        assert llm.chat([{"role": "user", "content": "hi"}], silent=True) == "ok"
        assert llm.generate("hi", silent=True) == [["ok"]]
        assert llm.total_cost == 0.0
        assert llm.unpriced_calls == 0
        assert llm.total_input_tokens == 2_000_000

    def test_together_route_with_modal_upstream_id_is_refused(self):
        llm = LLM("together_ai/zai-org/GLM-5.3")
        create_async = AsyncMock(return_value=_mock_completion("ok"))
        llm._client.chat.completions.create = create_async
        sync = MagicMock()
        llm._sync_client = sync

        with pytest.raises(BudgetExceeded):
            llm.generate("hi", max_tokens=100, silent=True)
        with pytest.raises(BudgetExceeded):
            llm.chat([{"role": "user", "content": "hi"}], max_tokens=100, silent=True)
        create_async.assert_not_called()
        sync.chat.completions.create.assert_not_called()
