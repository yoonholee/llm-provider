# llm-provider

One Python client for every paid LLM call: direct SDKs per provider, async batching, per-key daily caps that do not serialize calls, and one call ledger per machine.

Every call books its worst-case cost (request bytes as input tokens plus `max_tokens` of output, at list price) against the key's daily cap and the run's cap before it is sent, then settles to the billed cost.
Book and settle are each one short `BEGIN IMMEDIATE` transaction on a SQLite file shared by all processes on the machine, so hundreds of calls run at once while every process sees the same totals.
Design: `agent_notes/spec.md`. Agents start with `AGENTS.md`.

## Install / upgrade

```bash
uv add "llm-provider @ git+https://github.com/yoonholee/llm-provider" --upgrade
```

## Usage

```python
from llm_provider import LLM

llm = LLM("gpt-5.6-luna", run="my-experiment")
results = llm.generate(["What is 2+2?", "Name a color."])
# [["4"], ["Blue"]]

# With system prompt
llm = LLM("gemini/gemini-4-neon", run="my-experiment")
results = llm.generate("Solve: 2+2", system_prompt="Be concise.")

# Batching happens automatically: all prompts run concurrently
llm = LLM("gpt-5.6-luna", run="my-experiment", run_cap_usd=5)
results = llm.generate([f"Question {i}" for i in range(100)])

# Check usage
print(llm.total_input_tokens, llm.total_output_tokens, llm.total_cost)
```

### Multi-turn chat

```python
result = llm.chat([
    {"role": "system", "content": "Be concise."},
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "4"},
    {"role": "user", "content": "And 3+3?"},
])  # -> "6"
```

### Responses API and flex tier (OpenAI)

```python
llm = LLM("gpt-5.6-luna", run="my-experiment", api="responses")
reply = llm.chat(
    [{"role": "system", "content": "Answer in JSON."}, {"role": "user", "content": "Return json: {...}"}],
    service_tier="flex", reasoning_effort="low", response_format={"type": "json_object"},
)
```

- `api="responses"` sends Chat Completions-style arguments to the Responses API: system messages become `instructions`, `max_tokens` becomes `max_output_tokens`, `reasoning_effort` and `response_format` map to `reasoning` and `text.format`, and `store` defaults to false. It returns one completion, so `n > 1` is refused. JSON mode needs the word "json" in the input messages, not only in the instructions.
- `service_tier="flex"` works on either API for models with `flex=1` in `models.csv` and is refused on others before sending. It is booked and billed at flex prices (batch rates, cached input at half the cached price), billed at the tier the response reports, and waits up to 15 minutes. When flex has no capacity (429 `resource_unavailable`) the call is resent once on the default tier at default prices.

### Retries

`generate` and `chat` retry 429s, 5xx, 408, 409, and failed connections up to 5 times with exponential backoff, on top of the OpenAI and Anthropic SDKs' own 2 retries. Only a 429 halves the concurrency window and rotates keys. A 5xx settles at zero, except a 504, which like a timeout or a dropped connection may have been billed and settles at its worst case.

### Multi-model parallel

Query multiple models on the same prompt(s), in parallel:

```python
from llm_provider import multi_generate, multi_chat

# Batch generation across models
results = multi_generate(
    ["gpt-5.6-luna", "gemini/gemini-4-neon", "xai/grok-4.7"],
    ["What is 2+2?", "Name a color."],
)
# {"gpt-5.6-luna": [["4"], ["Blue"]], ...}

# Chat across models
results = multi_chat(
    ["gpt-5.6-luna", "meta/muse-spark-1.3"],
    [{"role": "user", "content": "Hello"}],
)
# {"gpt-5.6-luna": "Hi!", "meta/muse-spark-1.3": "Hello!"}
```

### Batch API (50% cost savings)

For offline workloads, the batch API submits to provider batch endpoints at half the cost of real-time requests. Same return format as `generate()`.

```python
llm = LLM("gpt-5.6-luna", run="my-batch")

# All-in-one: submit, poll, retrieve
results = llm.batch(["What is 2+2?", "Name a color."], system_prompt="Be concise.")
# [["4"], ["Blue"]]  -- same format as generate()

# Split workflow for long-running jobs
batch_id = llm.batch_submit(["What is 2+2?", "Name a color."])
# "openai:2:<booking id>:batch_abc123"

status = llm.batch_status(batch_id)
# {"status": "in_progress", "counts": {"completed": 1, "failed": 0, "total": 2}}

results = llm.batch_retrieve(batch_id)  # None if not done
# [["4"], ["Blue"]]
```

`batch()` polls every 60 s by default (`poll_interval`). Batch IDs are self-contained strings, so results can be retrieved from another process. A batch is charged its worst case at batch prices.

Supported models:
- `gpt-*`, `o3-*`, `o4-*` (OpenAI)
- `anthropic/*` (Anthropic)
- `gemini/*` (Gemini)
- other routes raise `NotImplementedError`

## Caps, runs, and sub-caps

- Daily caps per key live in `~/.config/llm-provider/caps.toml` (`LLM_CAPS`), by secrets-file name, on the Pacific calendar day. A key with no entry and no run cap uses a $50/day fallback (overridable via `[defaults] daily_usd` in `caps.toml` or `LLM_DEFAULT_DAILY_CAP_USD`).
- Tag each run with `run=` or `LLM_RUN`; `run_cap_usd=` or `LLM_RUN_CAP_USD` adds a cap for that run. Untagged calls are logged under `untagged/<script>`.
- `max_tokens` defaults to the model table's value (about twice the observed p99 output length) and is sent to the provider as the real limit.
- A job that runs elsewhere (Modal) gets a sub-cap: `env = llm_provider.grant("OPENAI_API_KEY_ALLEN", run="job", usd=20)` holds $20 of the key's cap and returns the job's environment; `settle_grant(env["LLM_GRANT"], spent_usd)` releases it. A grant whose launcher dies settles at its full amount.
- Errors that cannot have been billed (429, other 4xx, refused connections) settle at zero; other errors settle at the worst case, as do bookings of processes that died.
- A 429 sets a cooldown for the key that every process on the machine waits out.
- `llm_provider.run_status("my-experiment", total=N)` reports calls, spend, and an ETA once 50 calls have settled.

## Model naming

- `gpt-*`, `o3-*`, `o4-*` -- OpenAI (direct SDK, HTTP/2)
- `gemini/...` -- Gemini (native SDK)
- `anthropic/...` -- Anthropic (native SDK; `temperature`, `top_p`, `top_k` are dropped, since the current API version rejects them)
- `xai/grok-...` -- xAI; reasoning tokens are not capped by `max_tokens`, so the worst case adds 128k of them
- `meta/muse-...` -- Meta Muse
- `together_ai/...`, `sambanova/...`, `openrouter/...` -- OpenAI-compatible
- `local/...` -- local OpenAI-compatible server, unmetered

Prices and default `max_tokens` are in `src/llm_provider/models.csv`; a model missing from it is refused.

## Files and environment

- Keys are read from `~/.config/dotfiles/secrets.env` (`LLM_SECRETS_FILE`), falling back to the environment; comma-separated values rotate on 429.
- Store: `~/.local/share/llm-provider/llm.db`, or `/scr/yoonho/llm-provider/llm.db` where `/scr/yoonho` exists, or `LLM_DB`. It must be on local disk.
- `LLM_STORE_BODIES=0` stops storing compressed prompts and responses.
- `LOCAL_BASE_URL` overrides the local server URL (default `http://localhost:30000/v1`).

## Measured (2026-12-02, laptop, local mock provider)

| Check | Before | After |
|---|---|---|
| Capped calls per minute, 5 s latency, 4 processes | 12 (llm_toolkit flock guard) | 1,790 |
| Uncapped throughput on the same harness | 1,753 (previous llm-provider) | 1,790 with caps on |
| Cap check per call at 70 calls/s, 8 processes, p50 / p99 | 8.9 / 212 ms (flock guard) | 1.5 / 11 ms |
| Spend over cap, 1,000 fuzz runs with a worker `kill -9`'d mid-run | no cross-process cap | max 1.00x of cap, 80,971 calls |
| Second `generate()` in one process | fails, "Event loop is closed" | works |

The p99 cap check misses its 5 ms target (the laptop's load average was about 14); Yoonho accepted it on 2026-12-02, since calls take 3 to 10 s.

## Checks

```bash
uv run --extra dev pytest -q
uv run python tests/acceptance.py overshoot --iters 1000
uv run python tests/acceptance.py throughput
uv run python tests/acceptance.py overhead
```
