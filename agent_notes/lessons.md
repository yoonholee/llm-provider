# Lessons Learned

## 2026-02-17: llm_provider.py optimization

### Architecture: per-provider routing
Provider detection: Gemini (`gemini/*`), OpenAI (`gpt-*`, `o1*`, `o3*`, `o4*`, `chatgpt-*`), Together (`together_ai/*`), SambaNova (`sambanova/*`), OpenRouter (`openrouter/*`), Local (`local/*`). Anthropic moved from litellm to its direct SDK on 2026-12-02 (see below).
- OpenAI: `AsyncOpenAI(http_client=httpx.AsyncClient(http2=True))` -- HTTP/2 is the key
- Together: `AsyncOpenAI(api_key=..., base_url="https://api.together.xyz/v1")` -- default httpx
- Gemini: `genai.Client(api_key=...)` -- native SDK with streaming
- Default `max_concurrent=32` (benchmarked optimal for OpenAI; c=64 triggers rate limiting)
- Adaptive concurrency via AIMD semaphore: +1 on success, halve on 429

### What worked
| Optimization | Impact | Notes |
|---|---|---|
| Direct OpenAI SDK + HTTP/2 | 1.5-2x throughput, 2x TTFT | `http2=True` is the only httpx knob that matters |
| Direct Together SDK | 1.6x throughput, 2.5x TTFT | Avoids litellm overhead |
| Native Gemini SDK | 1.4x TTFT + correctness | Fixes litellm content=None bug |
| Concurrency: 256 → 32 | Prevents rate limiting | c=32 = 3691 tok/s, c=64 = 2308 tok/s (OpenAI) |
| thinking_budget=0 | Fastest Gemini config | 0.67s vs 0.84s for thinking_level=MINIMAL |
| Client reuse | Critical | Per-request creation dropped Gemini 887 → 245 tok/s |

### What didn't work
| Idea | Result |
|---|---|
| httpx keepalive_expiry, pool_timeout, big pool | No improvement on top of http2 |
| TCP_NODELAY (socket_options) | Not supported by httpx.AsyncClient |
| HTTP/2 for Together | Hurt throughput |
| HTTP/2 for OpenRouter | 2.6x slower (0.95s vs 2.47s wall, c=16). Proxy layer negates multiplexing benefit. |
| Direct Anthropic SDK | Slower than litellm at c=32 (1543 vs 1882 tok/s), noisy at c=64. HTTP/2 doesn't help. |
| Scheduling order (longest-first) | Minimal effect with gather+semaphore |
| litellm 1.81.x | Worse bugs than 1.80.9 (pass-through broken, event loop spam) |

### Provider-specific notes

**OpenAI:**
- c=32 optimal, c=64 hits rate limit wall
- Prefix caching: automatic for gpt-4.1-mini+ (49% cached on 2nd batch, needs >=1024 token prefix). gpt-4.1-nano doesn't support it. Mainly cost savings (50% off), minimal TTFT impact.
- Long system prompts don't hurt TTFT or throughput

**Gemini 3 Flash:**
- `thinking_budget=0` disables thinking (fastest). `thinking_level` and `thinking_budget` can't be mixed (400 error). `thinking_budget=0` works on both Gemini 2.5 and 3.
- Default temperature 1.0 is optimal. Lower causes thinking loops.
- Scales linearly to c=64 without rate limiting (unlike OpenAI)
- TTFT is rock-steady (~0.87s) regardless of system prompt length
- Long system prompts don't hurt throughput at all (1986 tok/s with long sys vs 1796 without)
- Must reuse `genai.Client` across requests
- Cache key must reflect actual thinking_config
- `chunk` after async for is undefined if stream is empty -- always track `last_chunk = None`

**Together:**
- Default httpx settings are optimal. HTTP/2 hurts. Big pool doesn't help.
- Suffers badly with long system prompts (4.14s TTFT vs 0.23s for OpenAI)

**Anthropic:**
- Direct SDK vs litellm, measured 2026-02-17 with anthropic 0.81.0 (litellm was dropped on 2026-12-02 anyway):
  - c=32: direct+h2 = 0.80-0.83x of litellm (consistently slower, 3 runs)
  - c=64: noisy (0.58x to 1.13x), no reliable advantage either way
  - TTFT p50 slightly better with direct+h2 at c=64 (~0.49s vs ~0.74s) but throughput isn't
  - HTTP/2 doesn't help Anthropic the way it helps OpenAI (non-streaming: h2 was 1275 vs default 1376 tok/s at c=32)
  - Hypothesis: Anthropic API may use connection-level rate limiting that negates HTTP/2 multiplexing benefits

### Adaptive concurrency / AIMD (2026-02-17)

Replaced fixed `asyncio.Semaphore(max_concurrent)` with AIMD controller.
- On success: window += 1 (up to max)
- On 429 RateLimitError: window //= 2 (floor at 4)
- Throughput: +9% OpenAI, +4% Gemini in benchmarks (within noise, but lower variance)
- Real value: robustness. Adapts to rate limit changes without manual tuning.
- Detection: `type(exc).__name__ == "RateLimitError"` or `status_code == 429`

### uvloop (2026-02-17) -- no improvement

Tested uvloop as event loop replacement. Results within noise on Python 3.13:
- OpenAI: 846 tok/s (baseline 965) -- actually worse
- Gemini: 775 tok/s (baseline 742) -- marginally better
Not worth the dependency. The asyncio bottleneck is API latency, not event loop scheduling.

### Concurrency sweep (2026-02-17)

n=64 prompts, streaming, direct SDK vs litellm at each concurrency level.

**OpenAI (gpt-4.1-nano):**
| c | Path | tok/s | TTFT p50 | TTFT p95 | wall |
|---|---|---|---|---|---|
| 32 | direct | 2456 | 0.213s | 0.753s | 3.50s |
| 32 | litellm | 1674 | 0.507s | 1.585s | 5.26s |
| 64 | direct | 4096 | 0.293s | 0.563s | 2.09s |
| 64 | litellm | 1783 | 0.766s | 2.924s | 4.70s |

Key: HTTP/2 multiplexing dominates at c=32+. litellm's HTTP/1.1 can't multiplex, so each concurrent request needs its own TCP connection, hitting limits.

**Gemini (gemini-3-flash-preview):**
| c | Path | tok/s | TTFT p50 | TTFT p95 | wall |
|---|---|---|---|---|---|
| 8 | direct | 682 | 0.836s | 1.025s | 12.57s |
| 8 | litellm | 640 | 0.826s | 1.039s | 13.15s |
| 16 | direct | 1369 | 0.800s | 1.063s | 6.28s |
| 16 | litellm | 1303 | 0.818s | 1.033s | 6.44s |
| 32 | direct | 2420 | 0.872s | 1.076s | 3.52s |
| 32 | litellm | 2329 | 0.814s | 1.057s | 3.75s |
| 64 | direct | 4209 | 0.889s | 1.096s | 2.00s |
| 64 | litellm | 2692 | 0.915s | 2.275s | 3.17s |

Key: Nearly identical until c=64, where direct SDK pulls ahead 1.6x. Gemini native SDK uses HTTP/2 by default. litellm's p95 TTFT degrades 2.1x at c=64.

**Together (Llama-3.3-70B-Instruct-Turbo):**
| c | Path | tok/s | TTFT p50 | TTFT p95 |
|---|---|---|---|---|
| 32 | direct | 2010 | 0.394s | 0.984s |
| 32 | litellm | 1597 | 0.475s | 1.145s |
| 64 | direct | 1145 | 0.850s | 2.625s |
| 64 | litellm | 1720 | 0.806s | 5.112s |

Key: Direct wins at c=32 (1.3x), but at c=64 Together's rate limits kick in and both degrade. HTTP/2 actually hurts Together (tested separately).

**Anthropic (claude-haiku-4.5, anthropic 0.81.0):**
| c | Path | tok/s | TTFT p50 | TTFT p95 |
|---|---|---|---|---|
| 8 | direct+h2 | 462 | 0.570s | 1.214s |
| 8 | litellm | 658 | 0.445s | 0.686s |
| 16 | direct+h2 | 940 | 0.446s | 0.911s |
| 16 | litellm | 1062 | 0.462s | 0.932s |
| 32 | direct+h2 | 1543 (median of 3) | 0.486s | 0.803s |
| 32 | litellm | 1861 (median of 3) | 0.544s | 0.776s |
| 64 | direct+h2 | 1587 (high variance) | 0.491s | 1.003s |
| 64 | litellm | 1972 (high variance) | 0.793s | 1.796s |

Key: litellm is consistently faster at c=8-32. At c=64, throughput is noisy (ratio 0.58-1.13x across runs). Direct+h2 has better TTFT p50 at c=64 but unreliable throughput advantage. HTTP/2 doesn't help Anthropic — may use per-connection rate limiting. Decision: keep on litellm.

### OpenRouter (2026-02-22)

- Provider: `openrouter/*` prefix, base URL `https://openrouter.ai/api/v1`
- Defaults to `extra_body={"provider": {"sort": "price"}}` (cheapest provider first)
- `allow_fallbacks` is true by default on OpenRouter side, auto-falls back if cheapest is slow/down
- Override sorting: `extra_body={"provider": {"sort": "throughput"}}` for fastest
- Other useful controls: `require_parameters`, `data_collection: "deny"`, `quantizations`
- HTTP/2 hurts (same as Together). Proxy layer negates multiplexing. Left HTTP/2 off.
- OpenRouter min `max_tokens` varies by backend provider (Azure rejects <16). Use >=32 to be safe.
- Benchmark (c=16, 3 runs, openai/gpt-4.1-mini via OpenRouter):

| Proto | wall | p50 | p95 |
|---|---|---|---|
| HTTP/1.1 | **0.95s** | **0.38s** | **0.80s** |
| HTTP/2 | 2.47s | 0.77s | 2.47s |

### Multi-model parallel API (2026-02-22)

- `multi_generate(models, prompts, ...)` and `multi_chat(models, messages, ...)`: query N models in parallel
- Uses `ThreadPoolExecutor(max_workers=len(models))`, one thread per model
- Each model's `LLM.generate()` handles its own async batching internally
- Returns `dict[str, ...]` keyed by model name
- No shared concurrency control across models (each has its own AIMD semaphore)

### Adaptive concurrency v2 (2026-02-22)

- Replaced `_AIMDSemaphore` with `_AdaptiveSemaphore`: header-aware + AIMD fallback
- OpenAI `x-ratelimit-remaining-requests` / `x-ratelimit-limit-requests` headers parsed via httpx `event_hooks`
- EMA smoothing (alpha=0.3) prevents oscillation when headers fluctuate
- `_has_header_signal` flag: once headers arrive, AIMD on_success becomes no-op (prevents double-counting)
- Semaphore now persistent on `LLM` instance -- rate limit state carries across `generate()` calls
- httpx event_hooks don't need `with_raw_response()` -- they fire on every response transparently

### Batch API (2026-02-22)

- All three major providers supported: OpenAI (file-based JSONL), Anthropic (inline requests), Gemini (InlinedRequest)
- Batch IDs are stateless strings: `"{provider}:{n_prompts}:{booking_id}:{raw_id}"` -- no instance state needed between submit/retrieve
- OpenAI: upload JSONL file -> `batches.create` -> poll `batches.retrieve` -> `files.content` to download output JSONL
- Anthropic: inline `messages.batches.create(requests=[...])` -> poll `messages.batches.retrieve` -> iterate `messages.batches.results(id)`
- Gemini: inline `batches.create(model=..., src=[InlinedRequest(...)])` -> poll `batches.get(name=...)` -> `batch_job.dest.inlined_responses`
- All providers return results in arbitrary order -- must reorder by `custom_id` index

### Future optimization ideas (not yet implemented)
- **Structured output / JSON mode**: Constrained decoding eliminates retry-on-parse-failure.
- After HTTP/2 + direct SDK, the bottleneck is API servers. Further gains come from spending less, not going faster.

## 2026-12-02: caps and ledger rewrite

- The direct Anthropic SDK benchmarked slower than litellm in February (see What didn't work); it replaced litellm anyway so litellm and its cache could go. Re-benchmark if Anthropic throughput matters.

- `generate()` runs each batch in a fresh `asyncio.run` loop, so an async client created in an earlier loop fails with "Event loop is closed" on the second call; the client is now recreated per loop (`_bind_async_client`).
- `_run_async` caught every `RuntimeError` from `asyncio.run` and reran the same coroutine under nest_asyncio, turning any RuntimeError raised inside a call into "cannot reuse already awaited coroutine"; it now checks for a running loop first.
- Several processes opening a new SQLite file at once can fail `PRAGMA journal_mode=WAL` with "database is locked" without waiting on the busy timeout; `store.connect` retries.
- xAI does not cap reasoning tokens with `max_tokens` and reports them outside `completion_tokens`.
- Anthropic's API version 2026-10-21 rejects `temperature`, `top_p`, and `top_k`.
