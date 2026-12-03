# Dispatch: Responses API, flex tier, and 5xx retries

## Goal

Phase 4 of `agent_notes/spec.md` moves minimax's 26 `common.llm` callers onto `llm_provider.LLM`, and the spec says llm-provider must first match the features minimax uses: "the Responses API, flex tier, reasoning effort, JSON mode, and n samples per prompt".
Today llm-provider sends every OpenAI call to Chat Completions, passes `service_tier="flex"` through but bills it at standard price with the SDK's 600 s timeout, and retries only 429s at the `LLM` level.
Evidence: `providers/openai_api.py` calls only `chat.completions.create`; `models.cost` has no tier; `provider.py` `_batch.run_one` and `chat` retry only when `_is_rate_limit(e)`; `gemini.create_client` builds `genai.Client` with no retry options, so a Gemini 503 fails the call at once.
The reference behavior is minimax `experiments/common/llm.py` (`request_body`, `parse_reply`, `call`).

Question: can a minimax caller switch to `LLM(model, api="responses").generate(..., service_tier="flex", reasoning_effort=..., response_format=json)` and get the same request body, flex billing, capacity fallback, and retry behavior?
Expected answer: yes, shown by mocked tests and one real call per path on the Allen OpenAI key.

## Tasks

### Task A: Responses API on the OpenAI route

Output: `LLM(model, api="responses")` sends `client.responses.create` for `generate` and `chat`; any other route with `api="responses"` raises `ValueError` at construction.
Mapping, matching minimax: system prompt or system messages to `instructions`; remaining messages to `input`; `max_tokens` to `max_output_tokens`; `reasoning_effort` to `reasoning={"effort": ...}`; `response_format={"type": "json_object"}` to `text={"format": {"type": "json_object"}}`; `store=False`; `n > 1` raises `ValueError` (Responses returns one completion).
Parsing: text is the concatenated `output_text` parts; usage from `input_tokens`, `output_tokens` (includes reasoning), `input_tokens_details.cached_tokens`, `output_tokens_details.reasoning_tokens`.
Owned: `providers/openai_api.py`, `provider.py`, `tests/test_provider.py`, README.
Stop: tests below pass.

### Task B: flex tier

Output: `service_tier="flex"` books and bills at flex prices, gets a 900 s request timeout unless the caller sets one, and on OpenAI's 429 `resource_unavailable` settles that attempt at zero and resends once on the default tier.
Flex prices follow OpenAI's flex guide ("priced at Batch API rates, with additional discounts from prompt caching"): `batch_input`, `batch_output`, and half of `cached_input`, which matches every row of the pricing page's flex table checked on 2026-12-03.
A new `flex` column in `models.csv` marks the models that pricing page lists for flex; flex on any other model raises `ValueError` before sending.
The charged tier is the one the response reports (`response.service_tier`), so a request served on default is billed at default.
Owned: `models.py`, `models.csv`, `provider.py`, `providers/openai_api.py`, tests.
Depends on A only through shared files.

### Task C: retries on 5xx

Output: `generate` and `chat` retry 5xx, 408, 409, and connection or timeout errors with the same backoff as 429s (without halving the concurrency window or rotating keys), on every route.
A 5xx response settles at zero (the provider answered with an error and returned no completion, as minimax's ledger assumes); a 504, a timeout, or a dropped connection still settles at the worst case, since generation may have run and been billed.
Owned: `provider.py`, tests.

## Acceptance

Written before the work, each failing now:

1. `generate` with `api="responses"` sends `responses.create` with `instructions`, `input`, `max_output_tokens`, `reasoning`, `text.format`, `store=False`, and returns `output_text`; `n=2` raises.
2. `models.cost(..., tier="flex")` equals batch prices plus half-price cached input; flex on a model without the flag raises before any request.
3. A flex call whose response reports `service_tier="flex"` adds the flex cost to `total_cost`; a 429 `resource_unavailable` is followed by one default-tier request and returns its text.
4. A 503 then a success returns the success from `generate` and from `chat`, and the ledger holds a zero-charge error row plus the ok row.
5. `uv run --extra dev pytest -q` passes, and `uv run python tests/acceptance.py overshoot --iters 50` passes (caps semantics touched through `_billed`).

Smoke run of the real path, Allen OpenAI key, run tag `llm-provider-smoke`, `run_cap_usd=1`: one `generate` on chat and one on responses with `gpt-5.4-nano`, one responses call with `service_tier="flex"`, `reasoning_effort="low"`, and JSON mode; each returns sane text, the response reports the requested tier, and each ledger row costs under a cent (the ledger has no tier column, so the flex rows show as half the default cost).

## Defaults (logged, not asked)

- Spend: under $1 total on `OPENAI_API_KEY_ALLEN` (cap $100/day).
- Flex capacity fallback is on by default, as in minimax; the fallback attempt is a separate ledger row.
- Executed in the current session rather than by background workers: the three tasks share `provider.py` and total a few hundred lines.
