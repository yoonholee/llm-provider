# Spec: one LLM client with caps, ledger, and ETAs

Status: core built and pushed 2026-12-02 (llm-provider phases 1 and 2); measured results are in README.md. Callers in other repos (phases 3 to 5) are open.
Scoping numbers behind it: `~/repos/vault/agent_notes/llm-gateway/scoping.md`.

## Goal

Every paid LLM call from any of Yoonho's Python code goes through `llm-provider`.
That one library enforces per-key daily caps without serializing calls, records every call in one ledger per machine, and can estimate how long a run has left.
Today five overlapping layers do parts of this, and the cap that exists runs capped calls one at a time.

## Non-goals

- No daemon or HTTP gateway; all callers are Python.
- No cross-machine quota: caps hold per machine, so a key used on N machines can spend N times its cap.
- No response cache in v1; the ledger records a content hash so one can be added later.
- No LLM in the request path.

## Public interface

The existing `LLM` class stays the entry point, with the same `generate`, `chat`, and `batch*` methods.
New constructor arguments, each also readable from the environment:

| Argument | Env var | Meaning |
|---|---|---|
| `run` | `LLM_RUN` | Tag written on every ledger row; required for paid calls |
| `run_cap_usd` | `LLM_RUN_CAP_USD` | Optional cap for this run, checked with the key's daily cap |
| `max_tokens` | none | Optional; defaults to the model's entry in the model table |

A call is refused with `BudgetExceeded` before it is sent when booking it would pass any cap.
A paid call without a run tag is refused.

## Keys

Keys are read from `~/.config/dotfiles/secrets.env` (the file minimax already reads), never from the process environment.
A raw SDK call in an experiment then has no key and fails immediately.
Each key has an id (the hash of the key, as in today's `api_key_hash`) and a daily cap in `~/.config/llm-provider/caps.toml`.
The caps follow CLAUDE.md: $100 per Allen Google key, $500 per Allen xAI and Meta Muse key, $10 per lab key; a key with no cap entry is refused.
The cap day is the Pacific calendar day.

## Model table

One table holds, per route: input, cached-input, and output price per million tokens; default `max_tokens`; and whether it bills reasoning tokens as output.
It replaces `llm-provider`'s `prices.csv` and the toolkit's pricing layer, which moves here (`llm prices` keeps refreshing it).
Default `max_tokens` is about twice the ledger's p99 output length for that model, rounded up, and larger for reasoning models.
The default is sent to the provider as the real limit, so the booking is an upper bound.
A route with no price or a stale price is refused, as today.

## Store

One SQLite file per machine in WAL mode, on local disk: `~/.local/share/llm-provider/llm.db` on the Mac and `/scr/yoonho/llm-provider/llm.db` on IRIS nodes.
Opening it on a network filesystem raises an error.

Tables:

- `bookings(id, key_id, run, worst_usd, pid, host, created_ms)`: one row per call in flight.
- `daily_totals(key_id, day, spent_usd)` and `run_totals(run, spent_usd)`: running sums so the cap check is O(1).
- `calls(...)`: the ledger, with today's `usage` columns plus `run`, `content_hash`, and `body_id`.
- `bodies(id, hash, zstd_blob)`: compressed prompt and response text, prompts deduplicated by hash.
- `cooldowns(key_id, until_ms)`: set on a 429 so every process on the machine backs off together.

## Call path

1. Book: in one `BEGIN IMMEDIATE` transaction, read the key's and run's totals and open bookings, refuse if spent plus held plus this call's worst case passes a cap or the key's open bookings exceed its in-flight limit, else insert the booking and commit.
2. Send the request with no lock held, waiting out any cooldown first.
3. Settle: in one transaction, delete the booking, add the actual cost to both totals, and insert the ledger row; the body goes to `bodies` from a background writer.
4. Errors: a response with usage settles at its billed cost; an error with unknown billing settles at the worst case; a cut stream settles from its final usage chunk if present, else from counted tokens, else at the worst case.
5. Crash: on open, any booking whose pid is no longer alive on this host settles at the worst case.

The worst case is input tokens bounded from the request bytes, plus `max_tokens`, at list price.

## ETA

`llm usage --run NAME` reports calls done, spend, and an ETA once the run has 50 settled calls.
The ETA uses the run's median output length and time per call per model and the observed concurrency; the caller passes the total call count (`LLM(..., run_total=N)` or `LLM_RUN_TOTAL`).

## Analysis

A nightly job copies each machine's `llm.db` into the run store (`yoonholee/sandbox-runs`).
DuckDB reads the SQLite files directly for cross-machine queries, and Datasette serves a browsable view.

## Acceptance checks

All run against a local mock provider with a fixed delay and random costs, so they spend nothing.

1. Overshoot: about 1,000 fuzz runs, many processes against a $10 cap with random `kill -9` mid-call; final spend over cap is at most 1.0 in every run.
2. Throughput: capped calls per minute at 5 s mock latency is at least 50 times today's guard.
3. Overhead: book plus settle adds under 5 ms per call at 70 calls per second.
4. Wasted cap: the share of the cap spent when refusals start is reported (not gated).
5. Stability: rerun one past heavy job (an ifbench slice) and compare connection errors and 429s per 1,000 calls with its old ledger rows.

## Open questions

- Decided 2026-12-02: Anthropic uses its SDK directly and litellm is gone; Modal-style jobs get sub-caps through `grant`; the toolkit's old `usage.db` is left untouched, neither imported nor deleted.
- The ETA uses observed throughput (calls settled per second since the run's first call) rather than per-model output lengths, which is simpler and already reflects concurrency.
- Untagged calls are logged under `untagged/<script>` with a warning instead of being refused, so existing scripts keep working until they set a run tag.

## Deletion plan

Line counts are today's; "net" is rough.

### Phase 1: build the core in `llm-provider` (adds about 900 lines)

Add `caps.py` (book, settle, crash recovery), `store.py` (schema, writer thread), and `models.py` (the model table, moved from the toolkit's `pricing.py`).
Wire them into `LLM`, add the mock provider and checks 1 to 3, and land only when they pass.

### Phase 2: delete inside `llm-provider` (about −330)

| Remove | Lines | Why |
|---|---|---|
| `_cache.py` | 73 | Cache dropped |
| `pricing.py` and `prices.csv` | 45 | Replaced by the model table |
| `bench_ab.py` | 122 | Compares against litellm |
| `providers/litellm_api.py` and the litellm dependency | 89 | Only if Anthropic gets a direct path |

### Phase 3: dotfiles `llm_toolkit` (about −2,400)

| Remove | Lines | Replaced by |
|---|---|---|
| `client.py` | 651 | `llm_provider.LLM` |
| `ledger.py` | 420 | `llm-provider` store |
| `budget.py` | 191 | `caps.py` |
| `store.py` | 98 | `bodies` table |
| `batch.py` | 148 | `llm-provider` batch API |
| `pricing.py` | 442 | Moved, not deleted |
| Tests: `test_client`, `test_ledger`, `test_store`, `test_sdk_runtime`, `tools/test_llm_budget.py` | 855 | Phase 1 checks |

What stays: the `llm` CLI and its `models`, `prices`, `usage`, `bench` commands (now reading the new store), `catalog.py`, `consult.py`, and `session_index.py`, which are not about making calls.
`llm call` becomes a few lines over `LLM`.

### Phase 4: minimax (about −1,500)

| Remove | Lines | Replaced by |
|---|---|---|
| `common/ledger.py` | 288 | `caps.py` and the store |
| `common/spend.py` | 214 | Same |
| `common/llm.py`, except `code_blocks` and `parse_json` | about 560 | `llm_provider.LLM` |
| `tests/test_ledger.py`, `test_spend.py`, `test_llm_call.py` | 505 | Phase 1 checks |

26 files import `common.llm`; each switches to `LLM` with a run tag.
`llm-provider` must first match the features minimax uses: the Responses API, flex tier, reasoning effort, JSON mode, and n samples per prompt.

### Phase 5: sandbox (about −100)

`common/llm.py` keeps `FakeLLM` and `get_llm` and drops `Budgeted` and `SANDBOX_BUDGET_USD`, which the run cap replaces.

### Totals

About 4,300 lines removed and 900 added, so roughly −3,400 net across four repos.
Five copies of call, cap, and ledger logic become one.
