# llm-provider for agents

Every paid LLM call from Yoonho's Python code goes through this package; it enforces his per-key daily caps and records every call in one ledger per machine.
Human-facing detail is in README.md and the design in agent_notes/spec.md.

## Making calls

```python
from llm_provider import LLM, BudgetExceeded

llm = LLM("gpt-5.6-luna", run="exp-042", run_cap_usd=5)   # run tags the ledger; run_cap_usd is optional
texts = llm.generate(prompts, system_prompt="...")         # list of prompts -> list of [completion]
reply = llm.chat([{"role": "user", "content": "hi"}])      # one string
one = llm.complete(messages, max_tokens=4096)               # one attempt, no retries: .text, tokens, .tier, .cost, .response
```

- Never call a provider SDK directly: a raw call skips the caps and the ledger.
- Always pass `run=` (or set `LLM_RUN`); untagged calls land under `untagged/<script>`.
- Leave `max_tokens` unset unless you need a smaller one; the default comes from `src/llm_provider/models.csv`.
- `BudgetExceeded` means a cap would be passed or the model has no price. Stop and report it; never raise a cap or add a price to get past it.
- Routes: `gpt-*`, `gemini/...`, `anthropic/...`, `xai/...`, `meta/...`, `openrouter/...` (`:free` models only), `local/...` (unmetered).

## Caps and spend

- Caps live in `~/.config/llm-provider/caps.toml`, by secrets-file key name, per Pacific day. Only Yoonho changes them.
- Spend so far: `llm_provider.run_status("exp-042", total=N)` gives calls, errors, spend, and an ETA after 50 calls.
- The ledger is SQLite at `~/.local/share/llm-provider/llm.db` (`/scr/yoonho/llm-provider/llm.db` on IRIS): tables `calls`, `daily_totals`, `run_totals`, `bookings`.
- A job on another machine or in a container (Modal) gets a sub-cap from its launcher: `env = llm_provider.grant("OPENAI_API_KEY_ALLEN", run="job", usd=20)`, pass `env` to the job, then `llm_provider.settle_grant(env["LLM_GRANT"], spent_usd)` when it ends.
- Wrap long jobs in `babysit --name exp-042 --cap-usd 5 -- CMD` (dotfiles): it tags calls with the run and fires on stalls, spend overruns, and 429/5xx bursts.

## Changing this repo

- Adding a model is one row in `models.csv` with its list prices; set `default_max_tokens` to about twice its observed p99 output length (16384 or more for reasoning models).
- Run `uv run --extra dev pytest -q` before committing; run `uv run python tests/acceptance.py overshoot --iters 50` after touching `caps.py` or `store.py`.
- Lessons from past changes are in `agent_notes/lessons.md`.
