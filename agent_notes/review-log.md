# Review log

| Date | Trigger | Range | Claim or scope | Proved | Changed the result |
|---|---|---|---|---|---|
| 2026-12-02 | attack | 43a3806..e15b1bf | A key's daily charged spend never exceeds its cap under concurrency and SIGKILL | 2 (chat(n) booked one completion; day read before the booking lock) | Yes: both fixed in fa1a03a with regression tests |
| 2026-12-03 | attack | 45391aa..staged | Responses API mapping, flex booking and billing with one default-tier fallback, 5xx retries settled at zero, no undercharge | 3 (tier-only usage settled a usage-less success at zero; a retry after fallback went back to flex; chat text parts crashed the Responses mapping) | Yes: all three fixed before commit with regression tests |
