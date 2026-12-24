"""Per-key daily caps and per-run caps: book the worst case before a call, settle the real cost after.

Book and settle are each one short transaction on the machine's store, so calls run in parallel
while every process on the machine sees the same spent and held totals.

Config `~/.config/llm-provider/caps.toml` (or `LLM_CAPS`) names keys by their secrets-file variable:

    [keys.OPENAI_API_KEY_ALLEN]
    daily_usd = 100
    max_in_flight = 256     # optional

Keys whose values are equal share one cap (an alias such as OPENAI_API_KEY counts against its target).
A comma-separated pool of keys shares the one cap of its entry.
A paid call through a key with no cap entry is refused unless a run cap is set, which is how a
job launched elsewhere (for example on Modal) runs under a sub-cap granted by its launcher.
"""

import hashlib
import json
import os
import re
import time
import tomllib
import uuid
import zlib
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from llm_provider import store

PACIFIC = ZoneInfo("America/Los_Angeles")
DEFAULT_DAILY_USD = 50.0
DEFAULT_MAX_IN_FLIGHT = 256
_REAP_INTERVAL_S = 30.0


class BudgetExceeded(RuntimeError):
    """Booking this call would pass a daily or run cap, or its cost cannot be bounded."""


# --- Keys and config ---


def secrets_path() -> Path:
    return Path(
        os.environ.get("LLM_SECRETS_FILE", Path.home() / ".config/dotfiles/secrets.env")
    )


_VAR = re.compile(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?")


def _read_secrets(path: Path) -> dict[str, str]:
    """KEY=VALUE lines, with optional `export`, quotes, and `$NAME` references to earlier lines
    (not expanded inside single quotes), as the shell would read them."""
    values: dict[str, str] = {}
    try:
        text = path.read_text()
    except OSError:
        return values
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.removeprefix("export ").split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] == "'":
            value = value[1:-1]
        else:
            value = value.strip('"')
            value = _VAR.sub(
                lambda m: values.get(m.group(1), os.environ.get(m.group(1), "")), value
            )
        if value:
            values[name.strip()] = value
    return values


def secret(name: str) -> str | None:
    """A key from the secrets file, falling back to the process environment (for containers)."""
    return _read_secrets(secrets_path()).get(name) or os.environ.get(name) or None


def key_id(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class KeyCap:
    daily_usd: float
    max_in_flight: int
    pool: tuple[str, ...] = ()  # ids of the other keys that draw on the same cap


def caps_path() -> Path:
    return Path(
        os.environ.get("LLM_CAPS", Path.home() / ".config/llm-provider/caps.toml")
    )


_caps_cache: tuple[tuple, tuple[dict[str, KeyCap], KeyCap]] | None = None


def _mtime(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def _load_config() -> tuple[dict[str, KeyCap], KeyCap]:
    """Per-key caps and fallback cap, reread only when config, secrets, or env override changes."""
    global _caps_cache
    env_default = os.environ.get("LLM_DEFAULT_DAILY_CAP_USD")
    stamp = (
        str(caps_path()),
        _mtime(caps_path()),
        str(secrets_path()),
        _mtime(secrets_path()),
        env_default,
    )
    if _caps_cache is not None and _caps_cache[0] == stamp:
        return _caps_cache[1]
    result = _read_caps(env_default)
    _caps_cache = (stamp, result)
    return result


def load_caps() -> dict[str, "KeyCap"]:
    """Caps by key id, reread only when the caps or secrets file changes."""
    return _load_config()[0]


def default_cap() -> KeyCap:
    """Fallback daily cap for keys not listed in caps.toml."""
    return _load_config()[1]


def _read_caps(env_default: str | None = None) -> tuple[dict[str, KeyCap], KeyCap]:
    """Caps by key id and fallback cap. Aliases with the same value take the smaller cap."""
    path = caps_path()
    config = tomllib.loads(path.read_text()) if path.exists() else {}
    defaults = config.get("defaults", {})
    default_usd = (
        float(env_default)
        if env_default is not None
        else float(defaults.get("daily_usd", DEFAULT_DAILY_USD))
    )
    default_in_flight = int(defaults.get("max_in_flight", DEFAULT_MAX_IN_FLIGHT))
    fallback = KeyCap(default_usd, default_in_flight)
    out: dict[str, KeyCap] = {}
    for name, entry in config.get("keys", {}).items():
        value = secret(name)
        if value is None:
            continue
        cap = KeyCap(
            float(entry["daily_usd"]),
            int(entry.get("max_in_flight", default_in_flight)),
        )
        # The whole value counts too, since `grant` books a pool under it.
        ids = [
            key_id(value),
            *(key_id(v.strip()) for v in value.split(",") if v.strip()),
        ]
        for kid in ids:
            prev = out.get(kid)
            if prev is None or cap.daily_usd < prev.daily_usd:
                others = tuple(i for i in dict.fromkeys(ids) if i != kid)
                out[kid] = replace(cap, pool=others)
    return out, fallback


def today() -> str:
    return datetime.now(PACIFIC).date().isoformat()


def now_ms() -> int:
    return int(time.time() * 1000)


# --- Crash recovery ---


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


_last_reap: dict[str, float] = {}


def reap(con=None, force: bool = False) -> int:
    """Settle at worst case every booking on this host whose process has died. Returns how many."""
    con = con or store.connect()
    db = con.execute("PRAGMA database_list").fetchone()[2]
    if not force and time.monotonic() - _last_reap.get(db, -1e9) < _REAP_INTERVAL_S:
        return 0
    _last_reap[db] = time.monotonic()
    rows = con.execute(
        "SELECT DISTINCT pid FROM bookings WHERE host = ?", (store.HOST,)
    ).fetchall()
    dead = [pid for (pid,) in rows if pid != os.getpid() and not _pid_alive(pid)]
    reaped = 0
    for pid in dead:
        with store.transaction(con):
            bookings = con.execute(
                "SELECT id, key_id, run, worst_usd FROM bookings WHERE host = ? AND pid = ?",
                (store.HOST, pid),
            ).fetchall()
            for bid, kid, run, worst in bookings:
                _settle_in_txn(
                    con,
                    bid,
                    kid,
                    run,
                    worst,
                    model="(reaped)",
                    status="error",
                    error=f"process {pid} died",
                    settled_as="worst",
                    worst=worst,
                )
                reaped += 1
    return reaped


# --- Book and settle ---


@dataclass
class Booking:
    id: str
    key_id: str | None
    run: str | None
    worst_usd: float
    t0: float


def book(
    *,
    key_value: str | None,
    run: str | None,
    worst_usd: float,
    run_cap_usd: float | None = None,
    kind: str = "call",
    con=None,
) -> Booking | None:
    """Reserve `worst_usd` against the key's daily cap and the run's cap.

    Returns None when the key is at its in-flight limit (the caller waits and retries);
    raises BudgetExceeded when a cap would be passed.
    """
    if run is None and run_cap_usd is not None:
        raise ValueError("run_cap_usd needs a run name, or nothing counts against it")
    con = con or store.connect()
    reap(con)
    kid = key_id(key_value) if key_value else None
    cap = load_caps().get(kid) if kid else None
    if kid and cap is None and run_cap_usd is None:
        cap = default_cap()
    bid = uuid.uuid4().hex
    with store.transaction(con):
        # Read inside the lock, so a pause across midnight cannot check a stale day.
        day = today()
        if cap is not None:
            ids = (kid, *cap.pool)
            marks = ", ".join("?" * len(ids))
            open_n, held = con.execute(
                "SELECT COUNT(*), COALESCE(SUM(worst_usd), 0) FROM bookings "
                f"WHERE key_id IN ({marks})",
                ids,
            ).fetchone()
            if open_n >= cap.max_in_flight:
                return None
            spent = con.execute(
                "SELECT COALESCE(SUM(spent_usd), 0) FROM daily_totals "
                f"WHERE key_id IN ({marks}) AND day = ?",
                (*ids, day),
            ).fetchone()[0]
            if spent + held + worst_usd > cap.daily_usd:
                raise BudgetExceeded(
                    f"daily cap ${cap.daily_usd:g}: spent ${spent:.4f} + held ${held:.4f} "
                    f"+ this call ${worst_usd:.4f} would pass it"
                )
        if run is not None and run_cap_usd is not None:
            spent = con.execute(
                "SELECT spent_usd FROM run_totals WHERE run = ?", (run,)
            ).fetchone()
            spent = spent[0] if spent else 0.0
            held = con.execute(
                "SELECT COALESCE(SUM(worst_usd), 0) FROM bookings WHERE run = ?", (run,)
            ).fetchone()[0]
            if spent + held + worst_usd > run_cap_usd:
                raise BudgetExceeded(
                    f"run {run!r} cap ${run_cap_usd:g}: spent ${spent:.4f} + held ${held:.4f} "
                    f"+ this call ${worst_usd:.4f} would pass it"
                )
        con.execute(
            "INSERT INTO bookings VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (bid, kind, kid, run, worst_usd, os.getpid(), store.HOST, now_ms()),
        )
    return Booking(bid, kid, run, worst_usd, time.monotonic())


def _settle_in_txn(
    con,
    bid,
    kid,
    run,
    cost,
    *,
    model,
    status,
    error=None,
    settled_as,
    worst,
    usage=None,
    total_ms=None,
    request_hash=None,
    response_hash=None,
):
    deleted = con.execute("DELETE FROM bookings WHERE id = ?", (bid,)).rowcount
    if not deleted:
        return False
    day = today()
    if kid is not None:
        con.execute(
            "INSERT INTO daily_totals VALUES (?, ?, ?) "
            "ON CONFLICT(key_id, day) DO UPDATE SET spent_usd = spent_usd + excluded.spent_usd",
            (kid, day, cost),
        )
    if run is not None:
        con.execute(
            "INSERT INTO run_totals VALUES (?, ?) "
            "ON CONFLICT(run) DO UPDATE SET spent_usd = spent_usd + excluded.spent_usd",
            (run, cost),
        )
    usage = usage or {}
    con.execute(
        "INSERT INTO calls VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            bid,
            now_ms(),
            day,
            kid,
            run,
            model,
            status,
            error,
            usage.get("input_tokens"),
            usage.get("output_tokens"),
            usage.get("cached_tokens"),
            cost,
            settled_as,
            worst,
            total_ms,
            request_hash,
            response_hash,
        ),
    )
    return True


def _put_body(con, payload) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    digest = hashlib.sha256(raw).hexdigest()
    con.execute(
        "INSERT OR IGNORE INTO bodies VALUES (?, ?)", (digest, zlib.compress(raw, 6))
    )
    return digest


def settle(
    b: Booking,
    *,
    model: str,
    cost: float | None,
    usage: dict | None = None,
    error: BaseException | None = None,
    billed: bool | None = None,
    request=None,
    response=None,
    con=None,
) -> float:
    """Replace the booking with the charged cost and write the ledger row. Returns the charge.

    A success with a known cost charges that cost. An error charges zero when `billed` is False
    (the provider rejected or never received it) and the worst case otherwise.
    """
    con = con or store.connect()
    if error is None and cost is not None:
        charged, settled_as = cost, "actual"
    elif error is not None and billed is False:
        charged, settled_as = 0.0, "zero"
    else:
        charged, settled_as = b.worst_usd, "worst"
    store_bodies = os.environ.get("LLM_STORE_BODIES", "1") != "0"
    total_ms = int((time.monotonic() - b.t0) * 1000)
    with store.transaction(con):
        req_hash = (
            _put_body(con, request) if store_bodies and request is not None else None
        )
        resp_hash = (
            _put_body(con, response) if store_bodies and response is not None else None
        )
        _settle_in_txn(
            con,
            b.id,
            b.key_id,
            b.run,
            charged,
            model=model,
            status="ok" if error is None else "error",
            error=None if error is None else f"{type(error).__name__}: {error}"[:500],
            settled_as=settled_as,
            worst=b.worst_usd,
            usage=usage,
            total_ms=total_ms,
            request_hash=req_hash,
            response_hash=resp_hash,
        )
    return charged


# --- Sub-caps for jobs ---


def grant(key_name: str, run: str, usd: float, con=None) -> dict[str, str]:
    """Hold `usd` of a key's daily cap for a job that runs elsewhere, and return its environment.

    The job runs under `LLM_RUN_CAP_USD`; the launcher calls `settle_grant` with the job's real
    spend when it finishes. If the launcher dies first, the grant settles at its full amount.
    """
    value = secret(key_name)
    if value is None:
        raise BudgetExceeded(f"no secret named {key_name}")
    while True:
        b = book(key_value=value, run=None, worst_usd=usd, kind="grant", con=con)
        if b is not None:
            break
        time.sleep(0.1)
    return {
        "LLM_RUN": run,
        "LLM_RUN_CAP_USD": f"{usd:g}",
        "LLM_GRANT": b.id,
        key_name: value,
    }


def settle_grant(grant_id: str, spent_usd: float, con=None) -> None:
    """Release a grant, charging the job's real spend."""
    if not settle_open(grant_id, model="(grant)", cost=spent_usd, con=con):
        raise KeyError(f"no open grant {grant_id}")


# --- Shared 429 backoff ---


def cooldown_until(kid: str | None, con=None) -> int:
    if kid is None:
        return 0
    con = con or store.connect()
    row = con.execute(
        "SELECT until_ms FROM cooldowns WHERE key_id = ?", (kid,)
    ).fetchone()
    return row[0] if row else 0


def set_cooldown(kid: str | None, seconds: float, con=None) -> None:
    if kid is None:
        return
    con = con or store.connect()
    until = now_ms() + int(seconds * 1000)
    with store.transaction(con):
        con.execute(
            "INSERT INTO cooldowns VALUES (?, ?) "
            "ON CONFLICT(key_id) DO UPDATE SET until_ms = MAX(until_ms, excluded.until_ms)",
            (kid, until),
        )


# --- Run status and ETA ---


def run_status(run: str, total: int | None = None, con=None) -> dict:
    """Calls settled, spend, open bookings, and an ETA from observed throughput once 50 calls settled."""
    con = con or store.connect()
    done, spent, first, last = con.execute(
        "SELECT COUNT(*), COALESCE(SUM(cost_usd), 0), MIN(ts_ms - COALESCE(total_ms, 0)), MAX(ts_ms) "
        "FROM calls WHERE run = ?",
        (run,),
    ).fetchone()
    open_n = con.execute(
        "SELECT COUNT(*) FROM bookings WHERE run = ?", (run,)
    ).fetchone()[0]
    errors = con.execute(
        "SELECT COUNT(*) FROM calls WHERE run = ? AND status = 'error'", (run,)
    ).fetchone()[0]
    out = {
        "run": run,
        "done": done,
        "errors": errors,
        "in_flight": open_n,
        "spent_usd": spent,
        "eta_s": None,
    }
    if total is not None and done >= 50 and last > first:
        rate = done / ((now_ms() - first) / 1000)
        out["eta_s"] = max(total - done, 0) / rate
        out["projected_usd"] = spent / done * total
    return out


def settle_open(
    booking_id: str, *, model: str, cost: float | None = None, con=None
) -> bool:
    """Settle an open booking by id, at `cost` or else its worst case. False if already settled."""
    con = con or store.connect()
    row = con.execute(
        "SELECT key_id, run, worst_usd FROM bookings WHERE id = ?", (booking_id,)
    ).fetchone()
    if row is None:
        return False
    b = Booking(booking_id, row[0], row[1], row[2], time.monotonic())
    settle(b, model=model, cost=cost, con=con)
    return True
