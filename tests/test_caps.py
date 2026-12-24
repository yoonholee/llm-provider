"""Caps, ledger, sub-caps, and crash recovery against a real SQLite store (see conftest for isolation)."""

import os
import subprocess
import sys

import pytest

from llm_provider import caps, store

KEY = "test-openai_api_key"  # OPENAI_API_KEY in conftest, capped at $1000/day


def _cap(isolated_store, name="OPENAI_API_KEY", usd=1.0, max_in_flight=256):
    (isolated_store / "caps.toml").write_text(
        f"[keys.{name}]\ndaily_usd = {usd}\nmax_in_flight = {max_in_flight}\n"
    )


def _spent(key=KEY):
    row = (
        store.connect()
        .execute(
            "SELECT spent_usd FROM daily_totals WHERE key_id = ?", (caps.key_id(key),)
        )
        .fetchone()
    )
    return row[0] if row else 0.0


def test_booking_past_daily_cap_is_refused(isolated_store):
    _cap(isolated_store, usd=1.0)
    b = caps.book(key_value=KEY, run="r", worst_usd=0.6)
    with pytest.raises(caps.BudgetExceeded, match="daily cap"):
        caps.book(key_value=KEY, run="r", worst_usd=0.6)
    caps.settle(b, model="m", cost=0.1)
    assert caps.book(key_value=KEY, run="r", worst_usd=0.6) is not None
    assert _spent() == pytest.approx(0.1)


def test_run_cap_is_enforced_alongside_key_cap(isolated_store):
    b = caps.book(key_value=KEY, run="job", worst_usd=0.3, run_cap_usd=0.5)
    caps.settle(b, model="m", cost=0.3)
    with pytest.raises(caps.BudgetExceeded, match="run 'job'"):
        caps.book(key_value=KEY, run="job", worst_usd=0.3, run_cap_usd=0.5)
    assert (
        caps.book(key_value=KEY, run="other", worst_usd=0.3, run_cap_usd=0.5)
        is not None
    )


def test_uncapped_key_uses_default_fallback_cap(isolated_store, monkeypatch):
    b = caps.book(key_value="unknown-key", run="r", worst_usd=40.0)
    assert b is not None
    with pytest.raises(caps.BudgetExceeded, match="daily cap"):
        caps.book(key_value="unknown-key", run="r", worst_usd=15.0)
    caps.settle(b, model="m", cost=0.0)

    # Explicit run_cap_usd bypasses the fallback cap (e.g. remote grant > $50).
    assert (
        caps.book(key_value="unknown-key", run="r", worst_usd=60.0, run_cap_usd=100.0)
        is not None
    )

    # [defaults] in caps.toml and LLM_DEFAULT_DAILY_CAP_USD override the fallback.
    (isolated_store / "caps.toml").write_text("[defaults]\ndaily_usd = 5\n")
    with pytest.raises(caps.BudgetExceeded, match="daily cap"):
        caps.book(key_value="other-unknown-key", run="r", worst_usd=6.0)
    monkeypatch.setenv("LLM_DEFAULT_DAILY_CAP_USD", "10")
    assert caps.book(key_value="other-unknown-key", run="r", worst_usd=6.0) is not None


def test_aliases_share_one_cap(isolated_store, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY_ALLEN", KEY)
    (isolated_store / "caps.toml").write_text(
        "[keys.OPENAI_API_KEY]\ndaily_usd = 100\n\n[keys.OPENAI_API_KEY_ALLEN]\ndaily_usd = 2\n"
    )
    caps.book(key_value=KEY, run="r", worst_usd=1.5)
    with pytest.raises(caps.BudgetExceeded):
        caps.book(key_value=KEY, run="r", worst_usd=1.0)


def test_rotating_keys_share_their_pools_cap(isolated_store, monkeypatch):
    monkeypatch.setenv("GEMINI_KEYS", "pool-a, pool-b")
    _cap(isolated_store, name="GEMINI_KEYS", usd=1.0)
    first = caps.book(key_value="pool-a", run="r", worst_usd=0.6)
    with pytest.raises(caps.BudgetExceeded, match="daily cap"):
        caps.book(key_value="pool-b", run="r", worst_usd=0.6, run_cap_usd=100)
    caps.settle(first, model="m", cost=0.6)
    with pytest.raises(caps.BudgetExceeded, match="daily cap"):
        caps.book(key_value="pool-b", run="r", worst_usd=0.6)
    assert caps.book(key_value="pool-b", run="r", worst_usd=0.3) is not None


def test_grant_on_a_pool_counts_against_its_cap(isolated_store, monkeypatch):
    monkeypatch.setenv("GEMINI_KEYS", "pool-a,pool-b")
    _cap(isolated_store, name="GEMINI_KEYS", usd=1.0)
    with pytest.raises(caps.BudgetExceeded, match="daily cap"):
        caps.grant("GEMINI_KEYS", run="job", usd=2.0)
    caps.grant("GEMINI_KEYS", run="job", usd=0.8)
    with pytest.raises(caps.BudgetExceeded, match="daily cap"):
        caps.book(key_value="pool-a", run="r", worst_usd=0.3)


def test_run_cap_without_a_run_is_refused(isolated_store):
    with pytest.raises(ValueError, match="run name"):
        caps.book(key_value="unknown-key", run=None, worst_usd=500.0, run_cap_usd=100.0)


def test_in_flight_limit_makes_caller_wait(isolated_store):
    _cap(isolated_store, usd=10, max_in_flight=2)
    first = caps.book(key_value=KEY, run="r", worst_usd=0.01)
    caps.book(key_value=KEY, run="r", worst_usd=0.01)
    assert caps.book(key_value=KEY, run="r", worst_usd=0.01) is None
    caps.settle(first, model="m", cost=0.0)
    assert caps.book(key_value=KEY, run="r", worst_usd=0.01) is not None


@pytest.mark.parametrize(
    "billed,charged,settled_as",
    [(False, 0.0, "zero"), (None, 0.5, "worst")],
)
def test_errors_charge_zero_or_worst(isolated_store, billed, charged, settled_as):
    b = caps.book(key_value=KEY, run="r", worst_usd=0.5)
    assert (
        caps.settle(b, model="m", cost=None, error=RuntimeError("x"), billed=billed)
        == charged
    )
    row = (
        store.connect()
        .execute("SELECT cost_usd, settled_as, status FROM calls")
        .fetchone()
    )
    assert row == (charged, settled_as, "error")


def test_success_without_usage_charges_worst(isolated_store):
    b = caps.book(key_value=KEY, run="r", worst_usd=0.5)
    assert caps.settle(b, model="m", cost=None) == 0.5


def test_dead_process_bookings_settle_at_worst(isolated_store):
    code = (
        "import os; from llm_provider import caps; "
        f"caps.book(key_value={KEY!r}, run='crash', worst_usd=0.25); os._exit(0)"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env=os.environ.copy())
    con = store.connect()
    assert con.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 1
    assert caps.reap(force=True) == 1
    assert con.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0
    assert _spent() == pytest.approx(0.25)
    assert con.execute(
        "SELECT settled_as FROM calls WHERE run = 'crash'"
    ).fetchone() == ("worst",)


def test_grant_holds_headroom_until_settled(isolated_store):
    _cap(isolated_store, usd=1.0)
    env = caps.grant("OPENAI_API_KEY", run="modal-job", usd=0.8)
    assert env["LLM_RUN"] == "modal-job" and env["LLM_RUN_CAP_USD"] == "0.8"
    with pytest.raises(caps.BudgetExceeded):
        caps.book(key_value=KEY, run="r", worst_usd=0.3)
    caps.settle_grant(env["LLM_GRANT"], spent_usd=0.1)
    assert _spent() == pytest.approx(0.1)
    assert caps.book(key_value=KEY, run="r", worst_usd=0.3) is not None


def test_bodies_are_deduplicated(isolated_store):
    for _ in range(3):
        b = caps.book(key_value=KEY, run="r", worst_usd=0.01)
        caps.settle(
            b,
            model="m",
            cost=0.001,
            request={"prompt": "same"},
            response={"texts": ["a"]},
        )
    con = store.connect()
    assert con.execute("SELECT COUNT(*) FROM calls").fetchone()[0] == 3
    assert con.execute("SELECT COUNT(*) FROM bodies").fetchone()[0] == 2


def test_cooldown_is_shared_and_only_extends(isolated_store):
    kid = caps.key_id(KEY)
    caps.set_cooldown(kid, 10)
    later = caps.cooldown_until(kid)
    caps.set_cooldown(kid, 1)
    assert caps.cooldown_until(kid) == later > caps.now_ms()


def test_run_status_reports_eta_after_fifty_calls(isolated_store):
    for _ in range(50):
        b = caps.book(key_value=KEY, run="eta", worst_usd=0.01)
        caps.settle(b, model="m", cost=0.002)
    status = caps.run_status("eta", total=100)
    assert status["done"] == 50
    assert status["spent_usd"] == pytest.approx(0.1)
    assert status["projected_usd"] == pytest.approx(0.2)
    assert status["eta_s"] is not None and status["eta_s"] >= 0


def test_store_refuses_network_filesystem(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "_fs_type", lambda path: "nfs")
    with pytest.raises(RuntimeError, match="network filesystem"):
        store.connect(tmp_path / "remote.db")


def test_many_processes_can_open_a_new_store_at_once(isolated_store):
    code = (
        "from llm_provider import caps; "
        f"b = caps.book(key_value={KEY!r}, run='open', worst_usd=0.001); caps.settle(b, model='m', cost=0.001)"
    )
    procs = [
        subprocess.Popen([sys.executable, "-c", code], env=os.environ.copy())
        for _ in range(16)
    ]
    assert [p.wait(timeout=60) for p in procs] == [0] * 16
    assert (
        store.connect()
        .execute("SELECT COUNT(*) FROM calls WHERE run = 'open'")
        .fetchone()[0]
        == 16
    )


def test_secrets_file_expands_references_like_the_shell(isolated_store):
    (isolated_store / "secrets.env").write_text(
        "OPENAI_API_KEY_ALLEN=abc\nexport OPENAI_API_KEY=\"$OPENAI_API_KEY_ALLEN\"\nLITERAL='$NOPE'\n"
    )
    assert caps.secret("OPENAI_API_KEY") == "abc"
    assert caps.secret("LITERAL") == "$NOPE"


def test_day_is_read_inside_the_booking_transaction(isolated_store, monkeypatch):
    _cap(isolated_store, usd=1.0)
    caps.settle(caps.book(key_value=KEY, run="r", worst_usd=0.9), model="m", cost=0.9)
    reads = []
    real_begin = store.transaction.__enter__

    def begin(self):
        reads.append("begin")
        return real_begin(self)

    monkeypatch.setattr(store.transaction, "__enter__", begin)
    monkeypatch.setattr(
        caps,
        "today",
        lambda: (
            reads.append("today") or caps.datetime.now(caps.PACIFIC).date().isoformat()
        ),
    )
    with pytest.raises(caps.BudgetExceeded):
        caps.book(key_value=KEY, run="r", worst_usd=0.5)
    assert reads.index("begin") < reads.index("today")
