"""One SQLite file per machine (WAL mode, local disk only) holding bookings, totals, the call ledger, and bodies.

Every process on the machine opens the same file; cross-process atomicity comes from
short `BEGIN IMMEDIATE` transactions, never from a lock held across a provider call.
"""

import os
import random
import socket
import sqlite3
import subprocess
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS bookings (
  id          TEXT PRIMARY KEY,
  kind        TEXT NOT NULL,          -- 'call' or 'grant'
  key_id      TEXT,
  run         TEXT,
  worst_usd   REAL NOT NULL,
  pid         INTEGER NOT NULL,
  host        TEXT NOT NULL,
  created_ms  INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS bookings_key ON bookings(key_id);
CREATE INDEX IF NOT EXISTS bookings_run ON bookings(run);
CREATE TABLE IF NOT EXISTS daily_totals (
  key_id    TEXT NOT NULL,
  day       TEXT NOT NULL,
  spent_usd REAL NOT NULL,
  PRIMARY KEY (key_id, day)
);
CREATE TABLE IF NOT EXISTS run_totals (
  run       TEXT PRIMARY KEY,
  spent_usd REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS calls (
  id            TEXT PRIMARY KEY,
  ts_ms         INTEGER NOT NULL,     -- settle time
  day           TEXT NOT NULL,
  key_id        TEXT,
  run           TEXT,
  model         TEXT NOT NULL,
  status        TEXT NOT NULL,        -- 'ok' or 'error'
  error         TEXT,
  input_tokens  INTEGER,
  output_tokens INTEGER,
  cached_tokens INTEGER,
  cost_usd      REAL NOT NULL,        -- what was charged to the caps
  settled_as    TEXT NOT NULL,        -- 'actual', 'worst', or 'zero'
  worst_usd     REAL NOT NULL,
  total_ms      INTEGER,
  request_hash  TEXT,
  response_hash TEXT
);
CREATE INDEX IF NOT EXISTS calls_run ON calls(run, ts_ms);
CREATE INDEX IF NOT EXISTS calls_day ON calls(day);
CREATE TABLE IF NOT EXISTS bodies (
  hash TEXT PRIMARY KEY,
  zlib BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS cooldowns (
  key_id   TEXT PRIMARY KEY,
  until_ms INTEGER NOT NULL
);
"""

_NETWORK_FS = (
    "nfs",
    "nfs4",
    "cifs",
    "smbfs",
    "afpfs",
    "sshfs",
    "fuse.sshfs",
    "lustre",
    "gpfs",
    "beegfs",
    "webdav",
)

HOST = socket.gethostname()

_local = threading.local()
_checked: set[str] = set()


def default_path() -> Path:
    if os.environ.get("LLM_DB"):
        return Path(os.environ["LLM_DB"])
    scratch = Path("/scr/yoonho")
    if scratch.is_dir():
        return scratch / "llm-provider" / "llm.db"
    return Path.home() / ".local/share/llm-provider/llm.db"


def _fs_type(path: Path) -> str | None:
    """Filesystem type of the mount holding `path`, from /proc/mounts or `mount`."""
    target = str(path.resolve())
    best, best_type = "", None
    try:
        if Path("/proc/mounts").exists():
            lines = [ln.split() for ln in Path("/proc/mounts").read_text().splitlines()]
            mounts = [(p[1], p[2]) for p in lines if len(p) >= 3]
        else:
            out = subprocess.run(
                ["mount"], capture_output=True, text=True, timeout=5
            ).stdout
            mounts = []
            for ln in out.splitlines():
                # "<dev> on <mountpoint> (<type>, ...)"
                if " on " in ln and " (" in ln:
                    rest = ln.split(" on ", 1)[1]
                    point, opts = rest.rsplit(" (", 1)
                    mounts.append((point, opts.split(",")[0].strip(")")))
    except (OSError, subprocess.SubprocessError):
        return None
    for point, fstype in mounts:
        if (target == point or target.startswith(point.rstrip("/") + "/")) and len(
            point
        ) > len(best):
            best, best_type = point, fstype
    return best_type


def connect(path: Path | None = None) -> sqlite3.Connection:
    """This thread's connection to the store, created with the schema on first use.

    Refuses a path on a network filesystem, where SQLite locking is not reliable.
    """
    path = Path(path) if path else default_path()
    key = str(path)
    conns = getattr(_local, "conns", None)
    if conns is None:
        conns = _local.conns = {}
    con = conns.get(key)
    if con is not None:
        return con
    path.parent.mkdir(parents=True, exist_ok=True)
    if key not in _checked:
        fstype = _fs_type(path.parent)
        if fstype and fstype.lower() in _NETWORK_FS:
            raise RuntimeError(
                f"llm-provider store {path} is on a network filesystem ({fstype}); set LLM_DB to a local path"
            )
        _checked.add(key)
    con = sqlite3.connect(path, timeout=30, isolation_level=None)
    # Switching to WAL and creating the schema can fail with "database is locked" without
    # waiting on the busy timeout when several processes open a new file at once, so retry.
    for attempt in range(200):
        try:
            con.execute("PRAGMA busy_timeout=30000")
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            con.executescript(SCHEMA)
            break
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) or attempt == 199:
                raise
            time.sleep(0.01 + random.random() * 0.05)
    # Writers wait in transaction() with sub-millisecond sleeps; SQLite's own busy handler sleeps
    # in steps of up to 25 ms on some builds, which dominated the tail under contention.
    con.execute("PRAGMA busy_timeout=0")
    conns[key] = con
    return con


_WRITE_WAIT_S = 30.0


class transaction:
    """`with transaction(con):` runs the block in BEGIN IMMEDIATE, committing on success.

    Waiting for the write lock spins with short randomized sleeps for up to 30 s.
    """

    def __init__(self, con: sqlite3.Connection):
        self.con = con

    def __enter__(self):
        deadline = time.monotonic() + _WRITE_WAIT_S
        delay = 0.0002
        while True:
            try:
                self.con.execute("BEGIN IMMEDIATE")
                return self.con
            except sqlite3.OperationalError as exc:
                if (
                    "locked" not in str(exc) and "busy" not in str(exc)
                ) or time.monotonic() > deadline:
                    raise
                time.sleep(delay * (0.5 + random.random()))
                delay = min(delay * 1.5, 0.005)

    def __exit__(self, exc_type, exc, tb):
        self.con.execute("COMMIT" if exc_type is None else "ROLLBACK")
        return False
