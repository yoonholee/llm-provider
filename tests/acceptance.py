"""Acceptance checks for caps against a local mock OpenAI server; spends nothing.

    uv run python tests/acceptance.py overshoot --iters 1000   # cap never passed, with kill -9 mid-run
    uv run python tests/acceptance.py throughput               # capped calls per minute at 5 s latency
    uv run python tests/acceptance.py overhead                 # book + settle latency under contention

Each check prints one JSON line and exits non-zero when its bar is missed.
"""

import argparse
import json
import multiprocessing as mp
import os
import random
import signal
import statistics
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODEL = "gpt-4.1-nano"
KEY = "acceptance-key"


class MockServer:
    """OpenAI-shaped /v1/chat/completions that sleeps, returns random usage, and totals what it billed."""

    def __init__(self, delay_s: tuple[float, float]):
        from llm_provider import models

        self.delay_s = delay_s
        self.billed = 0.0
        self.calls = 0
        self.lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                try:
                    body = json.loads(
                        self.rfile.read(int(self.headers.get("Content-Length", 0)))
                    )
                except ValueError:
                    self.send_response(400)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                limit = (
                    body.get("max_completion_tokens") or body.get("max_tokens") or 16
                )
                prompt_tokens = max(1, len(json.dumps(body["messages"])) // 4)
                n = body.get("n", 1)
                completion = sum(random.randint(1, limit) for _ in range(n))
                time.sleep(random.uniform(*server.delay_s))
                payload = json.dumps(
                    {
                        "id": "x",
                        "object": "chat.completion",
                        "created": 0,
                        "model": body["model"],
                        "choices": [
                            {
                                "index": i,
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "ok"},
                            }
                            for i in range(n)
                        ],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion,
                            "total_tokens": prompt_tokens + completion,
                        },
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                with server.lock:
                    server.calls += 1
                    server.billed += models.cost(
                        body["model"], prompt_tokens, completion
                    )

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def _env(root: Path, url: str, cap_usd: float, max_in_flight: int = 256) -> dict:
    (root / "caps.toml").write_text(
        f"[keys.OPENAI_API_KEY]\ndaily_usd = {cap_usd}\nmax_in_flight = {max_in_flight}\n"
    )
    (root / "secrets.env").write_text(f"OPENAI_API_KEY={KEY}\n")
    return {
        "LLM_DB": str(root / "llm.db"),
        "LLM_CAPS": str(root / "caps.toml"),
        "LLM_SECRETS_FILE": str(root / "secrets.env"),
        "OPENAI_BASE_URL": url,
        "LLM_RUN": "acceptance",
    }


def _worker(env: dict, prompts: int, concurrency: int, max_tokens: int, rounds: int):
    os.environ.update(env)
    import logging

    logging.disable(logging.WARNING)
    from llm_provider import LLM, BudgetExceeded

    llm = LLM(MODEL, max_concurrent=concurrency)
    for _ in range(rounds):
        try:
            llm.generate(
                [f"prompt {random.random()}" for _ in range(prompts)],
                max_tokens=max_tokens,
                silent=True,
            )
        except BudgetExceeded:
            return


def _ledger_spent(env: dict) -> float:
    os.environ.update(env)
    from llm_provider import caps, store

    caps.reap(store.connect(Path(env["LLM_DB"])), force=True)
    row = (
        store.connect(Path(env["LLM_DB"]))
        .execute("SELECT COALESCE(SUM(spent_usd), 0) FROM daily_totals")
        .fetchone()
    )
    return row[0]


def overshoot(iters: int, workers: int = 4, cap_usd: float = 0.01) -> dict:
    server = MockServer((0.002, 0.02))
    ctx = mp.get_context("spawn")
    worst_ratio, killed = 0.0, 0
    t0 = time.time()
    try:
        for i in range(iters):
            with tempfile.TemporaryDirectory() as tmp:
                env = _env(Path(tmp), server.url, cap_usd)
                billed_before = server.billed
                procs = [
                    ctx.Process(target=_worker, args=(env, 16, 8, 500, 1000))
                    for _ in range(workers)
                ]
                for p in procs:
                    p.start()
                victim = random.choice(procs)
                time.sleep(random.uniform(0.3, 1.2))
                if victim.is_alive():
                    os.kill(victim.pid, signal.SIGKILL)
                    killed += 1
                for p in procs:
                    p.join(timeout=120)
                    if p.is_alive():
                        p.kill()
                time.sleep(
                    0.05
                )  # let in-flight responses to the killed worker finish billing
                billed = server.billed - billed_before
                ledger = _ledger_spent(env)
                ratio = max(billed, ledger) / cap_usd
                worst_ratio = max(worst_ratio, ratio)
                if billed > ledger + 1e-9:
                    return {
                        "check": "overshoot",
                        "ok": False,
                        "iter": i,
                        "billed": billed,
                        "ledger": ledger,
                        "reason": "server billed more than the ledger charged",
                    }
    finally:
        server.close()
    return {
        "check": "overshoot",
        "ok": worst_ratio <= 1.0 + 1e-9,
        "iters": iters,
        "workers_killed": killed,
        "max_spend_over_cap": round(worst_ratio, 4),
        "calls_billed": server.calls,
        "seconds": round(time.time() - t0, 1),
    }


def throughput(latency_s: float = 5.0, workers: int = 4, per_worker: int = 64) -> dict:
    server = MockServer((latency_s, latency_s))
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        env = _env(Path(tmp), server.url, cap_usd=100.0)
        procs = [
            ctx.Process(target=_worker, args=(env, per_worker, per_worker, 200, 2))
            for _ in range(workers)
        ]
        t0 = time.time()
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        wall = time.time() - t0
    server.close()
    per_min = server.calls / wall * 60
    old_guard_per_min = 60 / latency_s  # the flock guard holds its lock across the call
    return {
        "check": "throughput",
        "ok": per_min >= 50 * old_guard_per_min,
        "calls": server.calls,
        "wall_s": round(wall, 1),
        "capped_calls_per_min": round(per_min),
        "old_guard_per_min": old_guard_per_min,
        "speedup": round(per_min / old_guard_per_min, 1),
    }


def _overhead_worker(env: dict, rate_per_s: float, seconds: float, out):
    os.environ.update(env)
    from llm_provider import caps

    b = caps.book(
        key_value=KEY, run="overhead", worst_usd=1e-6
    )  # first open pays for schema and fs check
    caps.settle(b, model=MODEL, cost=0.0)
    lat = []
    end = time.time() + seconds
    while time.time() < end:
        t = time.perf_counter()
        b = caps.book(key_value=KEY, run="overhead", worst_usd=1e-6)
        caps.settle(
            b,
            model=MODEL,
            cost=1e-7,
            usage={"input_tokens": 1, "output_tokens": 1},
            request={"prompt": str(random.random())},
            response={"texts": ["ok"]},
        )
        lat.append((time.perf_counter() - t) * 1000)
        time.sleep(max(0.0, 1 / rate_per_s - lat[-1] / 1000))
    out.put(lat)


def overhead(total_rate: float = 70.0, workers: int = 8, seconds: float = 10.0) -> dict:
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        env = _env(Path(tmp), "http://unused", cap_usd=1e6)
        q = ctx.Queue()
        procs = [
            ctx.Process(
                target=_overhead_worker, args=(env, total_rate / workers, seconds, q)
            )
            for _ in range(workers)
        ]
        for p in procs:
            p.start()
        lat = [x for _ in procs for x in q.get(timeout=seconds + 60)]
        for p in procs:
            p.join()
    lat.sort()
    p50, p99 = statistics.median(lat), lat[int(0.99 * len(lat))]
    return {
        "check": "overhead",
        "ok": p99 < 5.0,
        "pairs": len(lat),
        "rate_per_s": round(len(lat) / seconds),
        "book_settle_ms_p50": round(p50, 2),
        "book_settle_ms_p99": round(p99, 2),
        "book_settle_ms_max": round(lat[-1], 2),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["overshoot", "throughput", "overhead"])
    ap.add_argument("--iters", type=int, default=1000)
    args = ap.parse_args()
    result = {
        "overshoot": lambda: overshoot(args.iters),
        "throughput": throughput,
        "overhead": overhead,
    }[args.check]()
    print(json.dumps(result))
    sys.exit(0 if result["ok"] else 1)
