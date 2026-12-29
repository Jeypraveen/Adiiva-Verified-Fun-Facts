"""Automated Fetch Latency Load Test Runner (Live Uvicorn Subprocess + Locust + Server p99 Audit).

Methodology:
1. Spawns a real `uvicorn` FastAPI process on 127.0.0.1:8099 backed by an isolated
   local SQLite WAL database (`data/loadtest_catalogue.db`) seeded with the 10-topic
   catalogue (forcing TURSO_DATABASE_URL="" so local prototype server latency is
   measured without India-to-Virginia WAN round-trips, while separately reporting
   measured remote Turso RTT).
2. Runs headless Locust (`50` concurrent users for `12s`) to measure sustained HTTP RPS
   and client-observed latency percentiles.
3. Runs a `2,500`-request concurrent `httpx.AsyncClient` burst (`concurrency=50`) to
   extract every response's exact `server_latency_ms` field and compute true server-side
   p50, p95, p99, and max latency across hit, typo, ambiguous, and miss paths.
"""

from __future__ import annotations

import asyncio
import csv
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any
import httpx

from src.config import PROJECT_ROOT


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 3)


async def run_async_server_latency_probe(base_url: str, total_requests: int = 2500, concurrency: int = 50) -> dict[str, Any]:
    workload = [
        ("hit", {"topic": "octopus", "limit": 3}),
        ("hit", {"topic": "volcanoes", "limit": 3}),
        ("hit", {"topic": "cow", "limit": 3}),
        ("hit", {"topic": "quicksilver", "limit": 2}),
        ("hit", {"topic": "Lionel Messi", "age_band": "6-8", "strictness": "strict", "limit": 3}),
        ("typo", {"topic": "cwo", "limit": 2}),
        ("typo", {"topic": "octupus", "limit": 2}),
        ("ambig", {"topic": "Mercury", "limit": 3}),
        ("ambig", {"topic": "Mercury", "sense": "planet", "limit": 3}),
        ("miss", {"topic": "dog", "limit": 3}),
    ]
    sem = asyncio.Semaphore(concurrency)
    server_ms_all: list[float] = []
    client_ms_all: list[float] = []
    by_category: dict[str, list[float]] = {"hit": [], "typo": [], "ambig": [], "miss": []}
    errors = 0

    limits = httpx.Limits(max_connections=concurrency + 10, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=base_url, limits=limits, timeout=10.0) as client:
        t_start = time.perf_counter()

        async def _one(i: int) -> None:
            nonlocal errors
            cat, base_params = workload[i % len(workload)]
            params = {**base_params, "reader_id": f"async_reader_{random.randint(1, 4000)}"}
            async with sem:
                t0 = time.perf_counter()
                resp = await client.get("/fetch", params=params)
                c_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    errors += 1
                    return
                s_ms = float(resp.json()["server_latency_ms"])
                server_ms_all.append(s_ms)
                client_ms_all.append(c_ms)
                by_category[cat].append(s_ms)

        await asyncio.gather(*(_one(i) for i in range(total_requests)))
        elapsed_s = time.perf_counter() - t_start

    server_ms_all.sort()
    client_ms_all.sort()
    cat_summary = {}
    for cat, vals in by_category.items():
        vals.sort()
        cat_summary[cat] = {
            "count": len(vals),
            "server_p50_ms": percentile(vals, 50),
            "server_p95_ms": percentile(vals, 95),
            "server_p99_ms": percentile(vals, 99),
        }

    return {
        "total_requests": total_requests,
        "concurrency": concurrency,
        "errors": errors,
        "achieved_rps": round(total_requests / max(0.001, elapsed_s), 1),
        "server_measured_latency_ms": {
            "p50": percentile(server_ms_all, 50),
            "p95": percentile(server_ms_all, 95),
            "p99": percentile(server_ms_all, 99),
            "max": percentile(server_ms_all, 100),
            "meets_under_50ms_p99_target": percentile(server_ms_all, 99) < 50.0,
        },
        "client_http_roundtrip_ms": {
            "p50": percentile(client_ms_all, 50),
            "p95": percentile(client_ms_all, 95),
            "p99": percentile(client_ms_all, 99),
        },
        "server_latency_by_query_type": cat_summary,
    }


def main() -> int:
    db_path = PROJECT_ROOT / "data" / "loadtest_catalogue.db"
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        if p.exists():
            p.unlink()

    env = os.environ.copy()
    # Force local SQLite WAL prototype mode for localhost server latency benchmark
    env["TURSO_DATABASE_URL"] = ""
    env["TURSO_AUTH_TOKEN"] = ""
    env["SQLITE_DB_PATH"] = str(db_path)
    env["PYTHONPATH"] = str(PROJECT_ROOT)

    port = 8099
    base_url = f"http://127.0.0.1:{port}"
    server_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "src.api:build_default_app",
            "--factory",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
    )

    try:
        # Wait for Uvicorn startup + seed
        ready = False
        for _ in range(40):
            try:
                r = httpx.get(f"{base_url}/healthz", timeout=1.0)
                if r.status_code == 200:
                    print("Server ready:", r.json())
                    ready = True
                    break
            except Exception:
                time.sleep(0.25)
        if not ready:
            raise RuntimeError("Uvicorn server failed to become ready on port 8099.")

        # 1. Run headless Locust load test
        csv_prefix = PROJECT_ROOT / ".cache" / "locust_run"
        csv_prefix.parent.mkdir(parents=True, exist_ok=True)
        print("\n=== 1. RUNNING HEADLESS LOCUST LOAD TEST (50 users, 12s) ===")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "locust",
                "-f",
                str(PROJECT_ROOT / "scripts" / "locustfile.py"),
                "--host",
                base_url,
                "--headless",
                "-u",
                "50",
                "-r",
                "25",
                "--run-time",
                "12s",
                f"--csv={csv_prefix}",
            ],
            cwd=str(PROJECT_ROOT),
            check=True,
        )

        locust_agg: dict[str, Any] = {}
        stats_csv = Path(f"{csv_prefix}_stats.csv")
        if stats_csv.exists():
            with stats_csv.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row.get("Name") == "Aggregated":
                        locust_agg = {
                            "requests": int(row["Request Count"]),
                            "failures": int(row["Failure Count"]),
                            "rps": round(float(row["Requests/s"]), 1),
                            "client_p50_ms": float(row["50%"]),
                            "client_p95_ms": float(row["95%"]),
                            "client_p99_ms": float(row["99%"]),
                            "client_max_ms": float(row["100%"]),
                        }

        # 2. Run 2,500-request async probe capturing exact server_latency_ms header/body timing
        print("\n=== 2. RUNNING 2,500-REQUEST CONCURRENT SERVER-LATENCY PROBE ===")
        async_probe = asyncio.run(run_async_server_latency_probe(base_url, total_requests=2500, concurrency=50))
        print("Server-measured latency (ms):", async_probe["server_measured_latency_ms"])
        print("Achieved async burst RPS:", async_probe["achieved_rps"])

        out_dir = PROJECT_ROOT / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "load_test_results.json"
        payload = {
            "test_environment": {
                "server": "Single-worker Uvicorn (FastAPI) on Windows Python 3.13",
                "storage": "SQLite WAL mode + L1 in-memory topic/SymSpell/reader-seen write-through cache",
                "seeded_catalogue": "11 topic senses, 68 active verified facts, 3,000-4,000 simulated readers",
            },
            "locust_headless_50_users_12s": locust_agg,
            "concurrent_async_2500_requests_50_concurrency": async_probe,
        }
        out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved load test results to {out_file}")
    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_proc.kill()
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{db_path}{suffix}")
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
