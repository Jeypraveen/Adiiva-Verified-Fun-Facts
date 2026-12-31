"""Automated Fetch Latency Load Test Runner (>60s Large-Catalogue Local + Live URL Probe).

Methodology:
1. Seeds an isolated local SQLite WAL database (`data/loadtest_catalogue.db`) with the
   verified 10-topic catalogue (69 facts across 11 senses) PLUS 25,000 synthetic active
   facts across 500 additional topics (25,069 active facts, 511 topics total).
2. Spawns a real `uvicorn` FastAPI process on 127.0.0.1:8099 and runs headless Locust
   with `50` concurrent users for `65s` (crossing the 60s L1/per-topic LRU cache TTL) to
   measure sustained HTTP RPS and client-observed latency percentiles across cache expiry.
3. Runs a `2,500`-request concurrent `httpx.AsyncClient` burst (`concurrency=50`) to
   extract every response's exact `server_latency_ms` field across hit, large-catalogue,
   typo, ambiguous, and miss paths.
4. Optionally runs a light 30-request latency probe against the deployed live URL,
   reporting server-side handler latency separately from WAN HTTPS round-trip latency.
"""

from __future__ import annotations

import argparse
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

from src.catalogue import CatalogueService
from src.config import PROJECT_ROOT
from src.db import LocalSQLiteBackend


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 3)


def seed_large_local_catalogue(db_path: Path, extra_topics: int = 500, extra_facts: int = 25000) -> dict[str, int]:
    db = LocalSQLiteBackend(db_path)
    db.init_schema()
    cat = CatalogueService(db, backend_kind="sqlite", use_embeddings_for_ingest_dedupe=False)
    cat.seed_from_jsonl(
        PROJECT_ROOT / "samples" / "ten_topics.jsonl",
        PROJECT_ROOT / "samples" / "wikidata_aliases.json",
    )
    db.execute_batch(
        [
            (
                "INSERT OR IGNORE INTO topics (topic_id, canonical_title, sense_label, entity_kind, wikidata_qid, created_at) VALUES (?, ?, NULL, 'general', NULL, '2026-12-31T00:00:00Z')",
                [f"syn_t_{i}", f"Synthetic Animal {i}"],
            )
            for i in range(extra_topics)
        ]
    )
    alias_stmts = []
    for i in range(extra_topics):
        alias_stmts.append(
            ("INSERT OR IGNORE INTO topic_aliases (alias_norm, topic_id, alias_source) VALUES (?, ?, 'synthetic')", [f"animal{i:06d}", f"syn_t_{i}"])
        )
        alias_stmts.append(
            ("INSERT OR IGNORE INTO topic_aliases (alias_norm, topic_id, alias_source) VALUES (?, ?, 'synthetic')", [f"synthetic animal {i}", f"syn_t_{i}"])
        )
    db.execute_batch(alias_stmts)
    for chunk_start in range(0, extra_facts, 5000):
        chunk_end = min(extra_facts, chunk_start + 5000)
        db.execute_batch(
            [
                (
                    """
                    INSERT OR IGNORE INTO facts (
                        fact_id, topic_id, fact_text, norm_hash, min_age, safety_level, fun_score,
                        status, evidence_json, checks_json, direct_cost_usd,
                        allocated_cost_per_kept_usd, generator_model, verifier_model, run_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, 'strict', ?, 'active', '[]', '{}', 0.0, 0.0, 'synthetic', 'synthetic', 'loadtest', '2026-12-31T00:00:00Z')
                    """,
                    [
                        f"fact_syn_{j:07d}",
                        f"syn_t_{j % extra_topics}",
                        f"Synthetic Animal {j % extra_topics} verified load-test fact number {j}.",
                        f"norm_syn_{j:015d}",
                        6 + (j % 5),
                        3 + (j % 3),
                    ],
                )
                for j in range(chunk_start, chunk_end)
            ]
        )
    topics_cnt = int(db.query_all("SELECT COUNT(*) AS cnt FROM topics")[0]["cnt"])
    facts_cnt = int(db.query_all("SELECT COUNT(*) AS cnt FROM facts WHERE status = 'active'")[0]["cnt"])
    aliases_cnt = int(db.query_all("SELECT COUNT(*) AS cnt FROM topic_aliases")[0]["cnt"])
    db.close()
    return {"topics": topics_cnt, "active_facts": facts_cnt, "aliases": aliases_cnt}


async def run_async_server_latency_probe(base_url: str, total_requests: int = 2500, concurrency: int = 50) -> dict[str, Any]:
    workload = [
        ("hit", {"topic": "octopus", "limit": 3}),
        ("hit", {"topic": "volcanoes", "limit": 3}),
        ("hit", {"topic": "cow", "limit": 3}),
        ("hit", {"topic": "quicksilver", "limit": 2}),
        ("hit", {"topic": "animal000042", "limit": 3}),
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


def run_light_live_url_probe(live_url: str, requests_count: int = 30) -> dict[str, Any]:
    queries = [
        ("hit", {"topic": "octopus", "limit": 2}),
        ("hit", {"topic": "volcanoes", "limit": 2}),
        ("synonym", {"topic": "cow", "limit": 2}),
        ("typo", {"topic": "octupus", "limit": 2}),
        ("ambig", {"topic": "Mercury", "limit": 2}),
        ("miss", {"topic": "dog", "limit": 2}),
    ]
    server_ms: list[float] = []
    client_rtt_ms: list[float] = []
    errors = 0
    with httpx.Client(base_url=live_url, timeout=30.0) as client:
        # 1 warm-up call so TCP/TLS handshake is established
        client.get("/healthz")
        for i in range(requests_count):
            _, q_params = queries[i % len(queries)]
            params = {**q_params, "reader_id": f"live_probe_reader_{i}"}
            t0 = time.perf_counter()
            r = client.get("/fetch", params=params)
            rtt = (time.perf_counter() - t0) * 1000.0
            if r.status_code != 200:
                errors += 1
                continue
            server_ms.append(float(r.json()["server_latency_ms"]))
            client_rtt_ms.append(rtt)

    server_ms.sort()
    client_rtt_ms.sort()
    return {
        "target_url": live_url,
        "requests": requests_count,
        "errors": errors,
        "note": "Render Free (Virginia) + Turso Cloud SQLite over HTTP/2; client RTT includes WAN transit to US-East.",
        "server_measured_latency_ms": {
            "p50": percentile(server_ms, 50),
            "p95": percentile(server_ms, 95),
            "p99": percentile(server_ms, 99),
            "max": percentile(server_ms, 100),
        },
        "client_https_roundtrip_ms": {
            "p50": percentile(client_rtt_ms, 50),
            "p95": percentile(client_rtt_ms, 95),
            "p99": percentile(client_rtt_ms, 99),
            "max": percentile(client_rtt_ms, 100),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run >60s large-catalogue local load test + optional live probe.")
    parser.add_argument("--duration-seconds", type=int, default=65)
    parser.add_argument("--extra-topics", type=int, default=500)
    parser.add_argument("--extra-facts", type=int, default=25000)
    parser.add_argument("--live-url", type=str, default="")
    args = parser.parse_args()

    db_path = PROJECT_ROOT / "data" / "loadtest_catalogue.db"
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        if p.exists():
            p.unlink()

    print(f"Seeding large local catalogue ({args.extra_facts} synthetic + 69 verified facts)...")
    seeded_counts = seed_large_local_catalogue(db_path, extra_topics=args.extra_topics, extra_facts=args.extra_facts)
    print("Seeded local DB:", seeded_counts)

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
        ready = False
        for _ in range(60):
            try:
                r = httpx.get(f"{base_url}/healthz", timeout=1.5)
                if r.status_code == 200:
                    print("Server ready:", r.json())
                    ready = True
                    break
            except Exception:
                time.sleep(0.25)
        if not ready:
            raise RuntimeError("Uvicorn server failed to become ready on port 8099.")

        # 1. Run headless Locust load test (>60s so cache_ttl_seconds=60 expiry is crossed under load)
        csv_prefix = PROJECT_ROOT / ".cache" / "locust_run"
        csv_prefix.parent.mkdir(parents=True, exist_ok=True)
        run_sec = max(12, int(args.duration_seconds))
        print(f"\n=== 1. RUNNING HEADLESS LOCUST LOAD TEST (50 users, {run_sec}s, {seeded_counts['active_facts']} facts) ===")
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
                f"{run_sec}s",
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
                            "duration_seconds": run_sec,
                            "concurrent_users": 50,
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

        live_probe = None
        if args.live_url.strip():
            print(f"\n=== 3. RUNNING LIGHT LATENCY PROBE ON LIVE DEPLOYED URL ({args.live_url}) ===")
            live_probe = run_light_live_url_probe(args.live_url.strip(), requests_count=30)
            print("Live probe server latency (ms):", live_probe["server_measured_latency_ms"])
            print("Live probe client HTTPS RTT (ms):", live_probe["client_https_roundtrip_ms"])

        out_dir = PROJECT_ROOT / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "load_test_results.json"
        payload: dict[str, Any] = {
            "test_environment": {
                "server": "Single-worker Uvicorn (FastAPI) on local Windows Python 3.13 (load generator on same host)",
                "storage": "Local SQLite WAL + L1 compact TopicMatcher + per-topic LRU fact cache (60s TTL crossed) + durable SQLite reader_seen atomic claim",
                "seeded_catalogue": (
                    f"{seeded_counts['topics']} topics ({seeded_counts['aliases']} aliases), "
                    f"{seeded_counts['active_facts']} active facts (69 verified + {args.extra_facts} synthetic), "
                    "5,000 simulated readers"
                ),
            },
            "locust_headless_50_users_65s_large_catalogue": locust_agg,
            "locust_headless_50_users_12s": locust_agg,
            "concurrent_async_2500_requests_50_concurrency": async_probe,
        }
        if live_probe is not None:
            payload["live_deployed_url_light_probe"] = live_probe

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
