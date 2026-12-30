"""Tiny in-memory telemetry for GET /metrics (no external agent, no dependencies).

Why: reviewers and operators can see live fetch hit/miss counts, rolling server-side latency
percentiles, and how many /generate calls were served from the catalogue (0 LLM) versus live.
Counters reset when the process restarts (Render Free), so this is a *live health view*, not a
long-term store. Rolling latency uses a bounded deque so memory stays constant.
"""

from __future__ import annotations

from collections import deque
import threading
import time


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 3)


class RuntimeMetrics:
    """Thread-safe counters plus a rolling window of the last N fetch server latencies."""

    def __init__(self, window: int = 1000) -> None:
        self._lock = threading.Lock()
        self._started = time.time()
        self._fetch_latency_ms: deque[float] = deque(maxlen=window)
        self.fetch_total = 0
        self.fetch_hits = 0
        self.fetch_misses = 0
        self.generate_cached = 0
        self.generate_live = 0
        self.generate_failed = 0
        self.generate_rate_limited = 0

    def record_fetch(self, hit: bool, server_latency_ms: float) -> None:
        with self._lock:
            self.fetch_total += 1
            if hit:
                self.fetch_hits += 1
            else:
                self.fetch_misses += 1
            self._fetch_latency_ms.append(float(server_latency_ms))

    def record_generate(self, outcome: str) -> None:
        with self._lock:
            if outcome == "cached":
                self.generate_cached += 1
            elif outcome == "live":
                self.generate_live += 1
            elif outcome == "failed":
                self.generate_failed += 1
            elif outcome == "rate_limited":
                self.generate_rate_limited += 1

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            vals = sorted(self._fetch_latency_ms)
            return {
                "uptime_seconds": int(time.time() - self._started),
                "note": "In-memory counters; reset on process restart.",
                "fetch": {
                    "total": self.fetch_total,
                    "hits": self.fetch_hits,
                    "misses": self.fetch_misses,
                    "rolling_window_size": len(vals),
                    "server_latency_ms": {
                        "p50": _percentile(vals, 50),
                        "p95": _percentile(vals, 95),
                        "p99": _percentile(vals, 99),
                        "max": round(vals[-1], 3) if vals else 0.0,
                    },
                },
                "generate": {
                    "served_from_catalogue_0_llm": self.generate_cached,
                    "live_pipeline_runs": self.generate_live,
                    "upstream_failures_quota_refunded": self.generate_failed,
                    "rate_limited_429": self.generate_rate_limited,
                },
            }
