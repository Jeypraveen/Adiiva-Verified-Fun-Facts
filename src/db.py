"""Durable SQLite database layer supporting both local sqlite3 (WAL) and Turso Cloud SQLite.

Why this dual-driver design?
- Offline unit tests (`pytest`) and local developer runs work out-of-the-box using
  Python's built-in `sqlite3` in WAL mode with zero cloud credentials.
- In deployed environments (e.g. Render Free where local container disks reset on
  spin-down or restart), setting `TURSO_DATABASE_URL` and `TURSO_AUTH_TOKEN` stores
  all catalogue facts, recall tombstones, audit records, and per-reader seen history
  in Turso Cloud SQLite over a persistent HTTP/2 keep-alive connection, using the
  exact same SQLite SQL dialect.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any, Protocol, Sequence
import httpx

SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS topics (
        topic_id TEXT PRIMARY KEY,
        canonical_title TEXT NOT NULL,
        sense_label TEXT,
        entity_kind TEXT NOT NULL,
        wikidata_qid TEXT,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS topic_aliases (
        alias_norm TEXT NOT NULL,
        topic_id TEXT NOT NULL,
        alias_source TEXT NOT NULL,
        PRIMARY KEY (alias_norm, topic_id),
        FOREIGN KEY (topic_id) REFERENCES topics(topic_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_topic_aliases_norm ON topic_aliases(alias_norm)",
    """
    CREATE TABLE IF NOT EXISTS facts (
        fact_id TEXT PRIMARY KEY,
        topic_id TEXT NOT NULL,
        fact_text TEXT NOT NULL,
        norm_hash TEXT NOT NULL UNIQUE,
        min_age INTEGER NOT NULL,
        safety_level TEXT NOT NULL,
        fun_score INTEGER NOT NULL,
        status TEXT NOT NULL DEFAULT 'active',
        evidence_json TEXT NOT NULL,
        checks_json TEXT NOT NULL,
        direct_cost_usd REAL NOT NULL,
        allocated_cost_per_kept_usd REAL,
        generator_model TEXT NOT NULL,
        verifier_model TEXT NOT NULL,
        run_id TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (topic_id) REFERENCES topics(topic_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_facts_topic_status ON facts(topic_id, status)",
    """
    CREATE TABLE IF NOT EXISTS fact_recalls (
        recall_id TEXT PRIMARY KEY,
        fact_id TEXT NOT NULL,
        reason TEXT NOT NULL,
        recalled_at TEXT NOT NULL,
        FOREIGN KEY (fact_id) REFERENCES facts(fact_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_fact_recalls_fact ON fact_recalls(fact_id)",
    """
    CREATE TABLE IF NOT EXISTS candidate_audit (
        audit_id TEXT PRIMARY KEY,
        run_id TEXT NOT NULL,
        topic_query TEXT NOT NULL,
        resolved_topic TEXT NOT NULL,
        fact_text TEXT NOT NULL,
        decision TEXT NOT NULL,
        checks_json TEXT NOT NULL,
        rejection_reasons_json TEXT NOT NULL,
        evidence_json TEXT NOT NULL,
        cost_usd REAL NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS reader_seen (
        reader_id TEXT NOT NULL,
        fact_id TEXT NOT NULL,
        seen_at TEXT NOT NULL,
        PRIMARY KEY (reader_id, fact_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_reader_seen_reader ON reader_seen(reader_id)",
    """
    CREATE TABLE IF NOT EXISTS topic_miss_queue (
        topic_norm TEXT PRIMARY KEY,
        raw_query TEXT NOT NULL,
        miss_count INTEGER NOT NULL DEFAULT 1,
        first_requested_at TEXT NOT NULL,
        last_requested_at TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'queued'
    )
    """,
)


class DatabaseBackend(Protocol):
    """Minimal synchronous SQL execution interface shared by local sqlite3 and Turso HTTP."""

    def init_schema(self) -> None: ...

    def query_all(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]: ...

    def query_batch(
        self, queries: Sequence[tuple[str, Sequence[Any]]]
    ) -> list[list[dict[str, Any]]]: ...

    def execute_batch(self, statements: Sequence[tuple[str, Sequence[Any]]]) -> None: ...

    def claim_unseen_facts(
        self, reader_id: str, fact_ids: Sequence[str], seen_at: str
    ) -> set[str]: ...

    def close(self) -> None: ...


class LocalSQLiteBackend:
    """Thread-safe local SQLite backend using Write-Ahead Logging (WAL)."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")

    def init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            try:
                for stmt in SCHEMA_STATEMENTS:
                    cur.execute(stmt)
                self._conn.commit()
            finally:
                cur.close()

    def query_all(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(sql, tuple(params))
            try:
                return [dict(row) for row in cur.fetchall()]
            finally:
                cur.close()

    def query_batch(
        self, queries: Sequence[tuple[str, Sequence[Any]]]
    ) -> list[list[dict[str, Any]]]:
        with self._lock:
            return [self.query_all(sql, params) for sql, params in queries]

    def execute_batch(self, statements: Sequence[tuple[str, Sequence[Any]]]) -> None:
        if not statements:
            return
        with self._lock:
            cur = self._conn.cursor()
            try:
                for sql, params in statements:
                    cur.execute(sql, tuple(params))
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            finally:
                cur.close()

    def claim_unseen_facts(
        self, reader_id: str, fact_ids: Sequence[str], seen_at: str
    ) -> set[str]:
        """Atomically insert unseen (reader_id, fact_id) pairs and return ONLY the newly claimed IDs."""
        if not fact_ids:
            return set()
        values_sql = ", ".join("(?, ?, ?)" for _ in fact_ids)
        params: list[Any] = []
        for fid in fact_ids:
            params.extend((reader_id, fid, seen_at))
        sql = (
            f"INSERT OR IGNORE INTO reader_seen (reader_id, fact_id, seen_at) "
            f"VALUES {values_sql} RETURNING fact_id"
        )
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(sql, tuple(params))
                claimed = {str(row["fact_id"]) for row in cur.fetchall()}
                self._conn.commit()
                return claimed
            except Exception:
                self._conn.rollback()
                raise
            finally:
                cur.close()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class TursoHTTPBackend:
    """Turso Cloud SQLite backend via `/v2/pipeline` over a persistent keep-alive pool."""

    def __init__(
        self,
        database_url: str,
        auth_token: str,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not database_url or not auth_token:
            raise ValueError("TursoHTTPBackend requires non-empty database_url and auth_token.")
        base = database_url.strip().replace("libsql://", "https://").rstrip("/")
        self._pipeline_url = f"{base}/v2/pipeline"
        self._auth_token = auth_token.strip()
        self._raw_url = database_url.strip()
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(15.0, connect=8.0),
            headers={
                "Authorization": f"Bearer {self._auth_token}",
                "Content-Type": "application/json",
            },
        )
        self._owns_client = http_client is None

    def _scrub(self, text: str) -> str:
        out = str(text)
        for secret in (self._auth_token, self._raw_url, self._pipeline_url):
            if secret and len(secret) > 6:
                out = out.replace(secret, "[REDACTED_TURSO]")
        return out

    @staticmethod
    def _encode_arg(val: Any) -> dict[str, Any]:
        if val is None:
            return {"type": "null"}
        if isinstance(val, bool):
            return {"type": "integer", "value": "1" if val else "0"}
        if isinstance(val, int):
            return {"type": "integer", "value": str(val)}
        if isinstance(val, float):
            return {"type": "float", "value": val}
        return {"type": "text", "value": str(val)}

    @staticmethod
    def _decode_cell(cell: dict[str, Any]) -> Any:
        ctype = cell.get("type")
        if ctype == "null":
            return None
        if ctype == "integer":
            return int(cell["value"])
        if ctype == "float":
            return float(cell["value"])
        return cell.get("value")

    def _post_pipeline(self, requests_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """POST one pipeline batch, retrying ONCE on a stale keep-alive socket or a transient 502/503/504.

        Why: after ~10 idle minutes a proxy may silently drop the pooled TCP connection; the first
        request on it then fails before the server ever sees it. One retry on a fresh socket hides
        this. Multi-statement writes execute inside a conditional Hrana batch that chains steps on
        `ok` and executes `ROLLBACK` whenever `COMMIT` is not `ok`.
        """
        payload = {"requests": [*requests_list, {"type": "close"}]}
        transient_statuses = (502, 503, 504)
        transient_errors = (
            httpx.ConnectError,
            httpx.ConnectTimeout,
            httpx.RemoteProtocolError,
            httpx.ReadError,
        )
        body: dict[str, Any] = {}
        for attempt in (1, 2):
            try:
                resp = self._client.post(
                    self._pipeline_url,
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {self._auth_token}",
                        "Content-Type": "application/json",
                    },
                )
                if resp.status_code in transient_statuses and attempt == 1:
                    continue
                resp.raise_for_status()
                body = resp.json()
                break
            except transient_errors as exc:
                if attempt == 1:
                    continue
                raise RuntimeError(f"Turso pipeline error: {self._scrub(str(exc))}") from None
            except Exception as exc:
                raise RuntimeError(f"Turso pipeline error: {self._scrub(str(exc))}") from None

        results = body.get("results") or []
        for res in results:
            if res.get("type") == "error":
                err_msg = (res.get("error") or {}).get("message", "unknown_sql_error")
                raise RuntimeError(f"Turso SQL error: {self._scrub(err_msg)}")
        return results

    def init_schema(self) -> None:
        reqs = [{"type": "execute", "stmt": {"sql": s}} for s in SCHEMA_STATEMENTS]
        self._post_pipeline(reqs)

    def query_all(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        return self.query_batch([(sql, params)])[0]

    def query_batch(
        self, queries: Sequence[tuple[str, Sequence[Any]]]
    ) -> list[list[dict[str, Any]]]:
        if not queries:
            return []
        reqs: list[dict[str, Any]] = []
        for sql, params in queries:
            stmt: dict[str, Any] = {"sql": sql}
            if params:
                stmt["args"] = [self._encode_arg(p) for p in params]
            reqs.append({"type": "execute", "stmt": stmt})
        results = self._post_pipeline(reqs)
        all_out: list[list[dict[str, Any]]] = []
        for idx in range(len(queries)):
            if idx >= len(results):
                all_out.append([])
                continue
            result_obj = (results[idx].get("response") or {}).get("result") or {}
            cols = [c["name"] for c in (result_obj.get("cols") or [])]
            rows_out: list[dict[str, Any]] = []
            for raw_row in result_obj.get("rows") or []:
                decoded = [self._decode_cell(cell) for cell in raw_row]
                rows_out.append(dict(zip(cols, decoded)))
            all_out.append(rows_out)
        return all_out

    def execute_batch(self, statements: Sequence[tuple[str, Sequence[Any]]]) -> None:
        """Execute statements atomically via Hrana conditional batching with automatic ROLLBACK."""
        if not statements:
            return
        steps: list[dict[str, Any]] = [{"stmt": {"sql": "BEGIN"}}]
        for idx, (sql, params) in enumerate(statements, start=1):
            stmt: dict[str, Any] = {"sql": sql}
            if params:
                stmt["args"] = [self._encode_arg(p) for p in params]
            steps.append(
                {
                    "condition": {"type": "ok", "step": idx - 1},
                    "stmt": stmt,
                }
            )
        commit_idx = len(statements) + 1
        steps.append(
            {
                "condition": {"type": "ok", "step": len(statements)},
                "stmt": {"sql": "COMMIT"},
            }
        )
        steps.append(
            {
                "condition": {
                    "type": "and",
                    "conds": [
                        {"type": "ok", "step": 0},
                        {"type": "not", "cond": {"type": "ok", "step": commit_idx}},
                    ],
                },
                "stmt": {"sql": "ROLLBACK"},
            }
        )

        results = self._post_pipeline([{"type": "batch", "batch": {"steps": steps}}])
        batch_res = ((results[0] if results else {}).get("response") or {}).get("result") or {}
        step_errors = batch_res.get("step_errors") or []
        for err in step_errors:
            if err is not None:
                msg = err.get("message", "unknown_batch_step_error") if isinstance(err, dict) else str(err)
                raise RuntimeError(f"Turso SQL batch failed and rolled back: {self._scrub(msg)}")

        step_results = batch_res.get("step_results") or []
        if len(step_results) <= commit_idx or step_results[commit_idx] is None:
            raise RuntimeError("Turso SQL batch did not commit and was rolled back.")

    def claim_unseen_facts(
        self, reader_id: str, fact_ids: Sequence[str], seen_at: str
    ) -> set[str]:
        """Atomically insert unseen (reader_id, fact_id) pairs and return ONLY the newly claimed IDs."""
        if not fact_ids:
            return set()
        values_sql = ", ".join("(?, ?, ?)" for _ in fact_ids)
        params: list[Any] = []
        for fid in fact_ids:
            params.extend((reader_id, fid, seen_at))
        sql = (
            f"INSERT OR IGNORE INTO reader_seen (reader_id, fact_id, seen_at) "
            f"VALUES {values_sql} RETURNING fact_id"
        )
        rows = self.query_all(sql, params)
        return {str(r["fact_id"]) for r in rows}

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
