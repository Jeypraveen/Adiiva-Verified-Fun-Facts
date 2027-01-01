"""Replace the live catalogue with the committed samples. DESTRUCTIVE - read before running.

Why this is needed: `Catalogue.seed_from_jsonl` deliberately short-circuits once the `facts` table
is non-empty, so a redeploy never overwrites a live catalogue. That is the right default, but it
means a regenerated `samples/ten_topics.jsonl` cannot reach the deployed service on its own.

What it deletes from the configured database (Turso in production):
    candidate_audit, fact_recalls, reader_seen, facts, topic_aliases, topics, topic_miss_queue

Everything is then re-seeded from `samples/ten_topics.jsonl` + `samples/wikidata_aliases.json`, so
the live catalogue ends up exactly matching the committed deliverable.

Known side effects, stated so they are not a surprise:
  - Any topic generated live via `POST /generate` that is NOT in the samples file is removed.
  - Per-reader history (`reader_seen`) is cleared, so readers can be served facts they saw before.
    This is unavoidable: regeneration changes every `fact_id`, making old history meaningless.
  - Recall tombstones for the previous catalogue are removed along with the facts they referenced.
  - `topic_miss_queue` is cleared.

Run `--backup-only` first. The backup is a full JSON dump and restores every table as it was.

    python -m scripts.reseed_live_catalogue --backup-only
    python -m scripts.reseed_live_catalogue --confirm-destructive
    python -m scripts.reseed_live_catalogue --restore .cache/live_turso_backup_pre_reseed.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from src.catalogue import CatalogueService, create_database_backend
from src.config import PROJECT_ROOT, Settings

TABLES = (
    "candidate_audit",
    "fact_recalls",
    "reader_seen",
    "facts",
    "topic_aliases",
    "topics",
    "topic_miss_queue",
)
DEFAULT_BACKUP = PROJECT_ROOT / ".cache" / "live_turso_backup_pre_reseed.json"


def counts(backend) -> dict[str, int]:
    out = {}
    for t in TABLES:
        out[t] = int(backend.query_all(f"SELECT COUNT(*) AS c FROM {t}")[0]["c"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backup-only", action="store_true")
    ap.add_argument("--confirm-destructive", action="store_true")
    ap.add_argument("--restore", type=Path, default=None)
    ap.add_argument("--backup-path", type=Path, default=DEFAULT_BACKUP)
    args = ap.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    settings = Settings.from_env()
    backend, kind = create_database_backend(settings)
    print(f"backend: {kind}")

    try:
        if args.restore:
            dump = json.loads(args.restore.read_text(encoding="utf-8"))
            print(f"restoring from {args.restore}")
            for table in TABLES:
                backend.execute_batch([(f"DELETE FROM {table}", [])])
            for table, rows in dump.items():
                if not rows:
                    continue
                cols = list(rows[0].keys())
                ph = ", ".join("?" for _ in cols)
                stmts = [
                    (f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) VALUES ({ph})",
                     [r[c] for c in cols])
                    for r in rows
                ]
                for i in range(0, len(stmts), 200):
                    backend.execute_batch(stmts[i : i + 200])
                print(f"  {table:20} restored {len(rows)}")
            print(f"\nfinal: {counts(backend)}")
            return 0

        before = counts(backend)
        print("current live counts:")
        for t, c in before.items():
            print(f"  {t:20} {c}")

        args.backup_path.parent.mkdir(parents=True, exist_ok=True)
        dump = {t: backend.query_all(f"SELECT * FROM {t}") for t in TABLES}
        args.backup_path.write_text(json.dumps(dump, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"\nbackup written: {args.backup_path} ({args.backup_path.stat().st_size // 1024} KB)")

        if not args.confirm_destructive:
            print("\nBackup only. Re-run with --confirm-destructive to replace the live catalogue.")
            return 0

        print("\nclearing superseded catalogue:")
        for table in TABLES:
            backend.execute_batch([(f"DELETE FROM {table}", [])])
            print(f"  {table:20} {before[table]} -> 0")

        print("\nseeding from committed samples:")
        catalogue = CatalogueService(
            backend, backend_kind=kind, use_embeddings_for_ingest_dedupe=False
        )
        print(f"  {catalogue.seed_from_jsonl(PROJECT_ROOT / 'samples' / 'ten_topics.jsonl', PROJECT_ROOT / 'samples' / 'wikidata_aliases.json')}")
        print(f"  alias sync: {catalogue.sync_wikidata_aliases(PROJECT_ROOT / 'samples' / 'wikidata_aliases.json')}")

        after = counts(backend)
        print("\npost-seed counts:")
        for t, c in after.items():
            print(f"  {t:20} {c}")

        expected_kept = sum(
            1
            for line in (PROJECT_ROOT / "samples" / "ten_topics.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line)["decision"] == "kept"
        )
        active = int(backend.query_all("SELECT COUNT(*) AS c FROM facts WHERE status='active'")[0]["c"])
        if active != expected_kept:
            print(f"\nWARNING: {active} active facts but the samples file holds {expected_kept} kept.")
            return 1
        print(f"\nOK: live catalogue now matches the committed deliverable ({active} active facts).")
        return 0
    finally:
        backend.close()


if __name__ == "__main__":
    raise SystemExit(main())
