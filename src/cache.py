"""Disk-backed deterministic JSON cache for LLM responses and Wikipedia/Wikidata fetches.

Design choice:
- Keyed by SHA-256 over canonical JSON (namespace, model/endpoint, prompt/params).
- Reruns cost 0 tokens while preserving recorded token counts for cost modelling,
  and cache_hit=True is explicitly flagged in telemetry so cached vs live calls
  are never confused.
- API keys and auth headers are never passed into cache keys or payloads.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class DiskCache:
    """Simple atomic-file JSON cache partitioned by namespace folder."""

    def __init__(self, root_dir: Path, enabled: bool = True) -> None:
        self.root_dir = root_dir
        self.enabled = enabled

    @staticmethod
    def make_key(payload: dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _path_for(self, namespace: str, key: str) -> Path:
        ns_dir = self.root_dir / namespace
        ns_dir.mkdir(parents=True, exist_ok=True)
        return ns_dir / f"{key}.json"

    def get(self, namespace: str, key_payload: dict[str, Any]) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        key = self.make_key(key_payload)
        path = self.root_dir / namespace / f"{key}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def set(self, namespace: str, key_payload: dict[str, Any], value: dict[str, Any]) -> None:
        if not self.enabled:
            return
        key = self.make_key(key_payload)
        path = self._path_for(namespace, key)
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(path)
