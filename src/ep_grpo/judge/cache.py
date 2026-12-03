"""Persistent SQLite disk cache for local LLM-as-a-Judge and log-prob queries.

Global context:
    Eliminates duplicate local GPU inference across checkpoints, OS restarts,
    Best-of-N reranking, and repeated calibration/evaluation calls. Keyed
    deterministically by SHA-256 of `(model_id, task_mode, payload_json)`.

References:
    - Python sqlite3 documentation: https://docs.python.org/3/library/sqlite3.html
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class JudgeDiskCache:
    """SQLite-backed key-value cache safe across process restarts."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # Local explanation: WAL mode allows concurrent reads (e.g. dashboard/eval)
        # while training appends new judge entries without lock contention.
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS judge_cache (
                    cache_key TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=30.0)

    @staticmethod
    def make_key(model_id: str, mode: str, payload: Any) -> str:
        """Compute deterministic SHA-256 cache key from model, mode, and input payload."""
        canonical = json.dumps(
            {"model_id": model_id, "mode": mode, "payload": payload},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, model_id: str, mode: str, payload: Any) -> Any | None:
        """Retrieve a cached response object, or None on cache miss."""
        key = self.make_key(model_id, mode, payload)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT response_json FROM judge_cache WHERE cache_key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def set(self, model_id: str, mode: str, payload: Any, value: Any) -> None:
        """Persist a JSON-serializable response under `(model_id, mode, payload)`."""
        key = self.make_key(model_id, mode, payload)
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO judge_cache
                    (cache_key, model_id, mode, response_json, created_utc)
                VALUES (?, ?, ?, ?, ?)
                """,
                (key, model_id, mode, json.dumps(value, ensure_ascii=False), now),
            )
            conn.commit()

    def count(self) -> int:
        """Return total number of cached judge evaluations."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM judge_cache").fetchone()
        return int(row[0]) if row else 0
