"""On-disk response cache, so reruns are free and give identical outputs.

Backed by SQLite from the standard library: one file, safe to read while
another process writes (WAL mode), and no extra dependency.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
from pathlib import Path

from pydantic import ValidationError

from .base import Completion, GenerationParams, ModelClient

log = logging.getLogger(__name__)

# Bump when the key recipe or the stored Completion format changes, so old rows stop matching.
CACHE_VERSION = 1


def cache_key(model: str, prompt: str, params: GenerationParams) -> str:
    """SHA-256 over a canonical JSON encoding of everything that affects the output."""
    payload = {
        "v": CACHE_VERSION,
        "model": model,
        "prompt": prompt,
        "params": params.model_dump(mode="json"),
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class DiskCache:
    """A small key -> Completion store. Thread-safe within one process."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS completions ("
                " key TEXT PRIMARY KEY, model TEXT NOT NULL, value TEXT NOT NULL,"
                " created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
            )
            self._conn.commit()

    def get(self, key: str) -> Completion | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM completions WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        try:
            return Completion.model_validate_json(row[0])
        except ValidationError:
            # A row written by an incompatible version. Treat as a miss; the next set() overwrites it.
            log.warning("ignoring unreadable cache entry %s", key[:12])
            return None

    def set(self, key: str, model: str, completion: Completion) -> None:
        # Waits and retries describe the call that filled the cache, not later hits.
        value = completion.model_copy(update={"cached": False, "wait_s": 0.0, "retries": 0}).model_dump_json()
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO completions (key, model, value) VALUES (?, ?, ?)",
                (key, model, value),
            )
            self._conn.commit()

    def __len__(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM completions").fetchone()[0]

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM completions")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class CachedClient(ModelClient):
    """Serves repeated requests from a DiskCache.

    Sampled requests (temperature > 0 with no seed) skip the cache by default.
    Caching them would freeze one random draw and quietly hide the run-to-run
    variance you might be trying to measure. Set `cache_sampled=True` to opt in.
    Failed calls are never cached.
    """

    def __init__(self, inner: ModelClient, cache: DiskCache, *, cache_sampled: bool = False):
        self.inner = inner
        self.cache = cache
        self.cache_sampled = cache_sampled
        self.name = inner.name
        self.max_concurrency = inner.max_concurrency
        self.hits = 0
        self.misses = 0
        self._count_lock = threading.Lock()

    def complete(self, prompt: str, params: GenerationParams | None = None) -> Completion:
        params = params or GenerationParams()
        if not params.deterministic and not self.cache_sampled:
            return self.inner.complete(prompt, params)
        key = cache_key(self.name, prompt, params)
        if (hit := self.cache.get(key)) is not None:
            with self._count_lock:
                self.hits += 1
            return hit.model_copy(update={"cached": True})
        with self._count_lock:
            self.misses += 1
        completion = self.inner.complete(prompt, params)
        self.cache.set(key, self.name, completion)
        return completion

    def close(self) -> None:
        self.inner.close()
        self.cache.close()
