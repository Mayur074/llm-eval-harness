"""A SQLite index over saved runs, for listing and querying them.

Run directories stay the source of truth: they are plain text, diffable and
readable without this library. The index only holds a row of metadata per
run (model, dataset hash, config hash, commit, aggregates, latency, cost) so
questions like "every gpt-4o-mini run on this dataset, best F1 first" don't
mean opening hundreds of directories. If the index is lost or out of date,
`rebuild()` recreates it from the directories.

Aggregates are stored as JSON, so any metric can be queried with SQLite's
JSON functions without a schema change:

    SELECT run_id, json_extract(aggregates, '$.f1') AS f1 FROM runs ORDER BY f1 DESC;
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .experiment import RunRecord

log = logging.getLogger(__name__)

INDEX_FILE = "index.sqlite"
SCHEMA_VERSION = 1

_COLUMNS = (
    "run_id", "run_dir", "run_name", "model_name", "dataset_name", "dataset_sha256", "config_hash",
    "git_commit", "git_dirty", "started_at", "duration_s", "n_samples", "n_errors", "n_cached",
    "aggregates", "latency_p50_s", "latency_p95_s", "cost_usd",
)


class IndexedRun(BaseModel):
    run_id: str
    run_dir: str
    run_name: str
    model_name: str
    dataset_name: str
    dataset_sha256: str
    config_hash: str
    git_commit: str | None
    git_dirty: bool | None
    started_at: str
    duration_s: float | None
    n_samples: int
    n_errors: int
    n_cached: int
    aggregates: dict[str, float]
    latency_p50_s: float | None
    latency_p95_s: float | None
    cost_usd: float | None


def _row(record: RunRecord, run_dir: Path) -> dict[str, Any]:
    m, r = record.manifest, record.result
    service = r.stats.service if r.stats else None
    return {
        "run_id": run_dir.name,  # same as m.run_id for runs saved by save_run; unique within a runs dir
        "run_dir": str(run_dir.resolve()),
        "run_name": m.run_name,
        "model_name": m.model_name,
        "dataset_name": r.dataset_name,
        "dataset_sha256": m.dataset.sha256,
        "config_hash": m.config_hash,
        "git_commit": m.git.commit,
        "git_dirty": m.git.dirty,
        "started_at": m.started_at.isoformat(),  # UTC, so string order is time order
        "duration_s": m.duration_s,
        "n_samples": len(r.samples),
        "n_errors": r.n_errors,
        "n_cached": r.n_cached,
        "aggregates": json.dumps(r.aggregates, sort_keys=True),
        "latency_p50_s": service.p50 if service else None,
        "latency_p95_s": service.p95 if service else None,
        "cost_usd": r.stats.cost_usd if r.stats else None,
    }


class RunIndex:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._init()

    def _init(self) -> None:
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, SCHEMA_VERSION):
            # Derived data, so an unknown layout is dropped and rebuilt rather than migrated.
            log.warning("run index %s has schema %d, expected %d; recreating it", self.path, version,
                        SCHEMA_VERSION)
            self._conn.execute("DROP TABLE IF EXISTS runs")
        with self._tx():
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS runs ("
                " run_id TEXT PRIMARY KEY, run_dir TEXT NOT NULL, run_name TEXT NOT NULL,"
                " model_name TEXT NOT NULL, dataset_name TEXT NOT NULL, dataset_sha256 TEXT NOT NULL,"
                " config_hash TEXT NOT NULL, git_commit TEXT, git_dirty INTEGER, started_at TEXT NOT NULL,"
                " duration_s REAL, n_samples INTEGER NOT NULL, n_errors INTEGER NOT NULL,"
                " n_cached INTEGER NOT NULL, aggregates TEXT NOT NULL, latency_p50_s REAL,"
                " latency_p95_s REAL, cost_usd REAL)"
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS runs_model ON runs (model_name, started_at)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS runs_dataset ON runs (dataset_sha256, started_at)")
            self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @contextmanager
    def _tx(self) -> Iterator[None]:
        try:
            yield
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise

    def add(self, record: RunRecord, run_dir: str | Path) -> None:
        """Insert or replace the row for one run."""
        row = _row(record, Path(run_dir))
        placeholders = ", ".join(f":{c}" for c in _COLUMNS)
        with self._tx():
            self._conn.execute(f"INSERT OR REPLACE INTO runs ({', '.join(_COLUMNS)}) VALUES ({placeholders})", row)

    def query(
        self,
        *,
        run_name: str | None = None,
        model_name: str | None = None,
        dataset_sha256: str | None = None,
        config_hash: str | None = None,
        limit: int | None = None,
    ) -> list[IndexedRun]:
        """Runs matching every filter given, newest first. Filters are exact matches."""
        filters = {"run_name": run_name, "model_name": model_name, "dataset_sha256": dataset_sha256,
                   "config_hash": config_hash}
        where = [f"{col} = ?" for col, v in filters.items() if v is not None]
        args: list[Any] = [v for v in filters.values() if v is not None]
        sql = "SELECT * FROM runs" + (f" WHERE {' AND '.join(where)}" if where else "")
        sql += " ORDER BY started_at DESC, run_id DESC"
        if limit is not None:
            if limit < 1:
                raise ValueError("limit must be positive")
            sql += " LIMIT ?"
            args.append(limit)
        return [self._to_model(r) for r in self._conn.execute(sql, args)]

    def __len__(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]

    @staticmethod
    def _to_model(row: sqlite3.Row) -> IndexedRun:
        data = dict(row)
        data["aggregates"] = json.loads(data["aggregates"])
        data["git_dirty"] = None if data["git_dirty"] is None else bool(data["git_dirty"])
        return IndexedRun.model_validate(data)

    def rebuild(self, root: str | Path) -> tuple[int, list[str]]:
        """Re-index every complete run directory directly under `root`.

        Returns (runs indexed, directories skipped with the reason). Rows for
        runs whose directory no longer exists are removed.
        """
        from .store import RunStoreError, load_run  # store imports this module

        root = Path(root)
        rows, skipped = [], []
        for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
            try:
                rows.append(_row(load_run(d), d))
            except RunStoreError as e:
                skipped.append(f"{d.name}: {e}")
        placeholders = ", ".join(f":{c}" for c in _COLUMNS)
        with self._tx():
            self._conn.execute("DELETE FROM runs")
            self._conn.executemany(
                f"INSERT OR REPLACE INTO runs ({', '.join(_COLUMNS)}) VALUES ({placeholders})", rows
            )
        return len(rows), skipped

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> RunIndex:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
