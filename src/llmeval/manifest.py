"""Run manifests: everything needed to tell exactly how a result was produced.

A score without its context is hard to trust. The manifest records the code
version (git commit and whether the tree had uncommitted changes), the config
hash, the dataset's content hash, the seed, and the versions of Python and
every package that can change a number.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

# Packages whose version can change a score or a cache key. Optional ones are recorded as None when absent.
TRACKED_PACKAGES = (
    "llmeval", "pydantic", "httpx", "numpy", "pyyaml",
    "transformers", "torch", "sentence-transformers", "tokenizers",
)


def canonical_hash(obj: Any) -> str:
    """SHA-256 of canonical JSON (sorted keys, no whitespace), so equal data always hashes equal."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


class GitInfo(BaseModel):
    commit: str | None = None
    branch: str | None = None
    dirty: bool | None = None  # uncommitted changes to tracked files; None when not a git checkout


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def git_info(cwd: str | Path | None = None) -> GitInfo:
    """Commit, branch and dirty flag for the checkout at `cwd`. Never raises."""
    cwd = Path(cwd or Path.cwd())
    commit = _git(["rev-parse", "HEAD"], cwd)
    if commit is None:
        return GitInfo()
    status = _git(["status", "--porcelain", "--untracked-files=no"], cwd)
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd)
    return GitInfo(commit=commit, branch=branch if branch != "HEAD" else None,
                   dirty=None if status is None else bool(status))


def package_versions(names: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def seed_everything(seed: int) -> list[str]:
    """Seed every RNG the harness or its backends may use. Returns the names of what was seeded.

    torch is only seeded if something already imported it (the HF client does);
    importing it here would add seconds to every run that doesn't need it.
    PYTHONHASHSEED can't be changed from inside a running process, and the
    harness never depends on set or dict-of-str iteration order for results.
    """
    random.seed(seed)
    seeded = ["random"]
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy is a core dependency
        pass
    else:
        np.random.seed(seed % 2**32)
        seeded.append("numpy")
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(seed)
        seeded.append("torch")
    return seeded


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class DatasetInfo(BaseModel):
    path: str
    sha256: str
    n_total: int
    n_used: int
    sample_ids_hash: str  # hash of the ids actually evaluated, so a subset is identified exactly


class PredictionsInfo(BaseModel):
    """Where a scored run's outputs came from, when they were made outside the harness (`llmeval score`)."""

    path: str
    sha256: str
    n_rows: int
    n_missing: int  # selected samples with no prediction, scored 0 (only with --missing zero)


class RunManifest(BaseModel):
    run_id: str
    run_name: str
    model_name: str
    config_hash: str
    dataset: DatasetInfo
    predictions: PredictionsInfo | None = None  # None for runs where the harness called the model
    seed: int
    seeded: list[str] = Field(default_factory=list)
    started_at: datetime
    finished_at: datetime | None = None
    duration_s: float | None = None
    command: list[str] | None = None
    git: GitInfo = Field(default_factory=GitInfo)
    python: str = Field(default_factory=lambda: platform.python_version())
    platform: str = Field(default_factory=platform.platform)
    packages: dict[str, str | None] = Field(default_factory=package_versions)


def make_run_id(name: str, started_at: datetime, config_hash: str) -> str:
    return f"{name}-{started_at.strftime('%Y%m%dT%H%M%SZ')}-{config_hash[:8]}"
