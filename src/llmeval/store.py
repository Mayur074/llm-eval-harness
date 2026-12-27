"""Save and load runs as plain files.

Each run gets its own directory:

    runs/<run_id>/
      config.yaml     the resolved config (paths absolute, template inlined)
      manifest.json   git commit, config and dataset hashes, seed, versions, timings
      summary.json    aggregates and counts
      samples.jsonl   one SampleResult per line

Everything is text, so runs can be diffed, grepped and read without the
library. `save_run` also adds a row to `<output_dir>/index.sqlite` (see
`index.py`) so runs can be listed and queried; that index is derived from the
directories and can be rebuilt at any time. The directory is written under a temporary name and renamed at the
end, so a crash never leaves a half-written run for `compare` to pick up.
"""

from __future__ import annotations

import json
import logging
import shutil
import sqlite3
from pathlib import Path

import yaml
from pydantic import ValidationError

from .config import RunConfig
from .experiment import RunRecord
from .index import INDEX_FILE, RunIndex
from .manifest import RunManifest
from .types import RunResult, SampleResult

CONFIG_FILE = "config.yaml"
MANIFEST_FILE = "manifest.json"
SUMMARY_FILE = "summary.json"
SAMPLES_FILE = "samples.jsonl"

log = logging.getLogger(__name__)


class RunStoreError(ValueError):
    """A run directory is missing, incomplete or unreadable."""


def save_run(record: RunRecord, output_dir: str | Path | None = None, *, index: bool = True) -> Path:
    """Write the run under `output_dir` (default: the config's output_dir) and return its directory.

    With `index`, the run is also added to `<output_dir>/index.sqlite`. A
    failure there is logged, not raised: the run itself is already safely on
    disk, and `llmeval runs --rebuild` can fix the index later.
    """
    root = Path(output_dir) if output_dir is not None else record.config.output_dir
    root.mkdir(parents=True, exist_ok=True)
    final = _free_path(root / record.manifest.run_id)
    # The saved run_id always equals the directory name. Without this, two runs of one config
    # in the same second share an id, and anything keyed on it (the index) loses one of them.
    # A copy is saved so the caller's record is left alone.
    if final.name != record.manifest.run_id:
        record = record.model_copy(update={"manifest": record.manifest.model_copy(update={"run_id": final.name})})
    tmp = final.with_name(f".{final.name}.tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    try:
        config_data = record.config.model_dump(mode="json", by_alias=True, exclude={"template_file"})
        (tmp / CONFIG_FILE).write_text(yaml.safe_dump(config_data, sort_keys=False, allow_unicode=True),
                                       encoding="utf-8")
        (tmp / MANIFEST_FILE).write_text(record.manifest.model_dump_json(indent=2), encoding="utf-8")
        summary = record.result.model_dump(mode="json", exclude={"samples"})
        (tmp / SUMMARY_FILE).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        with open(tmp / SAMPLES_FILE, "w", encoding="utf-8") as f:
            for s in record.result.samples:
                f.write(s.model_dump_json() + "\n")
        tmp.rename(final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if index:
        try:
            with RunIndex(root / INDEX_FILE) as idx:
                idx.add(record, final)
        except sqlite3.Error as e:
            log.warning("run saved to %s but not indexed (%s); run `llmeval runs %s --rebuild`", final, e, root)
    return final


def _free_path(path: Path) -> Path:
    """Run ids have one-second resolution; add a suffix if the same config ran twice in that second."""
    if not path.exists():
        return path
    n = 2
    while path.with_name(f"{path.name}-{n}").exists():
        n += 1
    return path.with_name(f"{path.name}-{n}")


def load_run(run_dir: str | Path) -> RunRecord:
    """Read a run directory written by `save_run` back into a RunRecord."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise RunStoreError(f"run directory not found: {run_dir}")
    missing = [f for f in (CONFIG_FILE, MANIFEST_FILE, SUMMARY_FILE, SAMPLES_FILE) if not (run_dir / f).is_file()]
    if missing:
        raise RunStoreError(f"{run_dir} is not a complete run, missing {missing}")
    try:
        config = RunConfig.model_validate(yaml.safe_load((run_dir / CONFIG_FILE).read_text(encoding="utf-8")))
        manifest = RunManifest.model_validate_json((run_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
        summary = json.loads((run_dir / SUMMARY_FILE).read_text(encoding="utf-8"))
        samples = []
        with open(run_dir / SAMPLES_FILE, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if line.strip():
                    try:
                        samples.append(SampleResult.model_validate_json(line))
                    except ValidationError as e:
                        raise RunStoreError(f"{run_dir / SAMPLES_FILE} line {lineno}: {e}") from None
        result = RunResult.model_validate({**summary, "samples": samples})
    except (ValidationError, json.JSONDecodeError, yaml.YAMLError) as e:
        raise RunStoreError(f"cannot read run {run_dir}: {e}") from None
    if len(samples) != manifest.dataset.n_used:
        raise RunStoreError(f"{run_dir}: manifest says {manifest.dataset.n_used} samples, found {len(samples)}")
    return RunRecord(config=config, manifest=manifest, result=result)
