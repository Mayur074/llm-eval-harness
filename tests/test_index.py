import json
import logging
import shutil
import sqlite3
from pathlib import Path

import pytest

from llmeval.cli import main
from llmeval.config import parse_config
from llmeval.experiment import run_from_config
from llmeval.index import INDEX_FILE, SCHEMA_VERSION, RunIndex
from llmeval.models import MockClient
from llmeval.store import SUMMARY_FILE, load_run, save_run

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data" / "samples" / "capitals.jsonl"


def config(name: str = "t", **changes):
    raw = {"name": name, "model": {"spec": "echo"}, "dataset": {"path": str(DATA)},
           "metrics": ["exact_match", "f1"], **changes}
    return parse_config(raw, Path("."))


def record(name: str = "t", answer: str = "Paris", model_name: str = "mock:a"):
    client = MockClient({"What is the capital of France?": answer}, name=model_name)
    return run_from_config(config(name), client=client)


def test_save_run_adds_a_row(tmp_path):
    run_dir = save_run(record(), tmp_path)
    with RunIndex(tmp_path / INDEX_FILE) as idx:
        rows = idx.query()
    assert len(rows) == 1
    row = rows[0]
    assert row.run_id == run_dir.name and row.run_dir == str(run_dir.resolve())
    assert row.model_name == "mock:a" and row.n_samples == 8 and row.n_errors == 0
    assert row.aggregates["exact_match"] == pytest.approx(1 / 8)
    assert row.latency_p50_s is not None and row.cost_usd is None
    assert len(row.dataset_sha256) == 64


def test_same_second_runs_are_both_indexed_and_ids_match_directories(tmp_path):
    rec = record()
    dirs = [save_run(rec, tmp_path) for _ in range(3)]
    with RunIndex(tmp_path / INDEX_FILE) as idx:
        ids = {r.run_id for r in idx.query()}
    assert ids == {d.name for d in dirs}
    assert all(load_run(d).manifest.run_id == d.name for d in dirs)
    assert rec.manifest.run_id == dirs[0].name  # the caller's record is not modified


def test_query_filters_and_limit(tmp_path):
    save_run(record("a", model_name="mock:x"), tmp_path)
    save_run(record("b", model_name="mock:y"), tmp_path)
    save_run(record("b", model_name="mock:x"), tmp_path)
    with RunIndex(tmp_path / INDEX_FILE) as idx:
        assert len(idx) == 3
        assert {r.run_name for r in idx.query(model_name="mock:x")} == {"a", "b"}
        assert [r.model_name for r in idx.query(run_name="b", model_name="mock:y")] == ["mock:y"]
        assert len(idx.query(limit=2)) == 2
        assert idx.query(model_name="nope") == []
        with pytest.raises(ValueError):
            idx.query(limit=0)


def test_aggregates_are_queryable_with_sqlite_json(tmp_path):
    save_run(record("good", answer="Paris"), tmp_path)
    save_run(record("bad", answer="Lyon"), tmp_path)
    conn = sqlite3.connect(tmp_path / INDEX_FILE)
    best = conn.execute("SELECT run_name FROM runs ORDER BY json_extract(aggregates, '$.f1') DESC").fetchall()
    assert [r[0] for r in best] == ["good", "bad"]


def test_rebuild_recovers_rows_skips_junk_and_drops_deleted_runs(tmp_path):
    keep = save_run(record("keep"), tmp_path)
    gone = save_run(record("gone"), tmp_path)
    (tmp_path / INDEX_FILE).unlink()
    shutil.rmtree(gone)
    (tmp_path / "not-a-run").mkdir()
    (tmp_path / ".hidden.tmp").mkdir()  # an interrupted save
    with RunIndex(tmp_path / INDEX_FILE) as idx:
        n, skipped = idx.rebuild(tmp_path)
        assert n == 1 and [r.run_id for r in idx.query()] == [keep.name]
    assert len(skipped) == 1 and skipped[0].startswith("not-a-run")


def test_index_failure_does_not_lose_the_run(tmp_path, monkeypatch, caplog):
    def broken(self, rec, run_dir):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(RunIndex, "add", broken)
    with caplog.at_level(logging.WARNING, logger="llmeval.store"):
        run_dir = save_run(record(), tmp_path)
    assert load_run(run_dir).result.aggregates
    assert "not indexed" in caplog.text and "--rebuild" in caplog.text


def test_save_without_index(tmp_path):
    save_run(record(), tmp_path, index=False)
    assert not (tmp_path / INDEX_FILE).exists()


def test_runs_saved_before_stats_existed_still_load_and_index(tmp_path):
    run_dir = save_run(record(), tmp_path, index=False)
    summary = json.loads((run_dir / SUMMARY_FILE).read_text())
    del summary["stats"]
    (run_dir / SUMMARY_FILE).write_text(json.dumps(summary))
    assert load_run(run_dir).result.stats is None
    with RunIndex(tmp_path / INDEX_FILE) as idx:
        idx.rebuild(tmp_path)
        row = idx.query()[0]
    assert row.latency_p50_s is None and row.cost_usd is None


def test_unknown_schema_version_is_recreated(tmp_path, caplog):
    path = tmp_path / INDEX_FILE
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE runs (whatever TEXT)")
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 7}")
    conn.commit()
    conn.close()
    with caplog.at_level(logging.WARNING, logger="llmeval.index"), RunIndex(path) as idx:
        assert len(idx) == 0
        idx.add(record(), tmp_path / "x")
        assert len(idx) == 1
    assert "recreating" in caplog.text


# --- CLI -----------------------------------------------------------------------

def test_cli_runs_lists_newest_first(tmp_path, capsys):
    save_run(record("first"), tmp_path)
    save_run(record("second"), tmp_path)
    assert main(["runs", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2
    assert all("mock:a" in line and "exact_match=0.125" in line for line in lines)


def test_cli_runs_json_and_filters(tmp_path, capsys):
    save_run(record("a", model_name="mock:x"), tmp_path)
    save_run(record("b", model_name="mock:y"), tmp_path)
    assert main(["runs", str(tmp_path), "--model", "mock:y", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["run_name"] for r in rows] == ["b"]


def test_cli_runs_rebuild_reports_skips(tmp_path, capsys):
    save_run(record(), tmp_path, index=False)
    (tmp_path / "junk").mkdir()
    assert main(["runs", str(tmp_path), "--rebuild"]) == 0
    captured = capsys.readouterr()
    assert "indexed 1 runs, skipped 1" in captured.err
    assert "mock:a" in captured.out


def test_cli_runs_empty_and_bad_args(tmp_path, capsys):
    assert main(["runs", str(tmp_path)]) == 0
    assert "no runs found" in capsys.readouterr().out
    assert main(["runs", str(tmp_path / "missing")]) == 2
    assert main(["runs", str(tmp_path), "--limit", "0"]) == 2


def test_cli_run_prints_stats(tmp_path, capsys):
    cfg = ROOT / "configs" / "capitals_mock.yaml"
    assert main(["run", str(cfg), "--output-dir", str(tmp_path), "--set", "concurrency=4",
                 "--set", "model.pricing={input_per_mtok: 1.0, output_per_mtok: 2.0}"]) == 0
    out = capsys.readouterr().out
    assert "8 model calls, concurrency 4" in out
    assert "latency (model): p50" in out
    assert "tokens: 64 in, 17 out" in out
    assert "cost: $0.0001" in out
