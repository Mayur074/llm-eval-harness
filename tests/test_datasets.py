import json

import pytest

from llmeval.datasets import DatasetError, load_dataset


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_jsonl_accepts_field_aliases(tmp_path):
    p = tmp_path / "d.jsonl"
    write_jsonl(p, [
        {"id": "a", "question": "Capital of France?", "answer": "Paris", "topic": "geo"},
        {"input": "2+2?", "references": ["4", "four"]},
    ])
    samples = load_dataset(p)
    assert samples[0].input == "Capital of France?"
    assert samples[0].references == ["Paris"]
    assert samples[0].metadata == {"topic": "geo"}
    assert samples[1].id == "1"  # falls back to row index
    assert samples[1].references == ["4", "four"]


def test_csv_with_json_list_cell(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text('id,input,references\nq1,Largest planet?,"[""Jupiter""]"\n', encoding="utf-8")
    samples = load_dataset(p)
    assert samples[0].references == ["Jupiter"]


def test_missing_input_raises(tmp_path):
    p = tmp_path / "d.jsonl"
    write_jsonl(p, [{"answer": "x"}])
    with pytest.raises(DatasetError, match="no input field"):
        load_dataset(p)


def test_duplicate_ids_raise(tmp_path):
    p = tmp_path / "d.jsonl"
    write_jsonl(p, [{"id": "1", "input": "a"}, {"id": "1", "input": "b"}])
    with pytest.raises(DatasetError, match="duplicate"):
        load_dataset(p)


def test_unsupported_format(tmp_path):
    p = tmp_path / "d.txt"
    p.write_text("hi")
    with pytest.raises(DatasetError):
        load_dataset(p)
