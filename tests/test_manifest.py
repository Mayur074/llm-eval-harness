import random
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import pytest

from llmeval.manifest import (
    GitInfo,
    canonical_hash,
    file_sha256,
    git_info,
    make_run_id,
    package_versions,
    seed_everything,
)


def test_canonical_hash_ignores_key_order_but_not_values():
    assert canonical_hash({"a": 1, "b": [1, 2]}) == canonical_hash({"b": [1, 2], "a": 1})
    assert canonical_hash({"a": 1}) != canonical_hash({"a": 1.5})
    assert canonical_hash([1, 2]) != canonical_hash([2, 1])  # list order is meaningful


def test_canonical_hash_handles_unicode():
    assert canonical_hash({"q": "Brasília"}) != canonical_hash({"q": "Brasilia"})


def test_file_sha256_matches_hashlib_across_chunks(tmp_path):
    import hashlib
    data = bytes(range(256)) * 5000  # bigger than one small chunk
    p = tmp_path / "f.bin"
    p.write_bytes(data)
    assert file_sha256(p, chunk_size=4096) == hashlib.sha256(data).hexdigest()


def test_seed_everything_makes_random_and_numpy_repeatable():
    seed_everything(7)
    a = (random.random(), np.random.rand())
    seed_everything(7)
    assert (random.random(), np.random.rand()) == a


def test_seed_everything_does_not_import_torch(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert "torch" not in seed_everything(1)
    assert "torch" not in sys.modules


def test_seed_everything_seeds_torch_when_already_loaded(monkeypatch):
    seen = []

    class FakeTorch:
        @staticmethod
        def manual_seed(s):
            seen.append(s)

    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    assert "torch" in seed_everything(5)
    assert seen == [5]


def test_seed_everything_accepts_seeds_numpy_would_reject():
    seed_everything(2**40)  # numpy needs < 2**32; reduced modulo


def test_package_versions_reports_missing_as_none():
    v = package_versions(("pydantic", "definitely-not-installed-pkg"))
    assert v["pydantic"] and v["definitely-not-installed-pkg"] is None


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    try:
        _git(tmp_path, "init", "-q", "-b", "main")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git not available")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "f.txt").write_text("1")
    _git(tmp_path, "add", "f.txt")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def test_git_info_clean_then_dirty(repo):
    info = git_info(repo)
    assert info.commit and len(info.commit) == 40
    assert info.branch == "main" and info.dirty is False
    (repo / "f.txt").write_text("2")
    assert git_info(repo).dirty is True


def test_untracked_files_do_not_make_tree_dirty(repo):
    (repo / "runs").mkdir()
    (repo / "runs" / "out.json").write_text("{}")
    assert git_info(repo).dirty is False


def test_git_info_outside_a_repo_is_empty_not_an_error(tmp_path):
    assert git_info(tmp_path / "nowhere") == GitInfo()


def test_run_id_format():
    t = datetime(2026, 12, 17, 9, 5, 3, tzinfo=timezone.utc)
    assert make_run_id("capitals", t, "abcdef1234") == "capitals-20261217T090503Z-abcdef12"
