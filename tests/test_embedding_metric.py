import sys
import types

import numpy as np
import pytest

from llmeval.metrics import (
    EmbeddingSimilarityMetric,
    HashingEmbedder,
    MetricError,
    MetricInput,
    SentenceTransformerEmbedder,
    get_metric,
    make_embedder,
)
from llmeval.metrics.embedding import unit_rows


def item(pred, refs, sid="s"):
    return MetricInput(sample_id=sid, input="q", prediction=pred, references=tuple(refs))


class TableEmbedder:
    """Returns fixed vectors per text and records every call."""

    name = "table"

    def __init__(self, table):
        self.table = {k: np.asarray(v, dtype=float) for k, v in table.items()}
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return np.stack([self.table[t] for t in texts])


def test_hashing_embedder_is_deterministic_across_instances():
    a = HashingEmbedder().embed(["The cat sat on the mat"])
    b = HashingEmbedder().embed(["The cat sat on the mat"])
    assert np.array_equal(a, b)
    assert a.shape == (1, 1024)


def test_hashing_similarity_orders_related_above_unrelated():
    m = EmbeddingSimilarityMetric(embedder="hashing")
    same, close, far = m.score_batch([
        item("Paris is the capital", ["paris is the capital"]),  # case and spacing only
        item("Paris is the capital of France", ["The capital of France is Paris"]),
        item("Paris is the capital of France", ["Photosynthesis needs light"]),
    ])
    assert same == pytest.approx(1.0)
    assert close > far


def test_hashing_embedder_validates_settings():
    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)
    with pytest.raises(ValueError):
        HashingEmbedder(ngram_range=(4, 2))


def test_empty_text_gives_zero_not_nan():
    m = EmbeddingSimilarityMetric(embedder="hashing")
    assert m.score(item("", ["something"])) == 0.0
    assert np.array_equal(unit_rows(np.zeros((2, 3))), np.zeros((2, 3)))


def test_negative_cosine_is_clipped_to_zero():
    emb = TableEmbedder({"a": [1, 0], "b": [-1, 0]})
    assert EmbeddingSimilarityMetric(emb).score(item("a", ["b"])) == 0.0


def test_best_reference_wins():
    emb = TableEmbedder({"p": [1, 0], "r1": [0, 1], "r2": [1, 1]})
    assert EmbeddingSimilarityMetric(emb).score(item("p", ["r1", "r2"])) == pytest.approx(1 / np.sqrt(2))


def test_batch_embeds_each_distinct_text_once():
    emb = TableEmbedder({"x": [1, 0], "y": [0, 1], "z": [1, 1]})
    m = EmbeddingSimilarityMetric(emb)
    scores = m.score_batch([item("x", ["y", "x"], "1"), item("x", ["z"], "2"), item("y", ["y"], "3")])
    assert len(emb.calls) == 1
    assert sorted(emb.calls[0]) == ["x", "y", "z"]
    assert scores == pytest.approx([1.0, 1 / np.sqrt(2), 1.0])
    assert m.score_batch([]) == []


def test_bad_embedder_output_is_rejected():
    class WrongShape:
        name = "wrong"

        def embed(self, texts):
            return np.zeros((len(texts) + 1, 4))

    class Nans:
        name = "nans"

        def embed(self, texts):
            return np.full((len(texts), 4), np.nan)

    with pytest.raises(MetricError, match="shape"):
        EmbeddingSimilarityMetric(WrongShape()).score(item("a", ["b"]))
    with pytest.raises(MetricError, match="non-finite"):
        EmbeddingSimilarityMetric(Nans()).score(item("a", ["b"]))


def test_missing_references_is_an_error():
    with pytest.raises(MetricError, match="needs references"):
        EmbeddingSimilarityMetric("hashing").score(item("a", []))


def test_make_embedder_specs():
    assert isinstance(make_embedder("hashing"), HashingEmbedder)
    st = make_embedder("st:BAAI/bge-small-en-v1.5")
    assert isinstance(st, SentenceTransformerEmbedder)
    assert st.name == "st:BAAI/bge-small-en-v1.5"
    custom = TableEmbedder({})
    assert make_embedder(custom) is custom
    with pytest.raises(ValueError, match="unknown embedder"):
        make_embedder("word2vec")
    with pytest.raises(TypeError, match="Embedder protocol"):
        make_embedder(object())


def test_registry_builds_configured_embedding_metric():
    m = get_metric("embedding_similarity", embedder="hashing")
    assert isinstance(m.embedder, HashingEmbedder)


def test_sentence_transformer_embedder_loads_lazily(monkeypatch):
    loaded = []

    class FakeST:
        def __init__(self, name, device=None):
            loaded.append((name, device))

        def encode(self, texts, batch_size, convert_to_numpy, show_progress_bar):
            return np.ones((len(texts), 3), dtype=np.float32)

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeST))
    emb = SentenceTransformerEmbedder("tiny-model", device="cpu")
    assert loaded == []  # nothing loaded at construction
    out = emb.embed(["a", "b"])
    emb.embed(["c"])
    assert loaded == [("tiny-model", "cpu")]  # loaded once, reused
    assert out.dtype == np.float64 and out.shape == (2, 3)


def test_sentence_transformer_missing_dependency_has_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # makes the import fail
    with pytest.raises(ImportError, match=r"\.\[embeddings\]"):
        SentenceTransformerEmbedder().embed(["a"])
