"""Embedding similarity: cosine between the prediction and the closest reference.

Embedders are pluggable behind a small protocol. Two ship with the harness:

- `SentenceTransformerEmbedder`: the real thing (e.g. all-MiniLM-L6-v2), needs
  `pip install -e ".[embeddings]"`.
- `HashingEmbedder`: character n-gram feature hashing. No model, no download,
  fully deterministic. It measures surface overlap, not meaning, so it's for
  tests and as a cheap lexical baseline, not a substitute for a real encoder.

Scores are cosine similarity clipped to [0, 1]. Negative cosine is rare for
sentence encoders and means "unrelated" for our purposes, and clipping keeps
every metric on the same [0, 1] scale (errored samples score 0 everywhere).
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .base import Metric, MetricError, MetricInput

log = logging.getLogger(__name__)

DEFAULT_ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@runtime_checkable
class Embedder(Protocol):
    """Anything that turns a batch of texts into one vector per text (hashing, sentence-transformers, your own)."""

    name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return a float array of shape (len(texts), dim)."""
        ...


class HashingEmbedder:
    """Signed feature hashing of character n-grams, L2-normalised.

    Uses blake2b rather than Python's hash(), which is salted per process and
    would make scores change between runs.
    """

    def __init__(self, dim: int = 1024, ngram_range: tuple[int, int] = (3, 5)) -> None:
        lo, hi = ngram_range
        if dim <= 0 or lo < 1 or hi < lo:
            raise ValueError(f"bad HashingEmbedder settings: dim={dim}, ngram_range={ngram_range}")
        self.dim = dim
        self.ngram_range = (lo, hi)
        self.name = f"hashing-{dim}-{lo}{hi}"

    def _bucket(self, gram: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "little")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float64)
        lo, hi = self.ngram_range
        for row, text in enumerate(texts):
            padded = f" {' '.join(text.lower().split())} "
            for n in range(lo, hi + 1):
                for i in range(len(padded) - n + 1):
                    idx, sign = self._bucket(padded[i:i + n])
                    out[row, idx] += sign
        return out


class SentenceTransformerEmbedder:
    """Wraps a sentence-transformers model. Loaded lazily on first use."""

    def __init__(self, model_name: str = DEFAULT_ST_MODEL, device: str | None = None, batch_size: int = 64) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.name = f"st:{model_name}"
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ImportError(
                    "SentenceTransformerEmbedder needs sentence-transformers: pip install -e '.[embeddings]'"
                ) from e
            log.info("loading embedding model %s", self.model_name)
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._load().encode(list(texts), batch_size=self.batch_size, convert_to_numpy=True,
                                      show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float64)


def unit_rows(x: np.ndarray) -> np.ndarray:
    """L2-normalise each row. Zero rows stay zero, so their cosine is 0 rather than NaN."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


def make_embedder(spec: str | Embedder) -> Embedder:
    """'hashing', 'st' (default model) or 'st:<model name>', or an Embedder instance."""
    if not isinstance(spec, str):
        if not isinstance(spec, Embedder):
            raise TypeError(f"{type(spec).__name__} does not implement the Embedder protocol (name, embed)")
        return spec
    if spec == "hashing":
        return HashingEmbedder()
    if spec == "st":
        return SentenceTransformerEmbedder()
    if spec.startswith("st:"):
        return SentenceTransformerEmbedder(spec[3:])
    raise ValueError(f"unknown embedder {spec!r}: use 'hashing', 'st' or 'st:<model name>'")


class EmbeddingSimilarityMetric(Metric):
    """Max cosine similarity between the prediction and any reference.

    `score_batch` embeds every distinct string once, so a run of N samples
    with R references each costs one batched encoder call, not N * (R + 1).
    """

    name = "embedding_similarity"

    def __init__(self, embedder: str | Embedder = "st") -> None:
        self.embedder = make_embedder(embedder)

    def score(self, item: MetricInput) -> float:
        return self.score_batch([item])[0]

    def score_batch(self, items: Sequence[MetricInput]) -> list[float]:
        if not items:
            return []
        for item in items:
            if not item.references:
                raise MetricError(f"{self.name} needs references, sample {item.sample_id!r} has none")
        texts = list(dict.fromkeys(t for item in items for t in (item.prediction, *item.references)))
        index = {t: i for i, t in enumerate(texts)}
        vectors = self.embedder.embed(texts)
        if vectors.shape[0] != len(texts) or vectors.ndim != 2:
            raise MetricError(f"embedder {self.embedder.name} returned shape {vectors.shape} for {len(texts)} texts")
        if not np.all(np.isfinite(vectors)):
            raise MetricError(f"embedder {self.embedder.name} returned non-finite values")
        unit = unit_rows(vectors)
        scores = []
        for item in items:
            # only the prediction-vs-reference dot products, not a full T x T matrix
            refs = unit[[index[r] for r in item.references]]
            best = float(np.max(refs @ unit[index[item.prediction]]))
            scores.append(float(np.clip(best, 0.0, 1.0)))
        return scores
