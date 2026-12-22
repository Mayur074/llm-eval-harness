"""A simulated model with a tunable error rate, for regression-gate tests and CI.

`ArithmeticClient` answers prompts like "What is 37 + 58?" and gets a chosen
share of them wrong. Which prompts it gets wrong is decided by a hash of
(seed, prompt), so a run is fully deterministic, and raising `error_rate`
with the same seed only adds errors (the failing prompts at 0.10 are a subset
of those at 0.15). That makes "the model got 5 points worse" something CI can
reproduce exactly, which no real model allows.

Changing `seed` reshuffles which prompts fail, which simulates churn: two
systems with the same accuracy that disagree on individual questions.
"""

from __future__ import annotations

import hashlib
import re

from .base import Completion, GenerationParams, ModelClient
from .errors import ConfigError

_EXPRESSION = re.compile(r"(-?\d+)\s*([-+*])\s*(-?\d+)")
UNPARSEABLE_ANSWER = "I don't know"


def _unit_hash(seed: int, prompt: str) -> float:
    """Stable value in [0, 1) for a (seed, prompt) pair; same on every machine and Python version."""
    digest = hashlib.sha256(f"{seed}\x00{prompt}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


class ArithmeticClient(ModelClient):
    """Solves the first `a op b` in the prompt, wrong (off by one) on about `error_rate` of prompts."""

    def __init__(self, error_rate: float = 0.0, seed: int = 0, name: str = "sim:arithmetic"):
        if not 0.0 <= error_rate <= 1.0:
            raise ConfigError(f"error_rate must be between 0 and 1, got {error_rate}")
        self.error_rate = error_rate
        self.seed = seed
        self.name = name

    def answer(self, prompt: str) -> str:
        match = _EXPRESSION.search(prompt)
        if match is None:
            return UNPARSEABLE_ANSWER
        a, op, b = int(match.group(1)), match.group(2), int(match.group(3))
        value = a + b if op == "+" else a - b if op == "-" else a * b
        if _unit_hash(self.seed, prompt) < self.error_rate:
            value += 1
        return str(value)

    def complete(self, prompt: str, params: GenerationParams | None = None) -> Completion:
        text = self.answer(prompt)
        return Completion(text=text, input_tokens=len(prompt.split()), output_tokens=1)
