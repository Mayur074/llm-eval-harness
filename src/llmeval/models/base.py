"""Model client interface, generation parameters, and offline test clients."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel, ConfigDict, Field


class GenerationParams(BaseModel):
    """Decoding settings sent with every request.

    Frozen so it can be part of a cache key. Defaults are greedy decoding,
    which is what you want for evaluation unless you are measuring variance.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float = Field(0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(256, gt=0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    stop: tuple[str, ...] = ()
    seed: int | None = None

    @property
    def deterministic(self) -> bool:
        """True when repeated calls should give the same output (greedy, or seeded sampling)."""
        return self.temperature == 0.0 or self.seed is not None


class Completion(BaseModel):
    """What a client returns for one prompt."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str | None = None
    cached: bool = False
    # Time spent waiting on our side (rate limiter, retry backoff) rather than on the model.
    wait_s: float = 0.0
    retries: int = 0


class ModelClient(ABC):
    """Anything that turns a prompt into text.

    `name` identifies the model in results and cache keys, so it should
    include the provider and model, e.g. "openai:gpt-4o-mini".
    """

    name: str = "model"
    # Most calls a run may have in flight at once; None means no limit.
    # A local model on one device sets 1, since parallel calls would only queue on its lock.
    max_concurrency: int | None = None

    @abstractmethod
    def complete(self, prompt: str, params: GenerationParams | None = None) -> Completion: ...

    def close(self) -> None:  # noqa: B027  (optional hook, not abstract on purpose)
        """Release network or model resources. No-op by default."""

    def __enter__(self) -> ModelClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class MockClient(ModelClient):
    """Returns canned answers keyed by prompt, so tests never hit a network.

    Unknown prompts get `default`. Token counts are whitespace word counts,
    which is crude but stable enough for tests.
    """

    def __init__(self, answers: dict[str, str] | None = None, default: str = "", name: str = "mock"):
        self.answers = answers or {}
        self.default = default
        self.name = name
        self.calls: list[str] = []

    def complete(self, prompt: str, params: GenerationParams | None = None) -> Completion:
        self.calls.append(prompt)
        text = self.answers.get(prompt, self.default)
        return Completion(text=text, input_tokens=len(prompt.split()), output_tokens=len(text.split()))


class EchoClient(ModelClient):
    """Repeats the prompt back. Handy as a dumb baseline."""

    name = "echo"

    def complete(self, prompt: str, params: GenerationParams | None = None) -> Completion:
        n = len(prompt.split())
        return Completion(text=prompt, input_tokens=n, output_tokens=n)
