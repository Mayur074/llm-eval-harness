"""Model client interface plus a mock client for offline tests."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class ModelClient(ABC):
    """Anything that turns a prompt into text. Real API clients arrive on day 2."""

    name: str = "model"

    @abstractmethod
    def complete(self, prompt: str) -> Completion: ...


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

    def complete(self, prompt: str) -> Completion:
        self.calls.append(prompt)
        text = self.answers.get(prompt, self.default)
        return Completion(text=text, input_tokens=len(prompt.split()), output_tokens=len(text.split()))


class EchoClient(ModelClient):
    """Repeats the prompt back. Handy as a dumb baseline."""

    name = "echo"

    def complete(self, prompt: str) -> Completion:
        n = len(prompt.split())
        return Completion(text=prompt, input_tokens=n, output_tokens=n)
