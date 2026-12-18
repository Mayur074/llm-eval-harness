"""Error taxonomy for model calls.

Every backend maps its own failures onto these classes, so the retry logic
only has to answer one question: is this error worth another attempt?

Retryable: rate limits, timeouts, dropped connections, 5xx. These are
usually transient and the same request can succeed a second later.
Not retryable: bad credentials, malformed requests, unparseable responses.
Retrying those just burns time and money.
"""

from __future__ import annotations

import time
from email.utils import parsedate_to_datetime


class ModelError(Exception):
    """Base class for every failure raised by a model client."""

    retryable: bool = False

    def __init__(self, message: str, *, status: int | None = None):
        super().__init__(message)
        self.status = status
        # Filled in by the wrappers on the way out, so a failed sample still reports
        # how many retries it used and how long it waited.
        self.retries = 0
        self.wait_s = 0.0


class ConfigError(ModelError):
    """The client is misconfigured (missing API key, unknown provider, missing extra)."""


class AuthenticationError(ModelError):
    """401/403: the key is wrong or lacks access to the model."""


class BadRequestError(ModelError):
    """4xx other than auth and rate limits: the request itself is wrong."""


class ResponseError(ModelError):
    """The provider answered 2xx but the body is not what we expect."""


class RetryableError(ModelError):
    """Transient failure. `retry_after` is the server's hint in seconds, if it gave one."""

    retryable = True

    def __init__(self, message: str, *, status: int | None = None, retry_after: float | None = None):
        super().__init__(message, status=status)
        self.retry_after = retry_after


class RateLimitError(RetryableError):
    """429."""


class ServerError(RetryableError):
    """5xx, including Anthropic's 529 'overloaded'."""


class ModelTimeoutError(RetryableError):
    """The request did not finish within the client timeout (or the server sent 408)."""


class ModelConnectionError(RetryableError):
    """DNS failure, refused or reset connection."""


def error_from_status(status: int, message: str, retry_after: float | None = None) -> ModelError:
    """Map an HTTP status code to the matching error class."""
    if status == 429:
        return RateLimitError(message, status=status, retry_after=retry_after)
    if status == 408:
        return ModelTimeoutError(message, status=status, retry_after=retry_after)
    if status >= 500:
        return ServerError(message, status=status, retry_after=retry_after)
    if status in (401, 403):
        return AuthenticationError(message, status=status)
    return BadRequestError(message, status=status)


def parse_retry_after(headers: dict[str, str] | None, now: float | None = None) -> float | None:
    """Read the server's wait hint, in seconds.

    Checks `retry-after-ms` (sent by OpenAI) before the standard `retry-after`,
    which may be a number of seconds or an HTTP date. Returns None when the
    header is missing or unparseable rather than guessing.
    """
    if not headers:
        return None
    lowered = {k.lower(): v for k, v in headers.items()}
    if (ms := lowered.get("retry-after-ms")) is not None:
        try:
            return max(0.0, float(ms) / 1000.0)
        except ValueError:
            pass
    raw = lowered.get("retry-after")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    now = time.time() if now is None else now
    return max(0.0, when.timestamp() - now)
