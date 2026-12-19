"""Order-preserving thread-pool map shared by judges and other batched scorers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


def parallel_map(fn: Callable[[T], R], items: Sequence[T], workers: int, *, name: str = "llmeval") -> list[R]:
    """`[fn(x) for x in items]` with up to `workers` calls at once, results in input order.

    If any call raises, calls not yet started are cancelled, calls in flight
    finish, and the first exception (by completion time) propagates.
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be a positive integer, got {workers!r}")
    workers = min(workers, max(len(items), 1))
    if workers == 1:
        return [fn(x) for x in items]
    out: list[R | None] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix=name) as pool:
        futures = {pool.submit(fn, x): i for i, x in enumerate(items)}
        try:
            for fut in as_completed(futures):
                out[futures[fut]] = fut.result()
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    return out  # type: ignore[return-value]
