"""Name -> metric factory registry, with plugin discovery through entry points.

Third-party packages can add metrics without touching this repo by declaring
an entry point in their pyproject:

    [project.entry-points."llmeval.metrics"]
    my_metric = "my_pkg.metrics:MyMetric"

The target can be a Metric subclass or any callable returning a Metric.
Plugins are loaded lazily, the first time a name is not found or the full
list is requested, so importing llmeval stays fast and a broken plugin
cannot break unrelated runs.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from importlib.metadata import entry_points
from typing import Any, TypeVar

from .base import Metric

log = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "llmeval.metrics"

MetricFactory = Callable[..., Metric]
F = TypeVar("F", bound=MetricFactory)


class UnknownMetricError(KeyError):
    """No metric is registered under that name."""

    def __str__(self) -> str:  # KeyError repr-quotes its message, which reads badly
        return str(self.args[0])


class MetricRegistry:
    """Name -> metric factory, with lazy discovery of plugins from the `llmeval.metrics` entry-point group."""

    def __init__(self, entry_point_group: str | None = ENTRY_POINT_GROUP) -> None:
        self._factories: dict[str, MetricFactory] = {}
        self._group = entry_point_group
        self._plugins_loaded = entry_point_group is None

    def register(self, name: str, factory: F | None = None, *, overwrite: bool = False) -> Any:
        """Register a factory. Works directly or as a class/function decorator."""
        if not name or not name.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"invalid metric name {name!r}: use letters, digits, '_' or '-'")

        def _add(f: F) -> F:
            if name in self._factories and not overwrite:
                raise ValueError(f"metric {name!r} is already registered; pass overwrite=True to replace it")
            if not callable(f):
                raise TypeError(f"factory for {name!r} must be callable, got {type(f).__name__}")
            self._factories[name] = f
            return f

        return _add(factory) if factory is not None else _add

    def create(self, name: str, **kwargs: Any) -> Metric:
        """Build a metric instance by name, passing kwargs to its factory."""
        factory = self._lookup(name)
        metric = factory(**kwargs)
        if not isinstance(metric, Metric):
            raise TypeError(f"factory for {name!r} returned {type(metric).__name__}, not a Metric")
        return metric

    def names(self) -> list[str]:
        self._load_plugins()
        return sorted(self._factories)

    def __contains__(self, name: object) -> bool:
        if name in self._factories:
            return True
        self._load_plugins()
        return name in self._factories

    def _lookup(self, name: str) -> MetricFactory:
        if name not in self._factories:
            self._load_plugins()
        try:
            return self._factories[name]
        except KeyError:
            raise UnknownMetricError(f"unknown metric {name!r}. available: {sorted(self._factories)}") from None

    def _load_plugins(self) -> None:
        if self._plugins_loaded:
            return
        self._plugins_loaded = True
        for ep in entry_points(group=self._group):
            if ep.name in self._factories:
                log.warning("plugin metric %r (%s) ignored: name already registered", ep.name, ep.value)
                continue
            try:
                self._factories[ep.name] = ep.load()
            except Exception as e:  # a broken plugin must not take down the harness
                log.warning("could not load plugin metric %r from %s: %s: %s", ep.name, ep.value, type(e).__name__, e)


default_registry = MetricRegistry()


def register_metric(name: str, factory: F | None = None, *, overwrite: bool = False) -> Any:
    """Register a metric on the default registry (usable as a decorator)."""
    return default_registry.register(name, factory, overwrite=overwrite)


def get_metric(name: str, **kwargs: Any) -> Metric:
    """Create a metric from the default registry."""
    return default_registry.create(name, **kwargs)


def list_metrics() -> list[str]:
    """Names of every registered metric, plugins included, sorted."""
    return default_registry.names()
