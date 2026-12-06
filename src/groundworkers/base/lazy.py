"""Shared lazy values built once across concurrent callers."""

from collections.abc import Callable
from threading import Lock


class LazyValue[T]:
    """Cache a successful build. A failed build can be retried.

    A build that returns ``None`` counts as failed and runs again on the next call.
    """

    def __init__(self, build: Callable[[], T]) -> None:
        self._build = build
        self._lock = Lock()
        self._value: T | None = None

    def get(self) -> T:
        value = self._value
        if value is not None:
            return value
        with self._lock:
            if self._value is None:
                self._value = self._build()
            return self._value

    def clear(self) -> T | None:
        with self._lock:
            value, self._value = self._value, None
            return value
