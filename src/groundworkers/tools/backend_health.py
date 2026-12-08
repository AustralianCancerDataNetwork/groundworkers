"""Shared, bounded health probes used by tool discovery and system status."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from threading import Thread
from typing import Any, cast

HealthProbe = Callable[[], Awaitable[tuple[bool, str | None, dict[str, Any]]]]


async def run_daemon_thread[T](function: Callable[[], T]) -> T:
    """Run a blocking probe without making event-loop shutdown wait for it."""
    loop = asyncio.get_running_loop()
    result: asyncio.Future[T] = loop.create_future()

    def complete(value: T | None, error: BaseException | None) -> None:
        if result.done():
            return
        if error is not None:
            result.set_exception(error)
        else:
            result.set_result(cast(T, value))

    def run() -> None:
        try:
            value = function()
            error = None
        except Exception as exc:
            value = None
            error = exc
        try:
            loop.call_soon_threadsafe(complete, value, error)
        except RuntimeError:
            # The bounded caller may have closed its temporary startup loop.
            pass

    Thread(target=run, name="groundworkers-backend-health", daemon=True).start()
    return await result


@dataclass(frozen=True)
class BackendHealth:
    available: bool
    detail: str | None
    checked_at: str
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HealthProbeLimits:
    startup_seconds: float = 5.0
    refresh_seconds: float = 2.0
    cache_seconds: float = 30.0


class BackendHealthMonitor:
    """Cache backend probes with one bounded probe per backend at a time."""

    def __init__(
        self,
        probes: Mapping[str, HealthProbe | None],
        limits: HealthProbeLimits = HealthProbeLimits(),
    ) -> None:
        self.probes = dict(probes)
        self.limits = limits
        self.on_started: Callable[[dict[str, BackendHealth]], None] | None = None
        self._results: dict[str, tuple[float, BackendHealth]] = {}
        self._locks = {name: asyncio.Lock() for name in probes}
        self._startup_lock = asyncio.Lock()
        self._started = False

    async def startup(self) -> dict[str, BackendHealth]:
        """Probe all configured backends concurrently, with the startup time limit."""
        results = dict(
            zip(self.probes, await asyncio.gather(*(self._probe(name, startup=True) for name in self.probes)))
        )
        self._started = True
        if self.on_started is not None:
            self.on_started(results)
        return results

    async def ensure_started(self) -> None:
        """Run startup() once, on the first caller's loop, which probe clients stay bound to."""
        if self._started:
            return
        async with self._startup_lock:
            if not self._started:
                await self.startup()

    async def get(self, name: str) -> BackendHealth:
        """Return a recent result or refresh a stale backend probe."""
        await self.ensure_started()
        return await self._probe(name, startup=False)

    async def get_all(self) -> dict[str, BackendHealth]:
        """Return health for every declared backend, refreshing stale entries."""
        results = await asyncio.gather(*(self.get(name) for name in self.probes))
        return dict(zip(self.probes, results))

    def cached(self, name: str) -> BackendHealth | None:
        entry = self._results.get(name)
        return entry[1] if entry is not None else None

    async def _probe(self, name: str, *, startup: bool) -> BackendHealth:
        probe = self.probes[name]
        if probe is None:
            return self._record(name, False, "not configured", {})
        async with self._locks[name]:
            cached = self._results.get(name)
            now = time.monotonic()
            if not startup and cached is not None and now - cached[0] < self.limits.cache_seconds:
                return cached[1]
            limit = (
                self.limits.startup_seconds
                if startup
                else self.limits.refresh_seconds
            )
            try:
                available, detail, extra = await asyncio.wait_for(probe(), timeout=limit)
            except TimeoutError:
                return self._record(
                    name, False, f"Health check timed out after {limit:g} seconds.", {}
                )
            except Exception as exc:
                return self._record(
                    name, False, f"Health check failed with {type(exc).__name__}.", {}
                )
            return self._record(name, available, detail, extra)

    def _record(
        self, name: str, available: bool, detail: str | None, extra: dict[str, Any]
    ) -> BackendHealth:
        result = BackendHealth(
            available=bool(available),
            detail=detail,
            checked_at=datetime.now(UTC).isoformat(),
            extra=extra,
        )
        self._results[name] = (time.monotonic(), result)
        return result
