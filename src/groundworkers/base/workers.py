"""Run blocking tool work in the transport's shared worker budget."""

from collections.abc import Callable
from contextvars import ContextVar
from functools import partial

from anyio import CapacityLimiter, to_thread

# The runtime QueuePool keeps five connections per engine before overflow.
TOOL_WORKER_LIMIT = 5

tool_worker_limiter: ContextVar[CapacityLimiter | None] = ContextVar(
    "tool_worker_limiter", default=None
)


async def run_blocking[**P, T](
    func: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
) -> T:
    """Offload a blocking section of an MCP tool, preserving direct service calls."""
    if tool_worker_limiter.get() is None:
        return func(*args, **kwargs)
    return await run_in_worker(func, *args, **kwargs)


async def run_in_worker[**P, T](
    func: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
) -> T:
    """Offload work even when there is no MCP transport."""
    return await to_thread.run_sync(
        partial(func, *args, **kwargs), limiter=tool_worker_limiter.get()
    )
