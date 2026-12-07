"""Small real-session helpers for MCP server tests."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import anyio
from mcp import ClientSession
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_client_server_memory_streams


def create_mcp_app(server):
    """Capture the FastMCP app created by a server without starting a listener."""
    captured = {}
    with patch.object(FastMCP, "run", lambda app, **kwargs: captured.update(app=app)):
        server.run()
    return captured["app"]


async def mcp_request(app, name: str | None = None, arguments=None, *, list_count=1):
    """Run a real MCP client session and call a tool or list tools concurrently."""
    async with create_client_server_memory_streams() as (client_streams, server_streams):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(
                app._mcp_server.run,
                *server_streams,
                app._mcp_server.create_initialization_options(),
            )
            try:
                async with ClientSession(*client_streams) as client:
                    await client.initialize()
                    if name is None:
                        results = await asyncio.gather(
                            *(client.list_tools() for _ in range(list_count))
                        )
                        return results[0] if list_count == 1 else results
                    return await client.call_tool(name, arguments or {})
            finally:
                tasks.cancel_scope.cancel()
