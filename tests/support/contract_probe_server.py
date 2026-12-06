"""Start the MCP server with the test-only network guard installed."""

from __future__ import annotations

import runpy

from tests.support.network_guard import install


def main() -> None:
    install()
    runpy.run_module("groundworkers.server", run_name="__main__")


if __name__ == "__main__":
    main()
