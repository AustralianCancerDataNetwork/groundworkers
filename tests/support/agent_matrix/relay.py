"""Record MCP packets while passing Claude Code's stdio connection through unchanged."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import BinaryIO, TextIO


def relay(
    source: BinaryIO, destination: BinaryIO, direction: str, log: TextIO, lock: threading.Lock
) -> None:
    for packet in source:
        try:
            message = json.loads(packet)
        except (ValueError, UnicodeError):
            message = {"unparsed": packet.decode("utf-8", errors="replace")}
        with lock:
            print(
                json.dumps({"direction": direction, "at": time.perf_counter(), "message": message}),
                file=log, flush=True,
            )
        destination.write(packet)
        destination.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    with (
        args.log.open("x", encoding="utf-8") as log,
        subprocess.Popen(args.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as server,
    ):
        assert server.stdin is not None and server.stdout is not None
        lock = threading.Lock()

        def forward_requests() -> None:
            # The subprocess or audit stream may close while this side is reading.
            with server.stdin, suppress(BrokenPipeError, ValueError):
                relay(sys.stdin.buffer, server.stdin, "request", log, lock)

        threading.Thread(target=forward_requests, daemon=True).start()
        try:
            relay(server.stdout, sys.stdout.buffer, "response", log, lock)
        except BrokenPipeError:
            server.terminate()
        finally:
            if server.poll() is None:
                server.terminate()


if __name__ == "__main__":
    main()
