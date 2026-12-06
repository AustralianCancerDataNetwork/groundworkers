"""Block and record outbound Python socket connections in a child process."""

from __future__ import annotations

import errno
import ipaddress
import json
import os
import socket
import traceback
from pathlib import Path
from typing import Any


def _host_name(host: Any) -> str | None:
    if isinstance(host, bytes):
        host = host.decode("ascii", errors="replace")
    return host.lower().rstrip(".") if isinstance(host, str) else None


def _allowed(host: Any, port: Any, allowlist: set[str]) -> bool:
    normalized = _host_name(host)
    if normalized is None:
        return True
    if normalized == "localhost":
        return True
    try:
        if ipaddress.ip_address(normalized.split("%", maxsplit=1)[0]).is_loopback:
            return True
    except ValueError:
        pass
    return normalized in allowlist or f"{normalized}:{port}" in allowlist


def _allow_resolved(name: str | None, results: Any, allowlist: set[str]) -> None:
    """Allow the addresses an allowed name resolves to, on the same terms."""
    if name is None:
        return
    for *_, sockaddr in results:
        address = str(sockaddr[0]).lower()
        if name in allowlist:
            allowlist.add(address)
        elif f"{name}:{sockaddr[1]}" in allowlist:
            allowlist.add(f"{address}:{sockaddr[1]}")


def _record(api: str, host: Any, port: Any, log_path: Path) -> None:
    frames = traceback.extract_stack()[:-2]
    stack = [
        f"{frame.filename}:{frame.lineno} in {frame.name}"
        for frame in frames[-8:]
        if Path(frame.filename).resolve() != Path(__file__).resolve()
    ]
    entry = {
        "host": host.decode("ascii", errors="replace")
        if isinstance(host, bytes)
        else host,
        "port": port,
        "api": api,
        "stack": stack,
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry) + "\n")


def install() -> None:
    """Patch Python socket APIs using the process environment settings."""
    log_value = os.environ.get("GROUNDWORKERS_NETWORK_LOG")
    if not log_value:
        raise RuntimeError("GROUNDWORKERS_NETWORK_LOG is required")
    allowlist = {
        entry.strip().lower()
        for entry in os.environ.get("GROUNDWORKERS_NETWORK_ALLOW", "").split(",")
        if entry.strip()
    }
    log_path = Path(log_value)

    for name in ("connect", "connect_ex"):
        original = getattr(socket.socket, name)

        def connect(self, address, *, _original=original, _name=name):
            if (
                isinstance(address, tuple)
                and address
                and not _allowed(
                    address[0], address[1] if len(address) > 1 else None, allowlist
                )
            ):
                _record(f"socket.{_name}", address[0], address[1], log_path)
                if _name == "connect_ex":
                    return errno.ENETUNREACH
                raise OSError(errno.ENETUNREACH, "Network is unreachable")
            return _original(self, address)

        setattr(socket.socket, name, connect)

    original_lookup = socket.getaddrinfo

    def getaddrinfo(host, port, *args, **kwargs):
        if not _allowed(host, port, allowlist):
            _record("socket.getaddrinfo", host, port, log_path)
            raise OSError("Name or service not known")
        results = original_lookup(host, port, *args, **kwargs)
        _allow_resolved(_host_name(host), results, allowlist)
        return results

    socket.getaddrinfo = getaddrinfo
    original_create_connection = socket.create_connection

    def create_connection(address, *args, **kwargs):
        host, port = address[:2]
        if not _allowed(host, port, allowlist):
            _record("socket.create_connection", host, port, log_path)
            raise OSError("Network is unreachable")
        return original_create_connection(address, *args, **kwargs)

    socket.create_connection = create_connection
