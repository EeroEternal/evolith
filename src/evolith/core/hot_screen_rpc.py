"""Engine-agnostic JSON-line RPC client for resident Inner-Screen Daemons (`P0-1`).

Lives in `evolith.core` so both `evolith.workbench` (server) and `evolith.xengine`
(outer RSI loop) share a single typed client protocol without creating a package
import cycle (`[Evolith-Arch-01]`).
"""

from __future__ import annotations

import json
import socket
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class HotScreenClientProtocol(Protocol):
    def call(self, method: str, **params: Any) -> dict[str, Any]: ...


def parse_rpc_endpoint(endpoint: str) -> tuple[str, int]:
    """Parse `host:port` into `(host, port)` with port range validation."""
    clean = endpoint.strip()
    if ":" not in clean:
        raise ValueError(
            f"[Evolith-RPC-01] Malformed RPC endpoint `{endpoint}` | "
            "expected `host:port` format | Fix: pass e.g. `127.0.0.1:18765`."
        )
    host_part, port_str = clean.rsplit(":", 1)
    host = host_part.strip() or "127.0.0.1"
    try:
        port = int(port_str.strip())
    except ValueError as exc:
        raise ValueError(
            f"[Evolith-RPC-01] Invalid port in RPC endpoint `{endpoint}`"
        ) from exc
    if not (1 <= port <= 65535):
        raise ValueError(
            f"[Evolith-RPC-01] Port {port} out of valid TCP range 1..65535"
        )
    return host, port


class HotScreenRpcClient:
    """Lightweight JSON-line TCP client for `WorkbenchGpuDaemon`."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 18765,
        timeout_sec: float = 120.0,
    ) -> None:
        self.host = host
        self.port = port
        self.timeout_sec = timeout_sec

    @classmethod
    def from_endpoint(cls, endpoint: str, *, timeout_sec: float = 120.0) -> HotScreenRpcClient:
        host, port = parse_rpc_endpoint(endpoint)
        return cls(host=host, port=port, timeout_sec=timeout_sec)

    def call(self, method: str, **params: Any) -> dict[str, Any]:
        payload = json.dumps({"method": method, "params": params}) + "\n"
        with socket.create_connection((self.host, self.port), timeout=self.timeout_sec) as sock:
            sock.sendall(payload.encode("utf-8"))
            buf = bytearray()
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                buf.extend(chunk)
                if b"\n" in chunk:
                    break
        if not buf:
            raise RuntimeError(f"Empty RPC response for `{method}`")
        return json.loads(buf.decode("utf-8").splitlines()[0])
