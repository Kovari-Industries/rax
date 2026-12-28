"""Evo socket protocol and allowlisted read-only queries."""
import json
import socket
import uuid
from typing import Protocol

from .contract import BY_NAME, validate_value
from .options import EvoOptions

MAX_RESPONSE = 40 * 1024 * 1024


class EvoRefused(ValueError):
    """A validated server response confirms that the request was refused."""


class MotionSession(Protocol):
    """The only lease operations used by the mapping and elevator runtimes."""
    def rpc(self, method: str, params: dict, *, timeout: float) -> dict: ...
    def withdraw(self, reason: str | None = None) -> None: ...


def send_request(options, method, params, *, owner=None, timeout=None, request_id=None):
    request_id = request_id or uuid.uuid4().hex
    request = {
        "version": 1,
        "id": request_id,
        "session_id": owner,
        "method": method,
        "params": params,
    }
    encoded = (json.dumps(request, allow_nan=False) + "\n").encode()
    if len(encoded) > 64 * 1024:
        raise ValueError("Evo request too large")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout or options["socket_timeout_s"])
        connection.connect(options["control_socket"])
        connection.sendall(encoded)
        with connection.makefile("rb") as reader:
            line = reader.readline(MAX_RESPONSE + 1)
    if len(line) > MAX_RESPONSE or not line.endswith(b"\n"):
        raise ConnectionError("Evo response is incomplete or too large")
    value = json.loads(
        line,
        parse_constant=lambda _: (_ for _ in ()).throw(
            ValueError("nonfinite response")
        ),
    )
    if (
        not isinstance(value, dict)
        or value.get("version") != 1
        or not isinstance(value.get("version"), int)
        or isinstance(value.get("version"), bool)
        or value.get("id") != request_id
        or not isinstance(value.get("ok"), bool)
    ):
        raise ValueError("invalid Evo response identity or version")
    expected = {"version", "id", "ok", "result" if value["ok"] else "error"}
    if set(value) != expected:
        raise ValueError("invalid Evo response fields")
    if not value["ok"]:
        error = value.get("error")
        if (
            not isinstance(error, dict)
            or not isinstance(error.get("code"), str)
            or not isinstance(error.get("message"), str)
            or "result" in value
        ):
            raise ValueError("invalid Evo error response")
        raise EvoRefused("Evo refused operation: " + json.dumps(value.get("error")))
    if not isinstance(value.get("result"), dict):
        raise ValueError("invalid Evo result")
    return value["result"]


def read_query(rpc, method, params):
    if method == "mapping_state":
        validate_value(params, BY_NAME["rax_map_state"]["inputSchema"])
        return rpc("mapping", {"operation": "state", "params": params})
    if (method not in ('status', 'capabilities', 'observe', 'pixel_to_position', 'camera_ray')
            or 'evo_' + method not in BY_NAME):
        raise ValueError('Unsupported read-only operation')
    if "include_images" in params:
        raise ValueError("include_images applies only to MCP observations")
    validate_value(params, BY_NAME['evo_' + method]['inputSchema'])
    return rpc(method, params)


class EvoReader:
    """Operator read-only queries. Queries never acquire or carry a lease."""
    def __init__(self, options):
        self.options = EvoOptions(options).values

    def read(self, method, **params):
        return read_query(self._query, method, params)

    def _query(self, method, params):
        return send_request(self.options, method, params)
