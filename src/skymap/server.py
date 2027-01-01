"""Local HTTP server: static front end plus the JSON endpoints under ``/api/``.

Standard library only.  Run with ``skymap`` or ``python -m skymap``.
"""

from __future__ import annotations

import argparse
import errno
import json
import re
import socket
import socketserver
import sys
import threading
import traceback
import webbrowser
from collections.abc import Sequence
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from skymap import __version__
from skymap.frames import Frame, compute_frame, parse_time
from skymap.sunlight import Night, compute_night, sun_enu

__all__ = [
    "SkymapHandler",
    "SkymapServer",
    "frame_from_query",
    "main",
    "make_server",
    "night_from_query",
    "resolve_static",
    "route",
    "server_url",
]

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
STATIC_DIR = (Path(__file__).parent / "static").resolve()

CONTENT_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".ico": "image/x-icon",
}
_JSON = "application/json; charset=utf-8"
_TEXT = "text/plain; charset=utf-8"

# A '+' in a UTC offset arrives as ' ' after form-style query decoding
# ('...T17:07:00+02:00' -> '...T17:07:00 02:00'); restore it.
_SPACE_OFFSET_RE = re.compile(
    r"(\d{2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?) (\d{2}(?::?\d{2})?)$"
)

type Response = tuple[HTTPStatus, str, bytes]


# --------------------------------------------------------------------------- #
# request -> response (pure functions)


def frame_from_query(query: str) -> Frame:
    """Build a :class:`Frame` from an ``/api/frame`` query string.

    Parameters: ``time`` (ISO 8601 or ``now``; defaults to ``now``), ``lat``
    and ``lon`` (degrees, required), ``dut1`` (seconds, default 0).

    Raises:
        ValueError: with a client-facing message for missing/invalid input.
    """
    params = parse_qs(query, keep_blank_values=True, max_num_fields=32)
    time_utc, lat, lon = _time_and_place(params)
    dut1 = _float_param(params, "dut1", default=0.0)
    return compute_frame(time_utc, lat, lon, dut1_s=dut1)


def night_from_query(query: str) -> Night:
    """Build a :class:`Night` from an ``/api/night`` query string.

    Parameters: ``time``, ``lat`` and ``lon`` as for ``/api/frame``, ``min_el``
    (degrees, default 10) and ``alt`` (km, an extra altitude to track).

    Raises:
        ValueError: with a client-facing message for missing/invalid input.
    """
    params = parse_qs(query, keep_blank_values=True, max_num_fields=32)
    time_utc, lat, lon = _time_and_place(params)
    min_el = _float_param(params, "min_el", default=10.0)
    extra = _float_param(params, "alt", default=0.0) if _param(params, "alt") else None
    return compute_night(time_utc, lat, lon, min_el, extra_altitude_km=extra)


def _time_and_place(params: dict[str, list[str]]) -> tuple[datetime, float, float]:
    time_text = _param(params, "time") or "now"
    time_utc = parse_time(_SPACE_OFFSET_RE.sub(r"\1+\2", time_text))
    return time_utc, _float_param(params, "lat"), _float_param(params, "lon")


def _param(params: dict[str, list[str]], name: str) -> str:
    values = params.get(name, [])
    if len(values) > 1:
        raise ValueError(f"parameter '{name}' given more than once")
    return values[0].strip() if values else ""


def _float_param(
    params: dict[str, list[str]], name: str, *, default: float | None = None
) -> float:
    """Numeric parameter; required unless a default is given."""
    text = _param(params, name)
    if not text:
        if default is None:
            raise ValueError(f"missing required parameter '{name}'")
        return default
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"parameter '{name}' must be a number, got {text!r}") from None


def _json_response(status: HTTPStatus, payload: dict[str, Any]) -> Response:
    body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    return status, _JSON, body


def _frame_payload(query: str) -> dict[str, Any]:
    frame = frame_from_query(query)
    return {**frame.to_dict(), "sun_enu": sun_enu(frame).tolist()}


def _night_payload(query: str) -> dict[str, Any]:
    return night_from_query(query).to_dict()


API = {"/api/frame": _frame_payload, "/api/night": _night_payload}


def _api_response(path: str, query: str) -> Response:
    endpoint = API.get(path)
    if endpoint is None:
        return _json_response(
            HTTPStatus.NOT_FOUND, {"error": f"unknown endpoint {path}"}
        )
    try:
        return _json_response(HTTPStatus.OK, endpoint(query))
    except ValueError as exc:
        return _json_response(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def resolve_static(url_path: str, root: Path = STATIC_DIR) -> Path | None:
    """Map a URL path to a file inside ``root``, or ``None`` if not servable.

    Symlinks are resolved first, so nothing outside ``root`` is ever served.
    """
    rel = unquote(url_path).lstrip("/")
    if "\x00" in rel:
        return None
    try:
        target = (root / rel).resolve()
        if target.is_dir():
            target = target / "index.html"
        if target.is_relative_to(root) and target.is_file():
            return target
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def _static_response(url_path: str) -> Response:
    path = resolve_static(url_path)
    if path is not None:
        try:
            body = path.read_bytes()
        except OSError:
            pass
        else:
            ctype = CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")
            return HTTPStatus.OK, ctype, body
    return HTTPStatus.NOT_FOUND, _TEXT, b"404 Not Found\n"


def route(target: str) -> Response:
    """Return ``(status, content_type, body)`` for a GET request target."""
    url = urlsplit(target)
    if url.path == "/api" or url.path.startswith("/api/"):
        return _api_response(url.path, url.query)
    return _static_response(url.path)


# --------------------------------------------------------------------------- #
# HTTP plumbing


class SkymapHandler(BaseHTTPRequestHandler):
    """Serves ``static/`` and ``/api/``; every response is ``no-store``."""

    server_version = f"skymap/{__version__}"
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
        self._respond(head_only=False)

    def do_HEAD(self) -> None:  # noqa: N802
        self._respond(head_only=True)

    def _method_not_allowed(self) -> None:
        self.close_connection = True  # any request body is left unread
        status, ctype, body = _json_response(
            HTTPStatus.METHOD_NOT_ALLOWED,
            {"error": f"method {self.command} not allowed"},
        )
        self._send(status, ctype, body, head_only=False, extra={"Allow": "GET, HEAD"})

    do_POST = do_PUT = do_PATCH = do_DELETE = _method_not_allowed

    def _respond(self, *, head_only: bool) -> None:
        try:
            status, ctype, body = route(self.path)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            status, ctype, body = _json_response(
                HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal server error"}
            )
        self._send(status, ctype, body, head_only=head_only)

    def _send(
        self,
        status: HTTPStatus,
        content_type: str,
        body: bytes,
        *,
        head_only: bool,
        extra: dict[str, str] | None = None,
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()
            if not head_only:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def end_headers(self) -> None:
        # Also covers responses generated by the stdlib (e.g. malformed requests).
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if getattr(self.server, "verbose", False):
            super().log_message(format, *args)


class SkymapServer(ThreadingHTTPServer):
    """Threaded HTTP server; ``verbose`` toggles per-request logging."""

    daemon_threads = True
    request_queue_size = 128  # the default of 5 drops connections in a burst

    def __init__(self, address: tuple[str, int], *, verbose: bool = False) -> None:
        self.verbose = verbose
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(address, SkymapHandler)

    def server_bind(self) -> None:
        # HTTPServer.server_bind calls socket.getfqdn(), which can stall on
        # reverse DNS; the name is unused here.
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name, self.server_port = str(host), int(port)


def make_server(
    host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, *, verbose: bool = False
) -> ThreadingHTTPServer:
    """Create and bind (but do not start) the server; ``port=0`` picks a free port."""
    return SkymapServer((host, port), verbose=verbose)


def server_url(server: ThreadingHTTPServer) -> str:
    """Browser URL for a bound server (wildcard addresses map to loopback)."""
    host, port = server.server_address[:2]
    host = str(host)
    host = {"0.0.0.0": "127.0.0.1", "": "127.0.0.1", "::": "::1"}.get(host, host)
    if ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{port}/"


def _port(text: str) -> int:
    port = int(text)
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"port must be in 0..65535, got {port}")
    return port


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: serve the app until Ctrl-C."""
    parser = argparse.ArgumentParser(
        prog="skymap", description="Serve the interactive ICRF RA/Dec sky map."
    )
    parser.add_argument(
        "--host", default=DEFAULT_HOST, help=f"bind address (default {DEFAULT_HOST})"
    )
    parser.add_argument(
        "--port",
        type=_port,
        default=DEFAULT_PORT,
        help=f"port (default {DEFAULT_PORT}; 0 = any free port)",
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="do not open a web browser"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="log every request to stderr"
    )
    args = parser.parse_args(argv)

    try:
        server = make_server(args.host, args.port, verbose=args.verbose)
    except OSError as exc:
        if args.port == 0 or exc.errno not in (errno.EADDRINUSE, errno.EACCES):
            print(
                f"skymap: cannot listen on {args.host}:{args.port}: {exc}",
                file=sys.stderr,
            )
            return 1
        print(
            f"skymap: port {args.port} unavailable ({exc.strerror}); "
            "using a free port instead.",
            file=sys.stderr,
        )
        try:
            server = make_server(args.host, 0, verbose=args.verbose)
        except OSError as exc2:
            print(f"skymap: cannot listen on {args.host}: {exc2}", file=sys.stderr)
            return 1

    url = server_url(server)
    print(f"skymap {__version__} serving at {url}  (Ctrl-C to stop)", flush=True)
    if not args.no_browser:
        opener = threading.Timer(0.3, webbrowser.open, args=(url,))
        opener.daemon = True
        opener.start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nskymap: shutting down.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
