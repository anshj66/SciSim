"""HTTP server for the interface, built on the standard library.

It listens on this computer only unless told otherwise. Requests must carry a known
``Host`` header, and requests that change something must carry a custom header that other
websites cannot send, so a page open in the same browser cannot drive the laboratory.
"""

from __future__ import annotations

import fnmatch
import gzip
import json
import mimetypes
import os
import re
import socket
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from .. import __version__
from ..core.accel import HAVE_NUMBA
from ..core.results import clean_json
from .jobs import JobManager, export
from .store import ExperimentStore
from .tools import LABS, all_tools
from .tools.numerics import data_home

STATIC = Path(__file__).parent / "static"
#: Reports shipped with the repository (absent when only the package is installed).
SHIPPED = Path(__file__).resolve().parents[2] / "reports"
ICON = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' fill='#23694c'/>"
    "<path d='M4 16C8 4 12 4 16 16s8 12 12 0' fill='none' stroke='white' stroke-width='3'/></svg>"
)
MAX_BODY = 1_000_000
WAIT = 0.35  # seconds a run request waits, so that short runs need no polling


def plotly_script() -> Path:
    import plotly

    return Path(plotly.__file__).parent / "package_data" / "plotly.min.js"


class HttpError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class Application:
    """Everything the interface can ask for, independent of HTTP details."""

    def __init__(self, home: Path | None = None, read_only=False):
        self.home = Path(home) if home else data_home()
        os.environ["SCISIM_HOME"] = str(self.home)
        self.jobs, self.store, self.read_only = JobManager(), ExperimentStore(self.home / "experiments"), read_only
        self._catalog = None

    def catalog(self) -> dict:
        if self._catalog is None:
            from ..ml.torch_backend import available

            tools = all_tools()
            self._catalog = clean_json(
                {
                    "version": __version__,
                    "numba": HAVE_NUMBA,
                    "torch": available(),
                    "read_only": self.read_only,
                    "solvers": {s["id"]: s for s in self._solvers()},
                    "labs": [
                        {"id": k, "title": t, "tools": [x.describe() for x in tools.values() if x.lab == k]}
                        for k, t in LABS
                    ],
                }
            )
        return self._catalog

    @staticmethod
    def _solvers():
        from ..solvers.ode import SOLVERS

        return [s.to_dict() for s in SOLVERS.values()]

    def dynamic_states(self, tool_id, params) -> list:
        """State variables of a model whose size depends on its parameters."""
        from ..catalog import get_system

        return [v.to_dict() for v in get_system(tool_id, **(params or {})).space]

    def reports(self) -> list[dict]:
        out = []
        for origin, folder in (("shipped", SHIPPED), ("user", self.home / "reports")):
            for page in sorted(folder.glob("*/report.html")) if folder.is_dir() else []:
                data = page.with_name("data.json")
                info = {}
                if data.is_file():
                    try:
                        info = json.loads(data.read_text(encoding="utf-8")).get("provenance", {})
                    except ValueError:
                        pass
                title = re.search(r"<title>(.*?)</title>", page.read_text(encoding="utf-8")[:3000])
                out.append(
                    {
                        "origin": origin,
                        "name": page.parent.name,
                        "title": title.group(1) if title else page.parent.name,
                        "url": f"/reports/{origin}/{page.parent.name}/report.html",
                        "mode": info.get("mode"),
                        "config": info.get("config_id"),
                        "run_time_s": info.get("run_time_s"),
                    }
                )
        return out

    def report_file(self, origin, rest) -> Path:
        folder = {"shipped": SHIPPED, "user": self.home / "reports"}.get(origin)
        return safe_join(folder, rest) if folder else None


def safe_join(base: Path, rest: str) -> Path | None:
    """Path below ``base``, or ``None`` if it would leave it or is not a file."""
    base = base.resolve()
    path = (base / rest).resolve()
    return path if path.is_relative_to(base) and path.is_file() else None


class Handler(BaseHTTPRequestHandler):
    app: Application
    allowed_hosts: tuple = ()
    server_version = f"SciSim/{__version__}"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass

    # -- plumbing ----------------------------------------------------------------------------
    def _send(self, status, body: bytes, media="application/json", *, cache=False, name=None):
        self.send_response(status)
        if (
            len(body) > 2048
            and "gzip" in self.headers.get("Accept-Encoding", "")
            and not media.startswith(("image/", "font/"))
        ):
            body = gzip.compress(body, 1)
            self.send_header("Content-Encoding", "gzip")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; script-src 'self' 'unsafe-eval' blob:; worker-src 'self' blob:; frame-ancestors 'self'",
        )
        if name:
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, value, status=200):
        self._send(status, json.dumps(value, allow_nan=False, separators=(",", ":")).encode())

    def _file(self, path: Path | None, *, cache=False):
        if path is None:
            raise HttpError(404, "not found")
        media = (
            {
                ".js": "text/javascript; charset=utf-8",
                ".css": "text/css; charset=utf-8",
                ".html": "text/html; charset=utf-8",
                ".woff2": "font/woff2",
                ".json": "application/json",
                ".md": "text/plain; charset=utf-8",
            }.get(path.suffix)
            or mimetypes.guess_type(path.name)[0]
            or "application/octet-stream"
        )
        self._send(200, path.read_bytes(), media, cache=cache)

    def _check_host(self):
        host = (self.headers.get("Host") or "").lower()
        name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
        if not any(name == p or ("*" in p and fnmatch.fnmatchcase(name, p)) for p in self.allowed_hosts):
            raise HttpError(403, f"host {name!r} is not allowed; start SciSim with --allow-host {name}")

    def _body(self) -> dict:
        if self.headers.get("X-SciSim") != "1":
            raise HttpError(403, "missing header")
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 <= size <= MAX_BODY:
            raise HttpError(413, "request too large")
        try:
            data = json.loads(self.rfile.read(size) or b"{}")
        except ValueError:
            raise HttpError(400, "the request is not valid JSON") from None
        if not isinstance(data, dict):
            raise HttpError(400, "the request must be a JSON object")
        return data

    def _dispatch(self, route):
        try:
            self._check_host()
            url = urlsplit(self.path)
            route(unquote(url.path), parse_qs(url.query))
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True  # the browser went away
        except Exception as exc:
            # a refused request may have an unread body, which must not be taken for the next request
            self.close_connection = True
            if isinstance(exc, HttpError):
                status, message = exc.status, str(exc)
            elif isinstance(exc, KeyError):
                status, message = 404, str(exc.args[0]) if exc.args else "not found"
            elif isinstance(exc, (ValueError, TypeError)):
                status, message = 400, str(exc)
            else:
                traceback.print_exc()
                status, message = 500, f"internal error ({type(exc).__name__})"
            self._json({"error": message}, status)
            self._take_rest()

    def _take_rest(self):
        """Read what is left of a refused request before the connection closes.

        Closing with unread data resets the connection, which can destroy the answer before the
        browser has read it. This happens mostly on Windows.
        """
        deadline = time.monotonic() + 2
        try:
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_WR)
            self.connection.settimeout(1)
            while time.monotonic() < deadline and self.rfile.read1(1 << 16):
                pass
        except OSError:
            pass  # the browser has closed its side already

    # -- routes --------------------------------------------------------------------------------
    def do_GET(self):
        self._dispatch(self._get)

    do_HEAD = do_GET

    def do_POST(self):
        self._dispatch(self._post)

    def do_DELETE(self):
        self._dispatch(self._delete)

    def _get(self, path, query):
        app = self.app
        if path == "/":
            return self._file(STATIC / "index.html")
        if path.startswith("/static/"):
            return self._file(safe_join(STATIC, path[8:]), cache=path.startswith("/static/vendor/"))
        if path == "/vendor/plotly.min.js":
            return self._file(plotly_script(), cache=True)
        if path == "/favicon.ico":  # asked for when a report is opened on its own
            return self._send(200, ICON.encode(), "image/svg+xml", cache=True)
        if path == "/api/catalog":
            return self._json(app.catalog())
        if path == "/api/health":
            return self._json({"ok": True, "version": __version__})
        if path == "/api/experiments":
            return self._json(app.store.list())
        if path == "/api/reports":
            return self._json(app.reports())
        parts = path.strip("/").split("/")
        if parts[:2] == ["api", "jobs"] and len(parts) == 3:
            return self._json(app.jobs.get(parts[2]).status())
        if parts[:2] == ["api", "jobs"] and len(parts) == 4 and parts[3] == "export":
            body, media, name = export(app.jobs.get(parts[2]), (query.get("format") or ["csv"])[0])
            return self._send(200, body, media, name=name)
        if parts[:2] == ["api", "experiments"] and len(parts) == 3:
            return self._json(app.store.get(parts[2]))
        if parts[0] == "reports" and len(parts) >= 4:
            return self._file(app.report_file(parts[1], "/".join(parts[2:])))
        raise HttpError(404, "not found")

    def _post(self, path, query):
        app, data = self.app, self._body()
        parts = path.strip("/").split("/")
        if path == "/api/run":
            tool = all_tools().get(data.get("tool"))
            if tool is None:
                raise HttpError(404, "no such tool")
            if app.read_only and tool.lab == "research":
                raise HttpError(403, "studies are switched off on this server; the finished reports are available")
            job = app.jobs.submit(tool, {k: data.get(k) for k in ("params", "state", "solver", "analysis", "options")})
            job.done.wait(WAIT)
            return self._json(job.status())
        if parts[:2] == ["api", "jobs"] and len(parts) == 4 and parts[3] == "cancel":
            app.jobs.get(parts[2]).cancel()
            return self._json({"ok": True})
        if path == "/api/states":
            return self._json(app.dynamic_states(str(data.get("tool")), data.get("params")))
        if path == "/api/experiments":
            if app.read_only:
                raise HttpError(403, "saving is switched off on this server")
            tool = all_tools().get(data.get("tool"))
            if tool is None:
                raise HttpError(404, "no such tool")
            return self._json(
                app.store.save(
                    data.get("name", ""),
                    tool,
                    data.get("request") or {},
                    data.get("summary") or {},
                    data.get("note", ""),
                ),
                201,
            )
        raise HttpError(404, "not found")

    def _delete(self, path, query):
        self._body()
        parts = path.strip("/").split("/")
        if parts[:2] == ["api", "experiments"] and len(parts) == 3 and not self.app.read_only:
            self.app.store.delete(parts[2])
            return self._json({"ok": True})
        raise HttpError(404, "not found")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows this option would let a second copy take over a port that is in use.
    allow_reuse_address = os.name != "nt"


def make_server(host="127.0.0.1", port=8765, *, home=None, allow_hosts=(), read_only=False) -> ThreadingHTTPServer:
    """Create the server without starting it. Port 0 picks a free port."""
    extra = tuple(
        h.strip().lower() for h in (*allow_hosts, *os.environ.get("SCISIM_ALLOW_HOSTS", "").split(",")) if h.strip()
    )
    local = ("localhost", "127.0.0.1", "[::1]")
    named = (host.lower(),) if host not in ("0.0.0.0", "::", "") else ()
    handler = type(
        "BoundHandler", (Handler,), {"app": Application(home, read_only), "allowed_hosts": local + named + extra}
    )
    return Server((host, port), handler)


def serve(host="127.0.0.1", port=8765, *, open_browser=True, home=None, allow_hosts=(), read_only=False) -> None:
    """Start the interface and block until interrupted."""
    try:
        server = make_server(host, port, home=home, allow_hosts=allow_hosts, read_only=read_only)
    except OSError:
        print(f"Port {port} is in use; choosing a free one.")
        server = make_server(host, 0, home=home, allow_hosts=allow_hosts, read_only=read_only)
    address = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{server.server_address[1]}/"
    print(f"SciSim {__version__} is running at {address}")
    print(f"Saved experiments go to {server.RequestHandlerClass.app.home}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.6, webbrowser.open, args=(address,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.RequestHandlerClass.app.jobs.shutdown()
        server.server_close()
