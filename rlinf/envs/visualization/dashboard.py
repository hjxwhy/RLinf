# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Serve the operator dashboard on the environment node's loopback interface."""

from __future__ import annotations

import json
import queue
import threading
from collections import deque
from collections.abc import Callable
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import time_ns
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from .telemetry import Telemetry

_WEB = Path(__file__).with_name("web")
_ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/app.css": ("app.css", "text/css"),
}
_COMMANDS = {
    "ready": ("start", "exit"),
    "running": ("pause", "stop", "exit"),
    "paused": ("start", "stop", "exit"),
    "completed": ("exit",),
}


class Dashboard:
    """Own one loopback server, its telemetry and a queue consumed by the environment."""

    def __init__(
        self, port: int = 8765, *, export: Callable[[str], bytes] | None = None
    ) -> None:
        self._lock = threading.Lock()
        self._events = deque(maxlen=80)
        self._commands: queue.Queue[str] = queue.Queue()
        self._status = {
            "phase": "starting",
            "steps": 0,
            "inferences": 0,
            "run_id": str(time_ns()),
            "exports": export is not None,
        }
        self._export = export
        self.telemetry = Telemetry()
        self._server = ThreadingHTTPServer(("127.0.0.1", port), self._handler())
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            args=(0.05,),
            daemon=True,
            name="RLinfDashboard",
        )
        try:
            self._thread.start()
        except BaseException:
            self._server.server_close()
            raise

    def update(self, **values: Any) -> None:
        """Publish episode metadata or progress and retain recent messages."""
        with self._lock:
            if values.get("message") and values["message"] != self._status.get(
                "message"
            ):
                self._events.append(
                    {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "message": values["message"],
                    }
                )
            self._status.update(values)

    def status(self) -> dict[str, Any]:
        """Return a snapshot of the controls, progress and events."""
        with self._lock:
            commands = _COMMANDS.get(self._status["phase"], ())
            return {
                **self._status,
                "events": list(self._events),
                "commands": commands,
                "controls_enabled": "stop" in commands or "start" in commands,
                "exit_enabled": "exit" in commands,
            }

    def next_command(self, timeout: float = 0) -> str | None:
        """Read one operator request, waiting at most timeout seconds."""
        try:
            return self._commands.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self) -> None:
        """Stop accepting HTTP requests and release the port and image encoder."""
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
        self.telemetry.close()

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        ui = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                parsed = urlsplit(self.path)
                path = parsed.path
                if path in _ASSETS:
                    filename, mime = _ASSETS[path]
                    self._send(
                        200, (_WEB / filename).read_bytes(), mime + "; charset=utf-8"
                    )
                elif path == "/api/status":
                    self._json(200, ui.status())
                elif path == "/api/telemetry":
                    try:
                        after = int(parse_qs(parsed.query).get("after", ["0"])[0])
                    except ValueError:
                        self._json(400, {"error": "Invalid frame cursor"})
                        return
                    self._json(200, ui.telemetry.since(after))
                elif path.startswith("/api/image/"):
                    jpeg = ui.telemetry.image(unquote(path.removeprefix("/api/image/")))
                    if jpeg is None:
                        self._json(404, {"error": "尚无图像"})
                    else:
                        self._send(200, jpeg, "image/jpeg")
                elif path in ("/api/export/actions.npy", "/api/export/trace.npz"):
                    name = path.split("/")[-1]
                    if ui._export is None:
                        self._json(409, {"error": "当前环境未启用轨迹记录"})
                        return
                    try:
                        body = ui._export(name)
                    except ValueError as exc:
                        self._json(409, {"error": str(exc)})
                        return
                    self._send(200, body, "application/octet-stream", name)
                else:
                    self.send_error(404)

            def do_POST(self) -> None:
                if self.path != "/api/command":
                    self.send_error(404)
                    return
                if (
                    self.headers.get_content_type() != "application/json"
                    or self.headers.get("Origin", ui.url) != ui.url
                ):
                    self.send_error(403)
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 1024:
                        raise ValueError
                    data = json.loads(self.rfile.read(length))
                    if not isinstance(data, dict) or not isinstance(
                        data.get("command"), str
                    ):
                        raise ValueError
                except ValueError:
                    self._json(400, {"error": "Invalid command payload"})
                    return
                if data["command"] not in ui.status()["commands"]:
                    self._json(409, {"error": "当前状态不支持该操作"})
                    return
                ui._commands.put(data["command"])
                self._json(202, {"message": "操作已提交"})

            def _json(self, code: int, data: dict[str, Any]) -> None:
                self._send(
                    code,
                    json.dumps(data, ensure_ascii=False, allow_nan=False).encode(),
                    "application/json; charset=utf-8",
                )

            def _send(
                self, code: int, body: bytes, mime: str, filename: str | None = None
            ) -> None:
                self.send_response(code)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                if filename:
                    self.send_header(
                        "Content-Disposition", f'attachment; filename="{filename}"'
                    )
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, format: str, *args: Any) -> None:
                """Skip per-frame access logs."""

        return Handler
