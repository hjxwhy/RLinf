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

from .execution import ExecutionPermit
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
    "initializing": ("pause", "exit"),
    "returning": ("pause", "exit"),
    "settling": ("exit",),
    "completed": ("exit",),
}

_EXECUTION_LABELS = {
    "holding": (
        "真机保持初始姿态",
        "正在保持初始姿态",
        "持续发送初始姿态，模型动作尚未下发。",
    ),
    "handoff": (
        "真机保持初始姿态",
        "保持姿态 · 等待新预测",
        "已确认模型接管，等待新预测。",
    ),
    "pending": (
        "真机控制已授权",
        "已确认 · 等待新预测",
        "正在切换到新观测，准备下发。",
    ),
    "active": ("真机控制已授权", "正在下发", "模型动作正在发送给机器人。"),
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
        self.execution: ExecutionPermit | None = None
        self.on_outcome: Callable[[str, bool], None] | None = None
        self._interrupt = False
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
            if "phase" in values:
                self._interrupt = False
                if self.execution and values["phase"] != "running":
                    self.execution.revoke(
                        keep_hold=values["phase"] in ("settling", "ready", "paused")
                    )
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

    def _controls(self) -> dict[str, Any]:
        """Use the same permissions for the displayed controls and incoming commands."""
        state = self._status
        phase = state["phase"]
        mode = self.execution.mode if self.execution else None
        commands = _COMMANDS.get(phase, ())
        if self._interrupt:
            commands = tuple(c for c in commands if c != "start")
        idle = not self._interrupt and phase in ("ready", "paused")
        running = not self._interrupt and phase == "running"
        preview = mode in ("preview", "holding")
        revision = state.get("instruction_revision")
        fresh = state["inferences"] > 0 and state.get("preview_revision") == revision
        return {
            "commands": commands,
            "execution": mode,
            "can_edit_instruction": revision is not None
            and (idle or running)
            and (preview or mode is None),
            "can_initialize": idle
            and mode == "preview"
            and bool(state.get("hold_after_initialization")),
            "can_enable": running and preview and fresh,
            "can_return": running
            and mode == "active"
            and bool(state.get("return_on_stop")),
        }

    def status(self) -> dict[str, Any]:
        """Return a snapshot of the controls, progress and events."""
        with self._lock:
            status = {**self._status, **self._controls(), "events": list(self._events)}
        commands = status["commands"]
        status.update(
            controls_enabled="stop" in commands or "start" in commands,
            exit_enabled="exit" in commands,
        )
        mode, phase = status["execution"], status["phase"]
        if phase in ("initializing", "returning"):
            label = "回位" if phase == "returning" else "初始化"
            status.update(
                prediction_only=False,
                mode_label="双臂回位" if phase == "returning" else "真机姿态初始化",
                phase_label="正在停止" if mode == "preview" else "正在" + label,
                message=status["pose_message"],
            )
        elif mode in _EXECUTION_LABELS:
            title, label, message = _EXECUTION_LABELS[mode]
            if mode == "holding" and phase == "running":
                label = "保持姿态 · 推理预览"
            status.update(
                prediction_only=False,
                mode_label=title,
                phase_label=label,
                message=message,
            )
        return status

    def instruction(self) -> tuple[int, str]:
        """Read the operator's latest instruction and its revision together."""
        with self._lock:
            return self._status["instruction_revision"], self._status["instruction"]

    def _submit(self, path: str, data: dict[str, Any]) -> dict[str, str] | None:
        command = data["command"]
        # CLI playback commands can omit the run ID. Browser actions belong to one run.
        local_command = path == "/api/command" and "run_id" not in data
        if not local_command and data.get("run_id") != self._status["run_id"]:
            return None
        # Probing rollout must not block the operator from stopping the robot.
        if path == "/api/execution" and command == "heartbeat":
            return (
                self.execution.heartbeat(data.get("key", ""))
                if self.execution
                else None
            )

        with self._lock:
            if path == "/api/outcome":
                episode = self._status.get("pending_episode")
                if (
                    not episode
                    or data.get("episode") != episode
                    or command not in ("success", "failure")
                    or self.on_outcome is None
                ):
                    return None
                self.on_outcome(episode, command == "success")
                self._status["pending_episode"] = None
                return {"message": "已提交任务结果"}
            controls = self._controls()
            if path == "/api/command":
                if command not in controls["commands"]:
                    return None
                if self.execution:
                    self.execution.revoke(keep_hold=command in ("start", "stop"))
                    if command == "pause" and self._status["phase"] in (
                        "initializing",
                        "returning",
                    ):
                        return {"message": "已中止"}
                    self._interrupt = True
                self._commands.put(command)
                return {"message": "操作已提交"}

            if path == "/api/instruction":
                text = data.get("instruction")
                if (
                    command != "apply"
                    or not controls["can_edit_instruction"]
                    or data.get("revision") != self._status["instruction_revision"]
                    or not isinstance(text, str)
                    or not 0 < len(text.strip()) <= 512
                ):
                    return None
                if self.execution:
                    self.execution.revoke(keep_hold=True)
                self._status["instruction"] = text.strip()
                self._status["instruction_revision"] += 1
                return {"instruction": self._status["instruction"]}

            return self._submit_execution(data, controls)

    def _submit_execution(
        self, data: dict[str, Any], controls: dict[str, Any]
    ) -> dict[str, str] | None:
        if self.execution is None:
            return None
        command = data["command"]
        key = data.get("key", "")
        if command == "disable":
            self.execution.revoke()
            return {}
        if command in ("prepare", "confirm"):
            if not controls["can_enable"]:
                return None
            if command == "prepare" and data.get("revision") != self._status.get(
                "instruction_revision"
            ):
                return None
            return self.execution.request(command, key)

        if command in ("prepare_pose", "confirm_pose"):
            if (
                not controls["can_initialize"]
                or data.get("hold_after_initialization") is not True
            ):
                return None
            phase, message, action = "initializing", "连接控制器", "initialize"
        elif command in ("return_pose", "stop_and_return") and controls["can_return"]:
            phase, message, action = "returning", "正在准备回位", command
        else:
            return None
        result = self.execution.request(command, key)
        if result and "token" in result:
            self._status.update(
                phase=phase, pose_message=message, preview_revision=None
            )
            self._commands.put(action)
        return result

    def next_command(self, timeout: float = 0) -> str | None:
        """Read one operator request, waiting at most timeout seconds."""
        try:
            return self._commands.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self) -> None:
        """Stop accepting HTTP requests and release the port and image encoder."""
        with self._lock:
            self._interrupt = True
            if self.execution:
                self.execution.revoke()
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
                if self.path not in (
                    "/api/command",
                    "/api/execution",
                    "/api/instruction",
                    "/api/outcome",
                ):
                    self.send_error(404)
                    return
                origin = self.headers.get("Origin")
                local = origin == ui.url and self.headers.get(
                    "Host"
                ) == ui.url.removeprefix("http://")
                if self.path == "/api/command":
                    local = origin in (None, ui.url)
                if self.headers.get_content_type() != "application/json" or not local:
                    self.send_error(403)
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    limit = 8192 if self.path == "/api/instruction" else 1024
                    if not 0 < length <= limit:
                        raise ValueError
                    data = json.loads(self.rfile.read(length))
                    if not isinstance(data, dict) or not isinstance(
                        data.get("command"), str
                    ):
                        raise ValueError
                    if isinstance(data.get("instruction"), str):
                        data["instruction"].encode("utf-8")
                except ValueError:
                    self._json(400, {"error": "Invalid command payload"})
                    return
                response = ui._submit(self.path, data)
                if response is None:
                    self._json(409, {"error": "当前状态不支持该操作"})
                    return
                self._json(202, response)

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
                self.send_header("X-Frame-Options", "DENY")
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
