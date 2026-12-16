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

"""Operator-controlled episode playback for cooperative Gym environments."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import gymnasium as gym

from rlinf.utils.logging import get_logger

from .dashboard import Dashboard


class DashboardWrapper(gym.Wrapper):
    """Gate reset and step on local operator commands.

    Preview binds the telemetry producer after reset, before rollout receives
    the first observation. Pause releases active control. Setting stopped
    interrupts waits and suppresses pending actions until the next reset.
    """

    def __init__(
        self,
        env: gym.Env,
        *,
        port: int,
        stopped: threading.Event,
        preview: Callable[[Dashboard], None],
        pause: Callable[[], None],
        export: Callable[[str], bytes] | None = None,
    ) -> None:
        super().__init__(env)
        self._port = port
        self._stopped = stopped
        self._preview = preview
        self._pause = pause
        self._export = export
        self.dashboard: Dashboard | None = None

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        """Preview the reset observation and block until start or cancellation."""
        self._close_dashboard()
        self._stopped.clear()
        try:
            self._last_obs, info = self.env.reset(**kwargs)
            self.dashboard = Dashboard(self._port, export=self._export)
            self._preview(self.dashboard)
            self.dashboard.update(
                phase="ready", phase_label="等待开始", message="点击开始执行评测"
            )
            get_logger().info("RLinf dashboard %s", self.dashboard.url)
            self._process_commands("ready")
            if self._stopped.is_set():
                info = {**info, "operator_truncated": True}
            else:
                self._last_obs = self._refresh_inputs()
            return self._last_obs, info
        except BaseException:
            self.close()
            raise

    def _refresh_inputs(self) -> Any:
        """Return the observation for the first prediction after Start."""
        return self._last_obs

    def _process_commands(self, phase: str) -> None:
        """Wait while idle and check once between actions while running."""
        while not self._stopped.is_set():
            command = self.dashboard.next_command(
                timeout=0 if phase == "running" else 0.05
            )
            if phase == "completed" and command != "exit":
                continue
            if command is not None:
                phase = self._handle_command(command, phase)
            if phase == "running":
                return

    def _handle_command(self, command: str, phase: str) -> str:
        """Apply one command and return the playback phase."""
        if command == "start":
            self.dashboard.update(
                phase="running", phase_label="正在执行", message="正在执行评测"
            )
            return "running"
        if command == "pause":
            self._pause()
            self.dashboard.update(
                phase="paused", phase_label="已暂停", message="已暂停"
            )
            return "paused"
        if command in ("stop", "exit"):
            self._stopped.set()
            if phase == "running":
                self._pause()
        return phase

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Handle controls between actions and retain completed traces until exit."""
        ui = self.dashboard
        if ui is None:
            raise gym.error.ResetNeeded("Reset the dashboard before stepping.")
        try:
            self._process_commands("running")
            if self._stopped.is_set():
                return self._last_obs, 0.0, False, True, {"operator_truncated": True}
            result = self._step_episode(action)
            self._last_obs = result[0]
            if (result[2] or result[3]) and not self._stopped.is_set():
                ui.update(
                    phase="completed",
                    phase_label="执行完成",
                    message="评测已完成，点击退出结束。",
                )
                self._process_commands("completed")
            return result
        except BaseException:
            self.close()
            raise

    def _step_episode(
        self, action: Any
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Process a policy action after any pending operator commands."""
        return self.env.step(action)

    def _close_dashboard(self) -> None:
        if self.dashboard is not None:
            self.dashboard.close()
            self.dashboard = None

    def close(self) -> None:
        """Wake blocked controls and close the environment and HTTP server."""
        self._stopped.set()
        try:
            self.env.close()
        finally:
            self._close_dashboard()
