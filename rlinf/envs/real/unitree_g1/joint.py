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

"""Synchronous, per-frame G1 joint control for RLinf evaluation."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np

from rlinf.envs.real.utils.config import get_hardware_config
from rlinf.robotics import G1Robot, G1RobotConfig, RobotInfo
from rlinf.robotics.parts.arms.unitree_g1 import (
    CAMERAS,
    IMAGE_SHAPE,
    STATE_FIELDS,
    G1Connection,
    open_g1_feedback,
)
from rlinf.scheduler import WorkerInfo
from rlinf.utils.logging import get_logger

from .action_codec import decode_action, hold_action

if TYPE_CHECKING:
    from rlinf.envs.visualization import Dashboard
    from rlinf.envs.visualization.execution import ExecutionPermit

Observation = dict[str, dict[str, np.ndarray]]
CONTROL_HZ = 30


@dataclass
class G1JointEnvConfig:
    """Select 14-D fixed, 21-D pivot, or 40-D WBC policy actions."""

    task_description: str = "Pick up the object"
    action_dim: int = 40
    enable_pivot: bool = True
    control_hz: float = CONTROL_HZ
    command_timeout: float = 0.5
    camera_max_age: float = 0.25
    is_dummy: bool = False
    dry_run: bool = True
    observe_only: bool = False
    dashboard_port: int = 8765
    operator_confirm_file: str | None = None


def _signals(source: str, fields: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Align measured and commanded end-effector poses in XYZ and roll/pitch/yaw."""
    from scipy.spatial.transform import Rotation

    values = {}
    for key, raw in fields.items():
        if source != "command" and not key.startswith("observation.state."):
            continue
        name = key.removeprefix("observation.state.").removeprefix("action.")
        data = np.asarray(raw).reshape(-1)
        if name in ("left_ee_6d", "right_ee_6d"):
            if source == "command":
                # IK also returns the original RPY command, including its angle wrapping.
                continue
            first, second = data[3:].astype(np.float64).reshape(2, 3)
            first /= max(np.linalg.norm(first), 1e-12)
            second -= first * np.dot(first, second)
            second /= max(np.linalg.norm(second), 1e-12)
            matrix = np.column_stack((first, second, np.cross(first, second)))
            data = np.concatenate(
                (data[:3], Rotation.from_matrix(matrix).as_euler("xyz"))
            )
            name = name.removesuffix("_6d") + "_rpy"
        if name in ("left_ee_rpy", "right_ee_rpy"):
            side = name.split("_")[0]
            for axis, v in zip(
                ("x", "y", "z", "roll", "pitch", "yaw"), data, strict=True
            ):
                values[f"{source}.ee.{side}.{axis}"] = float(v)
        else:
            for i, v in enumerate(data):
                values[f"{source}.{name}.{i}"] = float(v)
    return values


class G1PolicyEnv(gym.Env):
    """Shared observation and action layout for G1 joint policies."""

    def __init__(self, action_dim: int, control_hz: float) -> None:
        """Declare the state and the three RGB views in policy order."""
        self._stopped = threading.Event()
        self._period = 1 / control_hz
        self._next_tick = 0.0
        self.action_space = gym.spaces.Box(-np.inf, np.inf, (action_dim,), np.float32)
        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Dict(
                    {"proprio": gym.spaces.Box(-np.inf, np.inf, (35,), np.float32)}
                ),
                "frames": gym.spaces.Dict(
                    {
                        key: gym.spaces.Box(0, 255, IMAGE_SHAPE, np.uint8)
                        for key in CAMERAS
                    }
                ),
            }
        )

    @staticmethod
    def _label_dashboard(ui: Dashboard) -> None:
        ui.update(
            camera_labels={
                "head_stereo_left": "头部 · 左",
                "wrist_left": "左腕",
                "wrist_right": "右腕",
            },
            default_signal="ee.left",
            signal_labels={
                "ee.left": "左手末端",
                "ee.right": "右手末端",
                "left_arm": "左臂关节",
                "right_arm": "右臂关节",
                "lower_body": "下肢与腰部",
                "left_gripper": "左夹爪",
                "right_gripper": "右夹爪",
                "pivot": "底盘指令",
            },
        )

    def _wait_for_tick(self) -> bool:
        """Pace publication after IK and discard missed ticks after a stall."""
        ready = time.monotonic()
        self._next_tick = max(self._next_tick, ready)
        return not self._stopped.wait(self._next_tick - ready)

    def _finish_tick(self) -> float:
        """Keep the absolute cadence but recover at most 1 ms of jitter per tick."""
        published_at = time.monotonic()
        # Final feedback checks and the write can also stall after the wait.
        self._next_tick = max(self._next_tick, published_at - 0.001) + self._period
        return published_at

    def get_warmup_observation(self) -> Observation:
        """Build a synthetic sample without starting the command watchdog."""
        state = np.zeros(35, np.float32)
        state[:9] = [0.3, 0.15, 0.1, 1, 0, 0, 0, 1, 0]
        state[9:18] = [0.3, -0.15, 0.1, 1, 0, 0, 0, 1, 0]
        frames = {key: np.zeros(IMAGE_SHAPE, np.uint8) for key in CAMERAS}
        return {"state": {"proprio": state}, "frames": frames}


class G1JointEnv(G1PolicyEnv):
    """Execute one absolute motion target at a time under manual FSM control."""

    def __init__(
        self,
        override_cfg: dict[str, Any],
        worker_info: WorkerInfo | None,
        robot_info: RobotInfo[G1RobotConfig] | None,
        env_idx: int,
    ) -> None:
        """Build on the assigned robot node. Dummy runs never open hardware."""
        cfg = self.config = G1JointEnvConfig(**override_cfg)
        if cfg.action_dim not in (14, 21, 40):
            raise ValueError(
                f"Expected a 14, 21 or 40-D G1 action, got {cfg.action_dim}."
            )
        if (
            not 0 < cfg.control_hz <= CONTROL_HZ
            or cfg.command_timeout <= 1 / cfg.control_hz
        ):
            raise ValueError(
                f"Expected 0 < control_hz <= 30 with timeout longer than one tick, got {cfg.control_hz} Hz and {cfg.command_timeout} s."
            )
        local = os.environ.get("RLINF_G1_LOCAL_DASHBOARD") == "1"
        if cfg.observe_only and not cfg.dry_run:
            raise ValueError("G1 observe_only requires dry_run=true.")
        if local and not cfg.dry_run:
            raise ValueError("Robot-local G1 sessions must start with dry_run=true.")
        if not cfg.dry_run and (cfg.is_dummy or not cfg.operator_confirm_file):
            raise ValueError(
                "Writable G1 control requires real hardware and operator_confirm_file."
            )
        self.task_description = cfg.task_description
        super().__init__(cfg.action_dim, cfg.control_hz)
        self._last_obs: Observation | None = None
        self._fault: str | None = None
        self._robot: G1Robot | None = None
        self._resources = ExitStack()
        self._dashboard: Dashboard | None = None
        self._interactive = cfg.observe_only or local
        self._permit: ExecutionPermit | None = None
        self._probe: Callable[[], None] | None = None
        self._generation = ""
        self._budget: int | None = None
        if not cfg.is_dummy:
            self._hardware = get_hardware_config(
                G1RobotConfig, robot_info, is_dummy=False
            )
            if self._interactive:
                self._feedback = self._resources.enter_context(
                    open_g1_feedback(self._hardware, cfg.camera_max_age)
                )
            else:
                self._connect(dry_run=cfg.dry_run)

    def _connect(self, *, dry_run: bool) -> None:
        self._resources.close()
        robot = G1Robot.build(
            config=self._hardware,
            dry_run=dry_run,
            command_timeout=self.config.command_timeout,
            camera_max_age=self.config.camera_max_age,
        )
        robot.connect()
        self._robot = robot
        self._body = robot.child("body", G1Connection)

    def _get_observation(self) -> Observation:
        if self.config.is_dummy:
            return self.get_warmup_observation()
        if self._robot is None:
            snapshot = self._feedback()
            return {
                "state": {"proprio": snapshot["proprio"]},
                "frames": {key: snapshot[key] for key in CAMERAS},
            }
        body = self._robot.get_observation()["body"]
        frames = {key: body[key]["frame"] for key in CAMERAS}
        return {"state": {"proprio": body["proprio"]}, "frames": frames}

    def episode_wrappers(
        self, cfg: Mapping[str, Any]
    ) -> tuple[Callable[[gym.Env], gym.Env], ...]:
        """Gate interactive inference on the robot PC."""
        if not self._interactive:
            return ()
        from rlinf.envs.visualization import DashboardWrapper

        return (
            partial(
                DashboardWrapper,
                port=self.config.dashboard_port,
                stopped=self._stopped,
                preview=self._preview,
                pause=self._pause,
                refresh=self._refresh,
            ),
        )

    def bind_session_probe(self, probe: Callable[[], None]) -> None:
        """Require an independent rollout channel check during execution."""
        self._probe = probe

    def set_eval_budget_steps(self, budget_steps: int) -> None:
        """Keep the final prediction visible until the operator closes the page."""
        self._budget = budget_steps

    def _refresh(self) -> Observation:
        self._instruction_revision, self.task_description = (
            self._dashboard.instruction()
        )
        self._last_obs = self._get_observation()
        self._next_tick = time.monotonic()
        return self._last_obs

    def _preview(self, ui: Dashboard) -> None:
        from rlinf.envs.visualization.execution import ExecutionPermit

        self._dashboard = ui
        self._instruction_revision = 0
        if not self.config.observe_only and not self.config.is_dummy and self._probe:
            self._permit = ui.execution = ExecutionPermit(
                self.config.command_timeout, self._probe
            )
        self._label_dashboard(ui)
        ui.update(
            title="G1 观测与预测",
            mode_label="只读推理 · 不控制机器人",
            source="模拟观测" if self.config.is_dummy else "G1 实时观测",
            server="RLinf Rollout",
            prediction_only=True,
            instruction=self.task_description,
            instruction_revision=self._instruction_revision,
            pivot_enabled=self.config.enable_pivot and self.config.action_dim != 14,
            total_steps=self._budget,
            hz=self.config.control_hz,
        )
        self._publish({})

    def _publish(
        self, targets: dict[str, np.ndarray], *, executed: bool = False
    ) -> None:
        state = self._last_obs["state"]["proprio"]
        fields = {}
        start = 0
        for name, width in STATE_FIELDS.items():
            fields[f"observation.state.{name}"] = state[start : start + width]
            start += width
        images = {
            src.removeprefix("observation.images."): self._last_obs["frames"][key][
                ..., ::-1
            ]
            for key, src in CAMERAS.items()
        }
        self._dashboard.telemetry.publish(
            _signals("input", fields) | _signals("command", targets),
            images,
            elapsed=self._steps / self.config.control_hz,
            executed=executed,
        )
        self._dashboard.update(
            steps=self._steps,
            inferences=self._chunks,
            preview_revision=self._instruction_revision if targets else None,
        )

    def _pause(self) -> None:
        if self._permit:
            self._permit.revoke()
            if self._robot is not None:
                self._body.stop()
        self._generation = ""
        self._discard = True

    def _restart_prediction(
        self, generation: str
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        """Drop the old chunk and request a new prediction from fresh feedback."""
        self._generation = ""
        self._discard = True
        if self._robot is not None:
            self._body.stop()
        if generation and self._permit.prepare_hardware(generation):
            if self._robot is None:
                self._connect(dry_run=False)
            if self._permit.current() == generation and not self._stopped.is_set():
                self._body.reset(
                    publish_if_allowed=partial(self._permit.publish, generation)
                )
                self._generation = generation
        obs = self._refresh()
        if self._permit:
            self._permit.expect_prediction(self._generation)
        return obs, 0.0, False, self._stopped.is_set(), {"restart_policy": True}

    def on_action_chunk_begin(self) -> None:
        """Count returned chunks separately from previewed time steps."""
        self._chunks += 1
        self._discard = False

    def _confirm(self) -> None:
        path = Path(self.config.operator_confirm_file)
        start = time.time_ns()
        get_logger().info(
            "G1 ready. Confirm the manual FSM locally by creating %s.", path
        )
        while not self._stopped.is_set():
            try:
                if (
                    path.stat().st_mtime_ns >= start
                    and path.read_text().strip() == "READY"
                ):
                    path.unlink()
                    return
            except FileNotFoundError:
                pass
            self._stopped.wait(0.1)
        raise KeyboardInterrupt("G1 stopped before operator confirmation.")

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        """Require fresh operator confirmation for each writable episode."""
        super().reset(seed=seed)
        self._pause()
        self._stopped.clear()
        self._fault = None
        self._last_obs = None
        self._steps = self._chunks = 0
        self._discard = False
        try:
            if self._robot is not None and not self._interactive:
                self._body.stop()
                if not self.config.dry_run:
                    self._confirm()
                self._body.reset()
            self._last_obs = self._get_observation()
        except Exception:
            self.request_stop()
            raise
        self._next_tick = time.monotonic()
        return self._last_obs, {}

    def get_hold_action(self, fallback: np.ndarray | None = None) -> np.ndarray:
        """Use current measurements even when the last policy target was moving."""
        if self._last_obs is None:
            raise gym.error.ResetNeeded("Reset G1 before requesting a hold pose.")
        if self.config.is_dummy or self._interactive:
            state = self._last_obs["state"]["proprio"]
            height = 0.74
        else:
            state = self._body.read_proprio()
            height = self._body.height
        return hold_action(state, self.config.action_dim, height)

    def step(
        self, action: np.ndarray
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        """Latch faults through the rest of the chunk and return the last good frame."""
        if self._last_obs is None:
            raise gym.error.ResetNeeded("Reset G1 before stepping.")
        # At lower rates, take feedback at most one 30 Hz tick before publication.
        lead = self._next_tick - time.monotonic() - 1 / CONTROL_HZ
        if lead > 0:
            self._stopped.wait(lead)
        if not self._stopped.is_set():
            try:
                if self._dashboard is not None:
                    generation = self._permit.current() if self._permit else ""
                    revision, _ = self._dashboard.instruction()
                    if (
                        generation != self._generation
                        or self._discard
                        or revision != self._instruction_revision
                    ):
                        return self._restart_prediction(generation)
                targets = decode_action(
                    action, self.config.action_dim, self.config.enable_pivot
                )
                executed = False
                if self._robot is not None and (
                    not self._interactive or self._generation
                ):
                    solved = self._body.send_action(
                        targets, wait_for_tick=self._wait_for_tick
                    )
                    executed = bool(self._generation and solved)
                else:
                    self._wait_for_tick()
                if not self._stopped.is_set():
                    self._finish_tick()
                    if self._dashboard is not None:
                        self._steps += 1
                        if not self._discard:
                            self._publish(targets, executed=executed)
                    self._last_obs = self._get_observation()
            except Exception as exc:
                self._fault = str(exc)
                self.request_stop()
                get_logger().error("G1 episode interrupted: %s", exc)
        stopped = self._stopped.is_set()
        info = {"fault_truncated": stopped}
        if self._fault is not None:
            info["fault"] = self._fault
        finished = self._interactive and self._steps == self._budget
        if finished:
            self._pause()
        return self._last_obs, 0.0, False, stopped or finished, info

    def request_stop(self) -> None:
        """Interrupt the rate wait and disallow new targets until reset."""
        self._stopped.set()
        if self._permit:
            self._permit.revoke()
        if self._robot is not None:
            self._body.stop()

    def close(self) -> None:
        """Stop the publisher before releasing DDS and camera resources."""
        self.request_stop()
        self._dashboard = None
        self._resources.close()
        if self._robot is not None:
            self._robot.disconnect()
