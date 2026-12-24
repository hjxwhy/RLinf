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

"""Local G1 prediction previews and operator-authorized execution."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, Literal
from uuid import uuid4

import gymnasium as gym
import numpy as np

from rlinf.envs.visualization import Dashboard, DashboardWrapper
from rlinf.envs.visualization.execution import ExecutionPermit
from rlinf.robotics.parts.arms.unitree_g1 import CAMERAS, STATE_FIELDS
from rlinf.utils.logging import get_logger

from .action_codec import executed_action
from .joint import G1JointEnv, Observation


def signals(source: str, fields: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Align measured and commanded end-effector poses in XYZ and roll/pitch/yaw."""
    from scipy.spatial.transform import Rotation

    values = {}
    for key, raw in fields.items():
        if source not in ("command", "raw") and not key.startswith(
            "observation.state."
        ):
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


def label_dashboard(ui: Dashboard) -> None:
    """Use the same camera and joint labels for live and dataset previews."""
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


class G1DashboardWrapper(DashboardWrapper):
    """Manage preview, initial pose and policy handoff on the robot PC."""

    def __init__(self, env: gym.Env, *, stopped: threading.Event) -> None:
        self._joint: G1JointEnv = env.unwrapped
        super().__init__(
            env,
            port=self._joint.config.dashboard_port,
            stopped=stopped,
            preview=self._show_preview,
            pause=self._pause_control,
        )
        self._permit: ExecutionPermit | None = None
        self._probe: Callable[[], None] | None = None
        self._generation = ""
        self._budget: int | None = None
        self._recording = False
        self._hold_chunk = False
        self._phase = "ready"
        self._pending_command: str | None = None

    def _release_episode(self) -> None:
        if self._recording:
            self._recording = False
            self.dashboard.update(pending_episode=uuid4().hex)

    def bind_session_probe(self, probe: Callable[[], None]) -> None:
        """Require an independent rollout channel check during execution."""
        self._probe = probe
        if self._joint.manual_labels and self.dashboard is not None:
            self._enable_execution(self.dashboard)

    def _enable_execution(self, ui: Dashboard) -> None:
        cfg = self._joint.config
        if cfg.observe_only or cfg.is_dummy or self._probe is None:
            return
        if self._joint.pico is not None and not self._joint.manual_labels:
            raise ValueError("PICO takeover requires a synchronous --collect session.")
        self._permit = ui.execution = ExecutionPermit(cfg.command_timeout, self._probe)
        ui.update(hold_after_initialization=True, return_on_stop=True)

    def set_eval_budget_steps(self, budget_steps: int) -> None:
        """Keep the final prediction visible until the operator closes the page."""
        self._budget = budget_steps

    def reset(self, **kwargs: Any) -> tuple[Observation, dict[str, Any]]:
        """Start each episode in preview with no outstanding execution permission."""
        if self._joint.manual_labels and self.dashboard is not None:
            # Auto-reset completes a label without reopening the dashboard or DDS.
            return self._last_obs, {}
        self._pause_control()
        self._permit = None
        self._steps = self._chunks = 0
        self._discard = False
        obs, info = super().reset(**kwargs)
        return obs, {**info, "eval_until_done": True}

    def _process_commands(self, phase: str) -> None:
        if not self._joint.manual_labels:
            super()._process_commands(phase)

    def wait_for_operator(self) -> Literal["control", "policy"] | None:
        """Reserve a queued command before deciding whether to request inference."""
        if self._stopped.is_set():
            return "control"
        running = self._phase == "running"
        if self._pending_command is None:
            self._pending_command = self.dashboard.next_command(
                timeout=0 if running else 0.25
            )
        if self._pending_command is not None:
            return "control"
        return "policy" if running else None

    def step(
        self, action: np.ndarray
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        """Deliver operator labels as terminal steps without recording a hold."""
        if not self._joint.manual_labels:
            return super().step(action)

        try:
            command = self._pending_command or self.dashboard.next_command()
            self._pending_command = None
            if command in ("success", "failure"):
                success = command == "success"
                return (
                    self._last_obs,
                    float(success),
                    True,
                    False,
                    {"success": success, "pre_record": True, "end_action_chunk": True},
                )
            if command is not None:
                self._phase = self._handle_command(command, self._phase)
            if not self._stopped.is_set():
                if self._phase != "running":
                    return (
                        self._last_obs,
                        0.0,
                        False,
                        False,
                        {"pre_record": True, "restart_policy": True},
                    )
                # A preview produced before Start or an instruction edit is stale.
                if (
                    command is not None
                    or self.dashboard.instruction()[0] != self._instruction_revision
                ):
                    self._discard = True
                result = self._step_episode(action)
                self._last_obs = result[0]
                if not self._stopped.is_set():
                    return result
                if result[-1].get("fault_truncated"):
                    result[-1].update(
                        pre_record=True, record_reset=True, end_action_chunk=True
                    )
                    return result
            return (
                self._last_obs,
                0.0,
                False,
                True,
                {
                    "operator_truncated": True,
                    "pre_record": True,
                    "record_reset": True,
                    "end_action_chunk": True,
                },
            )
        except BaseException:
            self.close()
            raise

    def _refresh_inputs(self) -> Observation:
        self._next_instruction = self.dashboard.instruction()
        self._instruction_revision, self._joint.task_description = (
            self._next_instruction
        )
        self._last_obs = self._joint.refresh()
        return self._last_obs

    def next_policy_task(self) -> str:
        """Snapshot the instruction for the next prediction while the current chunk runs."""
        self._next_instruction = self.dashboard.instruction()
        return self._next_instruction[1]

    def _show_preview(self, ui: Dashboard) -> None:
        cfg = self._joint.config
        self._instruction_revision = 0
        self._enable_execution(ui)
        label_dashboard(ui)
        ui.update(
            title="G1 · PICO 接管采集"
            if self._joint.pico is not None
            else "G1 观测与预测",
            mode_label="推理预览",
            source="模拟观测" if cfg.is_dummy else "G1 实时观测",
            server="RLinf Rollout",
            prediction_only=True,
            instruction=self._joint.task_description,
            instruction_revision=self._instruction_revision,
            reusable=True,
            pivot_enabled=cfg.enable_pivot and cfg.action_dim != 14,
            total_steps=self._budget,
            hz=cfg.control_hz,
        )
        self._publish({})

    def _publish(
        self,
        targets: dict[str, np.ndarray],
        *,
        executed: bool = False,
        raw: np.ndarray | None = None,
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
        values = signals("input", fields) | signals("command", targets)
        if raw is not None:
            values.update(
                signals(
                    "raw",
                    {
                        "action.left_ee_rpy": raw[:6],
                        "action.right_ee_rpy": raw[6:12],
                    },
                )
            )
        self.dashboard.telemetry.publish(
            values,
            images,
            elapsed=self._steps / self._joint.config.control_hz,
            executed=executed,
        )
        self.dashboard.update(
            steps=self._steps,
            inferences=self._chunks,
            preview_revision=self._instruction_revision if targets else None,
        )

    def _pause_control(self, *, keep_pose: bool = False) -> None:
        if self._permit:
            self._permit.revoke(keep_hold=keep_pose)
            if self._joint.body is not None and self._permit.mode != "holding":
                self._joint.body.stop()
        self._generation = ""
        self._discard = True
        self._release_episode()

    def _prepare_control(self, generation: str) -> bool:
        if not self._permit.prepare_hardware(generation):
            return False
        if self._joint.body is None:
            self._joint.connect(dry_run=False)
        if self._permit.current() != generation or self._stopped.is_set():
            return False
        self._joint.body.reset(
            publish_if_allowed=partial(self._permit.publish, generation)
        )
        return self._permit.current() == generation and not self._stopped.is_set()

    def _handle_command(self, command: str, phase: str) -> str:
        if command in ("initialize", "return_pose", "stop_and_return"):
            returning = command != "initialize"
            label = "回位" if returning else "初始化"
            try:
                completed = self._initialize_pose(returning)
            except Exception as exc:
                self._joint.raise_if_disconnected(exc)
                get_logger().exception("G1 pose motion failed.")
                self.dashboard.update(
                    phase="completed",
                    phase_label=f"{label}失败",
                    message="控制已停止",
                    pose_message=f"{label}失败",
                )
                return "completed"
            message = label + ("完成" if completed else "已中止")
            self.dashboard.update(message=message, pose_message=message)
            if command != "stop_and_return":
                self.dashboard.update(
                    phase=phase,
                    phase_label={
                        "ready": "等待开始",
                        "paused": "已暂停",
                        "running": "正在推理",
                    }[phase],
                )
                return phase
            command = "stop"
        if command == "stop":
            self._pause_control(keep_pose=True)
            self.dashboard.update(
                phase="ready",
                phase_label="等待开始",
                message="推理已停止",
                preview_revision=None,
            )
            return "ready"
        return super()._handle_command(command, phase)

    def _initialize_pose(self, returning: bool) -> bool:
        """Run a separate, operator-authorized trajectory while rollout is idle."""
        self._release_episode()
        if returning:
            self._generation = ""
            self._discard = True
        generation = self._permit.current()
        holding = False
        try:
            if not self._permit.wait_for_connection(generation):
                return False
            if not self._prepare_control(generation):
                return False
            steps = max(1, round(5 * self._joint.config.control_hz))
            trajectory = self._joint.body.initial_pose_targets(steps)
            for i, targets in enumerate(trajectory):
                if self._stopped.is_set() or self._permit.current() != generation:
                    return False
                obs = self._joint.apply_target(targets, fixed_waist=True)
                if obs is None:
                    return False
                self._last_obs = obs
                self._publish({})
                self.dashboard.update(pose_message=f"正在移动双臂 · {i / steps:.0%}")
            if not self._permit.begin_hold(generation):
                return False
            self._joint.body.hold_initial_pose(
                partial(self._permit.repeat_hold, generation),
                partial(self._permit.revoke, generation),
            )
            self.dashboard.update(
                phase="settling",
                phase_label="等待姿态稳定",
                message="正在保持初始姿态，等待 2 秒后读取新观测。",
                pose_message="正在保持初始姿态。",
            )
            until = time.monotonic() + 2.0
            while time.monotonic() < until:
                if self.dashboard.next_command(timeout=0.05) == "exit":
                    self._stopped.set()
                if self._stopped.is_set() or self._permit.current() != generation:
                    return False
            self._refresh_inputs()
            self._publish({})
            holding = self._permit.current() == generation
            return holding
        finally:
            if not holding:
                self._pause_control()

    def _restart_prediction(
        self, generation: str
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        """Drop the old chunk and request a new prediction from fresh feedback."""
        self._release_episode()
        self._generation = ""
        self._discard = True
        if self._permit and self._permit.mode in ("holding", "handoff"):
            # Keep the stationary command alive through fresh observation and IK.
            self._generation = generation
        else:
            if self._joint.body is not None:
                self._joint.body.stop()
            if generation and self._prepare_control(generation):
                self._generation = generation
        obs = self._refresh_inputs()
        if self._permit:
            self._permit.expect_prediction(self._generation)
        return (
            obs,
            0.0,
            False,
            self._stopped.is_set(),
            {"restart_policy": True, "pre_record": True},
        )

    def on_action_chunk_begin(self) -> None:
        """Activate the instruction that produced this chunk, including delayed RTC replies."""
        if self._pending_command is not None or self._stopped.is_set():
            return
        self._hold_chunk = self._joint.pico is not None and self._joint.pico.active
        if self._hold_chunk:
            return
        self._instruction_revision, self._joint.task_description = (
            self._next_instruction
        )
        self._chunks += 1
        self._discard = False

    def _step_episode(
        self, action: np.ndarray
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        try:
            generation = self._permit.current(for_policy=True) if self._permit else ""
            if generation != self._generation or self._discard:
                return self._restart_prediction(generation)
            self._joint.policy_enabled = bool(generation)
            obs, reward, terminated, truncated, info = self.env.step(action)
            info["action_task"] = self._joint.task_description
            if not self._stopped.is_set():
                self._steps += 1
                targets, executed = self._joint.last_command
                if self._joint.manual_labels:
                    if executed and generation and not self._joint.body.dry_run:
                        self._recording = True
                        if "executed_action" not in info:
                            info["executed_action"] = executed_action(
                                targets, action.size
                            )
                        info.setdefault("intervention_mask", np.zeros(2, dtype=bool))
                    else:
                        info["pre_record"] = True
                        self._release_episode()
                self._publish(
                    targets,
                    executed=executed,
                    raw=action
                    if self._joint.sync_chunk and not self._hold_chunk
                    else None,
                )
        except Exception as exc:
            return self._joint.step_result(fault=exc)
        finally:
            self._joint.policy_enabled = False
            if self._stopped.is_set() and self._permit:
                self._permit.revoke()
        if self._steps == self._budget:
            info["budget_truncated"] = True
            truncated = True
            self._pause_control()
        return obs, reward, terminated, truncated, info

    def request_stop(self) -> None:
        """Revoke execution before interrupting an in-flight command."""
        if self._permit:
            self._permit.revoke()
        self._joint.request_stop()

    def close(self) -> None:
        """Revoke execution before releasing the connection and dashboard."""
        self.request_stop()
        super().close()
