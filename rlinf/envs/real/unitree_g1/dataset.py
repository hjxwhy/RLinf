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

"""Offline G1 joint evaluation with optional loopback MuJoCo control."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np

from rlinf.robotics import G1RobotConfig, RobotInfo
from rlinf.robotics.parts.arms.unitree_g1 import (
    CAMERAS,
    IMAGE_SHAPE,
    STATE_FIELDS,
    open_g1_simulation,
    solve_g1_action,
)
from rlinf.scheduler import WorkerInfo

from .action_codec import decode_action
from .joint import CONTROL_HZ, G1PolicyEnv, Observation

if TYPE_CHECKING:
    from rlinf.envs.visualization import Dashboard


def _policy_observation(sample: dict[str, np.ndarray]) -> Observation:
    import cv2

    fields = []
    for name, width in STATE_FIELDS.items():
        value = np.asarray(sample[f"observation.state.{name}"], np.float32).reshape(-1)
        if value.size != width or not np.isfinite(value).all():
            raise ValueError(f"Expected {width} finite values for {name}, got {value}.")
        fields.append(value)
    frames = {}
    for name in CAMERAS:
        bgr = sample[f"observation.images.{name}"]
        resized = cv2.resize(bgr, IMAGE_SHAPE[1::-1], interpolation=cv2.INTER_LINEAR)
        frames[name] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return {"state": {"proprio": np.concatenate(fields)}, "frames": frames}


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


class G1DatasetJointEnv(G1PolicyEnv):
    """Play one LeRobot episode. Only the simulator supplies feedback for IK."""

    def __init__(
        self,
        override_cfg: dict[str, Any],
        worker_info: WorkerInfo | None,
        robot_info: RobotInfo[G1RobotConfig] | None,
        env_idx: int,
    ) -> None:
        """Read the instruction before RealWorldEnv caches task descriptions."""
        from g1_deploy.core.dataset import load_dataset_task

        super().__init__(40, CONTROL_HZ)
        self.root = Path(override_cfg["dataset_dir"])
        self.episode = override_cfg["episode"]
        self.task_description = override_cfg["task_description"] or load_dataset_task(
            self.root, self.episode
        )
        if not self.task_description:
            raise ValueError(
                "Missing dataset instruction. Set override_cfg.task_description."
            )
        self.output_dir = Path(override_cfg["output_dir"])
        self.port = override_cfg["dashboard_port"]
        self.headless = override_cfg["headless"]
        self.mujoco = override_cfg["mujoco"]
        self._resources = ExitStack()
        self._simulation = ExitStack()
        self._budget: int | None = None
        self._last_obs: Observation | None = None
        self._dashboard: Dashboard | None = None
        self._robot = None

    def set_eval_budget_steps(self, budget_steps: int) -> None:
        """Clamp playback to the number of ticks scheduled by EnvWorker."""
        self._budget = budget_steps

    def _read(self) -> Observation:
        index = math.floor(self._steps * self._dataset.fps / CONTROL_HZ)
        self._sample = self._dataset.observation_at(index)
        return _policy_observation(self._sample)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        """Prepare the first dataset observation without touching the simulator."""
        from g1_deploy.core.dataset import PrefetchedDataset, SmplDatasetEpisode
        from g1_deploy.core.recording import TraceRecorder

        super().reset(seed=seed)
        self.close()
        self._stopped.clear()
        self._steps = self._chunks = 0
        try:
            self._dataset = PrefetchedDataset(
                SmplDatasetEpisode(self.root, self.episode, profile="joint")
            )
            self._resources.callback(self._dataset.close)
            self._limit = math.ceil(
                self._dataset.length * CONTROL_HZ / self._dataset.fps
            )
            if self._budget is not None:
                self._limit = min(self._limit, self._budget)
            if self._limit <= 0:
                raise ValueError(
                    f"Expected a nonempty G1 episode, got {self._limit} ticks."
                )
            self._last_obs = self._read()
            source = f"Dataset episode {self.episode} · {self.task_description}"
            self._recorder = TraceRecorder(CONTROL_HZ, source)
            self._next_tick = time.monotonic()
            return self._last_obs, {}
        except BaseException:
            self.close()
            raise

    def episode_wrappers(
        self, cfg: Mapping[str, Any]
    ) -> tuple[Callable[[gym.Env], gym.Env], ...]:
        """Attach local controls only to interactive playback."""
        if self.headless:
            return ()
        from rlinf.envs.visualization import DashboardWrapper

        return (
            partial(
                DashboardWrapper,
                port=self.port,
                stopped=self._stopped,
                preview=self._preview,
                pause=self._stop_simulation,
                export=lambda name: self._recorder.export(name),
            ),
        )

    def _preview(self, ui: Dashboard) -> None:
        self._dashboard = ui
        ui.update(
            title="G1 关节策略调试台",
            robot_type="joint",
            mode_label="MuJoCo" if self.mujoco else "离线推理",
            source=self._recorder.source,
            total_steps=self._limit,
            hz=CONTROL_HZ,
            server="RLinf Rollout",
            trace_path=str(self.output_dir / "trace.npz"),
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
        self._publish(ui, {}, {}, 0.0, executed=False)

    def _publish(
        self,
        ui: Dashboard,
        measured: Observation,
        targets: Observation,
        elapsed: float,
        *,
        executed: bool,
    ) -> None:
        images = {
            field.removeprefix("observation.images."): self._sample[
                f"observation.images.{name}"
            ]
            for name, field in CAMERAS.items()
        }
        ui.telemetry.publish(
            _signals("input", self._sample)
            | _signals("live", measured)
            | _signals("command", targets),
            images,
            elapsed=elapsed,
            executed=executed,
        )

    def on_action_chunk_begin(self) -> None:
        """Count policy responses separately from executed frames."""
        self._chunks += 1

    def _stop_simulation(self) -> None:
        self._robot = None
        self._simulation.close()
        if self._dashboard:
            self._dashboard.update(fsm=None)

    def step(
        self, action: np.ndarray
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        """Execute one target and never advance past EOF in a partial chunk."""
        if self._last_obs is None:
            raise gym.error.ResetNeeded("Reset G1 dataset before stepping.")
        if self._steps >= self._limit:
            return self._last_obs, 0.0, False, True, {}
        try:
            if not self._stopped.is_set():
                self._execute(action)
        except BaseException:
            self.close()
            raise
        return (
            self._last_obs,
            0.0,
            False,
            self._stopped.is_set() or self._steps >= self._limit,
            {},
        )

    def _execute(self, action: np.ndarray) -> None:
        targets = decode_action(action, 40, True)
        measured = {}
        if self.mujoco:
            if self._robot is None:
                self._robot = self._simulation.enter_context(
                    open_g1_simulation(self._stopped)
                )
                if self._dashboard:
                    self._dashboard.update(fsm=506)
            if self._stopped.is_set():
                return
            measured = self._robot.live_observation(self._sample)
            targets = solve_g1_action(targets, measured)
        if not self._wait_for_tick():
            return
        if self.mujoco:
            mode = self._robot.fsm_id()
            if mode != 506:
                raise RuntimeError(
                    f"G1 left joint control after {self._steps} ticks. Expected FSM 506, got {mode}."
                )
            if self._stopped.is_set():
                return
            self._robot.arm_state_observation()
            self._robot.publish_action(targets)
        published_at = self._finish_tick()
        elapsed = self._steps / CONTROL_HZ
        self._recorder.append(
            {**targets, "policy_action": action},
            measured,
            self._sample,
            elapsed,
            published_at=published_at,
        )
        self._steps += 1
        ui = self._dashboard
        if ui:
            self._publish(ui, measured, targets, elapsed, executed=True)
            ui.update(steps=self._steps, inferences=self._chunks)
        if self._steps < self._limit:
            self._last_obs = self._read()
            return
        try:
            self._stop_simulation()
        finally:
            self._save()

    def _save(self) -> None:
        self._recorder.save(
            self.output_dir / "actions.npy", self.output_dir / "trace.npz"
        )

    def request_stop(self) -> None:
        """Wake a paused or waiting episode and suppress the remaining chunk."""
        self._stopped.set()

    def close(self) -> None:
        """Restore the simulator and release video decoders."""
        self.request_stop()
        try:
            try:
                self._stop_simulation()
            finally:
                if self._last_obs is not None and 0 < self._steps < self._limit:
                    self._save()
        finally:
            self._last_obs = None
            self._dashboard = None
            self._resources.close()
