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

"""Synchronous, per-frame G1 joint control for policy rollout and teleoperation."""

from __future__ import annotations

import errno
import os
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from rlinf.envs.real.utils.config import get_hardware_config
from rlinf.envs.real.wrappers.teleop import (
    TeleopDevice,
    TeleopIntervention,
    TeleopSample,
)
from rlinf.robotics import G1Robot, G1RobotConfig, RobotInfo
from rlinf.robotics.parts.arms.unitree_g1 import (
    CAMERAS,
    IMAGE_SHAPE,
    G1Connection,
    open_g1_feedback,
)
from rlinf.scheduler import WorkerInfo
from rlinf.utils.logging import get_logger

from .action_codec import (
    WristTransition,
    decode_action,
    executed_action,
    hold_action,
    write_wrist_action,
)
from .pico import PicoTakeover

Observation = dict[str, dict[str, np.ndarray]]
CONTROL_HZ = 30


def _raise_device_disconnect(fault: Exception) -> None:
    """Translate device loss into a retryable error without masking control faults."""
    if isinstance(fault, (ConnectionError, TimeoutError)):
        raise fault
    if isinstance(fault, OSError) and fault.errno in (
        errno.ENODEV,
        errno.ENETDOWN,
        errno.ENETUNREACH,
        errno.EHOSTUNREACH,
    ):
        raise ConnectionError(str(fault)) from fault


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
    pico: bool = False
    dashboard_port: int = 8765
    operator_confirm_file: str | None = None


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

    TELEOP = ("pico",)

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
        self.body: G1Connection | None = None
        self._resources = ExitStack()
        self._interactive = cfg.observe_only or local
        self.manual_labels = False
        self.policy_enabled = not self._interactive
        self.last_command: tuple[dict[str, np.ndarray], bool] | None = None
        self.sync_chunk = False
        self.pico: PicoTakeover | None = None
        self._transition: WristTransition | None = None
        if not cfg.is_dummy:
            self._hardware = get_hardware_config(
                G1RobotConfig, robot_info, is_dummy=False
            )
            if self._interactive:
                try:
                    self._feedback = self._resources.enter_context(
                        open_g1_feedback(self._hardware, cfg.camera_max_age)
                    )
                except OSError as exc:
                    _raise_device_disconnect(exc)
                    raise
            else:
                self.connect(dry_run=cfg.dry_run)

    def connect(self, *, dry_run: bool) -> None:
        """Replace the feedback-only connection with a joint controller."""
        if self.body is not None:
            raise RuntimeError("G1 joint control is already connected.")
        if self.config.observe_only or self.config.is_dummy:
            raise RuntimeError(
                "G1 joint control is unavailable in observe-only or dummy mode."
            )
        self._resources.close()
        robot = G1Robot.build(
            config=self._hardware,
            dry_run=dry_run,
            command_timeout=self.config.command_timeout,
            camera_max_age=self.config.camera_max_age,
        )
        robot.connect()
        self._robot = robot
        self.body = robot.child("body", G1Connection)

    def teleop_wrapper(self, env: gym.Env, devices: list[Any]) -> gym.Env:
        """Use the local G1 bridge for training and dashboard sessions."""
        dashboard_pico = self._interactive and (
            self.config.pico or os.environ.get("RLINF_G1_PICO") == "1"
        )
        if (
            self.config.is_dummy
            or self.config.observe_only
            or not (devices or dashboard_pico)
        ):
            return env
        if devices and devices not in (["pico"], [{"pico": {}}]):
            raise ValueError(
                f"Expected one G1 pico device without options, got {devices}."
            )
        self.pico = PicoTakeover()
        return _G1PicoIntervention(env, _G1PicoDevice())

    def episode_wrappers(
        self, cfg: Mapping[str, Any]
    ) -> tuple[Callable[[gym.Env], gym.Env], ...]:
        """Require local execution approval for manually labeled episodes."""
        self.manual_labels = bool(cfg.get("manual_labels", False))
        if self.manual_labels and not self._interactive:
            raise ValueError("G1 manual labels require the robot-local dashboard.")
        if not self._interactive:
            return ()
        from .dashboard import G1DashboardWrapper

        return (partial(G1DashboardWrapper, stopped=self._stopped),)

    def refresh(self, *, restart_clock: bool = True) -> Observation:
        """Read a policy observation and restart pacing unless inside a trajectory."""
        if self.config.is_dummy:
            self._last_obs = self.get_warmup_observation()
        else:
            if self._robot is None:
                state = self._feedback()
                frames = {key: state[key] for key in CAMERAS}
            else:
                state = self._robot.get_observation()["body"]
                frames = {key: state[key]["frame"] for key in CAMERAS}
            self._last_obs = {"state": {"proprio": state["proprio"]}, "frames": frames}
        if restart_clock:
            # A new episode or permission handoff starts from fresh feedback.
            if self.pico is not None:
                self.pico.reset()
            self.last_command = None
            self._transition = None
            self.sync_chunk = False
            self._next_tick = time.monotonic()
        return self._last_obs

    def begin_sync_chunk(self, size: int) -> None:
        """Join wrist targets over 200 ms, leaving the final frame untouched."""
        self.sync_chunk = True
        self._transition = None
        intervals = min(size - 1, round(0.2 * self.config.control_hz))
        if self.last_command is not None and intervals > 0:
            self._transition = WristTransition(self.last_command[0], intervals)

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
        self._stopped.clear()
        self._fault = None
        self._last_obs = None
        self.last_command = None
        try:
            if self.body is not None and not self._interactive:
                self.body.stop()
                if not self.config.dry_run:
                    self._confirm()
                self.body.reset()
            return self.refresh(), {}
        except Exception as exc:
            self.request_stop()
            self.raise_if_disconnected(exc)
            raise

    def get_measured_action(self, fallback: np.ndarray | None = None) -> np.ndarray:
        """Hold measured FK poses, the feedback PICO takeover is checked against."""
        if self._last_obs is None:
            raise gym.error.ResetNeeded("Reset G1 before requesting a hold pose.")
        if self.config.is_dummy or self._interactive:
            state = self._last_obs["state"]["proprio"]
            height = 0.74
        else:
            state = self.body.read_proprio()
            height = self.body.height
        return hold_action(state, self.config.action_dim, height)

    def get_hold_action(self, fallback: np.ndarray | None = None) -> np.ndarray:
        """Hold the last commanded wrists and grippers while PICO owns them."""
        action = self.get_measured_action(fallback)
        if self.pico is not None and self.pico.active and self.last_command is not None:
            write_wrist_action(action, self.last_command[0])
        return action

    def apply_target(
        self, targets: dict[str, np.ndarray], *, fixed_waist: bool = False
    ) -> Observation | None:
        """Pace one target and read fresh feedback, including during initial motion."""
        if self._stopped.is_set():
            return None
        if self.body is not None and (fixed_waist or self.policy_enabled):
            solved = self.body.send_action(
                targets, wait_for_tick=self._wait_for_tick, fixed_waist=fixed_waist
            )
            if fixed_waist and not solved:
                return None
        else:
            self._wait_for_tick()
            solved = None
        if self._stopped.is_set():
            return None
        self._finish_tick()
        if self._interactive or self.sync_chunk or self.pico is not None:
            self.last_command = (solved or targets, bool(solved))
        return self.refresh(restart_clock=False)

    def prepare_targets(self, action: np.ndarray) -> dict[str, np.ndarray]:
        """Pace and smooth the policy before an operator can override either wrist."""
        # At lower rates, take feedback at most one 30 Hz tick before publication.
        lead = self._next_tick - time.monotonic() - 1 / CONTROL_HZ
        if lead > 0:
            self._stopped.wait(lead)
        targets = decode_action(
            action, self.config.action_dim, self.config.enable_pivot
        )
        if self._transition is not None:
            self._transition.apply(targets)
        return targets

    def step(
        self, action: np.ndarray
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        """Latch faults through the rest of the chunk and return the last good frame."""
        if self._last_obs is None:
            raise gym.error.ResetNeeded("Reset G1 before stepping.")
        if not self._stopped.is_set():
            try:
                if self.pico is None or not self.policy_enabled:
                    targets = self.prepare_targets(action)
                else:
                    # Teleop has already smoothed the policy before arbitration.
                    targets = decode_action(
                        action, self.config.action_dim, self.config.enable_pivot
                    )
                self.apply_target(targets)
            except Exception as exc:
                return self.step_result(fault=exc)
        return self.step_result()

    def raise_if_disconnected(self, fault: Exception) -> None:
        """Propagate lost devices to elastic collection while keeping safety faults latched."""
        if self.manual_labels:
            _raise_device_disconnect(fault)

    def step_result(
        self, *, fault: Exception | None = None
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        """Report the last valid frame and latch any control fault until reset."""
        if fault is not None:
            self._fault = str(fault)
            self.request_stop()
            get_logger().error("G1 episode interrupted with %s", fault)
            self.raise_if_disconnected(fault)
        stopped = self._stopped.is_set()
        info = {"fault_truncated": stopped}
        if self._fault is not None:
            info["fault"] = self._fault
        return self._last_obs, 0.0, False, stopped, info

    def request_stop(self) -> None:
        """Interrupt the rate wait and disallow new targets until reset."""
        self._stopped.set()
        if self.body is not None:
            self.body.stop()

    def close(self) -> None:
        """Stop the publisher before releasing DDS and camera resources."""
        self.request_stop()
        if self.pico is not None:
            self.pico.close()
        self._resources.close()
        if self._robot is not None:
            self._robot.disconnect()


class _G1PicoDevice(TeleopDevice):
    """Express the two independent grip states in the G1 policy layout."""

    timeout = 0.0

    def read(self, env: gym.Env, policy_action: np.ndarray) -> TeleopSample:
        joint = env.unwrapped
        if not joint.policy_enabled or joint._stopped.is_set():
            return TeleopSample(None, False)
        targets = joint.prepare_targets(policy_action)
        if joint._stopped.is_set():
            return TeleopSample(None, False)
        mask, released = joint.pico.apply(targets, joint.get_measured_action())
        action = policy_action.copy()
        write_wrist_action(action, targets)
        info = {"intervention_mask": mask}
        if released:
            info["restart_policy"] = True
        return TeleopSample(
            action, bool(mask.any()), apply_when_inactive=True, info=info
        )

    def get_hold_action(
        self, env: gym.Env, fallback_action: np.ndarray | None = None
    ) -> np.ndarray:
        return env.unwrapped.get_hold_action(fallback_action)


class _G1PicoIntervention(TeleopIntervention):
    """Latch bridge faults and label successful steps with the solved command."""

    def step(
        self, action: np.ndarray
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        joint = self.unwrapped
        try:
            result = super().step(action)
            info = result[-1]
            if not info["fault_truncated"] and joint.policy_enabled:
                targets, solved = joint.last_command
                if solved:
                    command = executed_action(targets, action.size)
                    info["executed_action"] = command
                    if "intervene_action" in info:
                        info["intervene_action"] = command
                    return result
            result = joint.step_result()
        except gym.error.ResetNeeded:
            raise
        except Exception as exc:
            result = joint.step_result(fault=exc)
        # A preview or cancelled tick has no executed action to train on.
        result[-1]["pre_record"] = True
        return result
