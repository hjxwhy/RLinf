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

"""Local G1 DDS, camera stream, and measured-state inverse kinematics."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING

import numpy as np
from filelock import FileLock

from rlinf.utils.logging import get_logger

from ..base import Action, Features, Observation, RobotPart
from ..views import MethodCamera
from .base import Arm

if TYPE_CHECKING:
    from g1_deploy.joint.robot import JointRobot

    from ...robots.unitree_g1 import G1RobotConfig

# Arm reference in left/right DDS order from robotdeploy's worldaction RTC client.
INITIAL_ARM_Q = (
    -0.21,
    0.77,
    0.24,
    0.04,
    -0.52,
    0.10,
    -1.21,
    0.09,
    -0.90,
    -0.43,
    -0.49,
    0.81,
    0.56,
    0.99,
)


CAMERAS = {
    "cam_left_high": "observation.images.head_stereo_left",
    "cam_left_wrist": "observation.images.wrist_left",
    "cam_right_wrist": "observation.images.wrist_right",
}
IMAGE_SHAPE = (320, 448, 3)
STATE_FIELDS = {
    "left_ee_6d": 9,
    "right_ee_6d": 9,
    "left_gripper": 1,
    "right_gripper": 1,
    "lower_body": 15,
}


def _vector(value: np.ndarray, width: int, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.shape != (width,) or not np.isfinite(arr).all():
        raise ValueError(f"Expected {width} finite values for {name}, got {arr}.")
    return arr


def _arms(state: Observation, suffix: str = "") -> np.ndarray:
    return np.concatenate(
        [
            _vector(state[f"observation.state.{side}_arm{suffix}"], 7, side)
            for side in ("left", "right")
        ]
    )


def _wait_for_stand(robot: JointRobot, stopped: threading.Event) -> None:
    # hx_sim2real reports the new FSM ID before its standing motion finishes.
    deadline = time.monotonic() + 10
    while not stopped.is_set():
        code, payload = robot.loco._Call(7002, "")
        if code:
            raise RuntimeError(f"G1 GetFsmMode failed with code {code}.")
        if json.loads(payload)["data"] == 0:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Expected G1 stand mode within 10 s, got {payload}.")
        stopped.wait(0.05)


def _restore_simulation(robot: JointRobot) -> None:
    # Never override an operator transition or a controller trip to passive.
    if robot.fsm_id() != 506:
        return
    if robot.previous_fsm not in (801, 802):
        robot.close()
        return
    robot.prepare_fsm_restore()
    try:
        robot.switch_fsm(801)
    except TimeoutError:
        # hx_sim2real lowers the arms for two seconds, the entire SDK timeout.
        # Wait for that same transition without restarting the motion.
        deadline = time.monotonic() + 4
        while (mode := robot.fsm_id()) == 506 and time.monotonic() < deadline:
            time.sleep(0.05)
        if mode != 801:
            raise
    if robot.previous_fsm == 802:
        _wait_for_stand(robot, threading.Event())
        robot.switch_fsm(802)


@contextmanager
def open_g1_simulation(stopped: threading.Event) -> Iterator[JointRobot]:
    """Enter hx_sim2real joint control on loopback, without cameras or Dex1."""
    from g1_deploy.joint.ik import WBC_IK
    from g1_deploy.joint.robot import JointRobot

    with ExitStack() as stack:
        stack.enter_context(FileLock("/tmp/rlinf-g1-0.lock", timeout=0))
        robot = JointRobot(net="lo", domain_id=0, manage_fsm=True, live_grippers=False)
        stack.callback(robot._subscriber.Close)
        stack.callback(robot._publisher.Close)
        robot.wait_ready()
        current = robot.fsm_id()
        # Both fixed stand and walk/run must pass through locomotion (801).
        path = (802, 801, 506) if current == 802 else (0, 1, 4, 801, 506)
        if current not in path[:-1]:
            raise RuntimeError(
                f"Expected G1 simulation in {path[:-1]}, got FSM {current}."
            )
        stack.callback(_restore_simulation, robot)
        for target in path[path.index(current) + 1 :]:
            if target in (801, 506):
                _wait_for_stand(robot, stopped)
            if stopped.is_set():
                raise KeyboardInterrupt("Stopped during G1 simulation startup.")
            robot.switch_fsm(target)
        WBC_IK.reset(_arms(robot.arm_state_observation()))
        yield robot


def solve_g1_action(
    action: Action,
    state: Observation,
    *,
    fixed_waist: bool = False,
) -> Observation:
    """Convert fresh joint feedback and wrist targets into a validated DDS command."""
    from g1_deploy.joint.ik import WBC_IK
    from g1_deploy.joint.kinematics import xyzrpy_action_to_all_actions

    if "action.pivot" in action:
        _vector(action["action.pivot"], 7, "pivot")
    counts = WBC_IK.fallback_count, WBC_IK.fallback_count_waist
    solved = xyzrpy_action_to_all_actions(
        action,
        current_lr_arm_q=_arms(state),
        current_lr_arm_dq=_arms(state, "_dq"),
        current_lower_body=_vector(
            state["observation.state.live_lower_body"], 15, "lower_body"
        ),
        fixed_waist=fixed_waist,
    )
    if counts != (WBC_IK.fallback_count, WBC_IK.fallback_count_waist):
        raise RuntimeError("G1 IK returned a fallback instead of a solution.")
    for key, width in (
        ("left_arm", 7),
        ("right_arm", 7),
        ("tau", 14),
        ("pivot", 7),
        ("left_gripper", 1),
        ("right_gripper", 1),
    ):
        _vector(solved[f"action.{key}"], width, key)
    return solved


@contextmanager
def open_g1_feedback(
    config: G1RobotConfig, camera_max_age: float
) -> Iterator[Callable[[], Observation]]:
    """Subscribe to G1 feedback without constructing a command publisher."""
    from g1_deploy.joint.ik import WBC_IK
    from g1_deploy.joint.kinematics import xyzrpy_to_xyz6d
    from g1_deploy.smpl.robot import ImageStream
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorStates_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    feedback: dict[str, tuple[float, np.ndarray]] = {}
    condition = threading.Condition()

    def receive(name: str, msg: object) -> None:
        if name == "body":
            if len(msg.motor_state) < 29:
                return
            q = np.asarray([m.q for m in msg.motor_state[:29]], dtype=np.float64)
        else:
            if not msg.states:
                return
            q = np.array([msg.states[0].q], dtype=np.float32)
        if np.isfinite(q).all():
            with condition:
                feedback[name] = (time.monotonic(), q)
                condition.notify()

    def read() -> Observation:
        images = camera.read(timeout=camera_max_age)
        with condition:
            now = time.monotonic()
            if any(now - stamp > 0.25 for stamp, _ in feedback.values()):
                raise TimeoutError("G1 body or gripper feedback is older than 250 ms.")
            q, left, right = (feedback[k][1] for k in ("body", "left", "right"))
        lpose, rpose = WBC_IK.solve_fk_base(q[15:], q[:15])
        state = {
            "left_ee_6d": xyzrpy_to_xyz6d(lpose),
            "right_ee_6d": xyzrpy_to_xyz6d(rpose),
            "left_gripper": left,
            "right_gripper": right,
            "lower_body": q[:15],
        }
        return _snapshot(images, _pack_state(state))

    with ExitStack() as stack:
        ChannelFactoryInitialize(config.domain_id, config.net)
        for name, topic, dtype in (
            ("body", "rt/lowstate", LowState_),
            ("left", "rt/dex1/left/state", MotorStates_),
            ("right", "rt/dex1/right/state", MotorStates_),
        ):
            sub = ChannelSubscriber(topic, dtype)
            stack.callback(sub.Close)
            sub.Init(lambda msg, key=name: receive(key, msg), 10)
        camera = ImageStream(
            config.image_server,
            config.image_port,
            resize=IMAGE_SHAPE[1::-1],
            max_age=camera_max_age,
        )
        stack.callback(camera.close)
        camera.read()
        with condition:
            if not condition.wait_for(lambda: len(feedback) == 3, timeout=5):
                raise TimeoutError(
                    f"Expected body and both grippers, got {list(feedback)}."
                )
        yield read


def _pack_state(state: Observation) -> np.ndarray:
    return np.concatenate(
        [_vector(state[key], width, key) for key, width in STATE_FIELDS.items()]
    ).astype(np.float32)


def _snapshot(images: Observation, proprio: np.ndarray) -> Observation:
    obs = {"proprio": proprio}
    for key, source in CAMERAS.items():
        image = images[source]
        if image.shape != IMAGE_SHAPE or image.dtype != np.uint8:
            raise ValueError(
                f"Expected {source} uint8 {IMAGE_SHAPE}, got {image.dtype} {image.shape}."
            )
        obs[key] = np.ascontiguousarray(image[..., ::-1])
    return obs


class G1Connection(Arm):
    """Drive both arms as one unit because IK and DDS share a whole-body command."""

    def __init__(
        self,
        config: G1RobotConfig,
        dry_run: bool,
        command_timeout: float,
        camera_max_age: float,
    ) -> None:
        """Keep the connection local to the worker allocated this robot."""
        if not (
            0 < command_timeout < float("inf") and 0 < camera_max_age < float("inf")
        ):
            raise ValueError(
                f"Expected positive finite timeouts, got {command_timeout}, {camera_max_age}."
            )
        self.config = config
        self.dry_run = dry_run
        self.timeout = command_timeout
        self.camera_max_age = camera_max_age
        self._gate = threading.Condition()
        self._deadline: float | None = None
        self._publish_if_allowed: Callable[[Callable[[], None]], bool] | None = None
        self._initial_pose: Observation | None = None
        self._hold_guard: Callable[[Callable[[], None]], bool] | None = None
        self._hold_failure: Callable[[], None] | None = None
        self._next_hold = 0.0
        self._shutdown = False

    @property
    def parts(self) -> dict[str, RobotPart]:
        """Expose each camera as a view of the same combined JPEG."""
        return {name: MethodCamera(self, "read_camera", name) for name in CAMERAS}

    def read_camera(self, name: str) -> np.ndarray:
        """Read the RGB frame for one camera from the current snapshot."""
        return self.read_state()[name]

    @property
    def observation_features(self) -> Features:
        """Describe the ordered FK, gripper and lower-body state."""
        return {"proprio": {"shape": (35,), "dtype": np.float32}}

    @property
    def action_features(self) -> Features:
        """Describe absolute XYZ/RPY targets, Dex1 positions and optional pivot."""
        return {
            f"action.{name}": {"shape": (width,), "dtype": np.float32}
            for name, width in (
                ("left_ee_rpy", 6),
                ("right_ee_rpy", 6),
                ("left_gripper", 1),
                ("right_gripper", 1),
                ("pivot", 7),
            )
        }

    def _open(self) -> ExitStack:
        from g1_deploy.joint.ik import WBC_IK
        from g1_deploy.joint.robot import JointRobot
        from g1_deploy.smpl.robot import ImageStream

        cfg = self.config
        self._ik = WBC_IK
        with ExitStack() as stack:
            # The dashboard can open the controller on a different thread from teardown.
            stack.enter_context(
                FileLock(
                    f"/tmp/rlinf-g1-{cfg.domain_id}.lock", timeout=0, thread_local=False
                )
            )
            self._robot = JointRobot(
                net=cfg.net,
                domain_id=cfg.domain_id,
                manage_fsm=False,
                live_grippers=True,
                writable=not self.dry_run,
            )
            # JointRobot.close only restores the FSM. Its DDS channels have
            # separate lifetimes and must be closed before a reconnect.
            grippers = self._robot.grippers
            for channel in (
                self._robot._publisher,
                self._robot._subscriber,
                *grippers._subscribers.values(),
                *grippers._publishers.values(),
            ):
                stack.callback(channel.Close)
            stack.callback(self._robot.close)
            self._robot.wait_ready()
            self._camera = ImageStream(
                cfg.image_server,
                cfg.image_port,
                resize=IMAGE_SHAPE[1::-1],
                max_age=self.camera_max_age,
            )
            stack.callback(self._camera.close)
            self._camera.read()
            self._shutdown = False
            self._watchdog = threading.Thread(
                target=self._watch, name="G1Watchdog", daemon=True
            )
            self._watchdog.start()
            return stack.pop_all()

    def _release(self, device: ExitStack) -> None:
        with self._gate:
            self._shutdown = True
            self._gate.notify_all()
        self._watchdog.join()
        device.close()

    def _closing(self) -> None:
        self.stop()

    def _watch(self) -> None:
        with self._gate:
            while not self._shutdown:
                if self._deadline is None:
                    self._gate.wait()
                    continue
                now = time.monotonic()
                if now < self._deadline:
                    if self._hold_guard is None:
                        self._gate.wait(self._deadline - now)
                        continue
                    if now < self._next_hold:
                        self._gate.wait(min(self._deadline, self._next_hold) - now)
                        continue
                    try:
                        if self._repeat_initial_pose():
                            continue
                    except Exception:
                        get_logger().exception("G1 pose hold failed.")
                else:
                    get_logger().error("G1 command deadline expired. Reset required.")
                if self._hold_failure is not None:
                    self._hold_failure()
                try:
                    self.stop()
                except RuntimeError:
                    get_logger().exception("G1 failed to send the stop command.")

    def hold_initial_pose(
        self,
        guard: Callable[[Callable[[], None]], bool],
        on_failure: Callable[[], None],
    ) -> None:
        """Refresh the last stationary initialization target until stopped or replaced."""
        with self._gate:
            self._check_running()
            if self._initial_pose is None or np.any(
                self._initial_pose["action.pivot"][:3]
            ):
                raise RuntimeError("Expected a stationary G1 initialization command.")
            self._hold_guard = guard
            self._hold_failure = on_failure
            self._next_hold = time.monotonic() + 1 / 30
            self._gate.notify_all()

    def _repeat_initial_pose(self) -> bool:
        # The same gate serializes the watchdog, stop and first policy write.
        self._camera.read(timeout=0)
        self._robot.grippers.observation()
        self._robot.arm_state_observation()
        now = time.monotonic()
        if now >= self._deadline or not self._hold_guard(
            lambda: self._robot.publish_action(self._initial_pose)
        ):
            return False
        self._deadline = now + self.timeout
        self._next_hold = max(self._next_hold + 1 / 30, now + 1 / 30 - 0.001)
        return True

    def stop(self) -> None:
        """Latch the stop before asking the local controller to stop the pivot."""
        with self._gate:
            self._initial_pose = self._hold_guard = self._hold_failure = None
            if self._deadline is None:
                return
            self._deadline = None
            if self.dry_run or not self._published:
                return
            # The vendor stop reuses the last arm command. Never replay it
            # without fresh lowstate feedback.
            try:
                self._robot.arm_state_observation()
            except TimeoutError:
                get_logger().error("G1 lowstate expired. Suppressing further writes.")
                return
            self._robot.prepare_fsm_restore()

    def _check_running(self) -> None:
        with self._gate:
            if self._deadline is None or time.monotonic() >= self._deadline:
                self.stop()
                raise TimeoutError(
                    "G1 command stream stopped or expired. Reset required."
                )

    def reset(
        self, *, publish_if_allowed: Callable[[Callable[[], None]], bool] | None = None
    ) -> None:
        """Warm up the solver at the measured pose and discard its filter history."""
        from g1_deploy.joint.kinematics import FIXED_PIVOT, rot6d_to_rpy

        self.stop()
        state = self._robot.live_observation()
        q = _arms(state)
        lower = state["observation.state.lower_body"]
        poses = []
        for side in ("left", "right"):
            ee = state[f"observation.state.{side}_ee_6d"]
            poses.append(np.concatenate([ee[:3], rot6d_to_rpy(ee[3:])]))
        self._ik.reset(q)
        count = self._ik.fallback_count_waist
        self._ik.solve_base_ik_adaptive_waist(
            *poses, lower, q, fixed_waist=FIXED_PIVOT[[3, 5, 4]]
        )
        self._ik.reset(q)
        if self._ik.fallback_count_waist != count:
            raise RuntimeError("G1 IK returned a fallback during warmup.")
        self.height = float(FIXED_PIVOT[-1])
        with self._gate:
            self._publish_if_allowed = publish_if_allowed
            self._published = False
            self._deadline = time.monotonic() + self.timeout
            self._gate.notify_all()

    def read_proprio(self) -> np.ndarray:
        """Pack the 35 model inputs in checkpoint order."""
        state = self._robot.live_observation()
        return _pack_state({k: state[f"observation.state.{k}"] for k in STATE_FIELDS})

    def initial_pose_targets(self, steps: int) -> Iterator[Action]:
        """Open both grippers while moving the wrists to the initial pose."""
        from g1_deploy.joint.kinematics import FIXED_PIVOT
        from scipy.spatial.transform import Rotation, Slerp

        state = self._robot.arm_state_observation()
        grippers = {
            "action.left_gripper": np.array([4.2]),
            "action.right_gripper": np.array([4.2]),
        }
        lower = _vector(state["observation.state.live_lower_body"], 15, "lower_body")
        start = np.asarray(self._ik.solve_fk_base(_arms(state), lower))
        end = np.asarray(self._ik.solve_fk_base(np.array(INITIAL_ARM_Q), lower))
        t = np.linspace(0, 1, steps + 1)
        blend = t * t * (3 - 2 * t)
        trajectories = []
        for first, last in zip(start, end, strict=True):
            xyz = first[:3] + blend[:, None] * (last[:3] - first[:3])
            rotations = Rotation.from_euler("xyz", [first[3:], last[3:]])
            rpy = Slerp([0, 1], rotations)(blend).as_euler("xyz")
            trajectories.append(np.column_stack((xyz, rpy)))
        for left, right in zip(*trajectories, strict=True):
            yield {
                "action.left_ee_rpy": _vector(left, 6, "left wrist"),
                "action.right_ee_rpy": _vector(right, 6, "right wrist"),
                **grippers,
                "action.pivot": FIXED_PIVOT.copy(),
            }

    def get_observation(self) -> Observation:
        """Read the arm state shared with the three camera views."""
        return {"proprio": self.read_state()["proprio"]}

    def get_state(self) -> Observation:
        """Return RGB views and a fresh FK observation."""
        images = self._camera.read(timeout=self.camera_max_age)
        return _snapshot(images, self.read_proprio())

    def send_action(
        self,
        action: Action,
        *,
        wait_for_tick: Callable[[], bool] | None = None,
        fixed_waist: bool = False,
    ) -> Observation:
        """Solve before the publication deadline. A cancelled tick sends nothing."""
        self._check_running()
        try:
            self._robot.grippers.observation()
            state = self._robot.arm_state_observation()
            measured_at = time.monotonic()
            solved = solve_g1_action(action, state, fixed_waist=fixed_waist)
            # Wait outside the watchdog lock and revalidate feedback before writing.
            if wait_for_tick is not None and not wait_for_tick():
                return {}
            self._camera.read(timeout=self.camera_max_age)
            if time.monotonic() - measured_at > 0.25:
                raise TimeoutError(
                    "G1 solve exceeded the 250 ms lowstate validity window."
                )
            with self._gate:
                self._check_running()
                if not self.dry_run:
                    self._robot.arm_state_observation()

                    def write() -> None:
                        self._published = True
                        self._robot.publish_action(solved)
                        self._initial_pose = solved if fixed_waist else None
                        self._hold_guard = self._hold_failure = None

                    if self._publish_if_allowed is None:
                        write()
                    elif not self._publish_if_allowed(write):
                        self.stop()
                        return {}
                self.height = float(solved["action.pivot"][-1])
                self._deadline = time.monotonic() + self.timeout
            return solved
        except Exception:
            self.stop()
            raise
