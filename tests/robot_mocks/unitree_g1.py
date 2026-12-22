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

"""Offline g1_deploy devices for the Unitree EnvWorker."""

import threading
from types import ModuleType, SimpleNamespace

import numpy as np

from ._fakes import module


class G1Bench:
    """Record IK inputs, whole-body writes and cleanup at the vendor boundary."""

    def __init__(self) -> None:
        self.inputs = []
        self.sent = []
        self.readers = {}
        self.closed = []
        self.stopped = threading.Event()
        self.failure = None
        self.fallback_count_waist = 0
        self.fallback_count = 0
        self.pose_inputs = []
        self.previous_fsm = 802
        self.fsm_history = [self.previous_fsm]
        self.loco = SimpleNamespace(_Call=self.read_mode)
        self._publisher = self._subscriber = SimpleNamespace(
            Close=lambda: self.closed.append("dds")
        )
        self.grippers = SimpleNamespace(
            _publishers={}, _subscribers={}, observation=self.feedback
        )

    def modules(self) -> dict[str, ModuleType]:
        """Provide fresh simulated transport and solver modules."""
        return {
            mod.__name__: mod
            for mod in (
                module("unitree_sdk2py"),
                module("unitree_sdk2py.core"),
                module(
                    "unitree_sdk2py.core.channel",
                    ChannelFactoryInitialize=lambda domain, net: None,
                    ChannelSubscriber=self.subscribe,
                ),
                module("unitree_sdk2py.idl.unitree_hg.msg.dds_", LowState_=object),
                module("unitree_sdk2py.idl.unitree_go.msg.dds_", MotorStates_=object),
                module("g1_deploy"),
                module("g1_deploy.joint"),
                module("g1_deploy.smpl"),
                module("g1_deploy.joint.robot", JointRobot=self.open),
                module("g1_deploy.joint.ik", WBC_IK=self),
                module(
                    "g1_deploy.joint.kinematics",
                    xyzrpy_to_xyz6d=lambda pose: np.array(
                        [*pose[:3], 1, 0, 0, 0, 1, 0]
                    ),
                    xyzrpy_action_to_all_actions=self.solve,
                    rot6d_to_rpy=lambda r: np.zeros(3),
                    FIXED_PIVOT=np.array([0, 0, 0, 0, 0.15, 0, 0.74]),
                ),
                module("g1_deploy.smpl.robot", ImageStream=self.camera),
            )
        }

    def subscribe(self, topic, dtype):
        def init(callback, depth):
            self.readers[topic] = callback
            self.emit(0)

        return SimpleNamespace(Init=init, Close=lambda: self.readers.pop(topic))

    def emit(self, offset):
        for topic, callback in self.readers.items():
            if topic == "rt/lowstate":
                callback(
                    SimpleNamespace(
                        motor_state=[SimpleNamespace(q=i + offset) for i in range(29)]
                    )
                )
            else:
                q = 1.5 if "/left/" in topic else 2.5
                callback(SimpleNamespace(states=[SimpleNamespace(q=q)]))

    def solve_fk_base(self, arms, lower):
        return arms[:6], arms[7:13]

    def open(self, **options):
        self.options = options
        return self

    def wait_ready(self):
        if self.failure == "startup":
            raise TimeoutError("missing lowstate")

    def read_mode(self, api, payload):
        assert api == 7002
        return 0, '{"data":0}'

    def fsm_id(self):
        return self.fsm_history[-1]

    def switch_fsm(self, target):
        self.fsm_history.append(target)

    def feedback(self):
        if self.failure == "dex1":
            raise TimeoutError("stale Dex1")
        return {
            "observation.state.left_gripper": np.array([1.5]),
            "observation.state.right_gripper": np.array([2.5]),
        }

    def arm_state_observation(self):
        if self.failure == "dds":
            raise TimeoutError("stale lowstate")
        return {
            "observation.state.live_lower_body": np.arange(15) + len(self.inputs),
            "observation.state.left_arm": np.full(7, len(self.inputs)),
            "observation.state.right_arm": np.full(7, 3),
            "observation.state.left_arm_dq": np.full(7, 4),
            "observation.state.right_arm_dq": np.full(7, 5),
        }

    def live_observation(self):
        return {
            **self.arm_state_observation(),
            **self.feedback(),
            "observation.state.left_ee_6d": np.array([1, 2, 3, 1, 0, 0, 0, 1, 0]),
            "observation.state.right_ee_6d": np.array([4, 5, 6, 0, 1, 0, -1, 0, 0]),
            "observation.state.lower_body": np.arange(15),
        }

    def camera(self, host, port, *, resize, max_age):
        def read(timeout=5):
            if self.failure == "camera":
                raise TimeoutError("stale camera")
            return {
                f"observation.images.{key}": np.broadcast_to(
                    np.array([1, 2, i], np.uint8), (*resize[::-1], 3)
                )
                for i, key in enumerate(
                    ("head_stereo_left", "wrist_left", "wrist_right"), 10
                )
            }

        return SimpleNamespace(read=read, close=lambda: self.closed.append("camera"))

    def reset(self, q):
        self.stopped.clear()

    def solve_base_ik_adaptive_waist(self, left, right, lower, q, *, fixed_waist):
        np.testing.assert_allclose(fixed_waist, [0, 0, 0.15])
        self.warmup_q = q

    def solve(self, targets, **measurements):
        pivot = np.array([0, 0, 0, 0, 0.15, 0, 0.74])
        if measurements["fixed_waist"]:
            self.pose_inputs.append(
                (targets["action.left_ee_rpy"], targets["action.right_ee_rpy"])
            )
            if self.failure == "ik":
                self.fallback_count += 1
            arm = measurements["current_lr_arm_q"].copy()
            torque = pivot[4]
        else:
            self.inputs.append((targets, measurements))
            if self.failure == "ik":
                self.fallback_count_waist += 1
            arm = np.zeros(14)
            torque = 0.0
        return {
            **targets,
            "action.pivot": pivot,
            "action.lower_body": measurements["current_lower_body"],
            "action.left_arm": arm[:7],
            "action.right_arm": arm[7:],
            "action.tau": np.full(14, np.nan if self.failure == "tau" else torque),
        }

    def publish_action(self, command):
        self.sent.append(command)

    def prepare_fsm_restore(self):
        self.stopped.set()

    def close(self):
        self.closed.append("robot")
