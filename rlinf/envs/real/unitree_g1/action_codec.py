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

"""Absolute G1 end-effector actions in joint and full WBC layouts."""

import numpy as np

from rlinf.robotics.parts.base import Action


class WristTransition:
    """Fade the initial pose offset while preserving motion within a G1 chunk."""

    def __init__(self, previous: Action, intervals: int) -> None:
        self.previous = previous
        self.intervals = intervals
        self.index = 0
        self.offsets: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def apply(self, targets: dict[str, np.ndarray]) -> None:
        """Replace only the decoded wrist poses, leaving the model array intact."""
        if self.index >= self.intervals:
            return
        from scipy.spatial.transform import Rotation

        t = self.index / self.intervals
        weight = 1 - t * t * (3 - 2 * t)
        for key in ("action.left_ee_rpy", "action.right_ee_rpy"):
            pose = targets[key]
            rotation = Rotation.from_euler("xyz", pose[3:])
            if self.index == 0:
                last = self.previous[key]
                delta = Rotation.from_euler("xyz", last[3:]) * rotation.inv()
                self.offsets[key] = last[:3] - pose[:3], delta.as_rotvec()
                targets[key] = last.copy()
            else:
                translation, rotvec = self.offsets[key]
                corrected = pose.copy()
                corrected[:3] += weight * translation
                correction = Rotation.from_rotvec(weight * rotvec)
                corrected[3:] = (correction * rotation).as_euler("xyz")
                targets[key] = corrected
        self.index += 1


def decode_action(
    action: np.ndarray, width: int, enable_pivot: bool
) -> dict[str, np.ndarray]:
    """Select the command fields, skipping predicted leg joints and base in WBC."""
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (width,) or not np.isfinite(action).all():
        raise ValueError(f"Expected {width} finite G1 action values, got {action}.")
    targets = {
        "action.left_ee_rpy": action[:6],
        "action.right_ee_rpy": action[6:12],
        "action.left_gripper": action[12:13].clip(0, 4.2),
        "action.right_gripper": action[13:14].clip(0, 4.2),
    }
    if enable_pivot and width != 14:
        targets["action.pivot"] = action[-7:]
    return targets


_HANDS = ("left", "right")


def write_wrist_action(action: np.ndarray, targets: Action) -> None:
    """Write the wrist and gripper slots shared by every G1 action layout."""
    for i, side in enumerate(_HANDS):
        action[6 * i : 6 * i + 6] = targets[f"action.{side}_ee_rpy"]
        action[12 + i] = targets[f"action.{side}_gripper"][0]


def executed_action(targets: Action, width: int) -> np.ndarray:
    """Encode the solved wrist, gripper and pivot commands in the rollout layout.

    WBC does not command leg angles directly. Its leg slots carry the lower
    body feedback used by the solver, never the policy's unused predictions.
    """
    action = np.empty(width, np.float32)
    write_wrist_action(action, targets)
    if width != 14:
        pivot = targets["action.pivot"]
        action[-7:] = pivot
        if width == 40:
            action[14:26] = targets["action.lower_body"][:12]
            action[26:29] = pivot[[3, 5, 4]]
            action[29:32] = pivot[:3]
            action[32] = pivot[-1]
    return action


def hold_action(state: np.ndarray, width: int, height: float) -> np.ndarray:
    """Hold measured FK poses and Dex1 positions with zero base velocity."""
    action = np.zeros(width, np.float32)
    for start, dest in ((0, 0), (9, 6)):
        action[dest : dest + 3] = state[start : start + 3]
        # The six rotation entries are the first two columns of Rz Ry Rx.
        x, y = state[start + 3 : start + 9].reshape(2, 3)
        z = np.cross(x, y)
        action[dest + 3 : dest + 6] = (
            np.arctan2(y[2], z[2]),
            np.arctan2(-x[2], np.hypot(x[0], x[1])),
            np.arctan2(x[1], x[0]),
        )
    action[12:14] = state[18:20]
    if width == 40:
        action[14:29] = state[20:]
        action[32] = height
    if width != 14:
        action[-4:-1] = state[[32, 34, 33]]
        action[-1] = height
    return action
