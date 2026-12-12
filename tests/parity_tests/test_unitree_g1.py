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

"""Replay regular and RTC WBC chunks with g1_deploy's CPU solver and no DDS."""

from pathlib import Path

import numpy as np
import pytest


def test_g1_deploy_joint_parity(monkeypatch):
    """Compare the robot's dry-run commands against the original IK entry point."""
    pytest.importorskip("g1_deploy.joint.kinematics")
    from g1_deploy.joint import kinematics, robot
    from g1_deploy.smpl import robot as cameras

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from robot_mocks.unitree_g1 import G1Bench

    from rlinf.envs.real.unitree_g1.action_codec import decode_action
    from rlinf.robotics import G1RobotConfig, build_robot

    bench = G1Bench()
    feedback = {
        key: np.zeros_like(value, dtype=float)
        for key, value in bench.arm_state_observation().items()
    }
    monkeypatch.setattr(bench, "arm_state_observation", lambda: feedback)
    monkeypatch.setattr(
        bench, "live_observation", robot.JointRobot.live_observation.__get__(bench)
    )
    monkeypatch.setattr(robot, "JointRobot", bench.open)
    monkeypatch.setattr(cameras, "ImageStream", bench.camera)

    with np.load(Path(__file__).with_name("starvla_unitree_90k.npz")) as saved:
        rows = saved["actions"][:2, 0].reshape(-1, 40)

    solver = kinematics.WBC_IK
    count = solver.fallback_count_waist
    solver.reset(np.zeros(14))
    expected = [
        kinematics.xyzrpy_action_to_all_actions(
            {
                "action.left_ee_rpy": row[:6],
                "action.right_ee_rpy": row[6:12],
                "action.left_gripper": row[12:13].clip(0, 4.2),
                "action.right_gripper": row[13:14].clip(0, 4.2),
                "action.pivot": row[33:40],
            },
            np.zeros(14),
            np.zeros(14),
            np.zeros(15),
        )
        for row in rows
    ]
    g1 = build_robot("UnitreeG1", config=G1RobotConfig(0), dry_run=True)
    g1.connect()
    try:
        g1.reset()
        state = g1.get_observation()["body"]["proprio"]
        for offset, pose in zip(
            (0, 9), solver.solve_fk_base(np.zeros(14), np.zeros(15)), strict=True
        ):
            np.testing.assert_allclose(
                state[offset : offset + 9], kinematics.xyzrpy_to_xyz6d(pose), atol=1e-7
            )
        for row, reference in zip(rows, expected, strict=True):
            result = g1.send_action({"body": decode_action(row, 40, True)})["body"]
            for key in (
                "left_arm",
                "right_arm",
                "tau",
                "pivot",
                "left_gripper",
                "right_gripper",
            ):
                np.testing.assert_allclose(
                    result[f"action.{key}"],
                    reference[f"action.{key}"],
                    rtol=0,
                    atol=1e-7,
                )
        assert solver.fallback_count_waist == count
        assert not bench.sent
    finally:
        g1.disconnect()
