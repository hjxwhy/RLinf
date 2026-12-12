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

"""Unitree G1 resource and local whole-body connection."""

from __future__ import annotations

from dataclasses import dataclass

from ..discovery import RobotConfig
from ..robot import Robot


@dataclass
class G1RobotConfig(RobotConfig):
    """DDS interface and combined camera endpoint on the G1 worker."""

    net: str = "eth0"
    domain_id: int = 0
    image_server: str = "127.0.0.1"
    image_port: int = 5555


class G1Robot(Robot):
    """One G1 uses a single joint command publisher in the env process."""

    ROBOT_TYPE = "UnitreeG1"

    @classmethod
    def build(
        cls,
        *,
        config: G1RobotConfig,
        dry_run: bool = True,
        command_timeout: float = 0.5,
        camera_max_age: float = 0.25,
    ) -> G1Robot:
        """Declare the robot without opening DDS or importing vendor SDKs."""
        from ..parts.arms.unitree_g1 import G1Connection

        return cls(body=G1Connection(config, dry_run, command_timeout, camera_max_age))


G1Robot.register_type(G1RobotConfig)
