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

"""Unitree G1 joint-control tasks."""

from rlinf.envs.real.registry import register_tasks

from .dataset import G1DatasetJointEnv
from .joint import G1JointEnv, G1JointEnvConfig

TASKS = {"G1JointEnv-v1": G1JointEnv, "G1DatasetJointEnv-v1": G1DatasetJointEnv}
_ENTRY_POINTS = register_tasks(__name__, globals(), TASKS)

__all__ = [
    "TASKS",
    "G1DatasetJointEnv",
    "G1JointEnv",
    "G1JointEnvConfig",
    *_ENTRY_POINTS,
]
