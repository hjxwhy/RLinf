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


"""Read historical robot replay archives."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np


class RobotReplay:
    """Read historical G1 NPZ archives."""

    @staticmethod
    def read(path: Path) -> Iterator[dict[str, Any]]:
        """Yield executed chunks with sparse rewards and terminal flags per step."""
        outcome = json.loads((path / "outcome.json").read_text())
        for i in range(outcome["chunks"]):
            with np.load(path / f"{i:06d}.npz", allow_pickle=False) as data:
                chunk = dict(data)
            n = len(chunk["prediction"])
            rewards = np.zeros(n, dtype=np.float32)
            terminated = np.zeros(n, dtype=bool)
            truncated = np.zeros(n, dtype=bool)
            if i == outcome["chunks"] - 1:
                success = outcome["success"]
                rewards[-1] = float(bool(success))
                terminated[-1] = success is not None
                truncated[-1] = success is None
            yield dict(
                chunk, rewards=rewards, terminated=terminated, truncated=truncated
            )
