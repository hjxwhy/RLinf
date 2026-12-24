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


"""H-step replay for fine-tuning on completed RLinf LeRobot episodes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rlinf.data.datasets.dagger.lerobot_io import LeRobotEpisode
from rlinf.utils.logging import get_logger


@dataclass
class ChunkTransition:
    """Observation before execution, actual actions, and sparse H-step backup."""

    observation: dict[str, Any]
    actions: np.ndarray
    reward: float
    discount: float
    next_observation: dict[str, Any] | None


class ChunkReplay:
    """Index full chunks without crossing a task, segment, or episode boundary."""

    def __init__(self, horizon: int, gamma: float):
        if horizon < 1 or not 0 < gamma <= 1:
            raise ValueError(
                f"Expected H >= 1 and gamma in (0,1], got {horizon}, {gamma}"
            )
        self.horizon = horizon
        self.gamma = gamma
        self.shards: set[Path] = set()
        self._windows: list[tuple[LeRobotEpisode, int]] = []
        self._successes: list[int] = []
        self._episode_sizes: list[int] = []

    def __len__(self) -> int:
        return len(self._windows)

    @property
    def successes(self) -> int:
        """Number of windows eligible for success-only base fine-tuning."""
        return len(self._successes)

    def refresh(self, root: Path) -> int:
        """Add newly finalized rank shards, or one standalone LeRobot dataset."""
        paths = (
            [root]
            if (root / "meta/info.json").is_file()
            else sorted(root.glob("rank_*/id_*"))
        )
        added = 0
        for path in paths:
            path = path.resolve()
            if path in self.shards or path.name.endswith(".partial"):
                continue
            for episode in LeRobotEpisode.read_shard(path):
                added += self._index(episode)
            self.shards.add(path)
        return added

    def append(self, episode: LeRobotEpisode, capacity: int) -> bool:
        """Admit a complete live episode and evict the oldest as a unit."""
        if capacity < 1 or self.shards:
            raise ValueError(
                "Expected a positive capacity and a dedicated online replay."
            )
        previous = len(self)
        if not self._index(episode):
            return False
        self._episode_sizes.append(len(self) - previous)
        while len(self._episode_sizes) > capacity:
            removed = self._episode_sizes.pop(0)
            del self._windows[:removed]
            self._successes = [i - removed for i in self._successes if i >= removed]
        return True

    def _index(self, episode: LeRobotEpisode) -> int:
        table = episode.table
        done = np.asarray(table["done"].to_pylist(), dtype=bool).reshape(-1)
        if len(table) < self.horizon or not done[-1]:
            get_logger().warning(
                "Skipping short or unlabeled episode in %s", episode.path
            )
            return 0
        if done[:-1].any() or not np.array_equal(
            table["frame_index"].to_numpy(), np.arange(len(table))
        ):
            raise ValueError(f"Expected one contiguous episode in {episode.path}")
        success = bool(np.asarray(table["is_success"][-1].as_py()).item())
        # Include t+H in the continuity check unless the final command terminates.
        starts = np.arange(len(table) - self.horizon + 1)
        for key in ("task_index", "segment_id"):
            if key in table.column_names:
                values = table[key].to_numpy()
                changes = np.cumsum(np.r_[False, values[1:] != values[:-1]])
                ends = np.minimum(starts + self.horizon, len(table) - 1)
                starts = starts[changes[starts] == changes[ends]]
        if success:
            self._successes.extend(range(len(self), len(self) + len(starts)))
        self._windows.extend((episode, int(i)) for i in starts)
        return int(len(starts) > 0)

    def __getitem__(self, index: int) -> ChunkTransition:
        episode, start = self._windows[index]
        end = start + self.horizon
        terminal = end == len(episode.table)
        frame = episode.frame(start)
        actions = episode.table["actions"].slice(start, self.horizon).to_pylist()
        # is_success labels all frames. Only the last step earns the sparse reward.
        reward = (
            float(np.asarray(episode.table["is_success"][-1].as_py()).item())
            if terminal
            else 0.0
        )
        return ChunkTransition(
            frame,
            np.asarray(actions, dtype=np.float32),
            reward * self.gamma ** (self.horizon - 1),
            0.0 if terminal else self.gamma**self.horizon,
            None if terminal else episode.frame(end),
        )

    def sample(self, size: int, success_only: bool = False) -> list[ChunkTransition]:
        """Sample replay starts uniformly with replacement."""
        count = self.successes if success_only else len(self)
        if not count:
            raise ValueError(
                f"No eligible replay chunks with success_only={success_only}"
            )
        indices = np.random.randint(count, size=size)
        return [self[self._successes[i] if success_only else i] for i in indices]


def sample_mixed(
    offline: ChunkReplay,
    online: ChunkReplay,
    ratio: float,
    size: int,
    success_only: bool = False,
) -> list[ChunkTransition]:
    """Draw from the available sources, including success-only supervision."""
    # Stochastic rounding preserves the configured fraction even for B=1.
    available = [r.successes if success_only else len(r) for r in (offline, online)]
    if not any(available):
        return []
    if not all(available):
        return (offline if available[0] else online).sample(size, success_only)
    count = int(size * ratio + np.random.random())
    return offline.sample(count, success_only) + online.sample(
        size - count, success_only
    )
