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

"""Online DAgger episode storage shared by collection and training actors."""

import os
import threading
import time
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from rlinf.data.datasets.dagger import RollingLeRobotDataset
from rlinf.data.datasets.dagger.lerobot_io import LeRobotEpisode
from rlinf.data.schema.elastic_rollout import PolicyVersion, SyncRequired
from rlinf.data.schema.embodied_trajectory import TrajectoryCollector
from rlinf.data.storage.lerobot import next_lerobot_shard_id
from rlinf.scheduler import Channel, Worker
from rlinf.scheduler.channel.channel import DEFAULT_KEY
from rlinf.scheduler.channel.hooks import ChannelContext


class OnlineLeRobotMixin:
    """Own the rolling dataset and archive lifecycle for one DAgger actor rank."""

    _streaming_archive = False

    def _init_archive(self) -> None:
        # Actor-side LeRobot archive state for online DAgger training.
        self._next_lerobot_archive_id = 0
        self._pending_archive_path: str | None = None
        self._pending_archive_episodes: list[list[dict]] = []
        self._pending_archive_lock = threading.RLock()
        self._lerobot_archive_error: Exception | None = None
        self._last_lerobot_episode_time: float | None = None

    def _online_lerobot_cfg(self) -> DictConfig:
        return OmegaConf.select(
            self.cfg, "algorithm.dagger.online_lerobot", default=OmegaConf.create({})
        )

    def _build_lerobot_dataset(self) -> None:
        online_lerobot_cfg = self._online_lerobot_cfg()
        lerobot_num_workers = online_lerobot_cfg.get("lerobot_num_workers", 0)
        self._lerobot_resume_num_workers = int(lerobot_num_workers)
        if self._lerobot_resume_num_workers < 0:
            raise ValueError(
                "algorithm.dagger.online_lerobot.lerobot_num_workers must be non-negative."
            )
        self.dataset = RollingLeRobotDataset(
            root_dir=self.cfg.algorithm.dagger.online_lerobot.data_path,
            chunk_size=self.cfg.actor.model.num_action_chunks,
            min_frames=online_lerobot_cfg.get("min_frames", 1),
            wait_interval_s=online_lerobot_cfg.get("wait_interval_s", 10.0),
            require_all_intervene=self.cfg.algorithm.dagger.get(
                "only_save_expert", False
            ),
            window_size=online_lerobot_cfg.get("rolling_lerobot_window_size", None),
            in_memory_mode=True,
            fps=int(
                OmegaConf.select(
                    self.cfg, "algorithm.dagger.online_lerobot.fps", default=10
                )
            ),
        )

    def _current_archive_path(self) -> str:
        if self._pending_archive_path is None:
            self._pending_archive_path = os.path.join(
                self.cfg.algorithm.dagger.online_lerobot.data_path,
                f"rank_{self._rank}",
                f"id_{self._next_lerobot_archive_id}",
            )
        return self._pending_archive_path

    @Worker.timer("append_lerobot_episode")
    def _append_lerobot_episode(self, ep_frames: list[dict]) -> LeRobotEpisode | None:
        """Make an episode available for training and queue it for the next shard."""
        if not ep_frames:
            return
        self._last_lerobot_episode_time = time.monotonic()
        with self._pending_archive_lock:
            if self._lerobot_archive_error is not None:
                raise RuntimeError(
                    "Previous LeRobot archive write failed"
                ) from self._lerobot_archive_error
            archive_path = self._current_archive_path()
            episode = self.dataset.append_episode_to_memory(archive_path, ep_frames)
            self._pending_archive_episodes.append(ep_frames)
            self._next_lerobot_archive_id += 1
            finalize_interval = self._online_lerobot_cfg().get("finalize_interval")
            if finalize_interval is None:
                finalize_interval = 8
            if 0 < finalize_interval <= len(self._pending_archive_episodes):
                self._archive_pending_lerobot_episodes()
            return episode

    @Worker.timer("archive_lerobot_episodes")
    def _archive_pending_lerobot_episodes(self) -> None:
        # Checkpoint flushes and the async receive thread share this buffer.
        with self._pending_archive_lock:
            if self._lerobot_archive_error is not None:
                raise RuntimeError(
                    "Previous LeRobot archive write failed"
                ) from self._lerobot_archive_error
            if not self._pending_archive_episodes or self._pending_archive_path is None:
                return
            try:
                self._write_lerobot_archive(
                    self._pending_archive_path, self._pending_archive_episodes
                )
            except Exception as exc:
                self._lerobot_archive_error = exc
                self._logger.exception(
                    "Online LeRobot archive failed for %s (archive/errors=1)",
                    self._pending_archive_path,
                )
                raise
            self._pending_archive_path = None
            self._pending_archive_episodes.clear()

    def _write_lerobot_archive(
        self, archive_path: str, pending_episodes: list[list[dict]]
    ) -> None:
        """Write and finalize one shard before the caller releases its pending episodes."""
        from rlinf.data.storage.lerobot import LeRobotDatasetWriter

        writer = LeRobotDatasetWriter()
        cfg = self._online_lerobot_cfg()
        writer.create_from_frame(
            archive_path,
            pending_episodes[0][0],
            robot_type=cfg.get("robot_type", "panda"),
            fps=int(cfg.get("fps", 10)),
            streaming=self._streaming_archive,
        )
        for ep_frames in pending_episodes:
            writer.add_episode(ep_frames)
        writer.finalize()


class DataCollectorActorWorker(OnlineLeRobotMixin, Worker):
    """Consume native LeRobot episode shards without a policy or optimizer."""

    _streaming_archive = True

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        self._init_archive()
        self._collector: TrajectoryCollector | None = None

    def init_worker(self) -> tuple[str, PolicyVersion] | None:
        """Reserve fresh shard IDs without loading historical episodes."""
        self._build_lerobot_dataset()
        # A policy update can interrupt reception mid-episode on another robot.
        if self.cfg.runner.get("enable_elastic_rollout", False):
            self._collector = TrajectoryCollector()
            self._collector.setup(ChannelContext(name="Actor", cfg=self.cfg))
        root = Path(self._online_lerobot_cfg().data_path) / f"rank_{self._rank}"
        self._next_lerobot_archive_id = next_lerobot_shard_id(root)
        self.log_info(f"Saving DAgger episodes in {root}")
        return None

    def _on_episode(self, episode: LeRobotEpisode) -> PolicyVersion | None:
        self.log_info(f"Collected {len(episode.table)} frames in {episode.path}")
        return None

    async def recv_rollout_trajectories(
        self, input_channel: Channel
    ) -> PolicyVersion | SyncRequired | None:
        """Receive completed episodes until the producer drains or weights change."""
        while True:
            episodes = await input_channel.get(async_op=True).async_wait()
            if episodes is None or isinstance(episodes, SyncRequired):
                return episodes
            if self._collector is not None:
                episodes = [
                    frames
                    for part in episodes
                    for _, shard in self._collector.collect(part, DEFAULT_KEY)
                    for frames in shard
                ]
            version = None
            for frames in episodes:
                episode = self._append_lerobot_episode(frames)
                if episode is not None:
                    updated = self._on_episode(episode)
                    if updated is not None:
                        version = updated
            if version is not None:
                return version

    def finish(self) -> None:
        """Publish any final partial shard before stopping the actor."""
        self._archive_pending_lerobot_episodes()
