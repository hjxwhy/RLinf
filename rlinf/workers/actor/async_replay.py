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


"""Receive trajectories and coordinate replay readiness across async actors."""

import asyncio
import time

import torch

from rlinf.data.storage.replay.buffer import TrajectoryReplayBuffer
from rlinf.scheduler import Channel


class AsyncReplayMixin:
    """Keep the learner responsive when rollout producers disappear."""

    def _recv_rollout_thread_main(self, input_channel: Channel) -> None:
        # Producers can go offline without sending a final shard.
        while not self.should_stop:
            try:
                self._recv_queue.put(input_channel.get_nowait())
            except asyncio.QueueEmpty:
                time.sleep(0.1)

    async def _wait_for_replay_buffer_ready(
        self, min_buffer_size: int, demo_buffer: TrajectoryReplayBuffer | None = None
    ) -> bool:
        """Yield to the runner during elastic warmup so replacements can join."""
        elastic = self.cfg.runner.get("enable_elastic_rollout", False)
        # Zero warmup still requires a nonempty buffer before sampling.
        min_buffer_size = max(1, min_buffer_size)
        while True:
            self._drain_received_trajectories(
                max_trajectories=self.cfg.actor.get("recv_drain_max_trajectories", 1024)
            )
            ready = await self.replay_buffer.is_ready_async(min_buffer_size)
            if elastic:
                if demo_buffer is not None:
                    ready = ready and demo_buffer.is_ready(
                        max(1, self.cfg.algorithm.demo_buffer.min_buffer_size)
                    )
                # All FSDP ranks must skip or enter the optimizer together.
                if self._world_size > 1:
                    flag = torch.tensor(int(ready), device=self.device)
                    torch.distributed.all_reduce(
                        flag, op=torch.distributed.ReduceOp.MIN
                    )
                    ready = bool(flag.item())
                return ready
            if ready:
                return True
            await asyncio.sleep(1)
