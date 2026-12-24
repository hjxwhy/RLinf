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


"""Run elastic collection until the last operator exits."""

import time
from contextlib import ExitStack

from omegaconf import DictConfig

from rlinf.data.schema.embodied_trajectory import (
    select_trajectory_collector,
    select_trajectory_dispatcher,
)
from rlinf.data.schema.embodied_types import EndOfStream
from rlinf.scheduler import Channel, ErrorPolicy, WorkerGroup
from rlinf.utils.logging import get_logger


class CollectionRunner:
    """Route online episodes to a collector or a learning actor."""

    def __init__(
        self,
        cfg: DictConfig,
        rollout: WorkerGroup,
        env: WorkerGroup,
        actor: WorkerGroup,
    ):
        self.cfg = cfg
        self.rollout = rollout
        self.env = env
        self.actor = actor
        self.logger = get_logger()

    def _sync(self, version: int) -> None:
        recv = self.rollout.sync_model_from_actor()
        send = self.actor.sync_model_to_rollout()
        send.wait()
        applied = recv.wait()[0]
        if applied != version:
            raise RuntimeError(f"Expected rollout version {version}, got {applied}")
        self.logger.info(f"Rollout version {applied}")

    def _shutdown_env(self) -> None:
        try:
            self.env.shutdown()
        except TimeoutError:
            self.logger.warning("Retrying incomplete environment shutdown")
            self.env.shutdown()

    def run(self) -> None:
        """Drain requests, then episodes, before closing the archive."""
        with ExitStack() as stack:
            requests = Channel.create("Rollout")
            stack.callback(requests.close)
            replies = Channel.create("Env")
            stack.callback(replies.close)
            episodes = Channel.create(
                "Actor",
                node_rank=0,
                collector=select_trajectory_collector(self.cfg),
                dispatcher=select_trajectory_dispatcher(self.cfg),
                cfg=self.cfg,
                producers=[self.rollout],
                consumers=[self.actor],
            )
            stack.callback(episodes.close)
            stack.callback(self.actor.shutdown)
            stack.callback(self.rollout.shutdown)
            stack.callback(self._shutdown_env)

            rollout_fingerprint = self.rollout.init_worker().wait()[0]
            initial_weights = self.actor.init_worker().wait()[0]
            stack.callback(lambda: self.actor.finish().wait())
            if initial_weights is not None:
                fingerprint, version = initial_weights
                if rollout_fingerprint != fingerprint:
                    raise ValueError(
                        "Actor and rollout have different base weights or normalization."
                    )
                if version:
                    self._sync(version)

            receiving = self.actor.recv_rollout_trajectories(episodes)
            generating = self.rollout.generate(requests, replies, episodes, None)
            interacting = self.env.on_error(ErrorPolicy.RECOVER_OR_PRUNE).interact(
                replies, requests, None, None
            )
            while not interacting.done():
                if generating.done():
                    generating.wait()
                    raise RuntimeError("Rollout stopped before the environments.")
                if receiving.done():
                    version = receiving.wait()[0]
                    if version is None:
                        raise RuntimeError("Actor stopped before the environments.")
                    self._sync(version)
                    receiving = self.actor.recv_rollout_trajectories(episodes)
                time.sleep(0.05)
            interacting.wait()

            # Each env has acknowledged its last request. Only the shared rollout
            # can still enqueue episodes, including a final manual label.
            requests.put(EndOfStream(), key=0)
            generating.wait()
            episodes.put(EndOfStream())
            while receiving.wait()[0] is not None:
                receiving = self.actor.recv_rollout_trajectories(episodes)
