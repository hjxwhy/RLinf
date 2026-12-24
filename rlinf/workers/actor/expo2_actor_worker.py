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


"""Actor-side online EXPO²-FT replay, archival and weight publication."""

from omegaconf import OmegaConf

from rlinf.data.datasets.dagger.lerobot_io import LeRobotEpisode
from rlinf.hybrid_engines.weight_syncer import WeightSyncer
from rlinf.models.embodiment.starvla.expo2_ft import ReplayTrainer
from rlinf.utils.utils import collect_param_names_need_sync
from rlinf.workers.actor.collector_actor_worker import DataCollectorActorWorker


class Expo2ActorWorker(DataCollectorActorWorker):
    """Train directly on the same episodes that DAgger archives."""

    def init_worker(self) -> tuple[str, int]:
        """Restore the actor before any robot session is admitted."""
        cfg = self.cfg
        model = OmegaConf.merge(
            cfg.rollout.model, {"backbone_backend": "eager", "action_head_graph": None}
        )
        super().init_worker()
        self.weight_syncer = WeightSyncer.create(cfg.weight_syncer)
        self.trainer = ReplayTrainer(model, cfg.ft)
        learner = self.trainer.learner
        return learner.improvement.base_fingerprint, learner.step

    def _on_episode(self, episode: LeRobotEpisode) -> int | None:
        runner = self.cfg.ft.runner
        if self.trainer.learner.step >= runner.max_steps:
            return None
        if self.trainer.online.append(episode, self.cfg.ft.data.replay_episodes):
            return self.trainer.train(runner.updates_per_episode, self.log_info)
        return None

    async def sync_model_to_rollout(self) -> None:
        """Publish one immutable actor version, excluding Qwen and optimizer state."""

        async def send(bucket):
            await self.send(
                bucket, self.cfg.rollout.group_name, 0, async_op=True
            ).async_wait()

        learner = self.trainer.learner
        state = learner.weights.state_dict()
        if not self.weight_syncer.sender_initialized():
            names = collect_param_names_need_sync(learner.weights)
            await self.weight_syncer.init_sender(state, names, send)
        await self.weight_syncer.sync(state, send, learner.step)

    def finish(self) -> None:
        """Flush the archive and the final checkpoint."""
        try:
            super().finish()
        finally:
            self.trainer.close()
