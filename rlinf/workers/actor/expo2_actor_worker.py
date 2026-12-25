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
from rlinf.data.schema.elastic_rollout import PolicyVersion, RolloutReady
from rlinf.hybrid_engines.weight_syncer import WeightSyncer
from rlinf.models.embodiment.starvla.expo2_ft import ReplayTrainer
from rlinf.utils.utils import collect_param_names_need_sync
from rlinf.workers.actor.collector_actor_worker import DataCollectorActorWorker
from rlinf.workers.actor.elastic_weights import ElasticWeightSender


class Expo2ActorWorker(ElasticWeightSender, DataCollectorActorWorker):
    """Train directly on the same episodes that DAgger archives."""

    def init_worker(self) -> tuple[str, PolicyVersion]:
        """Restore the actor before any robot session is admitted."""
        cfg = self.cfg
        model = OmegaConf.merge(
            cfg.rollout.model, {"backbone_backend": "eager", "action_head_graph": None}
        )
        super().init_worker()
        self.weight_syncer = WeightSyncer.create(cfg.weight_syncer)
        self.trainer = ReplayTrainer(model, cfg.ft)
        learner = self.trainer.learner
        return learner.improvement.base_fingerprint, self._publication(learner.step)

    def _publication(self, step: int) -> PolicyVersion:
        return PolicyVersion(step, final=step >= self.cfg.ft.runner.max_steps)

    def _on_episode(self, episode: LeRobotEpisode) -> PolicyVersion | None:
        runner = self.cfg.ft.runner
        if self.trainer.learner.step >= runner.max_steps:
            return None
        if self.trainer.online.append(episode, self.cfg.ft.data.replay_episodes):
            step = self.trainer.train(runner.updates_per_episode, self.log_info)
            return self._publication(step)
        return None

    async def sync_model_to_rollout(
        self,
        targets: tuple[RolloutReady, ...] | None = None,
        *,
        patch_metadata: dict | None = None,
    ) -> None:
        """Stream one actor step to the replicas at their batch boundary."""
        group = self.cfg.rollout.group_name

        async def send(bucket):
            await self.send(bucket, group, 0, async_op=True).async_wait()

        learner = self.trainer.learner
        state = learner.weights.state_dict()
        if not self.weight_syncer.sender_initialized():
            self.param_names_need_sync = collect_param_names_need_sync(learner.weights)
        if targets is not None:
            await self._sync_to_replicas(
                targets, state, self.param_names_need_sync, learner.step, patch_metadata
            )
            return
        if not self.weight_syncer.sender_initialized():
            await self.weight_syncer.init_sender(
                state, self.param_names_need_sync, send
            )
        await self.weight_syncer.sync(state, send, learner.step)

    def finish(self) -> None:
        """Flush the archive and the final checkpoint."""
        try:
            super().finish()
        finally:
            self.trainer.close()
