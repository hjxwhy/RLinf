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


"""Online EXPO²-FT weight receiver for the elastic rollout."""

from rlinf.workers.rollout.hf.async_huggingface_worker import (
    AsyncMultiStepRolloutWorker,
)


class Expo2RolloutWorker(AsyncMultiStepRolloutWorker):
    """Install online EXPO²-FT updates between inference calls."""

    def init_worker(self) -> str:
        """Build the receiver while keeping the original base policy active."""
        from rlinf.models.embodiment.starvla.expo2_ft import (
            UnitreeExpo2,
            improvement_config,
        )

        super().init_worker()
        cfg = self.cfg.ft
        device = next(self.hf_model.model.flow_head.parameters()).device
        self.weights = UnitreeExpo2.build_modules(
            self.hf_model, improvement_config(cfg), cfg.algorithm.trainable_blocks
        )
        self.weights.to(device).eval()
        return self.weights["improvement"].base_fingerprint

    def _rollout_state_dict(self):
        return self.weights.state_dict()

    async def sync_model_from_actor(self) -> int:
        """Receive a complete staged update between inference batches."""

        if not self.weight_syncer.receiver_initialized():
            await self.weight_syncer.init_receiver(
                self.weights.state_dict(), self._recv_weight_bucket
            )
        self.version = await self.weight_syncer.apply(
            self.weights, self._recv_weight_bucket
        )
        # The base policy acts alone until the first optimizer update.
        if self.version:
            self.hf_model.model.expo2_ft = self.weights["improvement"]
        return self.version
