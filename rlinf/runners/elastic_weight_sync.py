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


"""Coordinate online weight publication independently of the policy and learner."""

import time

from rlinf.data.schema.elastic_rollout import (
    PatchReady,
    PolicyVersion,
    RolloutReady,
    SyncWeights,
)
from rlinf.scheduler import Channel, WorkerGroup


class ElasticWeightSync:
    """Track one batch-boundary receipt per rollout generation."""

    def __init__(
        self, actor: WorkerGroup, rollout: WorkerGroup, *, no_wait: bool = False
    ):
        self.actor = actor
        self.rollout = rollout
        self._pending: dict[RolloutReady, SyncWeights] = {}
        self._ack = None
        self._no_wait = no_wait
        self._sending = None
        self._metadata: dict | None = None
        self._cohort: frozenset[RolloutReady] = frozenset()

    def drain(self) -> None:
        """Finish any outstanding patch before teardown or the next publication."""
        if self._sending is not None:
            self._sending.wait()
            self._sending = None

    @property
    def receipt_ready(self) -> bool:
        """A delayed receiver can consume the next publication."""
        return self._ack is not None and self._ack.done()

    def publish(
        self,
        update: PolicyVersion,
        requests: Channel,
        episodes: Channel,
        base_fingerprint: str | None = None,
    ) -> None:
        """Publish at a training boundary, including the initial step zero."""
        # Coalesce before issuing markers. An acknowledged marker obligates
        # the actor to send exactly one payload to that replica.
        if self._sending is not None and not self._sending.done():
            return
        self.drain()
        # Seal the cohort before sending any weights. A pending marker already
        # stops the receiver at a batch boundary, even across several updates.
        episodes.put(update)
        targets = set(episodes.get(key=PolicyVersion))
        live = {
            RolloutReady(w.rank, w.generation) for w in self.rollout.worker_info_list
        }
        self._pending = {r: marker for r, marker in self._pending.items() if r in live}
        issued = (targets & live) - self._pending.keys()
        for target in issued:
            marker = SyncWeights(target, base_fingerprint, update.step)
            requests.put(marker, key=target.rank)
            self._pending[target] = marker

        # Wait briefly for new receivers. Keep a single outstanding get for
        # stragglers rather than re-queuing markers on an unresponsive worker.
        prepared = []
        deadline = time.monotonic() + 0.2
        while self._pending or self.receipt_ready:
            if self._ack is None:
                self._ack = requests.get(key=SyncWeights, async_op=True)
            if not self._ack.done():
                if not issued or time.monotonic() >= deadline:
                    break
                time.sleep(0.001)
                continue
            receipt = self._ack.wait()
            self._ack = None
            marker = receipt.marker if isinstance(receipt, PatchReady) else receipt
            # A duplicated receipt for an older step must not start a new send.
            if self._pending.get(marker.target) == marker:
                if isinstance(receipt, PatchReady):
                    if (
                        self._metadata is not None
                        and receipt.metadata != self._metadata
                    ):
                        raise ValueError(
                            f"Rollout {marker.target} has a different patch tensor layout"
                        )
                    self._metadata = receipt.metadata
                issued.discard(marker.target)
                del self._pending[marker.target]
                prepared.append(marker.target)
        if not prepared:
            return
        # A slow but live replica can miss a patch too. Compare the actual
        # participants, including their generations, not just the placement.
        cohort = frozenset(prepared)
        rebase = self._metadata is not None and cohort != self._cohort
        self._cohort = cohort
        if rebase:
            self.actor.sync_model_to_rollout(
                tuple(prepared), patch_metadata=self._metadata
            ).wait()
        elif self._no_wait and self._metadata is not None:
            # Finish the FSDP collectives on every rank before scheduling
            # training. Only the immutable patch transfer runs in parallel.
            self.actor.sync_model_to_rollout(tuple(prepared), background=True).wait()
            self._sending = self.actor.wait_weight_send()
        else:
            self.actor.sync_model_to_rollout(tuple(prepared)).wait()
