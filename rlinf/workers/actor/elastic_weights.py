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


"""Stream native weight updates to a generation-fenced set of replicas."""

import asyncio

from rlinf.data.schema.elastic_rollout import RolloutReady
from rlinf.hybrid_engines.weight_syncer import WeightPatchTransport
from rlinf.scheduler import WorkerAddress
from rlinf.scheduler.channel.channel_worker import (
    GenerationFenceMixin,
    StaleGenerationError,
)
from rlinf.scheduler.connection.async_work import PeerCommunicationError
from rlinf.scheduler.transport.errors import TransportError


class ElasticWeightSender(GenerationFenceMixin):
    """Keep one failed receiver out of the rest of a weight publication."""

    _weight_send: asyncio.Future | None = None

    async def wait_weight_send(self) -> None:
        """Finish the one outstanding patch send before another publication."""
        if self._weight_send is not None:
            try:
                await self._weight_send
            finally:
                self._weight_send = None

    async def _sync_to_replicas(
        self,
        targets: tuple[RolloutReady, ...],
        state: dict,
        names: list[str],
        version: int,
        patch_metadata: dict | None,
        *,
        is_sender: bool = True,
        background: bool = False,
    ) -> None:
        group = self.cfg.rollout.group_name
        peers = set(targets) if is_sender else set()

        async def transfer(target, bucket):
            peer = WorkerAddress(group, target.rank)
            try:
                self._validate_sender_generation(peer, target.generation)
                work = asyncio.create_task(
                    self._transfer(
                        peer,
                        target.generation,
                        lambda: self.send(
                            bucket,
                            group,
                            target.rank,
                            async_op=True,
                            options=self.weight_syncer.comm_options,
                        ),
                    )
                )
                # Fence while the operation is still registered. Cancelling the
                # waiter alone would leave a replayable send on the connection.
                _, pending = await asyncio.wait({work}, timeout=30)
                if pending:
                    self.fence_sender(peer, target.generation + 1)
                await work
            except (
                StaleGenerationError,
                PeerCommunicationError,
                TransportError,
                ConnectionError,
                TimeoutError,
            ) as exc:
                if not isinstance(exc, StaleGenerationError):
                    self.abort_peer_connection(peer, str(exc))
                peers.remove(target)
                self.log_warning(f"Stopped weight transfer to {target}: {exc}")

        async def send(bucket):
            if peers:
                delivery = asyncio.gather(*(transfer(peer, bucket) for peer in peers))
                # Only a completed patch owns its payload independently of the
                # training state. Full buckets may still alias actor parameters.
                if background and isinstance(bucket, WeightPatchTransport):
                    self._weight_send = delivery
                else:
                    await delivery

        # All ranks materialize sharded tensors in the same order, even when
        # only the source rank owns connections to the inference replicas.
        if patch_metadata is not None:
            await self.weight_syncer.sync_full(
                state, names, send, version, patch_metadata, is_sender
            )
            return
        if not self.weight_syncer.sender_initialized():
            await self.weight_syncer.init_sender(
                state, names, send, is_sender=is_sender
            )
        await self.weight_syncer.sync(state, send, version)
