# Copyright 2025 The RLinf Authors.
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

import asyncio
from typing import Optional

from omegaconf.omegaconf import DictConfig
from ray.exceptions import RayActorError

from rlinf.data.schema.elastic_rollout import (
    PatchReady,
    RequestShard,
    RolloutJoining,
    RolloutReady,
    RolloutResult,
    SyncWeights,
)
from rlinf.data.schema.embodied_types import EndOfStream, EnvProducer, PolicyInput
from rlinf.hybrid_engines.weight_syncer import PatchWeightSyncer
from rlinf.scheduler import Channel, ComponentPlacement, Worker
from rlinf.scheduler.worker.routing import CommMapper
from rlinf.scheduler.worker.worker_group import WorkerSetupError
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker


class AsyncMultiStepRolloutWorker(MultiStepRolloutWorker):
    @staticmethod
    def recovery_options(cfg: DictConfig) -> dict:
        """Restart inference replicas independently on actor or node loss."""
        if not cfg.runner.get("enable_elastic_rollout", False):
            return {}
        return {
            "max_restarts": -1,
            "max_func_retries": -1,
            "retry_exceptions": (RayActorError, ConnectionError, TimeoutError),
        }

    def __init__(self, cfg: DictConfig, placement: Optional[ComponentPlacement] = None):
        super().__init__(cfg, placement)
        self._generate_task: asyncio.Task = None
        self.staleness_threshold = cfg.algorithm.get("staleness_threshold", None)
        assert not self.enable_offload, (
            "Offload not supported in AsyncMultiStepRolloutWorker"
        )

        self._background_weight_sync_active = self.cfg.actor.get(
            "sync_weight_no_wait", False
        )
        self._weight_sync_requested = False
        self._weight_sync_work = None
        self._weight_sync_apply_total = 0
        self._weight_sync_coalesced_total = 0
        self._weight_sync_request_total = 0

    @Worker.timer("rollout/generate")
    async def generate(
        self,
        input_channel: Channel,
        output_channel: Channel,
        actor_channel: Channel,
        metric_channel: Channel | None,
    ):
        assert self._generate_task is None, (
            "generate task is not None but generate function is called."
        )
        self._generate_task = asyncio.create_task(
            self._generate(input_channel, output_channel, actor_channel, metric_channel)
        )
        try:
            await self._generate_task
        except asyncio.CancelledError:
            pass

    async def _init_replica(self, actor_channel: Channel) -> None:
        self._base_fingerprint = self.init_worker()
        self._publication = -1
        await actor_channel.put(
            RolloutJoining(self._replica), async_op=True
        ).async_wait()

    def _rollout_state_dict(self):
        return self.hf_model.state_dict()

    async def _receive_publication(
        self, update: SyncWeights, requests: Channel, actor: Channel
    ) -> None:
        if (
            update.base_fingerprint is not None
            and update.base_fingerprint != self._base_fingerprint
        ):
            raise WorkerSetupError(
                "Actor and rollout have different base weights or normalization."
            )
        # Publication numbers order commands. Algorithms may legitimately
        # publish several times with the same internal model version.
        if update.version <= self._publication:
            return
        receipt = update
        if (
            isinstance(self.weight_syncer, PatchWeightSyncer)
            and not self.weight_syncer.receiver_initialized()
        ):
            metadata = self.weight_syncer.prepare_replica(self._rollout_state_dict())
            receipt = PatchReady(update, metadata)
        await requests.put(receipt, key=SyncWeights, async_op=True).async_wait()
        await self.sync_model_from_actor()
        self._publication = update.version
        await actor.put(self._replica, async_op=True).async_wait()

    async def _generate(
        self,
        input_channel: Channel,
        output_channel: Channel,
        actor_channel: Channel,
        metric_channel: Channel | None,
    ):
        elastic = self.cfg.runner.get("enable_elastic_env", False)
        if elastic:
            self._elastic_writes = []
            if self.cfg.runner.get("enable_elastic_rollout", False):
                # Only generate is replayed. Load the policy before advertising this inbox.
                self._replica = RolloutReady(self._rank, self.generation)
                self._shard_results = {}
                # A blocked get from the previous incarnation must not steal
                # the replacement's first request. No new work targets us yet.
                await input_channel.remove_key(
                    self._rank, async_op=True, cancel_pending_gets=True
                ).async_wait()
                await self._init_replica(actor_channel)
            self._producers: dict[int, EnvProducer] = {}
            self._next_step: dict[int, int] = {}
            # _fill_batch counts requests. One vectorized source can supply many rows.
            env_count = self.placement.get_world_size("env")
            rollout_count = self.placement.get_world_size("rollout")
            self._row_limit = max(1, self.train_batch_size // rollout_count)
            self._request_limit = self._row_limit
            if self.train_batch_size > env_count:
                self._request_limit = len(
                    CommMapper.get_src_ranks(
                        self.train_batch_size, env_count, rollout_count, self._rank
                    )
                )
        while True:
            if self._background_weight_sync_active:
                await self._poll_background_weight_sync()
            await self.wait_if_stale()

            if elastic:
                completed = await self._serve_elastic(
                    input_channel, output_channel, actor_channel
                )
            else:
                await self.generate_one_step(
                    input_channel, output_channel, actor_channel
                )
                completed = self.train_trajectories_per_step
            if completed is None:
                return
            if self.finished_episodes is not None:
                self.finished_episodes += completed
            if not completed:
                continue
            rollout_metrics = {
                f"time/rollout/{key}": value
                for key, value in self.pop_execution_times().items()
            }
            if metric_channel is not None:
                metric_channel.put(
                    {"rank": self._rank, "time": rollout_metrics}, async_op=True
                )

    async def _serve_elastic(
        self, requests: Channel, replies: Channel, actor: Channel
    ) -> int | None:
        """Serve independent FIFO streams without waiting for a missing producer."""
        first = await self._take_decoupled_shard(requests, self._rank, None)
        items = await self._fill_batch(
            requests,
            self._rank,
            first,
            self._request_limit,
            self.cfg.rollout.get("batch_window_ms", 3) / 1000,
        )
        batch: list[PolicyInput] = []
        ranks: set[int] = set()
        completed = 0
        rows = 0

        async def flush() -> None:
            nonlocal rows
            if batch:
                self._serve_policy_inputs(batch, replies, actor, 0)
                batch.clear()
                ranks.clear()
                rows = 0
            if self._shard_results is not None:
                for result in self._shard_results.values():
                    self._elastic_writes.append(actor.put(result, async_op=True))
                self._shard_results.clear()
            for work in self._elastic_writes:
                await work.async_wait()
            self._elastic_writes.clear()

        for item in items:
            if isinstance(item, EndOfStream):
                await flush()
                return None
            if isinstance(item, SyncWeights):
                # A coalesced batch can straddle the update marker. Finish all
                # earlier forwards before allowing the receiver to mutate weights.
                if item.target == self._replica:
                    await flush()
                    await self._receive_publication(item, requests, actor)
                continue
            if isinstance(item, EnvProducer):
                await flush()
                previous = self._producers.get(item.rank)
                if previous is not None:
                    if item.generation <= previous.generation:
                        continue
                    # Retire pending gets locally. A wake-up packet could reach the new worker.
                    await replies.remove_key(
                        (previous, self._rank), async_op=True, cancel_pending_gets=True
                    ).async_wait()
                self._producers[item.rank] = item
                await replies.put(
                    self._next_step.get(item.rank, self.global_step),
                    key=(item, self._rank),
                    async_op=True,
                ).async_wait()
                continue

            if isinstance(item, RequestShard):
                if item.target != self._replica:
                    continue
                result = RolloutResult.for_shard(item, self.version)
                item = item.request
                rank = result.source.key.env_rank
                # Several logical slots can land on one survivor. Bound by
                # rows and keep each producer unique within a forward batch.
                if (
                    rank in ranks
                    or item.is_last
                    or rows + result.source.size > self._row_limit
                ):
                    await flush()
                self._shard_results[rank] = result
                rows += result.source.size
            else:
                key = item.request_key
                rank = key.env_rank
                if self._producers.get(rank) != key.producer:
                    continue
                if rank in ranks or item.is_last:
                    await flush()
                self._next_step[rank] = key.step_id + 1
            request = self._decompress_policy_input(item)
            if item.is_last:
                self._publish_final_inputs([request], [rank], actor)
                if self._shard_results is not None:
                    await flush()
                completed += sum(request.request_sizes)
            else:
                ranks.add(rank)
                batch.append(request)
        await flush()
        return completed

    async def wait_if_stale(self) -> None:
        if self.staleness_threshold is None:
            return
        assert self.finished_episodes is not None, (
            "finished_episodes should be initialized."
        )
        while True:
            capacity = (
                self.staleness_threshold + self.version + 1
            ) * self.train_trajectories_per_step
            if self.finished_episodes + self.train_trajectories_per_step <= capacity:
                break
            await asyncio.sleep(0.01)

    async def _shutdown(self, unregister: bool = True) -> None:
        """Stop the replayable receive loop before dismantling its P2P links."""
        if self._shard_results is not None:
            self.stop()
            await asyncio.gather(self._generate_task, return_exceptions=True)
            for task in self.decoupled_inflight_get_tasks.values():
                task.cancel()
            await asyncio.gather(
                *self.decoupled_inflight_get_tasks.values(), return_exceptions=True
            )
        super()._shutdown(unregister=unregister)

    def stop(self):
        if self._generate_task is not None and not self._generate_task.done():
            self._generate_task.cancel()
        if self._evaluate_task is not None and not self._evaluate_task.done():
            self._evaluate_task.cancel()

    async def _recv_and_apply_actor_sync(self) -> int:
        await super().sync_model_from_actor()
        return self.version

    def _start_background_weight_sync_if_needed(self):
        if (
            not self._background_weight_sync_active
            or not self._weight_sync_requested
            or self._weight_sync_work is not None
        ):
            return

        self._weight_sync_requested = False
        self._weight_sync_work = asyncio.create_task(self._recv_and_apply_actor_sync())

    async def _finish_background_weight_sync(self, work: asyncio.Task) -> int:
        """Await one apply task and retire it exactly once.

        Both the poll loop and an outstanding request can await the same task,
        so only the caller that still sees it as the active one retires it.
        """
        applied_version = await work
        if self._weight_sync_work is work:
            self._weight_sync_work = None
            self._weight_sync_apply_total += 1
            self._start_background_weight_sync_if_needed()
        return applied_version

    @Worker.timer("rollout/poll_weight_sync")
    async def _poll_background_weight_sync(self):
        self._start_background_weight_sync_if_needed()
        work = self._weight_sync_work
        if work is None:
            return

        if not work.done():
            return

        await self._finish_background_weight_sync(work)

    @Worker.timer("rollout/request_weight_sync")
    async def request_actor_sync_model(self) -> int:
        """Request a background sync and return once its weights are applied.

        The RPC is still asynchronous to the runner: calling it returns a
        ``WorkerGroupFuncResult`` immediately. Keeping this coroutine alive
        until rollout-side application finishes is what makes that result a
        truthful completion signal, which the runner relies on to coalesce
        requests, to switch back to a blocking sync, and to drain at teardown.

        Returns:
            The model version applied by the time this request finishes.
        """
        assert self._background_weight_sync_active, (
            "Background weight sync requires actor.sync_weight_no_wait=true."
        )
        self._weight_sync_request_total += 1
        if self._weight_sync_requested or self._weight_sync_work is not None:
            self._weight_sync_coalesced_total += 1

        # Wait out the applies already owed: one for a task in flight, one for a
        # request that has not started yet, plus this request when it is new.
        pending_apply_count = int(self._weight_sync_work is not None) + int(
            self._weight_sync_requested
        )
        if not self._weight_sync_requested:
            self._weight_sync_requested = True
            pending_apply_count += 1
        target_apply_total = self._weight_sync_apply_total + pending_apply_count

        self._start_background_weight_sync_if_needed()
        while self._weight_sync_apply_total < target_apply_total:
            work = self._weight_sync_work
            assert work is not None, (
                "A requested background weight sync has no active apply task."
            )
            await self._finish_background_weight_sync(work)

        return self.version
