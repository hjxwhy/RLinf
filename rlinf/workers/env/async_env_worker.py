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
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from http import HTTPStatus
from typing import Any

from aiohttp import ClientConnectionError
from omegaconf.omegaconf import DictConfig
from ray.exceptions import RayActorError

from rlinf.data.schema.elastic_rollout import (
    Probe,
    Register,
    ReplyQueue,
    RequestShard,
    RolloutReady,
    RolloutResult,
    Status,
)
from rlinf.data.schema.embodied_types import EnvProducer, PolicyInput
from rlinf.envs.serving.client import EnvShardMismatchError
from rlinf.scheduler import Channel, Worker
from rlinf.scheduler.connection.async_work import AsyncRouteWork
from rlinf.scheduler.connection.http import RPCError
from rlinf.scheduler.transport.errors import TransportError
from rlinf.scheduler.worker.routing import CommMapper, RouteEntry, RoutePlan
from rlinf.scheduler.worker.worker_group import WorkerSetupError
from rlinf.workers.env.env_worker import EnvWorker


@dataclass
class _PendingRequest:
    sequence: int
    inputs: dict[int, PolicyInput]
    targets: dict[int, set[RolloutReady]]
    write: Any = None


class AsyncEnvWorker(EnvWorker):
    @staticmethod
    def recovery_options(cfg: DictConfig) -> dict:
        """Replay interact on its original rank after a worker or device disconnect."""
        if not cfg.runner.get("enable_elastic_env", False):
            return {}
        return {
            "max_restarts": -1,
            "max_func_retries": -1,
            "retry_exceptions": (RayActorError, ConnectionError, TimeoutError),
        }

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        self._interact_task: asyncio.Task = None
        self._recover_rollout = cfg.runner.get("enable_elastic_rollout", False)
        assert not (self.train_enable_offload or self.eval_enable_offload), (
            "Offload not supported in AsyncEnvWorker"
        )

    def init_worker(self) -> None:
        """Defer independent devices to the call replayed after a worker loss."""
        if not self.elastic_env:
            super().init_worker()

    @Worker.timer("interact")
    async def interact(
        self,
        input_channel: Channel,
        rollout_channel: Channel,
        reward_channel: Channel | None,
        metric_channel: Channel | None,
    ):
        assert self._interact_task is None or self._interact_task.done(), (
            "Previous interact task is still running while a new interact call is made."
        )
        self._interact_task = asyncio.create_task(
            self._interact(
                input_channel,
                rollout_channel,
                reward_channel,
                metric_channel,
            )
        )
        try:
            await self._interact_task
        except (ClientConnectionError, RPCError, TransportError) as exc:
            # Discovery wraps connection failures, established clients raise them directly.
            if self.elastic_env and (
                isinstance(exc, ClientConnectionError)
                or exc.status
                in (HTTPStatus.SERVICE_UNAVAILABLE, HTTPStatus.GATEWAY_TIMEOUT)
                or isinstance(
                    exc.__cause__,
                    (ClientConnectionError, ConnectionError, TimeoutError),
                )
            ):
                raise ConnectionError(str(exc)) from None
            raise
        except asyncio.CancelledError:
            pass

    def _build_elastic_routes(self) -> None:
        # Use the assigned slots even when a lower rank is temporarily missing.
        env_count = self._component_placement.get_world_size("env")
        rollout_count = self._component_placement.get_world_size("rollout")
        env = self.worker_address.root_group_name
        rollout = self.cfg.rollout.group_name
        if self.train_num_envs_per_stage == 1:
            # Individual devices need no divisibility between the two groups.
            peers = [(self._rank % rollout_count, 1)]
        else:
            peers = CommMapper.get_dst_ranks(
                self.train_batch_size, env_count, rollout_count, self._rank
            )
        self._request_plan = RoutePlan(
            src_group_name=env,
            dst_group_name=rollout,
            src_rank=self._rank,
            dst_rank=None,
            src_world_size=env_count,
            dst_world_size=rollout_count,
            tag="policy",
            route_key=None,
            entries=[RouteEntry(rank, size, rank) for rank, size in peers],
        )
        self._reply_plan = RoutePlan(
            src_group_name=rollout,
            dst_group_name=env,
            src_rank=None,
            dst_rank=self._rank,
            src_world_size=rollout_count,
            dst_world_size=env_count,
            tag="policy",
            route_key=None,
            entries=[
                RouteEntry(rank, size, (self._producer, rank)) for rank, size in peers
            ],
        )

    async def _control(self, packet: Register | Probe) -> Status:
        # Control traffic uses a separate queue. Never cancel or duplicate an
        # outstanding P2P action get when probing an overdue inference.
        await asyncio.wait_for(
            self._commits.put(packet, async_op=True).async_wait(), 30
        )
        return await asyncio.wait_for(
            self._commits.get(key=self._control_key, async_op=True).async_wait(), 30
        )

    async def _register_stream(self, commits: Channel, requests: Channel) -> None:
        self._commits = commits
        self._requests = requests
        self._sequence = 0
        self._control_key = ReplyQueue(self._producer, self.worker_address.get_name())
        sizes = {e.peer_rank: e.batch_size for e in self._request_plan.entries}
        self._reply_plan = replace(
            self._reply_plan,
            entries=[
                replace(e, key=replace(self._control_key, slot=e.peer_rank))
                for e in self._reply_plan.entries
            ],
        )
        status = await self._control(Register(self._control_key, sizes))
        if status.retired:
            for slot in (None, *sizes):
                old = replace(self._control_key, producer=status.retired, slot=slot)
                await commits.remove_key(
                    old, async_op=True, cancel_pending_gets=True
                ).async_wait()
        self.set_global_step(status.next_step)
        self._ready = status.ready

    def _submit_request(self, channel: Channel, request: PolicyInput) -> None:
        if not self._recover_rollout:
            return super()._submit_request(channel, request)
        # Devices may reuse their buffers before an external-action upload
        # finishes. Split and compress once, retaining the exact retry inputs.
        entries = self._request_plan.entries
        record_only = self.enable_online_lerobot and (
            request.is_last or not request.requires_inference
        )
        if record_only:
            # The recording already has its images in episode_data.
            request = replace(request, obs={})
        if not request.requires_inference:
            request = deepcopy(request)
        shards = self._policy_input_split_fn(request, [e.batch_size for e in entries])
        pending = _PendingRequest(
            self._sequence,
            {e.peer_rank: shard for e, shard in zip(entries, shards, strict=True)},
            {},
        )
        self._sequence += 1
        self._request_writes.append(pending)
        if record_only:
            # No model output is needed for a recorded hold or the closing frame.
            pending.write = AsyncRouteWork(
                [
                    self._commits.put(
                        RolloutResult.for_recording(pending.sequence, slot, shard),
                        async_op=True,
                    )
                    for slot, shard in pending.inputs.items()
                ],
                lambda _: None,
            )
            return
        self._dispatch(pending, tuple(pending.inputs))

    def _dispatch(self, pending: _PendingRequest, missing: tuple[int, ...]) -> None:
        if not self._ready:
            return
        plan = self._request_plan.with_peers(missing)
        entries, packets = [], []
        for entry in plan.entries:
            slot = entry.peer_rank
            # At most one copy per replica incarnation, even when every
            # inference worker is slow or offline.
            attempted = pending.targets.setdefault(slot, set())
            choices = [p for p in self._ready if p not in attempted]
            if not choices:
                continue
            target = next(
                (p for p in choices if p.rank == slot),
                choices[(self._rank + slot) % len(choices)],
            )
            attempted.add(target)
            entries.append(replace(entry, key=target.rank))
            packets.append(
                RequestShard(pending.sequence, slot, target, pending.inputs[slot])
            )
        if not packets:
            return
        pending.write = self.send_to(
            self.cfg.rollout.group_name,
            self._requests,
            data=packets,
            route_plan=replace(plan, entries=entries),
            split_fn=lambda data, sizes: data,
            async_op=True,
        )

    async def _confirm_request(self) -> Any:
        pending = self._request_writes[0]
        received = self.recv_from(
            self.cfg.rollout.group_name,
            self._commits,
            route_plan=self._reply_plan,
            merge_fn=lambda parts: parts,
            infer_batch_size_fn=lambda reply: reply[1].size,
            async_op=True,
        )
        task = asyncio.create_task(received.async_wait())
        timeout = 1.0 if self._ready else 0.1
        try:
            while True:
                if pending.write is not None:
                    await asyncio.wait_for(pending.write.async_wait(), 30)
                    pending.write = None
                done, _ = await asyncio.wait({task}, timeout=timeout)
                timeout = min(timeout * 2, 1.0)
                if done:
                    break
                status = await self._control(
                    Probe(self._control_key, pending.sequence, pending.targets)
                )
                if not status.missing:
                    # Committed replies belong to the original gets, including
                    # replies already in transit when this probe was handled.
                    await asyncio.wait_for(task, 30)
                    break
                self._ready = status.ready
                self._dispatch(pending, status.missing)
            replies = task.result()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self._request_writes.popleft()
        current = []
        for entry, (seq, source, action, ready) in zip(
            self._reply_plan.entries, replies, strict=True
        ):
            request = pending.inputs[entry.peer_rank]
            expected = (
                request.env_parts[0].sources[0]
                if request.is_last
                else request.sources[0]
            )
            if seq != pending.sequence or expected != source:
                raise RuntimeError(
                    f"Expected request {pending.sequence} {expected}, got {seq} {source}"
                )
            if ready is not None:
                self._ready = ready
            if action is not None:
                if self._infer_action_batch_size(action) != source.size:
                    raise ValueError(f"Wrong action batch for {source}")
                current.append((source, action))
        return self._merge_elastic_actions(current) if current else None

    async def _drain_requests(self) -> None:
        if not self._recover_rollout:
            return await super()._drain_requests()
        while self._request_writes:
            await self._confirm_request()

    async def _recv_actions(
        self, input_channel: Channel, stage_id: int, *, mode: str = "train"
    ) -> Any:
        if self._recover_rollout and mode == "train":
            if stage_id not in self._supplied_actions:
                while len(self._request_writes) > 1:
                    await self._confirm_request()
                return await self._confirm_request()
            if len(self._request_writes) >= 8:
                await self._confirm_request()
        return await super()._recv_actions(input_channel, stage_id, mode=mode)

    async def _interact(
        self,
        input_channel: Channel,
        rollout_channel: Channel,
        reward_channel: Channel | None,
        metric_channel: Channel | None,
    ):
        controls = None
        if self.elastic_env:
            # The scheduler replays interact, not the earlier init/global-step RPCs.
            self._producer = EnvProducer(self._rank, self.generation)
            self._reset_policy = True
            self._build_elastic_routes()
            try:
                super().init_worker()
            except EnvShardMismatchError as exc:
                raise WorkerSetupError(str(exc)) from exc
            # A local EnvClient exposes device methods only after reset leases the slot.
            if self.train_assignment.cfg.get("manual_labels", False):
                (controls,) = self.env_list
                controls.bind_session_probe(
                    partial(
                        rollout_channel.qsize, key=self._request_plan.entries[0].key
                    )
                )
            if self._recover_rollout:
                await self._register_stream(input_channel, rollout_channel)
            else:
                # A failed producer may have sent only a prefix of the previous batch.
                # Register every shard before resuming at the furthest observed step.
                for entry in self._request_plan.entries:
                    await rollout_channel.put(
                        self._producer, key=entry.key, async_op=True
                    ).async_wait()
                steps = []
                for entry in self._reply_plan.entries:
                    step = await input_channel.get(
                        key=entry.key, async_op=True
                    ).async_wait()
                    if type(step) is not int:
                        raise RuntimeError(
                            f"Expected a starting step for {self._producer}, got {step!r}"
                        )
                    steps.append(step)
                self.set_global_step(max(steps))
        while True:
            if controls is not None:
                while (source := controls.wait_for_operator()) is None:
                    await asyncio.sleep(0)
                if source == "control":
                    # Keep the normal trajectory pair for labels without awaiting a prediction.
                    self._prefetched_train_bootstrap = self.bootstrap_step()
                    self._send_train_bootstrap(
                        rollout_channel,
                        self._prefetched_train_bootstrap,
                        self._trajectory_step,
                        0,
                        control_only=True,
                    )
            env_metrics = await self._run_interact_once(
                input_channel,
                rollout_channel,
                reward_channel,
                cooperative_yield=True,
            )

            env_metrics = {f"env/{k}": v for k, v in env_metrics.items()}
            env_interact_time_metrics = self.pop_execution_times()
            env_interact_time_metrics = {
                f"time/env/{k}": v for k, v in env_interact_time_metrics.items()
            }
            metrics = {
                "rank": self._rank,
                "env": env_metrics,
                "time": env_interact_time_metrics,
            }
            if metric_channel is not None:
                metric_channel.put(metrics, async_op=True)
            if self.elastic_env and self.should_stop:
                self._close_env_clients()
                return

    async def stop(self):
        if self._interact_task is not None and not self._interact_task.done():
            self._interact_task.cancel()
            await asyncio.gather(self._interact_task, return_exceptions=True)

    async def _shutdown(self, unregister: bool = True) -> None:
        """Stop the interaction loop before releasing its EnvServer slots."""
        await self.stop()
        super()._shutdown(unregister=unregister)
