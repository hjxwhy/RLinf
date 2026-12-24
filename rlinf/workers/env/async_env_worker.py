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
from functools import partial
from http import HTTPStatus

from aiohttp import ClientConnectionError
from omegaconf.omegaconf import DictConfig
from ray.exceptions import RayActorError

from rlinf.data.schema.embodied_types import EnvProducer
from rlinf.envs.serving.client import EnvShardMismatchError
from rlinf.scheduler import Channel, Worker
from rlinf.scheduler.connection.http import RPCError
from rlinf.scheduler.transport.errors import TransportError
from rlinf.scheduler.worker.worker_group import WorkerSetupError
from rlinf.workers.env.env_worker import EnvWorker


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
            self._rollout_rank = self._rank % self._component_placement.get_world_size(
                "rollout"
            )
            try:
                super().init_worker()
            except EnvShardMismatchError as exc:
                raise WorkerSetupError(str(exc)) from exc
            # A local EnvClient exposes device methods only after reset leases the slot.
            if self.train_assignment.cfg.get("manual_labels", False):
                (controls,) = self.env_list
                controls.bind_session_probe(
                    partial(rollout_channel.qsize, key=self._rollout_rank)
                )
            await rollout_channel.put(
                self._producer, key=self._rollout_rank, async_op=True
            ).async_wait()
            step = await input_channel.get(
                key=self._producer, async_op=True
            ).async_wait()
            if type(step) is not int:
                raise RuntimeError(
                    f"Expected a starting step for {self._producer}, got {step!r}"
                )
            self.set_global_step(step)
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
