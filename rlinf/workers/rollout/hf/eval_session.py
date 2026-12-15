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

"""Independent real-world eval requests over the embodied session transport."""

import asyncio
import uuid
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

import torch

from rlinf.data.schema.embodied_types import (
    ActionPayload,
    RTCActionResponse,
    RTCRequest,
)
from rlinf.scheduler import Channel
from rlinf.workers.rollout.session_server.proxy import (
    ChannelSessionProxy,
    EmbodiedInferRequest,
    SessionEndpointSpec,
)


@dataclass
class EvalSession:
    """One incarnation of an env rank, including its private RTC history."""

    key: str
    model_actions: torch.Tensor | None = None
    anchor: torch.Tensor | None = None
    chunk_id: int | None = None


@dataclass
class EvalWork:
    """A session RPC polled from the environment control thread."""

    future: Future

    def done(self) -> bool:
        """Return whether the reply or an error is available."""
        return self.future.done()

    def wait(self) -> torch.Tensor | ActionPayload | RTCActionResponse:
        """Wait for the matching reply and propagate transport errors."""
        return self.future.result()


class EvalClient(ChannelSessionProxy):
    """Submit one outstanding request per robot without blocking control ticks."""

    def __init__(
        self,
        rank: int,
        key: str,
        rollout_rank: int,
        requests: Channel,
        replies: Channel,
    ):
        super().__init__(
            [
                SessionEndpointSpec(
                    rank=rollout_rank,
                    node_rank=0,
                    transport="channel",
                    req_channel=Channel.connect(requests.name, None),
                    resp_channel=Channel.connect(replies.name, None),
                )
            ]
        )
        self.bind_caller(rank=rank)
        self.key = key
        self.loop = asyncio.get_running_loop()
        self.pending: Future | None = None

    def probe(self) -> None:
        """Check the active Ray request channel without submitting a prediction."""
        endpoint = self.endpoints[0]
        endpoint.req_channel.qsize(key=endpoint.rank)

    def submit(self, batch: dict[str, Any] | RTCRequest) -> EvalWork:
        """Submit from the synchronous environment loop to the worker event loop."""
        if self.pending is not None and not self.pending.done():
            raise RuntimeError("Expected one outstanding request per robot.")
        self.pending = asyncio.run_coroutine_threadsafe(self._infer(batch), self.loop)
        return EvalWork(self.pending)

    async def _infer(self, batch: dict[str, Any] | RTCRequest):
        rtc = isinstance(batch, RTCRequest)
        response = await self._rpc(
            EmbodiedInferRequest(
                req_id=uuid.uuid4().hex,
                mode="eval",
                caller_rank=self._bound_caller_rank,
                resp_key=self.key,
                obs=None if rtc else batch,
                rtc_request=batch if rtc else None,
            )
        )
        if rtc:
            if (
                response.rtc_response is None
                or response.rtc_response.chunk_id != batch.chunk_id
            ):
                raise RuntimeError(
                    f"Expected RTC chunk {batch.chunk_id} for session {self.key}."
                )
            return response.rtc_response
        if response.actions is None:
            raise RuntimeError(f"Missing actions for session {self.key}.")
        return response.actions

    async def aclose(self) -> None:
        """Release an interrupted request before closing its response queue."""
        if self.pending is not None and not self.pending.done():
            self.pending.cancel()
            await asyncio.sleep(0)
            return
        await super().aclose()
