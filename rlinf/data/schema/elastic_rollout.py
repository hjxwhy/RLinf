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

"""Commit fixed-policy inference results on the stable trajectory channel."""

from dataclasses import dataclass, field, replace
from typing import Any, Iterator

from rlinf.data.schema.embodied_trajectory import TrajectoryCollector, TrajectoryMode
from rlinf.data.schema.embodied_types import (
    EndOfStream,
    EnvPart,
    EnvProducer,
    PolicyInput,
    PolicyPart,
    TrajectoryKey,
    TrajectorySource,
)
from rlinf.scheduler.channel.channel import DEFAULT_KEY
from rlinf.scheduler.channel.hooks import ChannelContext, LeastLoadedDispatcher
from rlinf.scheduler.worker.worker_group import WorkerSetupError


@dataclass(frozen=True)
class RolloutReady:
    """Only initialized replicas can accept requests for this generation."""

    rank: int
    generation: int
    fingerprint: str


@dataclass(frozen=True)
class ReplyQueue:
    """Private reply route, independent of the physical inference replica."""

    producer: EnvProducer
    consumer: str
    slot: int | None = None


@dataclass(frozen=True)
class Register:
    """Start one producer generation with its original logical split."""

    reply: ReplyQueue
    sizes: dict[int, int]


@dataclass(frozen=True)
class Probe:
    """Ask which logical fragments of an outstanding request are missing."""

    reply: ReplyQueue
    sequence: int
    targets: dict[int, set[RolloutReady]] = field(default_factory=dict)


@dataclass
class Status:
    """Control reply for registration and timeout recovery."""

    ready: tuple[RolloutReady, ...]
    next_step: int
    missing: tuple[int, ...] = ()
    retired: EnvProducer | None = None


@dataclass(frozen=True)
class RequestShard:
    """One immutable input range, retryable on a different physical worker."""

    sequence: int
    slot: int
    target: RolloutReady
    request: PolicyInput


@dataclass
class RolloutResult:
    """All outputs of a single forward request, including the preceding transition."""

    sequence: int
    slot: int
    worker: RolloutReady | None
    version: int
    source: TrajectorySource
    final: bool
    external: bool
    action: Any = None
    policy: PolicyPart | None = None
    env: EnvPart | None = None

    @classmethod
    def for_shard(cls, shard: RequestShard, version: int) -> "RolloutResult":
        """Capture source identities before inference groups requests by mode."""
        request = shard.request
        return cls(
            shard.sequence,
            shard.slot,
            shard.target,
            version,
            request.env_parts[0].sources[0] if request.is_last else request.sources[0],
            request.is_last,
            not request.requires_inference,
        )

    @classmethod
    def for_recording(
        cls, sequence: int, slot: int, request: PolicyInput
    ) -> "RolloutResult":
        """Submit an external action or final LeRobot transition without inference."""
        env = request.env_parts[0]
        return cls(
            sequence,
            slot,
            None,
            0,
            env.sources[0] if request.is_last else request.sources[0],
            request.is_last,
            not request.requires_inference,
            policy=None
            if request.is_last
            else PolicyPart(
                sources=request.sources,
                obs={},
                external_actions=request.external_actions,
            ),
            env=env.complete(next_obs=None, next_rlt_obs=None)
            if env is not None
            else None,
        )

    def validate(
        self, expected: TrajectorySource, previous: TrajectoryKey | None
    ) -> None:
        """Verify both sides of the chunk boundary before the collector sees either."""
        if self.version != 0:
            raise ValueError(
                f"Fixed rollout expected checkpoint version 0, got {self.version}"
            )
        if self.source != expected:
            raise ValueError(f"Expected {expected}, got {self.source}")
        if (self.action is not None) != (not self.final and not self.external):
            raise ValueError("Action reply does not match the request mode")
        if self.final != (self.policy is None) or (
            self.policy is not None
            and (
                self.policy.sources != [expected]
                or self.policy.inferred == self.external
            )
        ):
            raise ValueError("Policy output does not match the requested range")
        attached = [replace(expected, key=previous)] if previous is not None else []
        if (self.env.sources if self.env is not None else []) != attached:
            raise ValueError(
                "Expected the preceding committed action's environment range"
            )


@dataclass
class _Stream:
    registration: Register
    next_step: int
    sequence: int = 0
    previous: TrajectoryKey | None = None
    pending: dict[int, dict[int, RolloutResult]] = field(default_factory=dict)
    stalled: dict[int, RolloutReady] = field(default_factory=dict)
    routes_changed: bool = False


class RolloutDispatcher(LeastLoadedDispatcher):
    """Keep reply consumers out of the actor load balancer."""

    def observe(self, consumer: str) -> None:
        """Only the actor group declared at setup receives training outputs."""

    def route(self, item: Any, key: Any) -> str | None:
        """Send receipts directly to their env, and balance trajectories normally."""
        if isinstance(key, ReplyQueue):
            return key.consumer
        return super().route(item, key)


class RolloutCollector(TrajectoryCollector):
    """Commit one complete logical request at a time, in order per producer."""

    commit_on_collect = True

    def setup(self, ctx: ChannelContext) -> None:
        """Initialize the replica directory and independent stream cursors."""
        super().setup(ctx)
        self._fingerprint: str | None = None
        self._ready: dict[int, RolloutReady] = {}
        self._requests: dict[int, _Stream] = {}

    def _available(self, stream: _Stream) -> tuple[RolloutReady, ...]:
        return tuple(
            replica
            for rank, replica in sorted(self._ready.items())
            if stream.stalled.get(rank) != replica
        )

    def collect(self, item: Any, key: Any) -> Iterator[tuple[Any, Any]]:
        """Accept a control message or a complete per-shard result."""
        if isinstance(item, EndOfStream):
            yield from super().collect(item, key)
            return
        if isinstance(item, RolloutReady):
            previous = self._ready.get(item.rank)
            if previous and item.generation <= previous.generation:
                return
            if not item.fingerprint or self._fingerprint not in (
                None,
                item.fingerprint,
            ):
                raise WorkerSetupError(
                    f"Rollout {item.rank} loaded a different fixed policy"
                )
            self._fingerprint = item.fingerprint
            self._ready[item.rank] = item
            for stream in self._requests.values():
                stream.routes_changed = True
            return
        producer = (
            item.source.key.producer
            if isinstance(item, RolloutResult)
            else item.reply.producer
        )
        stream = self._requests.get(producer.rank)
        current = stream.registration.reply.producer if stream else None
        if isinstance(item, Register):
            if not item.sizes or sum(item.sizes.values()) != self._source_batch_size:
                raise ValueError(
                    f"Expected {self._source_batch_size} rows, got {item.sizes}"
                )
            if current and producer.generation < current.generation:
                return
            if current != producer:
                stream = _Stream(item, stream.next_step if stream else 0)
                self._requests[producer.rank] = stream
                self._streams.pop(producer.rank, None)
            yield (
                item.reply,
                Status(
                    self._available(stream),
                    stream.next_step,
                    retired=current if current != producer else None,
                ),
            )
            return
        if producer != current:
            return
        sizes = stream.registration.sizes
        if isinstance(item, Probe):
            staged = stream.pending.get(item.sequence, {})
            missing = (
                tuple(slot for slot in sizes if slot not in staged)
                if item.sequence >= stream.sequence
                else ()
            )
            # Only quarantine attempts still missing when the probe arrives.
            for slot in missing:
                for replica in item.targets.get(slot, ()):
                    if self._ready.get(replica.rank) == replica:
                        stream.stalled[replica.rank] = replica
                        stream.routes_changed = True
            yield item.reply, Status(self._available(stream), stream.next_step, missing)
            return
        if item.worker is None:
            if self.plan.mode is not TrajectoryMode.LEROBOT or not (
                item.external or item.final
            ):
                raise ValueError("Only recording without inference can bypass rollout")
        elif self._ready.get(item.worker.rank) != item.worker:
            return
        else:
            # Even a late duplicate proves that this incarnation is serving again.
            if stream.stalled.pop(item.worker.rank, None) is not None:
                stream.routes_changed = True
        if item.sequence < stream.sequence:
            return
        parts = stream.pending.setdefault(item.sequence, {})
        if item.slot not in sizes or item.slot in parts:
            return
        parts[item.slot] = item

        # External actions may have several requests in flight. Never advance
        # past a hole, even if a later final transition arrived first.
        while len(parts := stream.pending.get(stream.sequence, {})) == len(sizes):
            first = parts[next(iter(sizes))]
            source_key = first.source.key
            if first.final:
                expected_key = stream.previous
            elif stream.previous is not None:
                expected_key = replace(
                    stream.previous, chunk_id=stream.previous.chunk_id + 1
                )
            else:
                expected_key = replace(source_key, chunk_id=0)
            if expected_key != source_key:
                raise ValueError(f"Expected chunk {expected_key}, got {source_key}")
            offset = 0
            for slot, size in sizes.items():
                part = parts[slot]
                part.validate(
                    TrajectorySource(source_key, size, offset), stream.previous
                )
                if (part.final, part.external) != (first.final, first.external):
                    raise ValueError("Mixed request modes in one logical batch")
                offset += size
            fragments = [
                fragment
                for slot in sizes
                for fragment in (parts[slot].policy, parts[slot].env)
                if fragment is not None
            ]
            if self.plan.mode is TrajectoryMode.LEROBOT:
                # The single recording actor owns image decoding and episode assembly.
                yield DEFAULT_KEY, fragments
            else:
                for fragment in fragments:
                    yield from super().collect(fragment, key)
            stream.previous = None if first.final else source_key
            stream.next_step = source_key.step_id + 1
            del stream.pending[stream.sequence]
            stream.sequence += 1
            # A single receipt carries membership changes for the entire request.
            ready = self._available(stream) if stream.routes_changed else None
            stream.routes_changed = False
            for slot in sizes:
                part = parts[slot]
                reply = ReplyQueue(producer, stream.registration.reply.consumer, slot)
                yield (
                    reply,
                    (part.sequence, part.source, part.action, ready),
                )
                ready = None
