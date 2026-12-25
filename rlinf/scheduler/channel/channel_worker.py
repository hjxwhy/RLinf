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
import gc
import threading
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ..trace import emit_scheduler_trace
from ..worker import Worker, WorkerAddress
from .channel import DEFAULT_KEY, _QueueEmptySentinel
from .hooks import (
    ChannelContext,
    iter_collected,
    resolve_collector,
    resolve_dispatcher,
)


class StaleGenerationError(RuntimeError):
    """Raised when a channel request arrives from a fenced worker generation."""


@dataclass(order=True)
class WeightedItem:
    """A class that holds an item with a weight for priority queueing."""

    weight: int
    item: Any = field(compare=False)


class PeekQueue(asyncio.Queue):
    """A queue that allows peeking at the next item without removing it."""

    def __init__(self, maxsize=0):
        """Initialize the PeekQueue.

        Args:
            maxsize (int): The maximum size of the queue. Defaults to 0 (unbounded).

        """
        super().__init__(maxsize)

    async def peek(self):
        """Peek at the next item in the queue without removing it."""
        while self.empty():
            getter = self._get_loop().create_future()
            self._getters.append(getter)
            try:
                await getter
            except:
                getter.cancel()  # Just in case getter is not done yet.
                try:
                    # Clean self._getters from canceled getters.
                    self._getters.remove(getter)
                except ValueError:
                    # The getter could be removed from self._getters by a
                    # previous put_nowait call.
                    pass
                if not self.empty() and not getter.cancelled():
                    # We were woken up by put_nowait(), but can't take
                    # the call.  Wake up the next in line.
                    self._wakeup_next(self._getters)
                raise
        item = self._queue[0]
        return item

    def peek_all(self):
        """Peek at all items in the queue without removing them."""
        return list(self._queue)

    def cancel_pending_gets(self, key: Any) -> None:
        """Release abandoned readers without sending a payload to a replacement."""
        while self._getters:
            waiter = self._getters.popleft()
            if not waiter.done():
                waiter.set_exception(KeyError(f"Channel key {key!r} was removed"))

    async def put_if_valid(self, try_insert: Callable[[], bool]) -> None:
        """Wait for capacity and invoke ``try_insert`` atomically on each attempt.

        ``try_insert`` returns True once it has inserted the item, False when
        the queue is full and the caller should wait, or raises to abort.
        """
        while True:
            try:
                if try_insert():
                    return
            except BaseException:
                if not self.full():
                    self._wakeup_next(self._putters)
                raise
            putter = self._get_loop().create_future()
            self._putters.append(putter)
            try:
                await putter
            except BaseException:
                putter.cancel()
                try:
                    self._putters.remove(putter)
                except ValueError:
                    pass
                if not self.full() and not putter.cancelled():
                    self._wakeup_next(self._putters)
                raise


def _clear_queue(queue: PeekQueue) -> None:
    """Remove all items from a queue, waking any putters blocked on a full queue."""
    while not queue.empty():
        queue.get_nowait()


class LocalChannel:
    """A local channel that holds the data in the current process, which cannot be connected by other workers."""

    def __init__(self, maxsize: int = 0):
        """Initialize the LocalChannel with a maximum size for the queue.

        Args:
            maxsize (int): The maximum size of the default channel queue. Defaults to 0 (unbounded).

        """
        self._queue_map: dict[str, PeekQueue] = {}

        self._queue_map[DEFAULT_KEY] = PeekQueue(maxsize=maxsize)

    def create_queue(self, key: Any, maxsize: int = 0):
        """Create a new queue in the channel. No effect if a queue with the same name already exists.

        Args:
            key (Any): The key of the queue to create.
            maxsize (int): The maximum size of the queue. Defaults to 0 (unbounded).

        """
        if key in self._queue_map:
            return
        self._queue_map[key] = PeekQueue(maxsize=maxsize)

    def qsize(self, key: Any = DEFAULT_KEY) -> int:
        """Get the size of the channel queue.

        Args:
            key (Any): The key of the queue to check.

        """
        if key not in self._queue_map:
            return 0
        return self._queue_map[key].qsize()

    def empty(self, key: Any = DEFAULT_KEY) -> bool:
        """Check if the channel queue is empty.

        Args:
            key (Any): The key of the queue to check.

        """
        if key not in self._queue_map:
            return True
        return self._queue_map[key].empty()

    def queued_summary(self) -> tuple[int, int]:
        """Sum queued elements and weights over every key.

        Reading weight off each :class:`WeightedItem` makes this the byte
        estimate of the queued data when producers put a size as the
        weight.
        """
        items = 0
        weight = 0
        for queue in self._queue_map.values():
            for weighted in queue.peek_all():
                items += 1
                weight += weighted.weight
        return items, weight

    def full(self, key: Any = DEFAULT_KEY) -> bool:
        """Check if the channel queue is full.

        Args:
            key (Any): The key of the queue to check.

        """
        if key not in self._queue_map:
            return False
        return self._queue_map[key].full()

    def maxsize(self, key: Any = DEFAULT_KEY) -> int:
        """Get the maximum size of the channel queue.

        Args:
            key (Any): The key of the queue to check.

        """
        if key not in self._queue_map:
            return self._queue_map[DEFAULT_KEY].maxsize
        return self._queue_map[key].maxsize

    def put(
        self,
        item: Any,
        weight: int,
        key: Any = DEFAULT_KEY,
        nowait: bool = False,
    ):
        """Put an item into the channel queue.

        Args:
            item (Any): The item to be put into the queue.
            weight (int): The weight of the item to be put into the queue.
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            nowait (bool): If True, directly raise asyncio.QueueFull if the queue is full. Defaults to False.

        """
        self.create_queue(key, maxsize=self.maxsize())
        item = WeightedItem(weight=weight, item=item)
        if nowait:
            self._queue_map[key].put_nowait(item)
        else:
            while self._queue_map[key].full():
                continue
            self._queue_map[key].put_nowait(item)

    def get(
        self,
        key: Any = DEFAULT_KEY,
        nowait: bool = False,
    ) -> Any:
        """Get an item from the channel queue.

        Args:
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            nowait (bool): If True, directly raise asyncio.QueueEmpty if the queue is empty. Defaults to False.

        """
        self.create_queue(key, maxsize=self.maxsize())
        if nowait:
            weighted_item: WeightedItem = self._queue_map[key].get_nowait()
        else:
            while self._queue_map[key].empty():
                continue
            weighted_item: WeightedItem = self._queue_map[key].get_nowait()
        return weighted_item.item

    async def get_batch(
        self,
        target_weight: int,
        key: Any = DEFAULT_KEY,
    ) -> list[Any]:
        """Get a batch of items from the channel queue based on the batch weight.

        Args:
            target_weight (int): The target weight for the batch. The batch will contain items until the total weight reaches this value.
            key (Any): The key to get the item from. A unique identifier for a specific set of items.

        """
        self.create_queue(key, maxsize=self.maxsize())
        batch = []
        current_weight = 0
        items: list[WeightedItem] = self._queue_map[key].peek_all()
        for item in items:
            if current_weight + item.weight > target_weight:
                break
            current_weight += item.weight
            item: WeightedItem = self._queue_map[key].get_nowait()
            batch.append(item.item)
            if current_weight >= target_weight:
                break

        return batch

    def peek_all(self, key: str = DEFAULT_KEY) -> list[Any]:
        """Get all items from the channel queue without removing them.

        Args:
            key (str): The key to get the items from. A unique identifier for a specific set of items.

        Returns:
            List[Any]: A list of all items in the queue.

        """
        self.create_queue(key, maxsize=self.maxsize())
        return self._queue_map[key].peek_all()

    def clear(self, key: Any = None):
        """Clear the channel queue for a specific key, or all queues if key is None.

        Args:
            key (Any): The key whose queue should be cleared. If None, every
                queue in the channel is cleared.

        """
        if key is None:
            for queue in self._queue_map.values():
                _clear_queue(queue)
        elif key in self._queue_map:
            _clear_queue(self._queue_map[key])

    def remove_key(self, key: Any = DEFAULT_KEY) -> int:
        """Drop every queued item for ``key`` and remove the queue itself.

        The default key cannot be removed: every other queue inherits its
        maxsize. The next put on ``key`` re-creates the queue.

        Args:
            key (Any): The key whose items are dropped.

        Returns:
            int: The number of items that were dropped.

        """
        if key == DEFAULT_KEY:
            raise ValueError(
                f"Expected a key other than the default queue, got {key!r}"
            )
        queue = self._queue_map.pop(key, None)
        return queue.qsize() if queue is not None else 0


class GenerationFenceMixin:
    """Bind a worker's P2P operations to one incarnation of each restartable peer."""

    def __init__(self, *args, **kwargs):
        """Track active transfers separately for each peer generation."""
        super().__init__(*args, **kwargs)
        self._generation_fence_lock = threading.Lock()
        self._min_valid_generation_by_sender: dict[WorkerAddress, int] = {}
        self._inflight_transfers: dict[WorkerAddress, list[tuple[int, Any]]] = {}

    def _check_sender_fence_locked(
        self, src_addr: WorkerAddress, src_generation: int
    ) -> None:
        """Raise StaleGenerationError when ``src_generation`` is below the sender fence."""
        min_valid = self._min_valid_generation_by_sender.get(src_addr, 0)
        if src_generation < min_valid:
            emit_scheduler_trace(
                "ch_put_fenced",
                channel_name=self._group_name,
                channel_rank=self._rank,
                sender_addr=src_addr.get_name(),
                sender_generation=src_generation,
                min_valid_generation=min_valid,
            )
            raise StaleGenerationError(
                f"Channel {self._group_name} rejected stale request from "
                f"{src_addr.get_name()} (generation={src_generation} < "
                f"min_valid={min_valid})."
            )

    def _fail_fenced_transfers(
        self, src_addr: WorkerAddress, min_valid_generation: int
    ) -> int:
        """Stop transfers from a dead generation before the connection can replay them."""
        to_fail: list[tuple[int, Any]] = []
        with self._generation_fence_lock:
            entries = self._inflight_transfers.get(src_addr)
            if entries:
                remaining: list[tuple[int, Any]] = []
                for gen, work in entries:
                    if gen < min_valid_generation:
                        to_fail.append((gen, work))
                    else:
                        remaining.append((gen, work))
                if remaining:
                    self._inflight_transfers[src_addr] = remaining
                else:
                    self._inflight_transfers.pop(src_addr, None)
        for gen, work in to_fail:
            if not work.done():
                work._fail_done(
                    StaleGenerationError(
                        f"Channel {self._group_name} fenced in-flight transfer for "
                        f"{src_addr.get_name()} (generation={gen} < "
                        f"min_valid={min_valid_generation})."
                    )
                )
        return len(to_fail)

    def _teardown_fenced_sender_groups(
        self,
        src_addr: WorkerAddress,
        min_valid_generation: int,
        *,
        force_local_reset: bool = False,
    ) -> None:
        """Abort and reset stale, uninitialized, or fenced-recv P2P connections for ``src_addr``."""
        if self._rendezvous is None:
            return

        def _stale_peer(conn) -> Any:
            spec = conn._spec
            if spec is None:
                return None
            peer_spec = next(
                (p for p in spec.peers if p.address == src_addr),
                None,
            )
            if (
                peer_spec is not None
                and peer_spec.generation > 0
                and peer_spec.generation < min_valid_generation
            ):
                return peer_spec
            return None

        # Phase A (out-of-band): abort matching links so blocked threads exit
        # rendezvous / transport and release _comm_lock.
        phase_a_stale_peers: dict[str, Any] = {}
        for _, conn in self._rendezvous.snapshot_local_connections():
            if not any(w == src_addr for w in conn._worker_addresses):
                continue
            stale_peer = _stale_peer(conn)
            if stale_peer is not None or conn._spec is None or force_local_reset:
                if stale_peer is not None:
                    phase_a_stale_peers[conn._name] = stale_peer
                conn.abort_local(
                    reason=(
                        f"sender {src_addr.get_name()} fenced at gen "
                        f"{min_valid_generation}"
                    )
                )

        # Phase B (under _comm_lock): clean ConnectionManager state before local reset.
        from ..manager import ConnectionManager

        conn_manager = ConnectionManager.get_proxy()
        with self._comm_lock:
            for _, conn in self._rendezvous.snapshot_local_connections():
                if not any(w == src_addr for w in conn._worker_addresses):
                    continue
                stale_peer = _stale_peer(conn)
                if stale_peer is None and conn._spec is None:
                    stale_peer = phase_a_stale_peers.get(conn._name)
                if stale_peer is not None:
                    if stale_peer.unique_id:
                        conn_manager.unregister_connection_if_stale(
                            conn._name, src_addr, stale_peer.unique_id
                        )
                    else:
                        conn_manager.unregister_connection(conn._name)
                    conn.reset_on_failure(peer_dead=True)
                elif force_local_reset:
                    conn_manager.advance_connection_epoch(conn._name)
                    conn.reset_on_failure(peer_dead=True)
                elif conn._spec is None:
                    conn.reset_on_failure(peer_dead=True)

    def _advance_sender_fence(
        self, src_addr: WorkerAddress, min_valid_generation: int
    ) -> tuple[int, int]:
        """Advance the minimum valid generation for ``src_addr`` monotonically."""
        with self._generation_fence_lock:
            prev = self._min_valid_generation_by_sender.get(src_addr, 0)
            new_min = max(prev, min_valid_generation)
            self._min_valid_generation_by_sender[src_addr] = new_min
            emit_scheduler_trace(
                "ch_sender_fenced",
                channel_name=self._group_name,
                channel_rank=self._rank,
                sender_addr=src_addr.get_name(),
                min_valid_generation=new_min,
            )
        failed_count = self._fail_fenced_transfers(src_addr, new_min)
        return new_min, failed_count

    def fence_sender(self, src_addr: WorkerAddress, min_valid_generation: int) -> int:
        """Advance the sender fence and tear down any pre-existing stale P2P link."""
        new_min, failed_count = self._advance_sender_fence(
            src_addr, min_valid_generation
        )
        self._teardown_fenced_sender_groups(
            src_addr, new_min, force_local_reset=failed_count > 0
        )
        return new_min

    def _validate_sender_generation(
        self,
        src_addr: Optional[WorkerAddress],
        src_generation: Optional[int],
    ) -> None:
        """Reject requests from fenced generations and advance the sender high-water mark."""
        if src_addr is None or src_generation is None or src_generation <= 0:
            return
        with self._generation_fence_lock:
            is_cold = src_addr not in self._min_valid_generation_by_sender
        if is_cold and self._worker_manager is not None:
            seeded_min = self._worker_manager.get_min_valid_generation(src_addr)
            if seeded_min > 1:
                self.fence_sender(src_addr, seeded_min)
            elif seeded_min == 1:
                with self._generation_fence_lock:
                    self._min_valid_generation_by_sender.setdefault(src_addr, 1)
        advanced_to: Optional[int] = None
        prev_min = 0
        with self._generation_fence_lock:
            self._check_sender_fence_locked(src_addr, src_generation)
            prev_min = self._min_valid_generation_by_sender.get(src_addr, 0)
            if src_generation > prev_min:
                self._min_valid_generation_by_sender[src_addr] = src_generation
                advanced_to = src_generation
        if advanced_to is not None:
            failed_count = self._fail_fenced_transfers(src_addr, advanced_to)
            if prev_min > 0 or failed_count > 0 or advanced_to > 1:
                self._teardown_fenced_sender_groups(
                    src_addr, advanced_to, force_local_reset=failed_count > 0
                )

    def on_concerned_worker_death(
        self,
        dead_worker_address: WorkerAddress,
        dead_unique_id: str | None = None,
        dead_generation: int | None = None,
    ) -> dict[str, Any]:
        """Fence the dead sender's generation before tearing down its collective links."""
        fenced_min = 0
        failed_count = 0
        if dead_generation is not None and dead_generation > 0:
            fenced_min, failed_count = self._advance_sender_fence(
                dead_worker_address, dead_generation + 1
            )
        result = super().on_concerned_worker_death(
            dead_worker_address=dead_worker_address,
            dead_unique_id=dead_unique_id,
            dead_generation=dead_generation,
        )
        if failed_count > 0 and not result.get("removed_groups"):
            self._teardown_fenced_sender_groups(
                dead_worker_address, fenced_min, force_local_reset=True
            )
        return result

    async def _transfer(
        self, peer: WorkerAddress, generation: int | None, start: Callable[[], Any]
    ) -> Any:
        """Keep a pending P2P transfer bound to the RPC caller's generation."""
        if generation is None or generation <= 0:
            return await start().async_wait()

        # Death notifications advance the fence before acquiring _comm_lock.
        # Recheck after submission so a concurrent reset cannot replay this work.
        error = None
        with self._comm_lock:
            with self._generation_fence_lock:
                self._check_sender_fence_locked(peer, generation)
            work = start()
            with self._generation_fence_lock:
                minimum = self._min_valid_generation_by_sender.get(peer, 0)
                if generation >= minimum:
                    entry = (generation, work)
                    self._inflight_transfers.setdefault(peer, []).append(entry)
            if generation < minimum:
                error = StaleGenerationError(
                    f"Channel {self._group_name} fenced {peer.get_name()} "
                    f"(generation={generation} < min_valid={minimum})."
                )
                work._fail_done(error)
        if error is not None:
            self._teardown_fenced_sender_groups(peer, minimum, force_local_reset=True)
            raise error
        try:
            return await work.async_wait()
        finally:
            with self._generation_fence_lock:
                entries = self._inflight_transfers.get(peer)
                if entries and entry in entries:
                    entries.remove(entry)
                    if not entries:
                        self._inflight_transfers.pop(peer)


class ChannelWorker(GenerationFenceMixin, Worker):
    """The actual worker that holds the channel."""

    MEM_CLEAN_THRESHOLD = 0.4
    MEM_CLEAN_PERIOD_SECONDS = 5

    def __init__(
        self,
        maxsize: int = 0,
        collector: Any = None,
        dispatcher: Any = None,
        context: ChannelContext | None = None,
        auto_recovery: bool = False,
        node_rank_to_channel_rank: Optional[dict[int, int]] = None,
    ):
        """Initialize the ChannelWorker with a maximum size for the queue.

        Args:
            maxsize (int): The maximum size of the default channel queue. Defaults to 0 (unbounded).
            collector (Any): Collector spec transforming items on the way in. See
                :func:`~rlinf.scheduler.channel.hooks.resolve_collector`. Defaults to pass-through.
            dispatcher (Any): Dispatcher spec choosing each item's consumer. See
                :func:`~rlinf.scheduler.channel.hooks.resolve_dispatcher`. Defaults to one shared queue per key.
            context (ChannelContext): Description of the channel handed to both hooks' ``setup``.
            auto_recovery (bool): Whether the channel owner restarts crashed channel actors.
            node_rank_to_channel_rank (Optional[dict[int, int]]): Mapping from cluster node rank
                to channel replica rank for distributed locality routing.

        """
        super().__init__(auto_recovery=auto_recovery)
        self._queue_map: dict[str, PeekQueue] = {}
        self._queue_map[DEFAULT_KEY] = PeekQueue(maxsize=maxsize)
        self._key_to_channel_rank: dict[Any, int] = {}
        self._node_rank_to_channel_rank: dict[int, int] = dict(
            node_rank_to_channel_rank or {}
        )

        self._context = context or ChannelContext(name=self.worker_address.get_name())
        self._collector = resolve_collector(collector)
        if self._collector.commit_on_collect and maxsize > 0:
            raise ValueError("Atomic collector outputs require unbounded queues.")
        self._dispatcher = resolve_dispatcher(dispatcher)
        self._collector.setup(self._context)
        self._dispatcher.setup(self._context)
        # Private per-consumer queues, only used when the dispatcher deals.
        self._deals = self._dispatcher.deals
        self._consumer_queues: dict[str, dict[str, PeekQueue]] = {}
        self._mem_cleaner_task = asyncio.create_task(self._mem_cleaner())

    def _consumer_queue(self, key: Any, consumer: str) -> PeekQueue:
        """Return the private queue holding ``key`` items dealt to ``consumer``."""
        queues = self._consumer_queues.setdefault(key, {})
        queue = queues.get(consumer)
        if queue is None:
            queue = PeekQueue(maxsize=self.maxsize(key))
            queues[consumer] = queue
        return queue

    def _queue_for_get(self, key: Any, consumer: str) -> PeekQueue:
        """Return the queue a consumer should read ``key`` from."""
        if not self._deals:
            self.create_queue(key, self.maxsize())
            return self._queue_map[key]
        observe = getattr(self._dispatcher, "observe", None)
        if observe is not None:
            observe(consumer)
        return self._consumer_queue(key, consumer)

    def _output_queue(self, key: Any, item: Any) -> PeekQueue:
        consumer = self._dispatcher.route(item, key) if self._deals else None
        if consumer is not None:
            return self._consumer_queue(key, consumer)
        self.create_queue(key, self.maxsize())
        return self._queue_map[key]

    async def _enqueue(
        self,
        key: Any,
        item: Any,
        weight: int,
        nowait: bool = False,
        *,
        src_addr: Optional[WorkerAddress] = None,
        src_generation: Optional[int] = None,
        emit_accept: bool = False,
    ):
        """Route one collected item to its queue, enforcing sender fencing before dispatch and across waits."""
        weighted_item = WeightedItem(weight=weight, item=item)
        if src_addr is None or src_generation is None or src_generation <= 0:
            queue = self._output_queue(key, item)
            if nowait:
                queue.put_nowait(weighted_item)
            else:
                await queue.put(weighted_item)
            return

        # Check sender fence before invoking stateful dispatchers so rejected
        # writes never mutate routing state.
        with self._generation_fence_lock:
            self._check_sender_fence_locked(src_addr, src_generation)
            queue = self._output_queue(key, item)

        def _try_insert() -> bool:
            with self._generation_fence_lock:
                self._check_sender_fence_locked(src_addr, src_generation)
                if nowait:
                    queue.put_nowait(weighted_item)
                else:
                    if queue.full():
                        return False
                    queue.put_nowait(weighted_item)
                if emit_accept:
                    emit_scheduler_trace(
                        "ch_put_accepted",
                        channel_name=self._group_name,
                        channel_rank=self._rank,
                        sender_addr=src_addr.get_name(),
                        sender_generation=src_generation,
                    )
                return True

        if nowait:
            _try_insert()
            return

        await queue.put_if_valid(_try_insert)

    def _unrouted_queue(self, key: Any) -> PeekQueue | None:
        """Return the shared queue populated before consumer discovery."""
        queue = self._queue_map.get(key)
        return queue if queue is not None and not queue.empty() else None

    async def _take(self, key: Any, consumer: str, nowait: bool) -> WeightedItem:
        """Take one item for ``consumer``, stealing from a peer if allowed."""
        queue = self._queue_for_get(key, consumer)
        if self._deals and queue.empty():
            unrouted = self._unrouted_queue(key)
            if unrouted is not None:
                return unrouted.get_nowait()
        if nowait:
            return queue.get_nowait()
        if self._deals and queue.empty():
            depths = {
                name: peer.qsize()
                for name, peer in self._consumer_queues.get(key, {}).items()
            }
            donor = self._dispatcher.rebalance(key, consumer, depths)
            if donor is not None and donor in self._consumer_queues.get(key, {}):
                return self._consumer_queues[key][donor].get_nowait()
        return await queue.get()

    async def _mem_cleaner(self):
        """A background task that cleans up memory when triggered."""
        mem_util_after_clean = 1.0
        current_mem_util = 1.0
        mem_clean_threshold = ChannelWorker.MEM_CLEAN_THRESHOLD
        while True:
            await asyncio.sleep(ChannelWorker.MEM_CLEAN_PERIOD_SECONDS)
            if self.has_accelerator and Worker.torch_platform.is_initialized():
                memory_reserved = Worker.torch_platform.memory_reserved()
                memory_allocated = Worker.torch_platform.memory_allocated()
                current_mem_util = (
                    memory_allocated / memory_reserved if memory_reserved > 0 else 1.0
                )
                if current_mem_util < mem_clean_threshold:
                    gc.collect()
                    Worker.torch_platform.synchronize()
                    Worker.torch_platform.empty_cache()
                    memory_reserved = Worker.torch_platform.memory_reserved()
                    memory_allocated = Worker.torch_platform.memory_allocated()
                    mem_util_after_clean = (
                        memory_allocated / memory_reserved
                        if memory_reserved > 0
                        else 1.0
                    )
                    if mem_util_after_clean < mem_clean_threshold:
                        mem_clean_threshold = mem_util_after_clean
                        self.log_debug(
                            f"ChannelWorker memory cleaned but still below threshold. Updated MEM_CLEAN_THRESHOLD to {mem_clean_threshold:.2f}"
                        )
                    else:
                        mem_clean_threshold = ChannelWorker.MEM_CLEAN_THRESHOLD

                    self.log_debug(
                        f"ChannelWorker memory after cleanup {Worker.torch_platform.memory_allocated()}, {Worker.torch_platform.memory_reserved()}"
                    )

    def get_memory_usage(self) -> tuple[int, int]:
        """Get the current device memory usage of the ChannelWorker.

        Returns:
            Tuple[int, int]: A tuple containing the allocated and reserved memory in bytes.

        """
        if self.has_accelerator and Worker.torch_platform.is_initialized():
            allocated = Worker.torch_platform.memory_allocated()
            reserved = Worker.torch_platform.memory_reserved()
            return allocated, reserved
        return 0, 0

    def create_queue(self, key: Any, maxsize: int = 0):
        """Create a new queue in the channel. No effect if a queue with the same name already exists.

        Args:
            key (Any): The key of the queue to create.
            maxsize (int): The maximum size of the queue. Defaults to 0 (unbounded).

        """
        if key in self._queue_map:
            return
        self._queue_map[key] = PeekQueue(maxsize=maxsize)

    def qsize(self, key: Any = DEFAULT_KEY, consumer: str | None = None) -> int:
        """Get the size of the channel queue.

        Args:
            key (Any): The key to check the queue size for.
            consumer (str): Report only this consumer's share when the dispatcher
                deals. Defaults to the total outstanding across all consumers.

        """
        if consumer is not None:
            return self._consumer_queues.get(key, {}).get(consumer, PeekQueue()).qsize()
        total = self._queue_map[key].qsize() if key in self._queue_map else 0
        for queue in self._consumer_queues.get(key, {}).values():
            total += queue.qsize()
        return total

    def empty(self, key: Any = DEFAULT_KEY) -> bool:
        """Check if the channel queue is empty.

        Args:
            key (Any): The key to check the queue emptiness for.

        """
        return self.qsize(key) == 0

    def queued_summary(self) -> tuple[int, int]:
        """Sum queued elements and weights over every key.

        Covers both the shared queues and the per-consumer queues a dealing
        dispatcher fills. Reading weight off each :class:`WeightedItem`
        makes this the byte estimate of the queued data when producers put
        a size as the weight.
        """
        items = 0
        weight = 0
        for queue in self._queue_map.values():
            for weighted in queue.peek_all():
                items += 1
                weight += weighted.weight
        for queues in self._consumer_queues.values():
            for queue in queues.values():
                for weighted in queue.peek_all():
                    items += 1
                    weight += weighted.weight
        return items, weight

    def full(self, key: Any = DEFAULT_KEY) -> bool:
        """Check if the channel queue is full.

        Args:
            key (Any): The key to check the queue fullness for.

        """
        if key not in self._queue_map:
            return False
        return self._queue_map[key].full()

    def maxsize(self, key: Any = DEFAULT_KEY) -> int:
        """Get the maximum size of the channel queue.

        Args:
            key (Any): The key to check the maximum size for.

        """
        if key not in self._queue_map:
            return self._queue_map[DEFAULT_KEY].maxsize
        return self._queue_map[key].maxsize

    def auto_recovery(self) -> bool:
        """Return whether this channel uses owner-side actor auto-recovery."""
        return self._auto_recovery

    def _collect_if_valid(
        self,
        item: Any,
        key: Any,
        src_addr: Optional[WorkerAddress],
        src_generation: Optional[int],
        weight: int,
    ) -> list[tuple[Any, Any]]:
        """Validate sender generation before invoking the collector, serialized with fence updates."""
        self._validate_sender_generation(src_addr, src_generation)
        if src_addr is None or src_generation is None or src_generation <= 0:
            return list(iter_collected(self._collector, item, key))
        with self._generation_fence_lock:
            self._check_sender_fence_locked(src_addr, src_generation)
            collected = list(iter_collected(self._collector, item, key))
            if self._collector.commit_on_collect:
                # Complete the entire fan-out before a death notification can
                # fence this sender. No queue can block or suspend this turn.
                for out_key, payload in collected:
                    self._output_queue(out_key, payload).put_nowait(
                        WeightedItem(weight=weight, item=payload)
                    )
                collected = []
            if not collected:
                emit_scheduler_trace(
                    "ch_put_accepted",
                    channel_name=self._group_name,
                    channel_rank=self._rank,
                    sender_addr=src_addr.get_name(),
                    sender_generation=src_generation,
                )
            return collected

    async def put(
        self,
        src_addr: WorkerAddress,
        nowait: bool = False,
        src_generation: Optional[int] = None,
    ):
        """Put an item into the channel queue.

        Args:
            src_addr (WorkerAddress): The address of the source worker.
            When a key is given, the channel will put the item in the queue associated with that key.
            nowait (bool): If True, directly raise asyncio.QueueFull if the queue is full. Defaults to False.
            src_generation (Optional[int]): Monotonic slot generation of ``src_addr`` for zombie fencing.

        """
        self._validate_sender_generation(src_addr, src_generation)
        try:
            item, (key, weight) = await self._transfer(
                src_addr,
                src_generation,
                lambda: self.recv(
                    src_addr.root_group_name, src_addr.rank_path, async_op=True
                ),
            )
        except (StaleGenerationError, asyncio.CancelledError):
            raise
        except Exception as exc:
            self.log_warning(f"Channel put recv from {src_addr} failed: {exc}")
            raise
        # Re-check after recv in case a death notification fenced src_addr mid-transfer,
        # validate before mutating any stateful collector, and enforce the fence atomically
        # on queue insertion (including across capacity waits).
        collected = self._collect_if_valid(item, key, src_addr, src_generation, weight)
        for idx, (out_key, out_item) in enumerate(collected):
            await self._enqueue(
                out_key,
                out_item,
                weight,
                nowait=nowait,
                src_addr=src_addr,
                src_generation=src_generation,
                emit_accept=(idx == 0),
            )

    async def put_via_ray(
        self,
        item: Any,
        weight: int,
        key: Any = DEFAULT_KEY,
        nowait: bool = False,
        src_addr: Optional[WorkerAddress] = None,
        src_generation: Optional[int] = None,
    ):
        """Put an item into the channel queue via Ray's communication. Useful when there is no worker.

        Args:
            item (Any): The item to be put into the queue.
            weight (int): The weight of the item to be put into the queue.
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            When a key is given, the channel will put the item in the queue associated with that key.
            nowait (bool): If True, directly raise asyncio.QueueFull if the queue is full. Defaults to False.
            src_addr (Optional[WorkerAddress]): Optional sender address for generation fencing.
            src_generation (Optional[int]): Optional monotonic slot generation of ``src_addr``.

        """
        collected = self._collect_if_valid(item, key, src_addr, src_generation, weight)
        for idx, (out_key, out_item) in enumerate(collected):
            await self._enqueue(
                out_key,
                out_item,
                weight,
                nowait=nowait,
                src_addr=src_addr,
                src_generation=src_generation,
                emit_accept=(idx == 0),
            )

    async def _reply(
        self,
        dst_addr: WorkerAddress,
        dst_generation: int | None,
        query_id: int,
        item: Any,
    ) -> None:
        """Send a reply only to the worker that submitted the get."""
        await self._transfer(
            dst_addr,
            dst_generation,
            lambda: self.send(
                item,
                dst_addr.root_group_name,
                dst_addr.rank_path,
                async_op=True,
                piggyback_payload=query_id,
            ),
        )

    async def get(
        self,
        dst_addr: WorkerAddress,
        query_id: int,
        key: Any = DEFAULT_KEY,
        nowait: bool = False,
        dst_generation: int | None = None,
    ) -> Any:
        """Get an item from the channel queue.

        Args:
            dst_addr (WorkerAddress): The address of the destination worker.
            dst_generation (int | None): Generation of a restartable consumer.
            query_id (int): The ID of this get query.
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            When a key is given, the channel will look for the item in the queue associated with that key.
            nowait (bool): If True, directly raise asyncio.QueueEmpty if the queue is empty. Defaults to False.

        """
        self._validate_sender_generation(dst_addr, dst_generation)
        consumer = dst_addr.get_name()
        if nowait:
            try:
                weighted_item: WeightedItem = await self._take(key, consumer, True)
            except asyncio.QueueEmpty:
                weighted_item = WeightedItem(weight=0, item=_QueueEmptySentinel())
        else:
            weighted_item: WeightedItem = await self._take(key, consumer, False)
        await self._reply(dst_addr, dst_generation, query_id, weighted_item.item)

    async def get_via_ray(self, key: Any = DEFAULT_KEY, nowait: bool = False) -> Any:
        """Get an item from the channel queue via Ray's communication. Useful when there is no worker.

        Args:
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            When a key is given, the channel will look for the item in the queue associated with that key.
            nowait (bool): If True, directly raise asyncio.QueueEmpty if the queue is empty. Defaults to False.

        """
        self.create_queue(key, self.maxsize())
        if nowait:
            weighted_item: WeightedItem = self._queue_map[key].get_nowait()
        else:
            weighted_item: WeightedItem = await self._queue_map[key].get()
        return weighted_item.item

    async def get_batch(
        self,
        dst_addr: WorkerAddress,
        query_id: int,
        target_weight: int,
        key: str = DEFAULT_KEY,
        dst_generation: int | None = None,
    ) -> list[Any]:
        """Get a batch of items from the channel queue based on the batch weight.

        Args:
            dst_addr (WorkerAddress): The address of the destination worker.
            dst_generation (int | None): Generation of a restartable consumer.
            query_id (int): The ID of this get query.
            target_weight (int): The target weight for the batch. The batch will contain items until the total weight reaches this value.
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            When a key is given, the channel will look for the item in the queue associated with that key.

        """
        self._validate_sender_generation(dst_addr, dst_generation)
        queue = self._queue_for_get(key, dst_addr.get_name())
        batch = []
        current_weight = 0
        while True:
            next_item: WeightedItem = await queue.peek()
            if next_item is None or current_weight + next_item.weight > target_weight:
                break
            current_weight += next_item.weight
            item = await queue.get()
            batch.append(item.item)
            if current_weight >= target_weight:
                break

        await self._reply(dst_addr, dst_generation, query_id, batch)

    async def get_batch_via_ray(
        self, target_weight: int, key: Any = DEFAULT_KEY
    ) -> list[Any]:
        """Get a batch of items from the channel queue via Ray's communication based on the batch weight.

        Args:
            target_weight (int): The target weight for the batch. The batch will contain items until the total weight reaches this value.
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            When a key is given, the channel will look for the item in the queue associated with that key.

        """
        self.create_queue(key, self.maxsize())
        batch = []
        current_weight = 0
        while True:
            next_item: WeightedItem = await self._queue_map[key].peek()
            if next_item is None or current_weight + next_item.weight > target_weight:
                break
            current_weight += next_item.weight
            item = await self._queue_map[key].get()
            batch.append(item.item)
            if current_weight >= target_weight:
                break
        return batch

    def peek_all(self, key: Any = DEFAULT_KEY) -> list[Any]:
        """Get all items from the channel queue without removing them.

        Args:
            key (Any): The key to get the item from. A unique identifier for a specific set of items.
            When a key is given, the channel will look for the item in the queue associated with that key.

        Returns:
            List[Any]: A list of all items in the queue.

        """
        self.create_queue(key, self.maxsize())
        return self._queue_map[key].peek_all()

    def clear(self, key: Any = None):
        """Clear the channel queue for a specific key, or all queues if key is None.

        Args:
            key (Any): The key whose queue should be cleared. If None, every
                queue held by this channel worker is cleared.

        """
        if key is None:
            for queue in self._queue_map.values():
                _clear_queue(queue)
            for queues in self._consumer_queues.values():
                for queue in queues.values():
                    _clear_queue(queue)
        else:
            if key in self._queue_map:
                _clear_queue(self._queue_map[key])
            if key in self._consumer_queues:
                for queue in self._consumer_queues[key].values():
                    _clear_queue(queue)

    def remove_key(
        self,
        key: Any = DEFAULT_KEY,
        *,
        cancel_pending_gets: bool = False,
        src_addr: WorkerAddress | None = None,
        src_generation: int | None = None,
    ) -> int:
        """Drop every queued item for ``key`` and delete the key's queues.

        Unlike a get, the dropped items never leave the worker, so large
        payloads are not pulled to the caller's node. By default a blocked
        reader is not woken. The default key cannot be removed: every other queue
        inherits its maxsize. The next put on ``key`` re-creates the queue.

        Args:
            key (Any): The key whose items and queues are dropped.
            cancel_pending_gets (bool): Fail blocked gets with KeyError. Only
                use this when all readers of the key have disconnected.
            src_addr: Address of the caller retiring the key.
            src_generation: Caller generation, when the caller is restartable.

        Returns:
            int: The number of items that were dropped, across the shared
            queue and all per-consumer queues.

        """
        if key == DEFAULT_KEY:
            raise ValueError(
                f"Expected a key other than the default queue, got {key!r}"
            )
        # A delayed cleanup must never detach the replacement's inbox.
        self._validate_sender_generation(src_addr, src_generation)
        fenced = (
            src_addr is not None and src_generation is not None and src_generation > 0
        )
        with self._generation_fence_lock if fenced else nullcontext():
            if fenced:
                self._check_sender_fence_locked(src_addr, src_generation)
            dropped = self.qsize(key)
            shared = self._queue_map.pop(key, None)
            consumers = self._consumer_queues.pop(key, {})
        if cancel_pending_gets:
            if shared is not None:
                shared.cancel_pending_gets(key)
            for queue in consumers.values():
                queue.cancel_pending_gets(key)
        return dropped

    def _resolve_replica_rank_for_node(self, src_node_rank: int) -> int:
        """Resolve the channel replica rank hosted on ``src_node_rank``."""
        if src_node_rank in self._node_rank_to_channel_rank:
            return self._node_rank_to_channel_rank[src_node_rank]
        if src_node_rank >= 0 and self._worker_manager is not None:
            for rank in self._worker_manager.get_group_ranks(self._group_name):
                info = self._worker_manager.get_worker_info(
                    WorkerAddress(self._group_name, rank)
                )
                if info is not None and info.alive:
                    self._node_rank_to_channel_rank[info.cluster_node_rank] = rank
            if src_node_rank in self._node_rank_to_channel_rank:
                return self._node_rank_to_channel_rank[src_node_rank]
        if not self._node_rank_to_channel_rank:
            return src_node_rank if 0 <= src_node_rank < self._world_size else 0
        return 0

    async def ensure_key_replica(self, key: Any, src_node_rank: int = -1) -> int:
        """Assign (or fetch) the replica rank that should host the given key.

        If the key is new, choose the replica placed on ``src_node_rank`` using
        the resolved node-to-replica mapping, falling back to rank 0 if no
        replica lives on that node.
        """
        default_rank = self._resolve_replica_rank_for_node(src_node_rank)
        return self._key_to_channel_rank.setdefault(key, default_rank)
