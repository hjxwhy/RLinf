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
import os
import signal
import sys
import threading
import time
import uuid
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Generic,
    Literal,
    NamedTuple,
    Optional,
    TypeVar,
)

import numpy as np
import ray
import ray.remote_function

from ..cluster import Cluster, ClusterEnvVar
from ..hardware import AcceleratorUtil
from ..placement import (
    NodePlacementStrategy,
    PackedPlacementStrategy,
    Placement,
    PlacementStrategy,
)
from ..trace import emit_scheduler_trace
from .worker import (
    Worker,
    WorkerAddress,
    WorkerClsType,
)

if TYPE_CHECKING:
    from ..manager import WorkerManager

ClsType = TypeVar("ClsType")

# Only best-effort cleanup may absorb a failed membership refresh.
_REFRESH_ERRORS = (
    ray.exceptions.RayError,
    RuntimeError,
    ValueError,
    ConnectionError,
    TimeoutError,
)


class ErrorPolicy(Enum):
    """Per-call error handling policy for :class:`WorkerGroup` remote calls.

    Attributes:
        FAILOVER: Run the group's auto-recovery budgets first, then terminate
            the driver process on unrecoverable failure.
        RAISE: Bypass the group's ``max_restarts`` / ``max_func_retries``
            budgets and raise :class:`WorkerGroupFuncExecutionError` from
            ``.wait()`` on the first failure without terminating the driver or
            pruning the failing worker.
        PRUNE: Bypass the group's ``max_restarts`` / ``max_func_retries``
            budgets, prune failed ranks on the first failure, and return
            ``None`` in their result slots without raising.
        RECOVER_OR_PRUNE: Recover transient failures and isolate ranks with a
            permanent setup error. Fail the call if every target is isolated.

    """

    FAILOVER = "failover"
    RAISE = "raise"
    PRUNE = "prune"
    RECOVER_OR_PRUNE = "recover_or_prune"


class WorkerSetupError(ValueError):
    """A permanent configuration error confined to one worker."""


def _validate_error_policy(policy: ErrorPolicy) -> ErrorPolicy:
    """Validate that ``policy`` is an :class:`ErrorPolicy` member."""
    if not isinstance(policy, ErrorPolicy):
        expected = ", ".join(f"ErrorPolicy.{member.name}" for member in ErrorPolicy)
        raise TypeError(
            f"on_error must be an ErrorPolicy ({expected}), got {policy!r}."
        )
    return policy


class WorkerGroupFuncExecutionError(RuntimeError):
    """Raised when a worker-group function fails without terminating the driver."""

    def __init__(
        self,
        func_name: str,
        cls_name: str,
        failed_ranks: list[int],
        restart_counts: dict[int, int],
        func_retry_counts: dict[int, int],
        last_errors: dict[int, BaseException | str],
        reason: str = "failed after exhausting recovery budget",
    ):
        """Initialize the error with per-rank failure and recovery diagnostics."""
        self.func_name = func_name
        self.cls_name = cls_name
        self.failed_ranks = sorted(failed_ranks)
        self.restart_counts = dict(restart_counts)
        self.func_retry_counts = dict(func_retry_counts)
        self.last_errors = {
            rank: str(error)
            for rank, error in last_errors.items()
            if rank in failed_ranks
        }
        self.last_exceptions: dict[int, BaseException] = {
            rank: error
            for rank, error in last_errors.items()
            if rank in failed_ranks and isinstance(error, BaseException)
        }
        details = ", ".join(
            (
                f"rank={rank} restarts={self.restart_counts.get(rank, 0)} "
                f"func_retries={self.func_retry_counts.get(rank, 0)} "
                f"error={self.last_errors.get(rank, 'unknown')}"
            )
            for rank in self.failed_ranks
        )
        super().__init__(f"{cls_name}.{func_name} {reason}: {details}")


class HttpServerInfo(NamedTuple):
    """Metadata for a started worker-group HTTP server."""

    host: str
    port: int
    path: str
    url: str


class WorkerGroup(Generic[WorkerClsType]):
    """The class that enables a worker to become a group of workers that can be executed collectively."""

    SHUTDOWN_RPC_TIMEOUT_S: float = 10.0
    _RECOVERY_READY_TIMEOUT_S = 120.0
    _RECOVERY_CLEANUP_TIMEOUT_S = 1.0

    @dataclass
    class WorkerRank:
        """A class that represents the ray actor and its rank in the worker group."""

        worker: ray.ObjectRef | Worker
        rank: int
        unique_id: str | None = None
        generation: int | None = None

    def __init__(self, worker_cls: type[Worker], args, kwargs):
        """Initialize the WorkerGroup with a worker class. Used as a decorator to create a worker group.

        Args:
            worker_cls (Type[Worker]): The worker class to be used in the group.
            args: The positional arguments of the class.
            kwargs: The keyword arguments of the class.

        """
        self._worker_cls = worker_cls
        self._worker_cls_args = args
        self._worker_cls_kwargs = kwargs
        self._worker_group_name = f"worker_group_{worker_cls.__name__}"

        self._workers: list[WorkerGroup.WorkerRank] = []
        self._cluster = None

        self._group_size = None
        # The strategy to place workers on different GPUs
        self._placement_strategy = None

        self._data_io_ranks = None
        self._http_server = None
        self._http_server_loop = None
        self._http_server_thread = None
        self._http_server_host = None
        self._http_server_port = None
        self._http_server_path = "/call"
        self._http_registered_functions: dict[str, str] = {}
        self._membership_lock = threading.RLock()
        self._lifecycle_lock = threading.RLock()
        self._placements_by_rank: dict[int, Placement] = {}
        self._isolate_gpu = True
        self._catch_system_failure = None
        self._max_concurrency = None
        self._disable_distributed_log = False
        self._max_restarts = 0
        self._max_func_retries = 0
        self._retry_exceptions: tuple[type[Exception], ...] | None = None
        self._failover = True
        self._is_owner = True
        self._inflight_results_lock = threading.RLock()
        self._inflight_results: dict[str, "WorkerGroupFuncResult"] = {}
        self._recovery_state_lock = threading.Lock()
        self._active_recovery_ranks: set[int] = set()
        self._retiring_workers: dict[int, WorkerGroup.WorkerRank] = {}
        self._pending_recovery_ranks: set[int] = set()
        self._cancelled_recovery_ranks: set[int] = set()
        self._is_shut_down = False

    def __getstate__(self) -> dict:
        """Return a pickle-safe non-owner snapshot of the worker-group state."""
        state = self.__dict__.copy()
        for field in (
            "_membership_lock",
            "_lifecycle_lock",
            "_inflight_results_lock",
            "_recovery_state_lock",
            "_http_server",
            "_http_server_loop",
            "_http_server_thread",
            "_inflight_results",
            "_active_recovery_ranks",
            "_retiring_workers",
            "_pending_recovery_ranks",
            "_cancelled_recovery_ranks",
            "_is_shut_down",
        ):
            state.pop(field, None)
        state["_is_owner"] = False
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore worker-group state after unpickling."""
        self.__dict__.update(state)
        self._is_owner = state.get("_is_owner", False)
        self._membership_lock = threading.RLock()
        self._lifecycle_lock = threading.RLock()
        self._inflight_results_lock = threading.RLock()
        self._recovery_state_lock = threading.Lock()
        self._http_server = None
        self._http_server_loop = None
        self._http_server_thread = None
        self._inflight_results = {}
        self._active_recovery_ranks = set()
        self._retiring_workers = {}
        self._pending_recovery_ranks = set()
        self._cancelled_recovery_ranks = set()
        self._is_shut_down = False

    def _require_owner(self, action: str) -> None:
        """Ensure mutating lifecycle operations only run on the owning handle."""
        if not self._is_owner:
            raise RuntimeError(
                f"Cannot {action} on a non-owner WorkerGroup handle for "
                f"'{self._worker_group_name}'; use the handle returned by launch()."
            )

    @property
    def worker_cls_name(self) -> str:
        """Get the name of the worker class."""
        return self._worker_cls.__name__

    @property
    def worker_group_name(self) -> str:
        """Get the name of the worker group."""
        return self._worker_group_name

    @property
    def worker_info_list(self):
        """Get the list of workers in the group."""
        return self._workers

    def _sort_workers(self):
        self._workers.sort(key=lambda worker_rank: worker_rank.rank)

    def _register_inflight_result(self, result: "WorkerGroupFuncResult") -> None:
        """Track a submitted worker-group function while it is unresolved."""
        with self._inflight_results_lock:
            self._inflight_results[result.call_id] = result
            shutting_down = self._is_shut_down
        # Dispatch can finish registering after shutdown took its cancellation snapshot.
        if shutting_down:
            result._mark_ranks_terminal_forced(result._target_ranks)

    def _unregister_inflight_result(self, result: "WorkerGroupFuncResult") -> None:
        """Stop tracking a worker-group function once it resolves."""
        with self._inflight_results_lock:
            self._inflight_results.pop(result.call_id, None)

    def _snapshot_inflight_results(self) -> list["WorkerGroupFuncResult"]:
        """Return a stable snapshot of currently in-flight logical calls."""
        with self._inflight_results_lock:
            return list(self._inflight_results.values())

    def _snapshot_active_recovery_ranks(self) -> set[int]:
        """Return ranks currently going through shared recovery."""
        with self._recovery_state_lock:
            return set(self._active_recovery_ranks)

    def _snapshot_pending_recovery_ranks(self) -> set[int]:
        """Return ranks that should be replayed once recovery finishes."""
        with self._recovery_state_lock:
            return set(self._pending_recovery_ranks)

    def _mark_ranks_pending_recovery(self, ranks: list[int]) -> None:
        """Record ranks that new calls should include for replay."""
        with self._recovery_state_lock:
            if self._is_shut_down:
                return
            eligible = [r for r in ranks if r not in self._cancelled_recovery_ranks]
            self._pending_recovery_ranks.update(eligible)

    def _evict_failed_worker_for_recovery(
        self,
        rank: int,
        failed_worker: Any,
        on_evicted: Optional[Callable[[], bool]] = None,
    ) -> None:
        """Detach only the failed incarnation and keep the rank available for replay."""
        with self._lifecycle_lock:
            if on_evicted is not None and not on_evicted():
                return
            if self._is_shut_down:
                return
            # Dispatch must see the rank as active or pending throughout eviction.
            self._mark_ranks_pending_recovery([rank])
            self._scale_down_if_active(
                [rank],
                expected_workers={rank: failed_worker}
                if failed_worker is not None
                else None,
                force=True,
                clear_auto_recovery=False,
                defer_shutdown=True,
            )
            self._trigger_recovery(rank)

    def _trigger_recovery(self, rank: int) -> None:
        """Reserve one recovery thread per rank, including teardown of cancelled ranks."""
        with self._recovery_state_lock:
            if self._is_shut_down or rank in self._active_recovery_ranks:
                return
            if (
                rank in self._cancelled_recovery_ranks
                and rank not in self._retiring_workers
            ):
                return
            self._active_recovery_ranks.add(rank)
            try:
                threading.Thread(
                    target=self._recover_rank, args=(rank,), daemon=True
                ).start()
            except RuntimeError:
                self._active_recovery_ranks.discard(rank)
                raise

    def _recover_rank(self, rank: int) -> None:
        """Release the old actor name outside the lifecycle lock before relaunch."""
        try:
            with self._lifecycle_lock, self._recovery_state_lock:
                retired = self._retiring_workers.get(rank)
            if retired is not None:
                self._retire_worker(retired)
                with self._recovery_state_lock:
                    cancelled = rank in self._cancelled_recovery_ranks
                if cancelled:
                    self._clear_dead_ranks_auto_recovery([rank])
                    self._refresh_survivors_after_unrecovered([rank])
                    return
            self._recover_inflight_ranks([rank])
        finally:
            with self._recovery_state_lock:
                self._active_recovery_ranks.discard(rank)
                failed_again = rank in self._retiring_workers
            if failed_again:
                self._trigger_recovery(rank)

    def _clear_dead_ranks_auto_recovery(self, ranks: list[int]) -> None:
        """Disable ``auto_recovery`` on dead ranks so peer collectives fail fast."""
        if not ranks or self._cluster is None:
            return
        from ..manager import WorkerManager

        try:
            wm = WorkerManager.get_proxy(no_wait=True)
            for rank in ranks:
                wm.clear_worker_auto_recovery(
                    WorkerAddress(self._worker_group_name, rank),
                    _manager_call_timeout=self._RECOVERY_CLEANUP_TIMEOUT_S,
                )
        except (ray.exceptions.RayError, ValueError, RuntimeError) as exc:
            Worker.logger.debug(
                f"Failed to clear auto_recovery for ranks {ranks} in group "
                f"{self._worker_group_name}: {exc}"
            )

    def _unregister_dead_rank_on_raise(
        self, rank: int, *, expected_worker: Any = None
    ) -> None:
        """Mark a dead actor non-recoverable on ErrorPolicy.RAISE so peers fail fast."""
        if self._cluster is None:
            return
        found = False
        unique_id: str | None = None
        generation: int | None = None
        with self._membership_lock:
            for worker_info in self._workers:
                if worker_info.rank == rank:
                    if (
                        expected_worker is not None
                        and worker_info.worker != expected_worker
                    ):
                        return
                    found = True
                    unique_id = worker_info.unique_id
                    generation = worker_info.generation
                    break
        if not found:
            return
        from ..manager import WorkerManager

        try:
            WorkerManager.get_proxy().unregister_worker(
                WorkerAddress(self._worker_group_name, rank),
                unique_id=unique_id,
                generation=generation,
                clear_auto_recovery=True,
            )
        except (ray.exceptions.RayError, ValueError, RuntimeError) as exc:
            Worker.logger.debug(
                f"Failed to clear auto_recovery for dead worker "
                f"{self._worker_group_name}:{rank}: {exc}"
            )

    def _refresh_survivors_after_unrecovered(self, ranks: list[int]) -> None:
        """Restore survivor membership even when the removed ranks were cancelled."""
        if not ranks or self._cluster is None or self._is_shut_down:
            return
        try:
            self._refresh_live_workers_state(reconcile=True)
        except _REFRESH_ERRORS as exc:
            Worker.logger.debug(
                f"Skipping survivor world_size refresh after unrecovered "
                f"ranks {ranks} in group {self._worker_group_name}: {exc}"
            )

    def _finish_recovery(self, ranks: set[int]) -> list[int]:
        """Release detached ranks only when no outstanding call can still recover them."""
        if not ranks:
            return []
        # Dispatch cannot register a new call between the last caller check
        # and removal from pending membership.
        with self._membership_lock:
            inflight = self._snapshot_inflight_results()
            active = set(self._active_ranks())
            with self._recovery_state_lock:
                # Ray may report a sibling's death after membership did. An
                # outstanding result can still request replay when it arrives.
                finished = {
                    rank
                    for rank in ranks
                    if self._is_shut_down
                    or rank in self._cancelled_recovery_ranks
                    or rank in active
                    or not any(call._can_attempt_recovery(rank) for call in inflight)
                }
                self._pending_recovery_ranks.difference_update(finished)
        detached = sorted(finished - active)
        if detached:
            self._clear_dead_ranks_auto_recovery(detached)
        return detached

    def _settle_delayed_results(self, ranks: set[int]) -> None:
        """Retire pending membership when a late Ray result needs no replay."""
        pending = ranks & self._snapshot_pending_recovery_ranks()
        if not pending:
            return
        with self._lifecycle_lock:
            with self._recovery_state_lock:
                pending &= self._pending_recovery_ranks
                pending.difference_update(self._retiring_workers)
            inflight = self._snapshot_inflight_results()
            detached = self._finish_recovery(
                {
                    r
                    for r in pending
                    if not any(call._still_needs_recovery(r) for call in inflight)
                }
            )
            if detached and self._group_size != len(self._active_ranks()):
                self._refresh_survivors_after_unrecovered(detached)

    def _recover_inflight_ranks(self, ranks: list[int]) -> bool:
        """Recover failed ranks once and replay them across all inflight calls."""
        with self._lifecycle_lock:
            with self._recovery_state_lock:
                # Another failure can enqueue teardown after _recover_rank
                # checked for it. Its next pass will own the restart budget.
                requested_ranks = sorted(set(ranks).difference(self._retiring_workers))
                if not requested_ranks:
                    return False
                if self._is_shut_down:
                    self._pending_recovery_ranks.difference_update(requested_ranks)
                    shut_down = True
                    cancelled: list[int] = []
                else:
                    shut_down = False
                    cancelled = [
                        r
                        for r in requested_ranks
                        if r in self._cancelled_recovery_ranks
                    ]
                    if cancelled:
                        self._pending_recovery_ranks.difference_update(cancelled)

            if shut_down:
                self._clear_dead_ranks_auto_recovery(requested_ranks)
                for result in self._snapshot_inflight_results():
                    result._mark_ranks_terminal_forced(requested_ranks)
                return False

            inflight_results = self._snapshot_inflight_results()
            if cancelled:
                for result in inflight_results:
                    result._mark_ranks_terminal_forced(cancelled)

            cancelled_set = set(cancelled)
            # Recover a rank while *any* inflight call still needs it.
            needed_ranks = [
                rank
                for rank in requested_ranks
                if rank not in cancelled_set
                and any(
                    result._still_needs_recovery(rank) for result in inflight_results
                )
            ]
            active_now = set(self._active_ranks())
            recoverable_ranks = [
                rank
                for rank in needed_ranks
                if any(
                    result._still_needs_recovery(rank)
                    and result._can_attempt_recovery(
                        rank, charge_restart=rank not in active_now
                    )
                    for result in inflight_results
                )
            ]
            # A rejected replay can finish its last caller before teardown runs.
            # Finalize detached ranks even when no caller remains to retry them.
            finished = set(requested_ranks) - set(recoverable_ranks)
            if finished:
                detached = self._finish_recovery(finished)
                exhausted_ranks = sorted(finished.intersection(needed_ranks))
                if exhausted_ranks or self._group_size != len(active_now):
                    self._refresh_survivors_after_unrecovered(
                        sorted(set(detached) - cancelled_set)
                    )
                if exhausted_ranks:
                    for result in self._snapshot_inflight_results():
                        result._mark_ranks_terminal_if_exhausted(exhausted_ranks)

            if not needed_ranks:
                return True
            if not recoverable_ranks:
                return False

            with self._recovery_state_lock:
                self._pending_recovery_ranks.update(recoverable_ranks)
                emit_scheduler_trace(
                    "ar_recovery_start",
                    group_name=self._worker_group_name,
                    ranks=list(recoverable_ranks),
                )

            already_active_ranks = [r for r in recoverable_ranks if r in active_now]
            ranks_to_relaunch = [r for r in recoverable_ranks if r not in active_now]

            for result in inflight_results:
                # Spend restart budget only for ranks that actually need relaunching;
                # ranks already active are marked waiting for replay without charging a restart.
                if ranks_to_relaunch:
                    result._begin_recovery_attempt(
                        ranks_to_relaunch, charge_restart=True
                    )
                if already_active_ranks:
                    result._begin_recovery_attempt(
                        already_active_ranks, charge_restart=False
                    )

        # Discovery and actor startup are independent. Only membership changes
        # and replay scheduling need to serialize with scale_down.
        recovered_ranks = self._recover_failed_workers(recoverable_ranks)
        with self._lifecycle_lock:
            # A new call may already have evicted the replacement before replay.
            workers = self._rank_to_worker()
            recovered_ranks = [r for r in recovered_ranks if r in workers]
            try:
                with self._recovery_state_lock:
                    self._pending_recovery_ranks.difference_update(recovered_ranks)
                    cancelled_recovered = [
                        r
                        for r in recovered_ranks
                        if self._is_shut_down or r in self._cancelled_recovery_ranks
                    ]
                    replayable_recovered = [
                        r
                        for r in recovered_ranks
                        if not self._is_shut_down
                        and r not in self._cancelled_recovery_ranks
                    ]
                replay_results = self._snapshot_inflight_results()
                for result in replay_results:
                    # Fan the recovered ranks back out to every inflight logical call,
                    # skipping ranks cancelled by a concurrent scale_down during launch.
                    if cancelled_recovered:
                        result._mark_ranks_terminal_forced(cancelled_recovered)
                    if replayable_recovered:
                        result._schedule_replay_on_recovered_ranks(replayable_recovered)
                return bool(replayable_recovered)
            finally:
                clear_unrecovered = self._finish_recovery(
                    set(recoverable_ranks) - set(recovered_ranks)
                )
                with self._recovery_state_lock:
                    emit_scheduler_trace(
                        "ar_recovery_end",
                        group_name=self._worker_group_name,
                        ranks=list(recoverable_ranks),
                        recovered_ranks=list(recovered_ranks),
                        pending_recovery_ranks=sorted(self._pending_recovery_ranks),
                    )
                if clear_unrecovered:
                    self._refresh_survivors_after_unrecovered(clear_unrecovered)
                for result in self._snapshot_inflight_results():
                    result._mark_ranks_terminal_if_exhausted(recoverable_ranks)

    def _rank_to_worker(self) -> dict[int, ray.ObjectRef]:
        with self._membership_lock:
            return {
                worker_info.rank: worker_info.worker for worker_info in self._workers
            }

    def _active_ranks(self) -> list[int]:
        with self._membership_lock:
            return sorted(worker_info.rank for worker_info in self._workers)

    def sync_worker_state(self, force: bool = False) -> list[int]:
        """Sync worker liveness from WorkerManager and prune dead local workers.

        Args:
            force: Forwarded to ``_scale_down_impl`` when pruning dead ranks.

        Returns:
            list[int]: Ranks removed locally because WorkerManager explicitly
                reported them as not alive.
        """
        self._require_owner("sync_worker_state")
        from ..manager import WorkerManager

        with self._lifecycle_lock:
            with self._membership_lock:
                if self._cluster is None or len(self._workers) == 0:
                    return []
                local_ranks = [worker_info.rank for worker_info in self._workers]

            wm = WorkerManager.get_proxy()
            dead_ranks: list[int] = []
            for rank in local_ranks:
                manager_info = wm.get_worker_info(
                    WorkerAddress(self._worker_group_name, rank)
                )
                if manager_info is not None and not manager_info.alive:
                    dead_ranks.append(rank)

            if not dead_ranks:
                return []
            self._scale_down_impl(dead_ranks, force=force)
            return dead_ranks

    def _wait_for_worker_up(
        self,
        expected_ranks: Optional[list[int]] = None,
        probe_actors: bool = True,
        recovery_wait: Callable | None = None,
        staged: Optional[list["WorkerGroup.WorkerRank"]] = None,
    ) -> None:
        """Wait until WorkerManager matches the local worker-group state.

        For a staged worker, recovery_wait enforces one cancellable deadline
        across actor readiness and registration.

        Raises:
            ray.exceptions.RayActorError: An expected actor died before registration.
        """
        from ..manager import WorkerManager

        if self._cluster is None:
            return

        require_exact_ranks = expected_ranks is None
        expected_ranks = (
            sorted(expected_ranks)
            if expected_ranks is not None
            else self._active_ranks()
        )
        worker_manager = WorkerManager.get_proxy(no_wait=recovery_wait is not None)
        expected_actor_names: dict[int, str] = {}
        expected_worker_handles: dict[int, ray.actor.ActorHandle] = {}
        expected_unique_ids: dict[int, str | None] = {}
        expected_workers = []
        if expected_ranks:
            with self._membership_lock:
                expected_workers = [
                    worker_info
                    for worker_info in (self._workers if staged is None else staged)
                    if worker_info.rank in expected_ranks
                ]
                expected_unique_ids = {
                    worker_info.rank: worker_info.unique_id
                    for worker_info in expected_workers
                }
            if probe_actors:
                actor_name_refs = [
                    worker_info.worker.get_actor_name.remote()
                    for worker_info in expected_workers
                ]
                actor_names = (recovery_wait or ray.get)(actor_name_refs)
                expected_actor_names = {
                    worker_info.rank: actor_name
                    for worker_info, actor_name in zip(
                        expected_workers, actor_names, strict=True
                    )
                }
                expected_worker_handles = {
                    worker_info.rank: worker_info.worker
                    for worker_info in expected_workers
                }
            else:
                expected_actor_names = {
                    worker_info.rank: WorkerAddress.from_parent_name_rank(
                        self._worker_group_name, worker_info.rank
                    ).get_name()
                    for worker_info in expected_workers
                }

        count = 0
        expected_rank_set = set(expected_ranks)
        while True:
            # A concurrent replacement may already be registered remotely
            # while it is still waiting for readiness outside local membership.
            if require_exact_ranks:
                registered = set(
                    worker_manager.get_group_ranks(self._worker_group_name)
                )
                registered -= self._snapshot_active_recovery_ranks() - expected_rank_set
            if not require_exact_ranks or registered == expected_rank_set:
                consistent = True
                synced_infos: dict[int, Any] = {}
                for rank in expected_ranks:
                    address = WorkerAddress(self._worker_group_name, rank)
                    try:
                        worker_info = worker_manager.get_worker_info(address)
                    except ray.exceptions.GetTimeoutError:
                        if recovery_wait is None:
                            raise
                        consistent = False
                        break
                    expected_uid = expected_unique_ids.get(rank)
                    if (
                        worker_info is None
                        or not worker_info.alive
                        or worker_info.actor_name != expected_actor_names[rank]
                        or (
                            expected_uid is not None
                            and worker_info.unique_id != expected_uid
                        )
                    ):
                        consistent = False
                        break
                    synced_infos[rank] = worker_info
                if consistent:
                    with self._membership_lock:
                        for worker_rank in expected_workers:
                            info = synced_infos.get(worker_rank.rank)
                            if info is not None and (
                                worker_rank.unique_id is None
                                or worker_rank.unique_id == info.unique_id
                            ):
                                worker_rank.unique_id = info.unique_id
                                worker_rank.generation = (
                                    info.generation if info.generation > 0 else None
                                )
                    return

            # Fail fast if a worker we wait on has already died: WorkerManager
            # will never sync a dead actor, so otherwise we would poll forever.
            if count % 1000 == 0:
                if expected_worker_handles:
                    probe_refs = [
                        handle._is_ready.remote()
                        for handle in expected_worker_handles.values()
                    ]
                    try:
                        if recovery_wait is None:
                            ray.get(probe_refs, timeout=Cluster.MANAGER_CALL_TIMEOUT_S)
                        else:
                            recovery_wait(probe_refs)
                    except ray.exceptions.GetTimeoutError:
                        pass
                    except ray.exceptions.RayActorError as error:
                        raise ray.exceptions.RayActorError(
                            error_msg=(
                                f"Worker(s) in group {self._worker_group_name} died while "
                                f"waiting to sync ranks {expected_ranks}: {error}"
                            )
                        ) from error
                elif expected_actor_names:
                    for rank, actor_name in expected_actor_names.items():
                        info = worker_manager.get_worker_info(
                            WorkerAddress(self._worker_group_name, rank)
                        )
                        if (info is not None and not info.alive) or (
                            ray.is_initialized()
                            and not Worker.check_worker_alive(actor_name)
                        ):
                            raise ray.exceptions.RayActorError(
                                error_msg=(
                                    f"Worker {actor_name} in group {self._worker_group_name} "
                                    f"died while waiting to sync ranks {expected_ranks}."
                                )
                            )

            time.sleep(0.001)
            count += 1
            if count % Cluster.TIMEOUT_WARN_TIME == 0:
                Worker.logger.warning(
                    f"Waiting for WorkerManager to sync group {self._worker_group_name} to ranks {expected_ranks} for {count // 1000} seconds."
                )

    def _resolve_scale_up_ranks(self, num_new_workers: int) -> list[int]:
        """Pick group ranks for scale-up, reusing dead ranks first."""
        from ..manager import WorkerManager

        if num_new_workers <= 0:
            return []

        worker_manager = WorkerManager.get_proxy()
        registered_ranks = worker_manager.get_group_registered_ranks(
            self._worker_group_name
        )
        unavailable_ranks = set(self._active_ranks())
        with self._recovery_state_lock:
            unavailable_ranks.update(
                self._active_recovery_ranks,
                self._pending_recovery_ranks,
                self._retiring_workers,
            )
        reusable_ranks = [
            rank for rank in registered_ranks if rank not in unavailable_ranks
        ][:num_new_workers]

        next_rank = registered_ranks[-1] + 1 if registered_ranks else 0
        while len(reusable_ranks) < num_new_workers:
            reusable_ranks.append(next_rank)
            next_rank += 1

        return reusable_ranks

    @classmethod
    def from_group_name(
        cls,
        worker_cls: type[ClsType],
        group_name: str,
        worker_manager: Optional["WorkerManager"] = None,
    ) -> "WorkerGroup[ClsType] | ClsType":
        """Retrieve a non-owner handle to an existing worker group by class and name."""
        from ..manager import WorkerManager

        assert issubclass(worker_cls, Worker), (
            "Worker class must be a subclass of Worker."
        )
        assert group_name is not None, "Group name must be provided."
        assert ray.is_initialized(), (
            "The Cluster has not been initialized. Cannot retrieve any worker groups."
        )

        if worker_manager is None:
            worker_manager = WorkerManager.get_proxy()
        active_ranks = worker_manager.get_group_ranks(group_name)
        assert len(active_ranks) > 0, f"Worker group {group_name} not found."

        workers: list[WorkerGroup.WorkerRank] = []
        for rank in active_ranks:
            addr = WorkerAddress(root_group_name=group_name, ranks=rank)
            worker_info = worker_manager.get_worker_info(addr)
            if worker_info is None or not worker_info.alive:
                continue
            actor_name = worker_info.actor_name

            count = 0
            while True:
                try:
                    actor: ray.ObjectRef = ray.get_actor(
                        name=actor_name, namespace=Cluster.NAMESPACE
                    )
                    workers.append(
                        WorkerGroup.WorkerRank(
                            actor,
                            rank,
                            unique_id=worker_info.unique_id,
                            generation=(
                                worker_info.generation
                                if worker_info.generation > 0
                                else None
                            ),
                        )
                    )
                    break
                except ValueError:
                    latest_info = worker_manager.get_worker_info(addr)
                    if latest_info is None or not latest_info.alive:
                        break
                    if latest_info.actor_name != actor_name:
                        worker_info = latest_info
                        actor_name = latest_info.actor_name
                        continue
                    time.sleep(0.001)
                    count += 1
                    if count % Cluster.TIMEOUT_WARN_TIME == 0:
                        Worker.logger.warning(
                            f"Retrieving worker group {group_name}. Waiting for its rank {rank} to be up for {count // 1000} seconds..."
                        )

        if not workers:
            raise RuntimeError(
                f"Worker group {group_name} has no alive workers remaining."
            )

        worker_group = worker_cls.create_group()
        worker_group._is_owner = False
        worker_group._cluster = Cluster()
        worker_group._worker_group_name = group_name
        worker_group._group_size = len(workers)
        worker_group._world_size = len(workers)
        worker_group._workers = workers
        worker_group._sort_workers()
        worker_group._attach_cls_func()
        return worker_group

    def launch(
        self: "WorkerGroup[WorkerClsType]",
        cluster: Cluster,
        placement_strategy: Optional[PlacementStrategy] = None,
        name: Optional[str] = None,
        max_concurrency: Optional[int] = None,
        isolate_gpu: bool = True,
        catch_system_failure: Optional[bool] = None,
        disable_distributed_log: bool = False,
        max_restarts: int = 0,
        max_func_retries: int = 0,
        failover: bool = True,
        retry_exceptions: tuple[type[Exception], ...] | None = None,
    ) -> "WorkerGroup[WorkerClsType] | WorkerClsType":
        """Create a worker group with the specified cluster and options.

        Args:
            cluster (ClusterResource): The cluster resource to use for worker placement.
            placement_strategy (Optional[PlacementStrategy]): The strategy to use for placing workers on nodes.
            name (str, optional): The name of the worker group.
            max_concurrency (Optional[int]): The maximum concurrency for the worker's underlying ray actor. See https://docs.ray.io/en/latest/ray-core/actors/async_api.html#setting-concurrency-in-async-actors for detailed explanation.
            isolate_gpu (bool): Whether a worker should only see the GPUs that it's assigned via controlling CUDA_VISIBLE_DEVICES. Defaults to True.
            catch_system_failure (Optional[bool]): Whether to catch system exit and signals in the worker process. If None, the environment variable RLINF_CATCH_FAILURE will take effect, whose default value is True. If set, then it will override the environment variable.
            disable_distributed_log (bool): Whether to disable distributed log for the worker group.
            max_restarts (int): Maximum number of worker restarts per rank for
                one logical function execution. Set to ``-1`` for unlimited.
            max_func_retries (int): Maximum number of function retries per rank
                for one logical function execution. Set to ``-1`` for unlimited.
            retry_exceptions: Restrict automatic recovery to these exception types.
                By default all failures are eligible for the configured retries.
            failover (bool): If True (default), terminate the main process when
                a worker function fails irrecoverably. If False, the driver
                continues running: when auto-recovery is disabled
                (``max_restarts == 0`` or ``max_func_retries == 0``), failed
                ranks are pruned and ``.wait()`` returns partial results with
                ``None`` at failed positions; when auto-recovery is enabled and
                exhausts its retry budget, ``.wait()`` raises
                ``WorkerGroupFuncExecutionError``.

        Returns:
            WorkerGroup: An instance of WorkerGroup with the specified configuration.

        """
        self._cluster = cluster

        self._placement_strategy = placement_strategy
        self._isolate_gpu = isolate_gpu
        self._catch_system_failure = catch_system_failure
        self._max_concurrency = max_concurrency
        self._disable_distributed_log = disable_distributed_log
        self._max_restarts = max_restarts
        self._max_func_retries = max_func_retries
        self._retry_exceptions = retry_exceptions
        self._failover = failover
        if self._max_restarts < -1:
            raise ValueError("max_restarts must be greater than or equal to -1.")
        if self._max_func_retries < -1:
            raise ValueError("max_func_retries must be greater than or equal to -1.")
        if self._catch_system_failure is None:
            self._catch_system_failure = (
                Cluster.get_sys_env_var(ClusterEnvVar.CATCH_FAILURE, "0") == "1"
            )

        if self._placement_strategy is None:
            if cluster.num_accelerators > 0:
                # Use all resources by default
                self._placement_strategy = PackedPlacementStrategy(
                    0, cluster.num_accelerators - 1
                )
            else:
                # If no accelerator is available, just launch one worker on CPU
                self._placement_strategy = NodePlacementStrategy([0])
        if name is not None:
            self._worker_group_name = name

        self._create_workers()
        self._attach_cls_func()
        self._is_ready().wait()
        self._wait_for_worker_up()
        self._group_size = len(self._workers)

        return self

    def execute_on(
        self: "WorkerGroup[WorkerClsType]",
        *ranks: int,
        on_error: Optional[ErrorPolicy] = None,
    ) -> "_WorkerGroupCallProxy[WorkerClsType] | WorkerClsType":
        """Return a per-call view restricted to specific ranks in the worker group.

        Each returned proxy carries its own target ranks and error policy rather
        than mutating shared state on the group, so concurrent callers never
        interfere with each other.

        Args:
            ranks (int): Ranks to execute the remote function on.
            on_error (Optional[ErrorPolicy]): Optional per-call error policy:
                :attr:`ErrorPolicy.FAILOVER` runs the group's auto-recovery
                budgets first and terminates the driver on unrecoverable
                failure; :attr:`ErrorPolicy.RAISE` bypasses ``max_restarts`` /
                ``max_func_retries`` and raises
                :class:`WorkerGroupFuncExecutionError` from ``.wait()`` on the
                first failure without killing the driver or pruning the worker;
                :attr:`ErrorPolicy.PRUNE` bypasses ``max_restarts`` /
                ``max_func_retries``, prunes failed ranks on the first failure,
                and returns ``None`` in their slots without raising. Defaults
                to the group's settings. :attr:`ErrorPolicy.RECOVER_OR_PRUNE`
                isolates permanent per-rank setup errors during recovery.

        Returns:
            _WorkerGroupCallProxy: Scoped call view bound to ``ranks`` and
                ``on_error``.

        """
        if len(set(ranks)) != len(ranks):
            raise ValueError(
                f"Duplicate rank(s) specified in execute_on: {list(ranks)}."
            )
        policy = _validate_error_policy(on_error) if on_error is not None else None
        return _WorkerGroupCallProxy(self, ranks=list(ranks), on_error=policy)

    def on_error(
        self: "WorkerGroup[WorkerClsType]",
        policy: ErrorPolicy,
    ) -> "_WorkerGroupCallProxy[WorkerClsType] | WorkerClsType":
        """Return a per-call view with an explicit error-handling policy.

        Unlike :meth:`set_failover_mode`, this does not mutate shared group
        state and is safe to call from concurrent threads or coroutines.

        Args:
            policy (ErrorPolicy): One of :attr:`ErrorPolicy.FAILOVER`
                (run the group's auto-recovery budgets first, then terminate
                the driver on unrecoverable failure),
                :attr:`ErrorPolicy.RAISE` (bypass ``max_restarts`` /
                ``max_func_retries`` and raise
                :class:`WorkerGroupFuncExecutionError` from ``.wait()`` on the
                first failure without killing the driver or pruning the
                worker), or :attr:`ErrorPolicy.PRUNE` (bypass
                ``max_restarts`` / ``max_func_retries``, prune failed ranks on
                the first failure, and return ``None`` without raising), or
                :attr:`ErrorPolicy.RECOVER_OR_PRUNE` (recover transient errors
                and isolate permanent per-rank setup errors).

        Returns:
            _WorkerGroupCallProxy: Scoped call view bound to ``policy``.

        """
        return _WorkerGroupCallProxy(self, on_error=_validate_error_policy(policy))

    def scale_up(
        self: "WorkerGroup[WorkerClsType]", placement_strategy: PlacementStrategy
    ) -> list[int]:
        """Scale up the worker group with a new placement strategy.

        Args:
            placement_strategy (PlacementStrategy): Placement for the added
                workers.

        Returns:
            list[int]: Newly assigned and launched worker ranks, in ascending
                order.

        """
        self._require_owner("scale_up")
        assert self._cluster is not None, "Worker group has not been launched."
        with self._lifecycle_lock:
            with self._recovery_state_lock:
                if self._is_shut_down:
                    raise RuntimeError(
                        f"Cannot scale_up worker group '{self._worker_group_name}' after shutdown()."
                    )
            Worker.logger.info(
                f"Scaling up worker group {self._worker_group_name} from active ranks {self._active_ranks()}."
            )
            synced_dead_ranks = self.sync_worker_state()
            if synced_dead_ranks:
                Worker.logger.info(
                    f"Worker group {self._worker_group_name} pruned dead ranks before scale-up: {sorted(synced_dead_ranks)}."
                )
            placements = placement_strategy.get_placement(
                self._cluster,
                self._isolate_gpu,
                worker_group_name=self._worker_group_name,
            )
            if len(placements) == 0:
                Worker.logger.info(
                    f"Scale-up for worker group {self._worker_group_name} generated no new placements."
                )
                return []

            target_ranks = self._resolve_scale_up_ranks(len(placements))
            with self._recovery_state_lock:
                self._cancelled_recovery_ranks.difference_update(target_ranks)
            Worker.logger.info(
                f"Worker group {self._worker_group_name} scale-up assigning target ranks {target_ranks}."
            )
            existing_ranks = set(self._active_ranks())
            for placement, target_rank in zip(placements, target_ranks, strict=True):
                placement.rank = target_rank
                if placement.rank in existing_ranks:
                    raise ValueError(
                        f"Trying to scale up with duplicate rank {placement.rank} in group {self._worker_group_name}."
                    )

            self._placement_strategy = placement_strategy
            emit_scheduler_trace(
                "scale_up_start",
                group_name=self._worker_group_name,
                ranks=list(target_ranks),
                target_node_ranks=[p.cluster_node_rank for p in placements],
            )
            self._launch_placements(placements)
            emit_scheduler_trace(
                "scale_up_end",
                group_name=self._worker_group_name,
                ranks=list(target_ranks),
                active_ranks=self._active_ranks(),
            )
            Worker.logger.info(
                f"Scaled up worker group {self._worker_group_name} to active ranks {self._active_ranks()}."
            )
        return list(target_ranks)

    def scale_down(
        self: "WorkerGroup[WorkerClsType]",
        ranks: list[int],
        force: bool = False,
    ) -> "WorkerGroup[WorkerClsType] | WorkerClsType":
        """Scale down workers by ranks.

        Args:
            ranks: The ranks to remove from the worker group.
            force: If True, skip the graceful ``_shutdown`` call and
                immediately kill the actor with ``ray.kill``.  This is useful
                when a long-running function is in progress and the caller does
                not want to wait for it to finish.
        """
        self._require_owner("scale_down")
        if not ranks:
            return self
        requested_ranks = set(ranks)
        sorted_requested = sorted(requested_ranks)
        # Validate requested ranks before cancelling recovery so an invalid
        # scale_down([valid_rank, invalid_rank]) never poisons active ranks.
        with self._membership_lock:
            pre_active = set(self._active_ranks())
            with self._recovery_state_lock:
                known_ranks = (
                    pre_active
                    | self._active_recovery_ranks
                    | self._pending_recovery_ranks
                )
        invalid_ranks = sorted(requested_ranks - known_ranks)
        if invalid_ranks:
            raise ValueError(
                f"Trying to scale down non-existing ranks {invalid_ranks} in group {self._worker_group_name}. Active ranks: {pre_active}."
            )

        with self._recovery_state_lock:
            cancelled_pending = requested_ranks & (
                self._pending_recovery_ranks | self._active_recovery_ranks
            )
            self._cancelled_recovery_ranks.update(requested_ranks)
        for result in self._snapshot_inflight_results():
            result._mark_ranks_terminal_forced(sorted_requested)

        with self._lifecycle_lock:
            with self._recovery_state_lock:
                still_cancelled = requested_ranks & self._cancelled_recovery_ranks
                self._pending_recovery_ranks.difference_update(still_cancelled)
            Worker.logger.info(
                f"Scaling down worker group {self._worker_group_name}; requested ranks: {sorted_requested}, current active ranks: {self._active_ranks()}."
            )
            pre_sync_active_ranks = set(self._active_ranks())
            synced_dead_ranks = set(self.sync_worker_state(force=force))
            if synced_dead_ranks:
                Worker.logger.info(
                    f"Worker group {self._worker_group_name} pruned dead ranks before scale-down: {sorted(synced_dead_ranks)}."
                )
            active_ranks = set(self._active_ranks())
            seen_ranks = known_ranks | pre_sync_active_ranks | synced_dead_ranks
            invalid_ranks = sorted(
                rank
                for rank in requested_ranks - active_ranks
                if rank not in seen_ranks and rank not in cancelled_pending
            )
            if invalid_ranks:
                raise ValueError(
                    f"Trying to scale down non-existing ranks {invalid_ranks} in group {self._worker_group_name}. Active ranks: {active_ranks}, Synced dead ranks: {synced_dead_ranks}, Pre-sync active ranks: {pre_sync_active_ranks}."
                )

            cancelled_targets = sorted(requested_ranks & still_cancelled)
            ranks_to_remove = sorted(requested_ranks & active_ranks & still_cancelled)
            if not ranks_to_remove:
                if cancelled_targets:
                    self._clear_dead_ranks_auto_recovery(cancelled_targets)
                    for result in self._snapshot_inflight_results():
                        result._mark_ranks_terminal_forced(cancelled_targets)
                if not force:
                    self.update_state()
                    self._wait_for_worker_up(probe_actors=False)
                Worker.logger.info(
                    f"Scale-down for worker group {self._worker_group_name} had nothing left to remove after sync."
                )
                return self

            # Cancel inflight calls right after _membership_lock drops the
            # removed ranks so no concurrent _dispatch can slip past and replay
            # onto a later scale_up replacement.
            self._scale_down_impl(
                ranks_to_remove,
                force=force,
                clear_auto_recovery=True,
                on_removed=lambda _: self._cancel_inflight_calls(cancelled_targets),
            )
            dead_cancelled = sorted(set(cancelled_targets) - set(ranks_to_remove))
            if dead_cancelled:
                self._clear_dead_ranks_auto_recovery(dead_cancelled)
            Worker.logger.info(
                f"Scaled down worker group {self._worker_group_name}; removed ranks {ranks_to_remove}, remaining active ranks {self._active_ranks()}."
            )
            return self

    def set_failover_mode(self, failover: bool):
        """Set the failover mode for the worker group.

        Args:
            failover: If True, terminate the main process when a worker function
                fails irrecoverably. If False, the driver continues running:
                failed ranks are pruned with ``None`` results when recovery is
                disabled, or ``WorkerGroupFuncExecutionError`` is raised from
                ``.wait()`` once retry budgets are exhausted.
        """
        self._require_owner("set_failover_mode")
        with self._membership_lock:
            self._failover = failover

    def _cancel_inflight_calls(
        self,
        ranks: list[int],
        *,
        exclude: Optional["WorkerGroupFuncResult"] = None,
    ) -> None:
        """Mark ``ranks`` cancelled on all tracked inflight calls (except ``exclude``)."""
        for result in self._snapshot_inflight_results():
            if result is not exclude:
                result._mark_ranks_terminal_forced(ranks)

    def _isolate_setup_failure(
        self, rank: int, error: Exception, *, failed_worker: Any
    ) -> bool:
        """Retire one failed incarnation before exposing its rank to new calls."""
        with self._lifecycle_lock, self._membership_lock:
            # An unpublished launch has no handle and can only own an empty slot.
            if self._rank_to_worker().get(rank) != failed_worker:
                return False
            calls = self._snapshot_inflight_results()
            if not any(call._accepts_isolation(rank) for call in calls):
                return False
            with self._recovery_state_lock:
                if self._is_shut_down or rank in self._cancelled_recovery_ranks:
                    return False
                self._cancelled_recovery_ranks.add(rank)
                self._pending_recovery_ranks.discard(rank)
            if failed_worker is not None:
                self._scale_down_impl([rank], force=True, defer_shutdown=True)
            # Decide once for all observers. Ordinary RPCs keep a handle error
            # without initiating driver failover for this isolated incarnation.
            for call in calls:
                call._mark_ranks_terminal_forced([rank], setup_error=error)
        Worker.logger.error(
            f"Isolating {self._worker_group_name}:{rank} after setup failure: {error}"
        )
        if failed_worker is not None:
            self._trigger_recovery(rank)
        return True

    def _scale_down_impl(
        self,
        ranks: list[int],
        force: bool = False,
        clear_auto_recovery: bool = True,
        on_removed: Optional[Callable[[list[int]], None]] = None,
        defer_shutdown: bool = False,
    ) -> None:
        """Remove workers by rank without re-syncing liveness first.

        Args:
            ranks: Ranks to remove.
            force: If True, skip the graceful ``_shutdown`` remote call and
                go straight to ``ray.kill``.  Also skip ``update_state`` and
                ``_wait_for_worker_up`` on the surviving workers because they
                may be busy running in-flight functions.
            clear_auto_recovery: When True (permanent removal), clear
                ``WorkerInfo.auto_recovery`` in ``WorkerManager`` so peers fail
                fast instead of waiting for recovery.
            on_removed: Optional hook invoked immediately after ``ranks`` are
                removed from ``self._workers`` under ``_membership_lock`` and
                before tearing down actors.
            defer_shutdown: Hand detached actors to their recovery threads.
        """
        with self._lifecycle_lock:
            sorted_ranks = sorted(ranks)
            emit_scheduler_trace(
                "scale_down_start",
                group_name=self._worker_group_name,
                ranks=sorted_ranks,
                force=force,
            )
            try:
                rank_set = set(sorted_ranks)
                with self._membership_lock:
                    to_shutdown = [w for w in self._workers if w.rank in rank_set]
                    self._workers = [w for w in self._workers if w.rank not in rank_set]
                if on_removed is not None:
                    on_removed(sorted_ranks)
                if defer_shutdown:
                    with self._recovery_state_lock:
                        self._retiring_workers.update((w.rank, w) for w in to_shutdown)
                else:
                    self._shutdown_workers(
                        to_shutdown,
                        force=force,
                        clear_auto_recovery=clear_auto_recovery,
                    )
                if not force:
                    self.update_state()
                    self._wait_for_worker_up(probe_actors=False)
            except BaseException:
                emit_scheduler_trace(
                    "scale_down_rollback",
                    group_name=self._worker_group_name,
                    ranks=sorted_ranks,
                    remaining_ranks=self._active_ranks(),
                    force=force,
                )
                raise
            emit_scheduler_trace(
                "scale_down_end",
                group_name=self._worker_group_name,
                ranks=sorted_ranks,
                remaining_ranks=self._active_ranks(),
                force=force,
            )

    def _scale_down_if_active(
        self,
        ranks: list[int],
        force: bool = False,
        expected_workers: Optional[dict[int, Any]] = None,
        clear_auto_recovery: bool = True,
        on_removed: Optional[Callable[[list[int]], None]] = None,
        defer_shutdown: bool = False,
    ) -> list[int]:
        """Atomically scale down ranks that are still locally active.

        Args:
            ranks: The ranks to remove if they are still active.
            force: If True, skip the graceful ``_shutdown`` call and skip the
                survivor-wide ``update_state``/``_wait_for_worker_up`` so busy
                surviving workers are not disrupted during failure eviction.
                Recovery refreshes surviving ranks once relaunch completes or
                terminates.
            expected_workers: Optional rank-to-actor map; when provided, a rank
                is only shut down if the currently active actor handle still
                matches ``expected_workers[rank]`` (prevents a stale error from
                killing a newly recovered replacement actor).
            clear_auto_recovery: When True (permanent removal), clear
                ``WorkerInfo.auto_recovery`` in ``WorkerManager`` so peers fail
                fast instead of waiting for recovery.
            on_removed: Optional hook forwarded to ``_scale_down_impl`` after
                removing ranks from ``self._workers`` and before actor teardown.
            defer_shutdown: Hand detached actors to their recovery threads.
        """
        with self._lifecycle_lock:
            with self._membership_lock:
                active_ranks = set(self._active_ranks())
                rank_worker_map = self._rank_to_worker()
                ranks_to_remove = sorted(
                    rank
                    for rank in set(ranks) & active_ranks
                    if expected_workers is None
                    or rank not in expected_workers
                    or rank_worker_map.get(rank) == expected_workers[rank]
                )
            if not ranks_to_remove:
                return []
            impl_kwargs: dict[str, Any] = {
                "force": force,
                "clear_auto_recovery": clear_auto_recovery,
            }
            if on_removed is not None:
                impl_kwargs["on_removed"] = on_removed
            if defer_shutdown:
                impl_kwargs["defer_shutdown"] = True
            self._scale_down_impl(ranks_to_remove, **impl_kwargs)
            return ranks_to_remove

    def _unregister_worker(
        self, info: "WorkerGroup.WorkerRank", force: bool, clear_auto_recovery: bool
    ) -> tuple[str, int] | None:
        """Fence the old incarnation before kill and again after a late registration."""
        from ..manager import WorkerManager

        address = WorkerAddress.from_parent_name_rank(
            self._worker_group_name, info.rank
        )
        # A timed-out eviction cannot collect watcher responses. Recovery uses
        # the same one-way death notifications as the manager's liveness loop.
        recovery = force and not clear_auto_recovery
        options = (
            {"_manager_call_timeout": self._RECOVERY_CLEANUP_TIMEOUT_S} if force else {}
        )
        try:
            return WorkerManager.get_proxy(no_wait=force).unregister_worker(
                address,
                unique_id=info.unique_id,
                generation=info.generation,
                return_notify_request=not recovery,
                clear_auto_recovery=clear_auto_recovery,
                **options,
            )
        except (ray.exceptions.RayError, ValueError, RuntimeError) as exc:
            if not force:
                raise
            Worker.logger.warning(f"Failed to unregister {address.get_name()}: {exc}")
            return None

    def _shutdown_worker(
        self,
        worker_info: "WorkerGroup.WorkerRank",
        force: bool = False,
        clear_auto_recovery: bool = True,
    ):
        """Shutdown one worker and unregister it before returning.

        Args:
            worker_info: The worker to shut down.
            force: If True, skip the graceful ``_shutdown`` remote call and
                go straight to ``ray.kill``.  This avoids waiting for any
                in-flight function to finish on the worker.
            clear_auto_recovery: When True, clear ``WorkerInfo.auto_recovery``
                so peer collectives fail fast instead of waiting for recovery.
        """
        actor_name = WorkerAddress.from_parent_name_rank(
            self._worker_group_name, worker_info.rank
        ).get_name()

        if not force and hasattr(worker_info.worker, "_shutdown"):
            try:
                ray.get(
                    worker_info.worker._shutdown.remote(unregister=False),
                    timeout=self.SHUTDOWN_RPC_TIMEOUT_S,
                )
            except ray.exceptions.GetTimeoutError:
                Worker.logger.warning(
                    f"Timed out waiting for worker {actor_name} graceful shutdown "
                    f"after {self.SHUTDOWN_RPC_TIMEOUT_S}s; proceeding with ray.kill()."
                )
            except (ray.exceptions.RayError, ValueError, RuntimeError) as exc:
                Worker.logger.debug(
                    f"Graceful shutdown RPC for worker {actor_name} ended with "
                    f"{type(exc).__name__}: {exc}; proceeding with ray.kill()."
                )

        notify_request = self._unregister_worker(
            worker_info, force, clear_auto_recovery
        )
        recovery = force and not clear_auto_recovery
        try:
            ray.kill(worker_info.worker)
        except (ray.exceptions.RayError, RuntimeError, ValueError) as exc:
            if not recovery:
                raise
            Worker.logger.debug(f"Failed to kill worker {actor_name}: {exc}")

        start_time = time.monotonic()
        timeout = self._RECOVERY_CLEANUP_TIMEOUT_S if recovery else 30.0
        # Recovery needs the named slot to be free. A separate dashboard poll
        # can consume the entire deadline before the first GCS lookup.
        while not recovery and Worker.check_worker_alive(actor_name):
            time.sleep(0.01)
            if time.monotonic() - start_time >= timeout:
                Worker.logger.warning(
                    f"Timed out waiting for worker {actor_name} to terminate after ray.kill()."
                )
                break
        # Ray's dashboard/list_actors can report DEAD slightly before GCS frees
        # the named-actor slot; wait until GCS releases the name so immediate
        # auto-recovery relaunch does not fail with "name is already taken".
        pending = self._wait_for_gcs_actor_release([actor_name], start_time, timeout)
        if pending and (recovery or self._is_shut_down):
            raise TimeoutError(f"Ray still reserves worker name {actor_name}")
        if worker_info.unique_id is not None and notify_request is None:
            notify_request = self._unregister_worker(
                worker_info, force, clear_auto_recovery
            )
        if isinstance(notify_request, tuple):
            request_id, count = notify_request
            Worker.wait_for_cmd_responses(request_id, count, timeout_s=5.0)

    def _retire_worker(self, worker: "WorkerGroup.WorkerRank") -> None:
        """Keep the original handle until Ray releases its name."""
        final_attempt = False
        while True:
            try:
                self._shutdown_worker(worker, force=True, clear_auto_recovery=False)
            except TimeoutError as exc:
                # Concurrent shutdown may have confirmed release already.
                with self._recovery_state_lock:
                    if self._retiring_workers.get(worker.rank) is not worker:
                        return
                    # A shared monitor must visit its other ranks before retrying.
                    if (
                        not self._is_shut_down
                        and worker.rank not in self._active_recovery_ranks
                    ):
                        raise
                    # Leave the handle in _retiring_workers for shutdown() to
                    # claim once this rank's recovery thread exits.
                    if final_attempt:
                        return
                    final_attempt = self._is_shut_down
                Worker.logger.warning(f"Retrying worker teardown: {exc}")
            else:
                with self._recovery_state_lock:
                    if self._retiring_workers.get(worker.rank) is worker:
                        del self._retiring_workers[worker.rank]
                return

    def _dispatch_update_state(
        self, workers: list["WorkerGroup.WorkerRank"], world_size: int
    ) -> list[Any]:
        """Dispatch update_state commands with identity fencing and return responses."""
        worker_addresses: list[WorkerAddress] = []
        target_unique_ids: dict[WorkerAddress, str | None] = {}
        target_generations: dict[WorkerAddress, int | None] = {}
        for worker_info in workers:
            addr = WorkerAddress(self._worker_group_name, worker_info.rank)
            worker_addresses.append(addr)
            if worker_info.unique_id is not None:
                target_unique_ids[addr] = worker_info.unique_id
            if worker_info.generation is not None:
                target_generations[addr] = worker_info.generation
        return Worker.dispatch_worker_cmd(
            function_name="update_state",
            worker_addresses=worker_addresses,
            kwargs={"world_size": world_size},
            target_unique_ids=target_unique_ids or None,
            target_generations=target_generations or None,
        )

    @staticmethod
    def _wait_for_gcs_actor_release(
        actor_names: list[str], start_time: float, timeout_s: float = 30.0
    ) -> list[str]:
        """Wait for GCS release and return names still reserved at the deadline."""
        if not ray.is_initialized() or not actor_names:
            return []
        pending_names = list(actor_names)
        while pending_names:
            still_registered: list[str] = []
            for actor_name in pending_names:
                try:
                    ray.get_actor(actor_name, namespace=Cluster.NAMESPACE)
                except ValueError:
                    continue
                except (ray.exceptions.RayError, RuntimeError):
                    pass
                still_registered.append(actor_name)
            pending_names = still_registered
            if not pending_names or time.monotonic() - start_time >= timeout_s:
                break
            time.sleep(0.01)
        return pending_names

    def _shutdown_workers(
        self,
        workers: list["WorkerGroup.WorkerRank"],
        force: bool = False,
        clear_auto_recovery: bool = True,
    ) -> list[str]:
        """Shut down workers concurrently and return any names still reserved.

        Falls back to ``_shutdown_worker`` for a single worker to keep behavior
        identical for single-rank calls and tests that patch per-worker helpers.
        """
        if not workers:
            return []
        if len(workers) == 1:
            self._shutdown_worker(
                workers[0],
                force=force,
                clear_auto_recovery=clear_auto_recovery,
            )
            return []

        actor_names = [
            WorkerAddress.from_parent_name_rank(
                self._worker_group_name, w.rank
            ).get_name()
            for w in workers
        ]
        if not force:
            remaining_map: dict[Any, str] = {}
            for worker_info, actor_name in zip(workers, actor_names, strict=True):
                if hasattr(worker_info.worker, "_shutdown"):
                    try:
                        ref = worker_info.worker._shutdown.remote(unregister=False)
                        remaining_map[ref] = actor_name
                    except (ray.exceptions.RayError, ValueError, RuntimeError) as exc:
                        Worker.logger.debug(
                            f"Graceful shutdown submit for worker {actor_name} ended with "
                            f"{type(exc).__name__}: {exc}; proceeding with ray.kill()."
                        )
            if remaining_map:
                deadline = time.monotonic() + self.SHUTDOWN_RPC_TIMEOUT_S
                timed_out_names: list[str] = []
                try:
                    while remaining_map:
                        timeout = deadline - time.monotonic()
                        if timeout <= 0:
                            timed_out_names = list(remaining_map.values())
                            break
                        ready, _ = ray.wait(
                            list(remaining_map.keys()),
                            num_returns=len(remaining_map),
                            timeout=timeout,
                        )
                        if not ready:
                            timed_out_names = list(remaining_map.values())
                            break
                        for ref in ready:
                            actor_name = remaining_map.pop(ref, "")
                            try:
                                ray.get(ref, timeout=0)
                            except (
                                ray.exceptions.RayError,
                                ValueError,
                                RuntimeError,
                            ) as exc:
                                Worker.logger.debug(
                                    f"Graceful shutdown RPC for worker {actor_name} ended with "
                                    f"{type(exc).__name__}: {exc}; proceeding with ray.kill()."
                                )
                except (ray.exceptions.RayError, ValueError, RuntimeError):
                    timed_out_names = []
                for actor_name in timed_out_names:
                    Worker.logger.warning(
                        f"Timed out waiting for worker {actor_name} graceful shutdown "
                        f"after {self.SHUTDOWN_RPC_TIMEOUT_S}s; proceeding with ray.kill()."
                    )

        notify_requests = [
            self._unregister_worker(w, force, clear_auto_recovery) for w in workers
        ]
        for worker_info, actor_name in zip(workers, actor_names, strict=True):
            try:
                ray.kill(worker_info.worker)
            except (ray.exceptions.RayError, ValueError, RuntimeError) as exc:
                Worker.logger.debug(
                    f"Ignoring ray.kill error for worker {actor_name}: {exc}"
                )

        start_time = time.monotonic()
        pending_alive = actor_names
        use_batch = Worker._is_default_check_worker_alive()
        state_api_available = use_batch
        while pending_alive:
            if state_api_available:
                alive_names = Worker.list_alive_worker_names()
                if alive_names is not None:
                    still_alive: list[str] = []
                    for name in pending_alive:
                        if name in alive_names or Worker.check_worker_alive(name):
                            still_alive.append(name)
                    pending_alive = still_alive
                else:
                    # State API / dashboard unavailable; switch to direct GCS check.
                    state_api_available = False
                    pending_alive = [
                        name
                        for name in pending_alive
                        if Worker._check_worker_alive_via_gcs(name)
                    ]
            else:
                checker = (
                    Worker._check_worker_alive_via_gcs
                    if use_batch
                    else Worker.check_worker_alive
                )
                pending_alive = [name for name in pending_alive if checker(name)]
            if not pending_alive:
                break
            if time.monotonic() - start_time >= 30:
                for actor_name in pending_alive:
                    Worker.logger.warning(
                        f"Timed out waiting for worker {actor_name} to terminate after ray.kill()."
                    )
                break
            time.sleep(0.01)

        pending = self._wait_for_gcs_actor_release(actor_names, start_time=start_time)
        for worker_info, notify_request in zip(workers, notify_requests, strict=True):
            if worker_info.unique_id is not None and notify_request is None:
                notify_request = self._unregister_worker(
                    worker_info, force, clear_auto_recovery
                )
            if isinstance(notify_request, tuple):
                request_id, count = notify_request
                Worker.wait_for_cmd_responses(request_id, count, timeout_s=5.0)
        return pending

    def update_state(self, ranks: Optional[list[int]] = None):
        """Refresh worker-group state after membership changes.

        Per-worker ``update_state`` is dispatched through the worker command channel (served
        by each worker's dispatcher thread), not a direct actor call. This way it is not
        blocked by a worker busy running a long-lived method (e.g. an env ``interact`` loop)
        on its main thread, so scaling up a group with in-flight work keeps every worker's
        world size consistent.
        """
        self._require_owner("update_state")
        with self._lifecycle_lock:
            with self._membership_lock:
                self._sort_workers()
                target_ranks = set(ranks) if ranks is not None else None
                workers = [
                    worker_info
                    for worker_info in self._workers
                    if target_ranks is None or worker_info.rank in target_ranks
                ]
                world_size = len(self._workers)

            if self._cluster is None or world_size == 0 or not workers:
                self._world_size = world_size
                self._group_size = world_size
                return

            from ..manager import WorkerManager

            wm = WorkerManager.get_proxy()
            alive_ranks = set(wm.get_group_ranks(self._worker_group_name))
            for worker_info in workers:
                if worker_info.rank not in alive_ranks:
                    addr = WorkerAddress(self._worker_group_name, worker_info.rank)
                    raise RuntimeError(
                        f"update_state failed: target {addr.get_name()} is not alive "
                        f"in group {self._worker_group_name}."
                    )

            responses = self._dispatch_update_state(workers, world_size)
            failed = [response for response in responses if not response.success]
            if failed:
                raise RuntimeError(
                    f"update_state failed on ranks {[r.rank for r in failed]} in group "
                    f"{self._worker_group_name}: {failed[0].error}"
                )
            self._world_size = world_size
            self._group_size = world_size

    def _refresh_live_workers_state(
        self,
        *,
        joining: Optional["WorkerGroup.WorkerRank"] = None,
        reconcile: bool = False,
    ) -> None:
        """Publish acknowledged membership after a join or recovery rollback."""
        from ..manager import WorkerManager
        from ..manager.manager import manager_rpc_wait

        with self._lifecycle_lock:
            with self._membership_lock:
                self._sort_workers()
                local_workers = list(self._workers)
            if joining is not None:
                local_workers.append(joining)
                reconcile = True

            if self._cluster is None or not local_workers:
                self._world_size = self._group_size = len(local_workers)
                return

            unconfirmed: set[int] = set()
            # Each retry must lose at least one target. A departing worker can
            # consume the entire RPC deadline, so each smaller set gets its own.
            while True:
                remaining = (
                    self._recovery_budget(joining.rank if joining else None)
                    if reconcile
                    else None
                )
                with manager_rpc_wait(remaining) if remaining else nullcontext():
                    alive = set(
                        WorkerManager.get_proxy().get_group_ranks(
                            self._worker_group_name
                        )
                    )
                    if reconcile:
                        # Stop dispatch to confirmed losses even if another
                        # survivor never acknowledges this membership.
                        with self._membership_lock:
                            for worker in local_workers:
                                if worker is not joining and worker.rank not in alive:
                                    self._evict_failed_worker_for_recovery(
                                        worker.rank, worker.worker
                                    )
                    if joining and joining.rank not in alive:
                        raise ConnectionError(
                            f"Joining worker {self._worker_group_name}:{joining.rank} is not alive."
                        )
                    live = [w for w in local_workers if w.rank in alive]
                    if unconfirmed and len(live) == len(local_workers):
                        break
                    local_workers = live
                    responses = (
                        self._dispatch_update_state(live, len(live)) if live else []
                    )
                unconfirmed = {w.rank for w in live} - {
                    r.rank for r in responses if r.success
                }
                if not unconfirmed:
                    with self._membership_lock:
                        if remaining is not None:
                            remaining()
                        if joining is not None:
                            self._workers.append(joining)
                            self._sort_workers()
                        self._world_size = self._group_size = len(live)
                    return
                if joining and joining.rank in unconfirmed:
                    break

            failed = [r for r in responses if not r.success]
            for response in failed:
                if not (response.target_lost or response.transient):
                    raise RuntimeError(
                        f"update_state failed on rank {response.rank} in group "
                        f"{self._worker_group_name}: {response.error}"
                    )
            if len(responses) != len(live):
                raise TimeoutError(
                    f"Expected {len(live)} update_state responses, got {len(responses)}."
                )
            raise ConnectionError(
                f"update_state could not reach ranks {sorted(unconfirmed)} in group "
                f"{self._worker_group_name}: {failed[0].error}"
            )

    def shutdown(self):
        """Shut down the group, retaining unconfirmed actors for a subsequent retry.

        Raises:
            TimeoutError: Recovery or actor teardown is still in progress.
        """
        self._require_owner("shutdown")
        with self._recovery_state_lock:
            already_shut_down = self._is_shut_down
            self._is_shut_down = True
            self._pending_recovery_ranks.clear()
        for result in self._snapshot_inflight_results():
            result._mark_ranks_terminal_forced(list(result._target_ranks))
        # Staged actors belong to their recovery threads. Let cancellation
        # release those handles before tearing down the published group.
        deadline = time.monotonic() + self.SHUTDOWN_RPC_TIMEOUT_S
        while self._snapshot_active_recovery_ranks() and time.monotonic() < deadline:
            time.sleep(0.01)
        with self._lifecycle_lock:
            with self._recovery_state_lock:
                pending_snapshot = sorted(self._pending_recovery_ranks)
                self._pending_recovery_ranks.clear()
            http_running = self._http_server is not None
            if http_running:
                self.stop_http_server()
            with self._membership_lock:
                with self._recovery_state_lock:
                    # Recovery owns its staged and retiring actors until it exits.
                    workers_to_shutdown = [
                        w
                        for rank, w in self._retiring_workers.items()
                        if rank not in self._active_recovery_ranks
                    ]
                    workers_to_shutdown.extend(self._workers)
                    self._retiring_workers.update((w.rank, w) for w in self._workers)
                self._workers.clear()
                known_ranks = list(self._placements_by_rank)
            pending = []
            if ray.is_initialized() and (workers_to_shutdown or not already_shut_down):
                pending = self._shutdown_workers(
                    workers_to_shutdown, clear_auto_recovery=True
                )
                self._clear_dead_ranks_auto_recovery(known_ranks)
            with self._recovery_state_lock:
                for worker in workers_to_shutdown:
                    name = WorkerAddress.from_parent_name_rank(
                        self._worker_group_name, worker.rank
                    ).get_name()
                    if (
                        name not in pending
                        and self._retiring_workers.get(worker.rank) is worker
                    ):
                        del self._retiring_workers[worker.rank]
                # A private launch can outlive the wait above and roll back
                # after the published workers have already been released.
                unfinished = self._active_recovery_ranks.union(self._retiring_workers)
                if unfinished:
                    raise TimeoutError(
                        f"Shutdown incomplete for {self._worker_group_name} ranks "
                        f"{sorted(unfinished)}, pending names {pending}. Retry shutdown()."
                    )
            if already_shut_down and not workers_to_shutdown and not http_running:
                return
        emit_scheduler_trace(
            "group_shutdown",
            group_name=self._worker_group_name,
            pending_recovery_ranks=pending_snapshot,
        )

    def _create_workers(self):
        """Create workers in the group, each worker is placed on a different GPU."""
        placements = self._placement_strategy.get_placement(
            self._cluster,
            self._isolate_gpu,
            worker_group_name=self._worker_group_name,
        )
        self._create_workers_from_placements(placements)
        self._sort_workers()
        self._world_size = len(self._workers)

    def _launch_placements(
        self,
        placements: list[Placement],
        sync_all_workers: bool = True,
    ) -> None:
        """Atomically launch already-resolved placements and synchronize group state."""
        launched_ranks = sorted(placement.rank for placement in placements)
        entered_update_state = False
        try:
            with self._membership_lock:
                self._create_workers_from_placements(placements)
                self._sort_workers()
                rank_worker_map = self._rank_to_worker()
                ready_refs = [
                    rank_worker_map[rank]._is_ready.remote()
                    for rank in launched_ranks
                    if rank in rank_worker_map
                ]
            if ready_refs:
                ray.get(ready_refs)
            self._wait_for_worker_up(expected_ranks=launched_ranks)
            entered_update_state = True
            self.update_state(None if sync_all_workers else launched_ranks)
        except Exception:
            emit_scheduler_trace(
                "scale_up_rollback",
                group_name=self._worker_group_name,
                ranks=list(launched_ranks),
            )
            self._scale_down_if_active(
                launched_ranks,
                force=True,
                clear_auto_recovery=True,
            )
            if entered_update_state:
                try:
                    self._refresh_live_workers_state()
                except _REFRESH_ERRORS as refresh_err:
                    Worker.logger.debug(
                        f"Best-effort survivor refresh after scale_up rollback failed "
                        f"for group {self._worker_group_name}: {refresh_err}"
                    )
            raise

    def _recovery_budget(
        self, rank: int | None = None, timeout_s: float = Cluster.MANAGER_CALL_TIMEOUT_S
    ) -> Callable[[], float]:
        """Share one cancellable deadline across the RPCs in a recovery phase."""
        deadline = time.monotonic() + timeout_s

        def remaining() -> float:
            with self._recovery_state_lock:
                if self._is_shut_down or rank in self._cancelled_recovery_ranks:
                    raise TimeoutError(
                        f"Recovery cancelled for {self._worker_group_name}"
                    )
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                raise TimeoutError(f"Timed out recovering {self._worker_group_name}")
            return seconds

        return remaining

    def _classify_failure(
        self, error: Exception, phase: Literal["execute", "launch", "submit"]
    ) -> Literal["retry", "isolate", "fail"]:
        """Classify one failure before applying the caller's isolation policy."""
        allowed = self._retry_exceptions
        if isinstance(error, ray.exceptions.RayTaskError):
            error = error.cause
        if isinstance(error, WorkerSetupError):
            return "isolate"
        if allowed is None:
            if phase == "submit" and not isinstance(
                error, ray.exceptions.RayActorError
            ):
                return "fail"
            return "retry"
        # Ray may hide the constructor cause. Honor the configured actor
        # error policy and per-call budget, including unlimited restarts.
        if phase == "launch" and isinstance(
            error,
            (
                ray.exceptions.ActorUnschedulableError,
                ray.exceptions.GetTimeoutError,
                getattr(ray.exceptions, "ActorAlreadyExistsError", ()),
            ),
        ):
            return "retry"
        return "retry" if isinstance(error, allowed) else "fail"

    def _recover_failed_workers(self, failed_ranks: list[int]) -> list[int]:
        """Try to relaunch failed ranks on their last known placements."""
        from ..manager.manager import manager_rpc_wait

        recovered = []
        for rank in sorted(set(failed_ranks)):
            with self._recovery_state_lock:
                retired = self._retiring_workers.get(rank)
                if retired is not None and (
                    self._is_shut_down or rank in self._active_recovery_ranks
                ):
                    continue
            if retired is not None:
                self._retire_worker(retired)
            with self._lifecycle_lock:
                with self._recovery_state_lock:
                    if (
                        self._is_shut_down
                        or rank in self._cancelled_recovery_ranks
                        or rank in self._retiring_workers
                    ):
                        continue
                if rank in self._active_ranks():
                    recovered.append(rank)
                    continue
                placement = self._placements_by_rank.get(rank)
            if placement is None:
                Worker.logger.warning(
                    f"No placement for {self._worker_group_name}:{rank}"
                )
                continue

            # Keep the handle private until registration and update_state succeed.
            # A failed attempt owns only this actor, never another rank's replacement.
            staged: list[WorkerGroup.WorkerRank] = []
            try:
                with manager_rpc_wait(self._recovery_budget(rank)):
                    if not self._cluster.get_node_info(
                        placement.cluster_node_rank
                    ).alive:
                        continue
                    try:
                        self._create_workers_from_placements([placement], staged=staged)
                    except (ValueError, AssertionError) as exc:
                        # Allocation re-reads node state after our liveness check.
                        if not self._cluster.get_node_info(
                            placement.cluster_node_rank
                        ).alive:
                            raise ConnectionError(
                                "Placement node left during allocation"
                            ) from exc
                        raise
                (candidate,) = staged
                with manager_rpc_wait(
                    self._recovery_budget(rank, self._RECOVERY_READY_TIMEOUT_S)
                ) as wait:
                    wait(candidate.worker._is_ready.remote())
                    self._wait_for_worker_up(
                        expected_ranks=[rank], recovery_wait=wait, staged=staged
                    )

                self._refresh_live_workers_state(joining=candidate)
                recovered.append(rank)
            except Exception as exc:
                Worker.logger.warning(
                    f"Failed to recover {self._worker_group_name}:{rank}: {exc}"
                )
                if staged:
                    emit_scheduler_trace(
                        "scale_up_rollback",
                        group_name=self._worker_group_name,
                        ranks=[rank],
                    )
                    with self._recovery_state_lock:
                        self._retiring_workers[rank] = staged[0]
                    try:
                        self._retire_worker(staged[0])
                    finally:
                        # Survivors may have adopted the provisional master or size.
                        self._refresh_survivors_after_unrecovered([rank])
                action = self._classify_failure(exc, "launch")
                with self._lifecycle_lock:
                    if action == "isolate" and self._isolate_setup_failure(
                        rank, exc, failed_worker=None
                    ):
                        continue
                    for result in self._snapshot_inflight_results():
                        result._record_replay_failure(
                            rank, exc, retry=action == "retry"
                        )
        return recovered

    def _create_workers_from_placements(
        self,
        placements: list[Placement],
        *,
        staged: Optional[list["WorkerGroup.WorkerRank"]] = None,
    ):
        if len(placements) == 0:
            return
        master_addr = self._cluster.get_node_ip(placements[0].cluster_node_rank)
        world_size = len(self._workers) + len(placements)
        # Resolve per-rank interpreters before spawning actors so an invalid
        # interpreter config fails without leaking earlier ranks.
        interpreters = [
            self._worker_cls.python_interpreter_for_rank(
                placement.rank,
                world_size,
                *self._worker_cls_args,
                **self._worker_cls_kwargs,
            )
            for placement in placements
        ]
        for placement, interpreter in zip(placements, interpreters):
            worker_name = WorkerAddress.from_parent_name_rank(
                self._worker_group_name, placement.rank
            ).get_name()
            accelerator_type = self._cluster.get_node_info(
                placement.cluster_node_rank
            ).accelerator_type
            accelerator_model = self._cluster.get_node_info(
                placement.cluster_node_rank
            ).accelerator_model
            worker_unique_id = uuid.uuid4().hex[:8]
            env_vars = {
                "GROUP_NAME": self._worker_group_name,
                "WORKER_NAME": worker_name,
                "WORKER_UNIQUE_ID": worker_unique_id,
                "MASTER_ADDR": master_addr,
                "WORLD_SIZE": str(world_size),
                "RANK": str(placement.rank),
                "NODE_RANK": str(placement.placement_node_rank),
                "CLUSTER_NODE_RANK": str(placement.cluster_node_rank),
                "LOCAL_ACCELERATOR_RANK": str(placement.local_accelerator_rank),
                "NODE_LOCAL_RANK": str(placement.local_rank),
                "NODE_LOCAL_WORLD_SIZE": str(placement.local_world_size),
                "AUTO_RECOVERY": (
                    "1"
                    if (self._max_restarts != 0 and self._max_func_retries != 0)
                    else "0"
                ),
                "RAY_ACTOR": str(1),
                "CLUSTER_NAMESPACE": Cluster.NAMESPACE,
                "CATCH_SYSTEM_FAILURE": "1"
                if self._catch_system_failure
                else "0",  # Inform the Worker process to catch signals
                "VISIBLE_DEVICES": ",".join(placement.visible_accelerators),
                "ACCELERATOR_TYPE": str(accelerator_type),
                "ACCELERATOR_MODEL": accelerator_model,
                "ISOLATE_ACCELERATOR": "1" if placement.isolate_accelerator else "0",
                "LOCAL_HARDWARE_RANKS": ",".join(
                    map(str, placement.local_hardware_ranks)
                ),
                "NODE_GROUP_LABEL": placement.node_group_label,
            }
            env_vars.update(
                AcceleratorUtil.get_accelerator_env_var(
                    accelerator_type, placement.visible_accelerators
                )
            )

            worker = self._cluster.allocate(
                cls=self._worker_cls,
                worker_name=worker_name,
                worker_rank=placement.rank,
                node_rank=placement.cluster_node_rank,
                max_concurrency=self._max_concurrency,
                env_vars=env_vars,
                node_group_label=placement.node_group_label,
                disable_distributed_log=self._disable_distributed_log,
                cls_args=self._worker_cls_args,
                cls_kwargs=self._worker_cls_kwargs,
                python_interpreter_path=interpreter,
            )

            target = self._workers if staged is None else staged
            target.append(
                WorkerGroup.WorkerRank(
                    rank=placement.rank,
                    worker=worker,
                    unique_id=worker_unique_id,
                )
            )
            if staged is None:
                self._placements_by_rank[placement.rank] = deepcopy(placement)

            node_group = self._cluster.get_node_group(placement.node_group_label)
            node = self._cluster.get_node_info(placement.cluster_node_rank)
            cfg_env_vars = node_group.get_node_env_vars(placement.cluster_node_rank)
            node_python = (
                node_group.get_node_python_interpreter_path(placement.cluster_node_rank)
                or node.python_interpreter_path
            )
            Worker.logger.debug(
                f"Worker rank {placement.rank} in group {self.worker_group_name} launched with cfg env vars: {cfg_env_vars}, env vars: {env_vars}, python interpreter {interpreter or node_python}."
            )

    def _attach_cls_func(self):
        """Attach the class function to the worker group so they can be called directly via the worker group instance.

        This allows execution of the original class methods collectively across multiple workers in the group.
        """
        # Get all callable methods of the WorkerGroup class and the Worker class
        worker_group_cls_func_list = [
            func
            for func in dir(WorkerGroup)
            if callable(getattr(WorkerGroup, func)) and not func.startswith("_")
        ]
        hidden_worker_group_cls_func_list = [
            func
            for func in dir(WorkerGroup)
            if callable(getattr(WorkerGroup, func))
            and func.startswith("_")
            and not func.startswith("__")
        ]
        func_list = [
            func
            for func in dir(self._worker_cls)
            if callable(getattr(self._worker_cls, func)) and not func.startswith("_")
        ]
        hidden_func_list = [
            func
            for func in dir(self._worker_cls)
            if callable(getattr(self._worker_cls, func))
            and func.startswith("_")
            and not func.startswith("__")
        ]
        for func_name in func_list:
            if func_name in worker_group_cls_func_list:
                if func_name == "update_state":
                    # Use WorkerGroup.update_state as the authoritative API.
                    continue
                raise ValueError(
                    f"Function {func_name} already exists in the {WorkerGroup.__name__} class, please rename it in the {self._worker_cls} class."
                )
            else:
                setattr(self, func_name, WorkerGroupFunc(self, func_name))

        for func_name in hidden_func_list:
            if func_name in hidden_worker_group_cls_func_list:
                raise ValueError(
                    f"Function {func_name} already exists in the {WorkerGroup.__name__} class, please rename it in the {self._worker_cls} class."
                )
            else:
                # If the function starts with an underscore, create a HiddenWorkerGroupFunc
                setattr(
                    self,
                    func_name,
                    HiddenWorkerGroupFunc(func_name, self._worker_cls.__name__),
                )

        # Attach ready checking func
        setattr(self, "_is_ready", WorkerGroupFunc(self, "_is_ready"))

    def _get_worker_actor_name(self, rank: int) -> str:
        """Get the immutable Ray actor name for the given current group rank."""
        from ..manager import WorkerManager

        worker_manager = WorkerManager.get_proxy()
        worker_info = worker_manager.get_worker_info(
            WorkerAddress(self._worker_group_name, rank)
        )
        if worker_info is not None:
            return worker_info.actor_name

        rank_worker_map = self._rank_to_worker()
        assert rank in rank_worker_map, (
            f"Cannot get worker actor for rank {rank} in group {self._worker_group_name}."
        )
        return ray.get(rank_worker_map[rank].get_actor_name.remote())

    def _resolve_http_target_ranks(self, ranks: Optional[list[int]]) -> list[int]:
        """Resolve HTTP target ranks, defaulting to all active ranks."""
        active_ranks = self._active_ranks()
        if ranks is None:
            return active_ranks

        invalid_ranks = [rank for rank in ranks if rank not in active_ranks]
        if invalid_ranks:
            raise ValueError(f"Invalid rank(s) specified: {invalid_ranks}")
        return list(ranks)

    def start_http_server(
        self,
        host: str = "0.0.0.0",
        port: Optional[int] = None,
        path: str = "/call",
    ) -> HttpServerInfo:
        """Start an :class:`HTTPServer` that dispatches registered worker functions."""
        if self._http_server is not None:
            raise RuntimeError(
                f"HTTP server for worker group {self._worker_group_name} is already running."
            )

        from aiohttp import web

        from ..connection import HTTPServer

        self._http_registered_functions = self._worker_cls.get_public_worker_methods()
        if not self._http_registered_functions:
            raise ValueError(
                f"Worker class {self._worker_cls.__name__} has no public callable functions."
            )

        normalized_path = path if path.startswith("/") else f"/{path}"
        server = HTTPServer(host=host, port=0 if port is None else port)

        @server.post(normalized_path)
        async def handle_call(payload):
            response_payload, status_code = await asyncio.to_thread(
                self._handle_http_call, payload
            )
            if status_code == 200:
                return response_payload
            return web.json_response(response_payload, status=status_code)

        @server.get("/healthz")
        def healthz():
            return {
                "status": "ok",
                "worker_group": self._worker_group_name,
                "registered_functions": sorted(self._http_registered_functions.keys()),
            }

        loop = asyncio.new_event_loop()
        loop_ready = threading.Event()

        def _run_loop() -> None:
            asyncio.set_event_loop(loop)
            loop_ready.set()
            loop.run_forever()
            loop.close()

        thread = threading.Thread(
            target=_run_loop,
            name=f"{self._worker_group_name}_http_server",
            daemon=True,
        )
        thread.start()
        loop_ready.wait()

        try:
            asyncio.run_coroutine_threadsafe(server.start(), loop).result(timeout=30)
        except BaseException:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=5)
            raise

        self._http_server = server
        self._http_server_loop = loop
        self._http_server_thread = thread
        self._http_server_host = host
        self._http_server_port = server.port
        self._http_server_path = normalized_path
        current_node_address = ray.util.get_node_ip_address()

        return HttpServerInfo(
            host=current_node_address,
            port=self._http_server_port,
            path=self._http_server_path,
            url=(
                f"http://{current_node_address}:{self._http_server_port}"
                f"{self._http_server_path}"
            ),
        )

    def _handle_http_call(self, payload: dict) -> tuple[dict, int]:
        """Validate and execute a single HTTP request payload."""
        if not isinstance(payload, dict):
            return {"error": "POST body must be a JSON object."}, 400

        function_name = payload.get("function")
        if not isinstance(function_name, str) or function_name == "":
            return {
                "error": "POST body must include a non-empty 'function' string."
            }, 400

        if function_name not in self._http_registered_functions:
            return {
                "error": f"Function '{function_name}' is not a public method on {self._worker_cls.__name__}.",
                "registered_functions": sorted(self._http_registered_functions.keys()),
            }, 400

        args = payload.get("args", [])
        kwargs = payload.get("kwargs", {})
        ranks = payload.get("ranks")

        if not isinstance(args, list):
            return {"error": "'args' must be a JSON array."}, 400
        if not isinstance(kwargs, dict):
            return {"error": "'kwargs' must be a JSON object."}, 400
        if isinstance(ranks, int):
            ranks = [ranks]
        if ranks is not None and (
            not isinstance(ranks, list)
            or not all(isinstance(rank, int) for rank in ranks)
        ):
            return {
                "error": "'ranks' must be omitted, an integer, or an array of integers."
            }, 400

        try:
            target_ranks = self._resolve_http_target_ranks(ranks)
        except ValueError as exc:
            return {"error": str(exc)}, 400

        request_id = payload.get("request_id", uuid.uuid4().hex)
        worker_addresses = [
            WorkerAddress(self._worker_group_name, rank) for rank in target_ranks
        ]
        target_unique_ids: dict[WorkerAddress, str | None] = {}
        target_generations: dict[WorkerAddress, int | None] = {}
        with self._membership_lock:
            rank_meta = {
                worker_info.rank: (worker_info.unique_id, worker_info.generation)
                for worker_info in self._workers
            }
        wm = None
        for rank, addr in zip(target_ranks, worker_addresses, strict=True):
            uid, gen = rank_meta.get(rank, (None, None))
            if (uid is None or gen is None) and self._cluster is not None:
                if wm is None:
                    from ..manager import WorkerManager

                    wm = WorkerManager.get_proxy()
                info = wm.get_worker_info(addr)
                if (
                    info is not None
                    and info.alive
                    and (uid is None or info.unique_id == uid)
                ):
                    if uid is None:
                        uid = info.unique_id
                    if gen is None and info.generation > 0:
                        gen = info.generation
            if uid is not None:
                target_unique_ids[addr] = uid
            if gen is not None:
                target_generations[addr] = gen
        responses = Worker.dispatch_worker_cmd(
            function_name=function_name,
            worker_addresses=worker_addresses,
            args=tuple(args),
            kwargs=kwargs,
            request_id=request_id,
            target_unique_ids=target_unique_ids or None,
            target_generations=target_generations or None,
        )

        response_payload = {
            "request_id": request_id,
            "function": function_name,
            "results": [asdict(response) for response in responses if response.success],
            "errors": [
                asdict(response) for response in responses if not response.success
            ],
        }
        status_code = 200 if not response_payload["errors"] else 500
        return response_payload, status_code

    def stop_http_server(self):
        """Stop the worker group's :class:`HTTPServer`."""
        server = self._http_server
        loop = self._http_server_loop
        thread = self._http_server_thread
        if server is None:
            return

        self._http_server = None
        self._http_server_loop = None
        self._http_server_thread = None
        self._http_server_host = None
        self._http_server_port = None
        self._http_registered_functions = {}

        if loop is not None and not loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(server.close(), loop).result(
                    timeout=10
                )
            finally:
                loop.call_soon_threadsafe(loop.stop)
        if thread is not None:
            thread.join(timeout=5)


class HiddenWorkerGroupFunc:
    """Hidden functions that start with an underscore are not exposed to the user."""

    def __init__(self, func_name: str, cls_name):
        """Initialize the hidden function (function that starts with an underscore) to attach to WorkerGroup.

        Args:
            func_name (str): The name of the function.
            cls_name (str): The name of the class that the function belongs to.

        """
        self._func_name = func_name
        self._cls_name = cls_name

    def __call__(self, *args, **kwargs):
        """Raise an error if the user tries to call a hidden function directly.

        This is to prevent users from calling functions that are not meant to be called publicly.

        Raises:
            ValueError: If the user tries to call a hidden function directly.

        """
        raise ValueError(
            f"Function {self._func_name} of class {self._cls_name} is hidden (starts with an '_') and cannot be called directly via {WorkerGroup.__name__}. You can either remove the '_' or implement its logic somewhere else."
        )


class _WorkerGroupCallProxy(Generic[WorkerClsType]):
    """Immutable per-call view over a WorkerGroup with scoped ranks and error policy."""

    def __init__(
        self,
        worker_group: WorkerGroup[WorkerClsType],
        ranks: Optional[list[int]] = None,
        on_error: Optional[ErrorPolicy] = None,
    ):
        """Initialize a scoped call view over ``worker_group``."""
        self._worker_group = worker_group
        self._ranks = list(ranks) if ranks is not None else None
        self._on_error = on_error

    def execute_on(
        self,
        *ranks: int,
        on_error: Optional[ErrorPolicy] = None,
    ) -> "_WorkerGroupCallProxy[WorkerClsType] | WorkerClsType":
        """Return a view restricted to ``ranks`` and optional ``on_error`` policy."""
        if len(set(ranks)) != len(ranks):
            raise ValueError(
                f"Duplicate rank(s) specified in execute_on: {list(ranks)}."
            )
        policy = (
            self._on_error if on_error is None else _validate_error_policy(on_error)
        )
        return _WorkerGroupCallProxy(
            self._worker_group, ranks=list(ranks), on_error=policy
        )

    def on_error(
        self,
        policy: ErrorPolicy,
    ) -> "_WorkerGroupCallProxy[WorkerClsType] | WorkerClsType":
        """Return a view that applies ``policy`` to the remote call."""
        return _WorkerGroupCallProxy(
            self._worker_group,
            ranks=self._ranks,
            on_error=_validate_error_policy(policy),
        )

    def __reduce__(self):
        """Serialize the scoped view with its group, rank selection, and error policy."""
        return (type(self), (self._worker_group, self._ranks, self._on_error))

    def __getattr__(self, name: str):
        """Bind remote WorkerGroup functions to this proxy's ranks and error policy."""
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        attr = getattr(self._worker_group, name)
        if isinstance(attr, WorkerGroupFunc):
            return attr._bind(execution_ranks=self._ranks, on_error=self._on_error)
        return attr


class WorkerGroupFunc:
    """Public functions of the WorkerGroup that can be called directly."""

    def __init__(self, worker_group: WorkerGroup, func_name: str):
        """Initialize the WorkerGroupFunc to attach to WorkerGroup.

        Args:
            worker_group (WorkerGroup): The worker group to attach the function to.
            func_name (str): The name of the function.

        """
        self._worker_group = worker_group
        self._func_name = func_name

    @property
    def worker_group(self) -> WorkerGroup:
        """Get the worker group this function belongs to."""
        return self._worker_group

    @property
    def func_name(self) -> str:
        """Get the name of the function."""
        return self._func_name

    def _bind(
        self,
        *,
        execution_ranks: Optional[list[int]] = None,
        on_error: Optional[ErrorPolicy] = None,
    ):
        """Return a callable bound to fixed per-call target ranks and error policy."""

        def _bound(*args, **kwargs):
            return self._dispatch(
                args,
                kwargs,
                execution_ranks=execution_ranks,
                on_error=on_error,
            )

        return _bound

    def __call__(self, *args, **kwargs):
        """Execute the function on all active ranks in the worker group.

        This method collects the results from all workers in the group and returns a WorkerGroupFuncResult.
        """
        return self._dispatch(args, kwargs, execution_ranks=None, on_error=None)

    def _dispatch(
        self,
        args: tuple,
        kwargs: dict,
        *,
        execution_ranks: Optional[list[int]],
        on_error: Optional[ErrorPolicy],
    ):
        """Dispatch the function with explicit per-call ranks and error policy."""
        effective_on_error = on_error
        if effective_on_error in (ErrorPolicy.PRUNE, ErrorPolicy.RECOVER_OR_PRUNE):
            self._worker_group._require_owner(f"use {effective_on_error}")
        refs_by_rank: dict[int, ray.remote_function.RemoteFunction] = {}
        dispatched_workers: dict[int, Any] = {}
        with self._worker_group._membership_lock:
            if self._worker_group._is_shut_down:
                raise RuntimeError(
                    f"Cannot dispatch {self._func_name} after shutdown()"
                )
            if effective_on_error in (None, ErrorPolicy.RECOVER_OR_PRUNE):
                effective_failover = self._worker_group._failover
                effective_max_restarts = self._worker_group._max_restarts
                effective_max_func_retries = self._worker_group._max_func_retries
            elif effective_on_error is ErrorPolicy.FAILOVER:
                effective_failover = True
                effective_max_restarts = self._worker_group._max_restarts
                effective_max_func_retries = self._worker_group._max_func_retries
            else:
                effective_failover = False
                effective_max_restarts = 0
                effective_max_func_retries = 0

            if not self._worker_group._is_owner:
                if effective_on_error is None and not effective_failover:
                    # Non-owner handles are read-only RPC views: explicit
                    # ErrorPolicy.PRUNE was rejected above, and implicit
                    # failover=False normalizes to RAISE without mutating membership.
                    effective_on_error = ErrorPolicy.RAISE
                effective_max_restarts = 0
                effective_max_func_retries = 0

            recovery_enabled = (
                effective_max_restarts != 0 and effective_max_func_retries != 0
            )
            if (
                effective_on_error is ErrorPolicy.RECOVER_OR_PRUNE
                and not recovery_enabled
            ):
                raise ValueError("RECOVER_OR_PRUNE requires automatic recovery.")
            rank_worker_info_map = {
                worker_info.rank: worker_info
                for worker_info in self._worker_group._workers
            }
            active_ranks = sorted(rank_worker_info_map.keys())
            if recovery_enabled:
                with self._worker_group._recovery_state_lock:
                    pending_recovery_ranks = (
                        set(self._worker_group._pending_recovery_ranks)
                        - self._worker_group._cancelled_recovery_ranks
                    )
            else:
                pending_recovery_ranks = set()

            target_ranks = execution_ranks
            if target_ranks is None:
                target_ranks = sorted(set(active_ranks) | set(pending_recovery_ranks))
            invalid_ranks = [
                rank
                for rank in target_ranks
                if rank not in rank_worker_info_map
                and rank not in pending_recovery_ranks
            ]
            assert not invalid_ranks, f"Invalid rank(s) specified: {invalid_ranks}"

            for rank in target_ranks:
                worker_info = rank_worker_info_map.get(rank)
                if worker_info is None:
                    continue
                refs_by_rank[rank] = getattr(
                    worker_info.worker, self._func_name
                ).remote(*args, **kwargs)
                dispatched_workers[rank] = worker_info.worker

            return WorkerGroupFuncResult(
                self._worker_group,
                refs_by_rank,
                self._func_name,
                self._worker_group._worker_cls.__name__,
                list(target_ranks),
                args,
                kwargs,
                effective_max_restarts,
                effective_max_func_retries,
                effective_failover,
                dispatched_workers=dispatched_workers,
                on_error=effective_on_error,
            )


class WorkerGroupFuncResult:
    """A result object that contains the results of a function executed on a WorkerGroup."""

    AUTO_RECOVERY_RETRY_INTERVAL_S = 1.0

    def __init__(
        self,
        worker_group: WorkerGroup,
        results: dict[int, ray.remote_function.RemoteFunction],
        func_name: str,
        cls_name: str,
        target_ranks: list[int],
        args: tuple,
        kwargs: dict,
        max_restarts: int,
        max_func_retries: int,
        failover: bool = True,
        dispatched_workers: Optional[dict[int, Any]] = None,
        on_error: Optional[ErrorPolicy] = None,
    ):
        """Initialize the WorkerGroupFuncResult with the results of the Ray function execution.

        Upon creation, it starts a thread to wait for the results to complete.

        Args:
            worker_group (WorkerGroup): The worker group that the function was executed on.
            results (dict[int, ray.remote_function.RemoteFunction]): Rank-to-ref map
                for the submitted Ray function execution.
            func_name (str): The name of the function that was executed.
            cls_name (str): The name of the class that the function belongs to.
            target_ranks (list[int]): Group ranks corresponding to ``results``.
            args (tuple): Positional arguments used for the remote call.
            kwargs (dict): Keyword arguments used for the remote call.
            max_restarts (int): Maximum number of worker restarts per rank.
                Set to ``-1`` for unlimited.
            max_func_retries (int): Maximum number of function retries per rank.
                Set to ``-1`` for unlimited.
            failover (bool): If True (default), terminate the main process on
                unrecoverable failure. If False, the driver stays alive: with
                recovery disabled, failed ranks are pruned and return ``None``;
                with recovery enabled, exhausting retry budgets raises
                ``WorkerGroupFuncExecutionError`` from ``.wait()``.
            dispatched_workers (Optional[dict[int, Any]]): Rank-to-actor handle
                map captured at dispatch time so stale failures never tear down
                a newly recovered replacement actor.
            on_error (Optional[ErrorPolicy]): Optional per-call error policy
                override (:class:`ErrorPolicy`).

        """
        self._worker_group: WorkerGroup = worker_group
        self._call_id = str(uuid.uuid4())
        self._remote_results_by_rank = dict(results)
        self._dispatched_workers_by_rank: dict[int, Any] = dict(
            dispatched_workers or {}
        )
        self._local_results = None
        self._wait_error: Optional[BaseException] = None
        self._func_name = func_name
        self._pid = os.getpid()
        self._cls_name = cls_name
        self._target_ranks = target_ranks
        self._args = args
        self._kwargs = kwargs
        self._max_restarts = max_restarts
        self._max_func_retries = max_func_retries
        self._failover = failover
        self._on_error = on_error
        self._restart_counts = dict.fromkeys(target_ranks, 0)
        self._func_retry_counts = dict.fromkeys(target_ranks, 0)
        self._last_errors: dict[int, BaseException | str] = {}
        self._failure_exception: WorkerGroupFuncExecutionError | None = None
        self._wait_done = False
        self._done_event = threading.Event()
        self._state_lock = threading.RLock()
        self._pending_replay_refs: dict[int, ray.remote_function.RemoteFunction] = {}
        self._ranks_waiting_for_replay: set[int] = set(target_ranks) - set(
            self._remote_results_by_rank
        )
        self._failed_ranks: set[int] = set()
        # Ranks whose result this call has already collected.
        self._resolved_ranks: set[int] = set()
        self._terminal_ranks: set[int] = set()
        self._isolated_ranks: set[int] = set()
        self._cancelled_ranks: set[int] = set()
        self._replay_condition = threading.Condition(self._state_lock)

        # Every definition should be put before the thread starts
        emit_scheduler_trace(
            "ar_call_start",
            call_id=self._call_id,
            group_name=self._worker_group._worker_group_name,
            target_ranks=list(self._target_ranks),
            max_restarts=self._max_restarts,
            max_func_retries=self._max_func_retries,
            failover=self._failover,
            on_error=(
                self._on_error.value
                if self._on_error is not None
                else (
                    ErrorPolicy.FAILOVER.value
                    if self._failover
                    else ErrorPolicy.RAISE.value
                    if self._recovery_enabled()
                    else ErrorPolicy.PRUNE.value
                )
            ),
        )
        self._worker_group._register_inflight_result(self)
        self._wait_thread = threading.Thread(target=self._wait_for_results, daemon=True)
        self._wait_thread.start()

    @property
    def call_id(self) -> str:
        """Get the logical call identifier for inflight tracking."""
        return self._call_id

    def _trigger_recovery(self, ranks: list[int]) -> None:
        """Retry only ranks still owed by this call."""
        for rank in ranks:
            if self._still_needs_recovery(rank):
                self._worker_group._trigger_recovery(rank)

    def _schedule_on_ranks(
        self, ranks: list[int]
    ) -> dict[int, ray.remote_function.RemoteFunction]:
        """Dispatch the current function again on the specified ranks."""
        refs_by_rank: dict[int, ray.remote_function.RemoteFunction] = {}
        with self._worker_group._membership_lock:
            rank_worker_info_map = {
                worker_info.rank: worker_info
                for worker_info in self._worker_group._workers
            }
            for rank in ranks:
                worker_info = rank_worker_info_map.get(rank)
                if worker_info is None:
                    continue
                with self._state_lock:
                    self._dispatched_workers_by_rank[rank] = worker_info.worker
                refs_by_rank[rank] = getattr(
                    worker_info.worker, self._func_name
                ).remote(*self._args, **self._kwargs)
        return refs_by_rank

    def _has_restart_budget(self, rank: int) -> bool:
        """Return whether this call can spend another restart on the rank."""
        return (
            self._max_restarts == -1 or self._restart_counts[rank] < self._max_restarts
        )

    def _has_func_retry_budget(self, rank: int) -> bool:
        """Return whether this call can spend another replay on the rank."""
        return (
            self._max_func_retries == -1
            or self._func_retry_counts[rank] < self._max_func_retries
        )

    def _recovery_enabled(self) -> bool:
        """Return whether recovery is configured for this logical call."""
        return self._max_restarts != 0 and self._max_func_retries != 0

    def _can_attempt_recovery(self, rank: int, *, charge_restart: bool = True) -> bool:
        """Return whether this logical call can still recover the given rank."""
        with self._state_lock:
            if not self._recovery_enabled() or rank not in self._target_ranks:
                return False
            if (
                rank in self._terminal_ranks
                or rank in self._resolved_ranks
                or rank in self._cancelled_ranks
            ):
                return False
            return self._has_func_retry_budget(rank) and (
                not charge_restart or self._has_restart_budget(rank)
            )

    def _begin_recovery_attempt(
        self, ranks: list[int], *, charge_restart: bool = True
    ) -> None:
        """Consume one restart budget (when relaunching) for every rank this call needs recovered."""
        with self._state_lock:
            for rank in ranks:
                # Fan-out reaches every inflight call: skip ranks this call has
                # already resolved or queued a replay for, so a cycle for another
                # call can't replay completed work or re-spend this call's budget.
                if rank in self._resolved_ranks or rank in self._pending_replay_refs:
                    continue
                needs_recovery = (
                    rank in self._failed_ranks or rank in self._ranks_waiting_for_replay
                )
                if needs_recovery and self._can_attempt_recovery(
                    rank, charge_restart=charge_restart
                ):
                    self._ranks_waiting_for_replay.add(rank)
                    if charge_restart:
                        self._restart_counts[rank] += 1
                        emit_scheduler_trace(
                            "ar_budget_spent",
                            call_id=self._call_id,
                            group_name=self._worker_group._worker_group_name,
                            rank=rank,
                            restart_count=self._restart_counts[rank],
                            max_restarts=self._max_restarts,
                        )

    def _mark_terminal(self, rank: int, *, isolated: bool = False) -> None:
        """Commit one terminal outcome while holding the result condition."""
        if rank in self._resolved_ranks or rank in self._terminal_ranks:
            return
        self._ranks_waiting_for_replay.discard(rank)
        self._failed_ranks.discard(rank)
        self._terminal_ranks.add(rank)
        if isolated:
            self._isolated_ranks.add(rank)
        emit_scheduler_trace(
            "ar_rank_terminal",
            call_id=self._call_id,
            group_name=self._worker_group._worker_group_name,
            rank=rank,
            isolated=isolated,
        )
        self._replay_condition.notify_all()

    def _record_replay_failure(
        self, rank: int, error: Exception, *, retry: bool = False
    ) -> None:
        """Keep the last cause even when the restart budget expires on this attempt."""
        with self._replay_condition:
            if self._still_needs_recovery(rank):
                self._last_errors[rank] = error
                if not retry:
                    self._mark_terminal(rank)

    def _schedule_replay_on_recovered_ranks(self, ranks: list[int]) -> None:
        """Keep a replay owed until the submission returns a ref or a terminal error."""
        for rank in ranks:
            with self._state_lock:
                if (
                    rank not in self._ranks_waiting_for_replay
                    or rank in self._resolved_ranks
                    or rank in self._pending_replay_refs
                ):
                    continue

            # Leave the rank visible to concurrent cancellation during submission.
            try:
                refs = self._schedule_on_ranks([rank])
            except Exception as exc:
                action = self._worker_group._classify_failure(exc, "submit")
                if (
                    action == "isolate"
                    and self._on_error is ErrorPolicy.RECOVER_OR_PRUNE
                    and self._worker_group._isolate_setup_failure(
                        rank, exc, failed_worker=self._dispatched_workers_by_rank[rank]
                    )
                ):
                    continue
                actor_lost = isinstance(exc, ray.exceptions.RayActorError)
                if actor_lost:
                    self._worker_group._evict_failed_worker_for_recovery(
                        rank, self._dispatched_workers_by_rank[rank]
                    )
                with self._replay_condition:
                    if rank not in self._ranks_waiting_for_replay:
                        continue
                    self._last_errors[rank] = exc
                    # A rejected submission has no Ray ref. Leave it owed for
                    # the normal retry loop only for configured transient errors.
                    if action == "retry":
                        self._func_retry_counts[rank] += 1
                        if self._has_func_retry_budget(rank):
                            continue
                    self._record_replay_failure(rank, exc)
                continue

            with self._replay_condition:
                if rank not in refs or rank not in self._ranks_waiting_for_replay:
                    continue
                self._ranks_waiting_for_replay.remove(rank)
                self._pending_replay_refs[rank] = refs[rank]
                self._func_retry_counts[rank] += 1
                self._failed_ranks.discard(rank)
                emit_scheduler_trace(
                    "ar_replay_scheduled",
                    call_id=self._call_id,
                    group_name=self._worker_group._worker_group_name,
                    rank=rank,
                    func_retry_count=self._func_retry_counts[rank],
                    max_func_retries=self._max_func_retries,
                )
                self._replay_condition.notify_all()

    def _still_needs_recovery(self, rank: int) -> bool:
        """Whether this call still needs the rank recovered.

        True when this call owes the rank a replay -- either it failed the rank
        or the rank was unavailable at dispatch (``_ranks_waiting_for_replay``)
        -- and has not reached a final state for it (resolved, replay queued, or
        terminal). Recovery continues while *any* inflight call still needs the
        rank, so a call that needs it later is not starved by another call's
        decision.
        """
        with self._state_lock:
            if self._wait_done:
                return False
            if (
                rank in self._resolved_ranks
                or rank in self._pending_replay_refs
                or rank in self._terminal_ranks
            ):
                return False
            return rank in self._failed_ranks or rank in self._ranks_waiting_for_replay

    def _mark_ranks_terminal_if_exhausted(self, ranks: list[int]) -> None:
        """Only a rank still owed a replay can exhaust its budget."""
        active = set(self._worker_group._active_ranks())
        with self._replay_condition:
            for rank in ranks:
                if self._still_needs_recovery(rank) and not self._can_attempt_recovery(
                    rank, charge_restart=rank not in active
                ):
                    self._mark_terminal(rank)

    def _accepts_isolation(self, rank: int) -> bool:
        """Whether this call still owns a recoverable target at this rank."""
        with self._state_lock:
            return (
                self._on_error is ErrorPolicy.RECOVER_OR_PRUNE
                and rank in self._target_ranks
                and rank not in self._resolved_ranks
                and rank not in self._terminal_ranks
                and rank not in self._cancelled_ranks
                and not self._wait_done
            )

    def _mark_ranks_terminal_forced(
        self, ranks: list[int], *, setup_error: Exception | None = None
    ) -> None:
        """Isolate immediately, or cancel future retries of a running call."""
        with self._replay_condition:
            for rank in ranks:
                if (
                    rank not in self._target_ranks
                    or rank in self._resolved_ranks
                    or rank in self._terminal_ranks
                ):
                    continue
                if setup_error is not None and self._recovery_enabled():
                    # All recovery calls lose this incarnation. Only callers
                    # that opted into pruning may return a partial result.
                    self._pending_replay_refs.pop(rank, None)
                    self._last_errors[rank] = setup_error
                    isolated = self._accepts_isolation(rank)
                    if not isolated:
                        self._cancelled_ranks.add(rank)
                    self._mark_terminal(rank, isolated=isolated)
                    continue
                # Explicit scale-down still allows an already submitted RPC to succeed.
                self._cancelled_ranks.add(rank)
                if self._still_needs_recovery(rank):
                    self._mark_terminal(rank)

    def _finalize_results(self, ordered_results: dict[int, object]) -> None:
        with self._state_lock:
            self._local_results = [
                ordered_results.get(rank) for rank in self._target_ranks
            ]
            self._wait_done = True
            self._done_event.set()
            self._worker_group._unregister_inflight_result(self)
        emit_scheduler_trace(
            "ar_call_end",
            call_id=self._call_id,
            group_name=self._worker_group._worker_group_name,
            status="ok",
        )

    def _should_failover(self, ranks: list[int] | set[int]) -> bool:
        """A targeted call can fail while other ranks keep the group running."""
        if not self._failover or not ranks:
            return False
        if not self._recovery_enabled():
            return True
        with self._state_lock:
            failed = set(ranks) - self._cancelled_ranks
            if not failed or not failed.issubset(self._isolated_ranks):
                return bool(failed)
        group = self._worker_group
        with group._membership_lock:
            return not group._workers and not group._snapshot_pending_recovery_ranks()

    def _finalize_failure(self, failed_ranks: list[int]) -> None:
        reason = (
            "failed"
            if self._on_error in (ErrorPolicy.RAISE, ErrorPolicy.RECOVER_OR_PRUNE)
            else "failed after exhausting recovery budget"
        )
        with self._state_lock:
            self._failure_exception = WorkerGroupFuncExecutionError(
                func_name=self._func_name,
                cls_name=self._cls_name,
                failed_ranks=failed_ranks,
                restart_counts=self._restart_counts,
                func_retry_counts=self._func_retry_counts,
                last_errors=self._last_errors,
                reason=reason,
            )
            self._wait_done = True
            self._done_event.set()
            self._worker_group._unregister_inflight_result(self)
        emit_scheduler_trace(
            "ar_call_end",
            call_id=self._call_id,
            group_name=self._worker_group._worker_group_name,
            status="failed",
        )
        if self._should_failover(failed_ranks):
            self._handle_unrecoverable_failure()

    def _handle_unrecoverable_failure(self) -> None:
        # Explicit group shutdown cancels pending replays. Keep the error on
        # the handle for wait(), but do not signal the driver during teardown.
        if self._worker_group._is_shut_down:
            return
        print(
            f"Exception occurred while running {self._cls_name}'s function {self._func_name}; terminating the driver process."
        )
        sys.stdout.flush()
        sys.stderr.flush()
        os.kill(self._pid, signal.SIGUSR1)

    def _consume_replay_decision(
        self, unresolved_ranks: set[int], *, wait: bool = False
    ) -> tuple[dict[int, ray.remote_function.RemoteFunction], list[int]]:
        """Take ready replays and terminal ranks, optionally waiting one retry interval."""
        with self._replay_condition:
            if (
                wait
                and unresolved_ranks.isdisjoint(self._pending_replay_refs)
                and unresolved_ranks.isdisjoint(self._terminal_ranks)
            ):
                self._replay_condition.wait(timeout=self.AUTO_RECOVERY_RETRY_INTERVAL_S)
            refs = {
                rank: self._pending_replay_refs.pop(rank)
                for rank in unresolved_ranks
                if rank in self._pending_replay_refs
            }
            return refs, sorted(unresolved_ranks & self._terminal_ranks)

    def _prune_rank(self, rank: int) -> bool:
        """Cancel pending calls without removing a newer actor at the same rank."""
        group = self._worker_group
        with group._lifecycle_lock:
            with self._state_lock:
                if rank in self._cancelled_ranks or group._is_shut_down:
                    return False
                failed_worker = self._dispatched_workers_by_rank.get(rank)
            active = group._rank_to_worker().get(rank)
            if (
                active is not None
                and failed_worker is not None
                and active != failed_worker
            ):
                return False
            with group._recovery_state_lock:
                group._cancelled_recovery_ranks.add(rank)
                group._pending_recovery_ranks.discard(rank)
            removed = group._scale_down_if_active(
                [rank],
                force=True,
                clear_auto_recovery=True,
                expected_workers={rank: failed_worker}
                if failed_worker is not None
                else None,
                on_removed=lambda _: group._cancel_inflight_calls([rank], exclude=self),
            )
            if not removed:
                group._cancel_inflight_calls([rank], exclude=self)
                group._clear_dead_ranks_auto_recovery([rank])
            return True

    def _wait_for_results(self):
        """Wait for all remote results and trigger recovery the moment a rank fails.

        This runs in a separate thread to avoid blocking the main thread. Rather
        than collecting every ref first and only then kicking off recovery, the
        loop triggers recovery on each failure immediately so that relaunch and
        replay can overlap with the remaining pending refs of the same call.
        """
        try:
            pending_refs: dict[int, ray.remote_function.RemoteFunction] = dict(
                self._remote_results_by_rank
            )
            ref_to_rank: dict[object, int] = {
                ref: rank for rank, ref in pending_refs.items()
            }
            ordered_results: dict[int, object] = {}
            unresolved_ranks: set[int] = set()
            pruned_ranks: set[int] = set()
            recovery = self._recovery_enabled()

            with self._state_lock:
                missing_initial = set(self._target_ranks) - set(pending_refs)
                need_trigger = set(self._ranks_waiting_for_replay)
            if missing_initial:
                for rank in missing_initial:
                    self._last_errors.setdefault(
                        rank, "rank unavailable during recovery"
                    )
                if recovery:
                    unresolved_ranks.update(missing_initial)
                    if need_trigger:
                        self._trigger_recovery(sorted(need_trigger))
                elif self._failover or self._on_error is ErrorPolicy.RAISE:
                    self._finalize_failure(sorted(missing_initial))
                    return

            while pending_refs or unresolved_ranks:
                if unresolved_ranks:
                    replay_refs, newly_terminal = self._consume_replay_decision(
                        unresolved_ranks, wait=not pending_refs
                    )
                    unresolved_ranks.difference_update(newly_terminal)
                    if newly_terminal:
                        with self._state_lock:
                            failed = self._terminal_ranks - self._isolated_ranks
                        if self._should_failover(failed):
                            self._finalize_failure(sorted(failed))
                            return
                    for rank, ref in replay_refs.items():
                        unresolved_ranks.discard(rank)
                        pending_refs[rank] = ref
                        ref_to_rank[ref] = rank

                if pending_refs:
                    # A sibling RPC may isolate a rank whose Ray ref never returns.
                    if recovery:
                        with self._state_lock:
                            for rank in self._terminal_ranks.intersection(pending_refs):
                                ref_to_rank.pop(pending_refs.pop(rank))
                        if not pending_refs:
                            continue
                    timeout = self.AUTO_RECOVERY_RETRY_INTERVAL_S if recovery else None
                    ready_refs, _ = ray.wait(
                        list(pending_refs.values()),
                        num_returns=1,
                        timeout=timeout,
                    )
                    if not ready_refs:
                        if unresolved_ranks:
                            self._trigger_recovery(sorted(unresolved_ranks))
                        continue
                    ready_ref = ready_refs[0]
                    rank = ref_to_rank.pop(ready_ref)
                    pending_refs.pop(rank, None)
                    try:
                        value = ray.get(ready_ref)
                        with self._state_lock:
                            if rank in self._terminal_ranks:
                                continue
                            ordered_results[rank] = value
                            self._resolved_ranks.add(rank)
                            self._failed_ranks.discard(rank)
                            emit_scheduler_trace(
                                "ar_rank_resolved",
                                call_id=self._call_id,
                                group_name=self._worker_group._worker_group_name,
                                rank=rank,
                            )
                    except Exception as error:
                        print(
                            f"Exception occurred while running {self._cls_name}'s "
                            f"function {self._func_name} on rank {rank}: "
                            f"exception is {error}"
                        )
                        sys.stdout.flush()
                        sys.stderr.flush()
                        with self._state_lock:
                            if rank in self._terminal_ranks:
                                continue
                            self._last_errors[rank] = error
                            cancelled = rank in self._cancelled_ranks
                            failed_worker = self._dispatched_workers_by_rank.get(rank)
                            if not recovery:
                                self._failed_ranks.add(rank)
                                emit_scheduler_trace(
                                    "ar_replay_failed",
                                    call_id=self._call_id,
                                    group_name=self._worker_group._worker_group_name,
                                    rank=rank,
                                )
                        if recovery:
                            action = self._worker_group._classify_failure(
                                error, "execute"
                            )
                            if not cancelled and action != "retry":
                                if (
                                    self._on_error is not ErrorPolicy.RECOVER_OR_PRUNE
                                    or action != "isolate"
                                ):
                                    self._finalize_failure([rank])
                                    return
                                if self._worker_group._isolate_setup_failure(
                                    rank, error, failed_worker=failed_worker
                                ):
                                    continue
                                # A newer incarnation owns the slot. Replay the stale call there.

                            def _record_recovery_failure(
                                _rank: int = rank,
                            ) -> bool:
                                with self._replay_condition:
                                    if (
                                        _rank in self._pending_replay_refs
                                        or _rank in self._terminal_ranks
                                    ):
                                        return False
                                    if (
                                        _rank in self._cancelled_ranks
                                        or self._worker_group._is_shut_down
                                    ):
                                        self._mark_terminal(_rank)
                                        return False
                                    self._failed_ranks.add(_rank)
                                    emit_scheduler_trace(
                                        "ar_replay_failed",
                                        call_id=self._call_id,
                                        group_name=self._worker_group._worker_group_name,
                                        rank=_rank,
                                    )
                                    return True

                            self._worker_group._evict_failed_worker_for_recovery(
                                rank, failed_worker, _record_recovery_failure
                            )
                            unresolved_ranks.add(rank)
                        elif self._failover or self._on_error is ErrorPolicy.RAISE:
                            if (
                                self._on_error is ErrorPolicy.RAISE
                                and self._worker_group._is_owner
                                and isinstance(error, ray.exceptions.RayActorError)
                            ):
                                self._worker_group._unregister_dead_rank_on_raise(
                                    rank, expected_worker=failed_worker
                                )
                            self._finalize_failure([rank])
                            return
                        elif self._prune_rank(rank):
                            pruned_ranks.add(rank)
                    else:
                        if recovery:
                            self._worker_group._settle_delayed_results({rank})
                elif unresolved_ranks:
                    self._trigger_recovery(sorted(unresolved_ranks))

            if recovery:
                with self._state_lock:
                    failed = self._terminal_ranks - self._isolated_ranks
                    if self._isolated_ranks and not self._resolved_ranks:
                        failed.update(self._isolated_ranks)
                if failed:
                    self._finalize_failure(sorted(failed))
                    return
            elif pruned_ranks:
                # Refresh surviving ranks' world_size once all failed ranks from
                # this call have been pruned without touching unrelated dead
                # ranks owned by concurrent RAISE or auto-recovery calls.
                try:
                    with self._worker_group._lifecycle_lock:
                        self._worker_group._refresh_live_workers_state()
                except _REFRESH_ERRORS as sync_err:
                    Worker.logger.warning(
                        f"Failed to refresh surviving workers after pruning ranks "
                        f"{sorted(pruned_ranks)} in group "
                        f"{self._worker_group._worker_group_name}: {sync_err}"
                    )
            self._finalize_results(ordered_results)
        except Exception as e:
            self._worker_group._unregister_inflight_result(self)
            # Record the crash so wait() raises instead of returning None.
            with self._state_lock:
                self._wait_error = e
                self._wait_done = True
                self._done_event.set()
            emit_scheduler_trace(
                "ar_call_end",
                call_id=self._call_id,
                group_name=self._worker_group._worker_group_name,
                status="error",
            )
            if self._failover:
                self._handle_unrecoverable_failure()
        finally:
            if self._recovery_enabled():
                # A non-retryable error may end the call with other refs outstanding.
                with self._state_lock:
                    abandoned = (
                        set(self._target_ranks)
                        - self._resolved_ranks
                        - self._terminal_ranks
                    )
                if abandoned:
                    self._worker_group._settle_delayed_results(abandoned)

    def consume_duration(self, reduction_type: str = "max"):
        """Get the max execution time of a function across different ranks of a group.

        This implicitly waits for the function to finish.

        Args:
            reduction_type (str): The type of reduction to apply. Can be "max", "min", or "mean".
        """
        self.wait()
        execution_times = self._worker_group.pop_execution_time(self._func_name).wait()
        reduction_func = getattr(np, reduction_type)
        return reduction_func(execution_times)

    def consume_durations(
        self, reduction_type: str = "max", return_per_rank: bool = False
    ) -> dict[str, float] | tuple[dict[str, float], list[dict[str, float]]]:
        """Get execution time map across ranks.

        Args:
            reduction_type (str): The type of reduction to apply. Can be "max", "min", or "mean".
            return_per_rank (bool): If True, also return the raw per-rank timing dicts.

        Returns:
            dict[str, float] | tuple[dict[str, float], list[dict[str, float]]]:
                Reduced timing dict, and optionally per-rank timing dicts.
        """
        self.wait()
        metrics_list = self._worker_group.pop_execution_times().wait()
        reduction_func = getattr(np, reduction_type)
        merged: dict[str, list[float]] = {}
        for metrics in metrics_list:
            if not metrics:
                continue
            for key, value in metrics.items():
                merged.setdefault(key, []).append(value)
        reduced_metrics = {
            key: float(reduction_func(values)) for key, values in merged.items()
        }
        if return_per_rank:
            return reduced_metrics, metrics_list
        return reduced_metrics

    def wait(self):
        """Wait for all remote results to complete and return the results."""
        if not self._wait_done:
            self._wait_thread.join()
        if self._failure_exception is not None:
            raise self._failure_exception
        if self._wait_error is not None:
            raise self._wait_error
        return self._local_results

    async def async_wait(self):
        """Asynchronously wait for all remote results to complete and return the results."""
        while not self._wait_done:
            await asyncio.sleep(0.1)
        if self._failure_exception is not None:
            raise self._failure_exception
        if self._wait_error is not None:
            raise self._wait_error
        return self._local_results

    def done(self):
        """Query the completion state of the function."""
        return self._done_event.is_set()
