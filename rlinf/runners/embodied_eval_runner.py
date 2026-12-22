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

import signal
import sys
import time
import typing
from concurrent.futures import Future
from pathlib import Path
from queue import SimpleQueue

from rlinf.config import use_eval_sessions
from rlinf.data.storage.replay.robot import (
    LeRobotExport,
    RobotReplay,
    SessionBoundary,
    receive_episodes,
)
from rlinf.scheduler import (
    Channel,
    Cluster,
    FlexiblePlacementStrategy,
    NodePlacementStrategy,
    PlacementStrategy,
)
from rlinf.scheduler import WorkerGroupFuncResult as Handle
from rlinf.scheduler.manager import WorkerAddress, WorkerManager
from rlinf.utils.distributed import ScopedTimer
from rlinf.utils.logging import get_logger
from rlinf.utils.metric_logger import MetricLogger
from rlinf.utils.metric_utils import compute_evaluate_metrics, print_metrics_table

if typing.TYPE_CHECKING:
    from omegaconf.dictconfig import DictConfig

    from rlinf.workers.env.env_worker import EnvWorker
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker


class EmbodiedEvalRunner:
    def __init__(
        self,
        cfg: "DictConfig",
        rollout: "MultiStepRolloutWorker",
        env: "EnvWorker",
        run_timer=None,
        session_server=None,
        session_router=None,
    ):
        self.cfg = cfg
        self.rollout = rollout
        self.session_server = session_server
        self.session_router = session_router
        self._session_stopped = False
        self._session_serve_handles: list[Handle] = []
        self._env_stopped = False
        self.env = env
        self._joins: SimpleQueue[PlacementStrategy] = SimpleQueue()

        # Data channels
        if self.session_server is None:
            self.env_channel = Channel.create("Env")
            if use_eval_sessions(cfg):
                from rlinf.workers.rollout.hf.eval_session import TimestampRequests

                self.rollout_channel = Channel.create(
                    "Rollout", node_rank=0, collector=TimestampRequests
                )
            else:
                self.rollout_channel = Channel.create("Rollout")
            self.session_req_channel = None
            self.session_resp_channel = None
        else:
            self.env_channel = None
            self.rollout_channel = None
            self.session_req_channel = Channel.create("SessionReq")
            self.session_resp_channel = Channel.create("SessionResp")

        # this timer checks if we should stop training
        self.run_timer = run_timer

        self.timer = ScopedTimer(reduction="max", sync_cuda=False)
        self.metric_logger = MetricLogger(cfg)

        self.logger = get_logger()

    def init_workers(self):
        env_proxy_bound = False
        try:
            rollout_handle = self.rollout.init_worker()
            if use_eval_sessions(self.cfg):
                self.env.set_failover_mode(False)
                rollout_handle.wait()
                return
            session_handle = (
                self.session_server.init_worker()
                if self.session_server is not None
                else None
            )
            env_handle = self.env.init_worker()

            rollout_handle.wait()
            if session_handle is not None:
                session_handle.wait()
            if self.session_server is not None:
                from rlinf.workers.rollout.sglang.launcher import (
                    start_embodied_session_server,
                )

                def _mark_env_proxy_bound() -> None:
                    nonlocal env_proxy_bound
                    env_proxy_bound = True

                self._session_serve_handles.clear()
                start_embodied_session_server(
                    session_server=self.session_server,
                    rollout_group=self.rollout,
                    env_group=self.env,
                    env_init_handle=env_handle,
                    req_channel=self.session_req_channel,
                    resp_channel=self.session_resp_channel,
                    session_router=self.session_router,
                    serve_handles_out=self._session_serve_handles,
                    on_env_proxy_bound=_mark_env_proxy_bound,
                )
            else:
                env_handle.wait()
        except BaseException:
            self._finish_run(close_env_proxy=env_proxy_bound)
            raise

    def _wait_with_session_server(self, handle: Handle):
        from rlinf.workers.rollout.sglang.launcher import wait_with_session_server

        return wait_with_session_server(handle, self._session_serve_handles)

    def add_eval_workers(self, placement: PlacementStrategy) -> None:
        """Queue an env group expansion on the driver during robot evaluation."""
        if not use_eval_sessions(self.cfg):
            raise ValueError("Adding robots requires decoupled real-world evaluation.")
        self._joins.put(placement)

    def _discover_eval_nodes(self, seen: dict[int, str], occupied: set[int]) -> None:
        """Admit explicitly selected node ranks once per Ray node incarnation."""
        allowed = self.cfg.runner.get("eval_node_ranks", [])
        if not allowed:
            return
        cluster = Cluster()
        env_group = self.cfg.cluster.component_placement.env.node_group
        group = cluster.get_node_group(env_group)
        if group is None:
            return
        nodes = cluster.get_node_group("node")
        for index, node in enumerate(nodes.nodes):
            rank = node.node_rank
            if rank not in allowed or not node.alive or seen.get(rank) == node.ray_id:
                continue
            if rank in occupied:
                seen.setdefault(rank, node.ray_id)
                continue
            if group.ignore_hardware:
                placement = NodePlacementStrategy([index], "node")
            elif rank in group.node_ranks:
                hardware = group.local_hardware_ranks[group.node_ranks.index(rank)]
                if len(hardware) != 1:
                    self.logger.warning(
                        f"Expected one robot on node {rank}, found {len(hardware)}."
                    )
                    seen[rank] = node.ray_id
                    continue
                placement = FlexiblePlacementStrategy([hardware], group.label)
            else:
                continue
            seen[rank] = node.ray_id
            self.add_eval_workers(placement)

    def _evaluate_sessions(self) -> dict[str, float]:
        """Run a finite evaluation, optionally recording executed robot episodes."""
        if not self.cfg.runner.get("collect_robot_episodes", False):
            return self._run_sessions()
        replay = RobotReplay(
            Path(self.cfg.runner.logger.log_path) / "episodes",
            self.cfg.rollout.model.model_path,
            export=LeRobotExport.from_eval(self.cfg.env.eval),
        )
        self.logger.info(f"Saving robot episodes in {replay.root}.")
        channel = Channel.create("RobotEpisodes", node_rank=0, maxsize=32)
        with receive_episodes(channel, replay) as receiver:
            return self._run_sessions(channel, receiver)

    def _run_sessions(
        self, episodes: Channel | None = None, receiver: Future | None = None
    ) -> dict[str, float]:
        jobs = {}
        started = {}
        seen_nodes = {}
        next_discovery = 0.0
        results = []
        manager = WorkerManager.get_proxy()
        rollout_ranks = sorted(w.rank for w in self.rollout.worker_info_list)
        self.rollout.ensure_evaluate_service(
            input_channel=self.rollout_channel,
            output_channel=self.env_channel,
            sessions=True,
        ).wait()
        try:
            while True:
                if receiver is not None and receiver.done():
                    receiver.result()
                    raise RuntimeError(
                        "Robot replay receiver stopped during collection."
                    )
                for rank, (handle, target, key) in list(jobs.items()):
                    if not handle.done():
                        continue
                    result = handle.wait()[0]
                    self.rollout.execute_on(target).close_eval_session(rank, key).wait()
                    self.env_channel.remove_key(key)
                    del jobs[rank]
                    if result is None:
                        self.logger.warning(
                            f"Env {rank} disconnected during evaluation."
                        )
                    else:
                        results.append(result)
                        self.logger.info(f"Env {rank} completed evaluation.")

                    if episodes is not None:
                        episodes.put_nowait(SessionBoundary(key))

                while not self._joins.empty():
                    try:
                        self.env.scale_up(self._joins.get_nowait())
                    except Exception as exc:
                        self.logger.warning(f"Failed to join evaluation: {exc!r}")

                for worker in list(self.env.worker_info_list):
                    rank = worker.rank
                    if rank in jobs or (rank in started and started[rank][0] is worker):
                        continue
                    info = manager.get_worker_info(
                        WorkerAddress(self.cfg.env.group_name, rank)
                    )
                    if info is None or not info.alive:
                        continue
                    key = f"eval:{rank}:{info.unique_id}"
                    target = rollout_ranks[rank % len(rollout_ranks)]
                    self.rollout.execute_on(target).open_eval_session(rank, key).wait()
                    if episodes is not None:
                        episodes.put_nowait(
                            SessionBoundary(key, info.cluster_node_rank)
                        )
                    handle = self.env.execute_on(rank).evaluate_session(
                        self.env_channel, self.rollout_channel, key, target
                    )
                    jobs[rank] = handle, target, key
                    started[rank] = worker, info.cluster_node_rank
                    self.logger.info(
                        f"Env {rank} on node {info.cluster_node_rank} joined rollout {target} with session {key}."
                    )
                if time.monotonic() >= next_discovery:
                    self._discover_eval_nodes(
                        seen_nodes, {started[rank][1] for rank in jobs}
                    )
                    next_discovery = time.monotonic() + 1.0
                if not jobs and self._joins.empty():
                    break
                time.sleep(0.05)
        finally:
            try:
                if jobs:
                    self.env.close_eval_envs().wait()
                    if receiver is not None and not receiver.done():
                        # Each env drains its upload thread after closing its dashboard.
                        for handle, _, _ in jobs.values():
                            handle.wait()
            finally:
                self.rollout.stop_evaluate_service().wait()
                for _, _, key in jobs.values():
                    self.env_channel.remove_key(key)
        if not results:
            raise RuntimeError("All robot workers exited before completing evaluation.")
        return compute_evaluate_metrics(results)

    def evaluate(self):
        if use_eval_sessions(self.cfg):
            return self._evaluate_sessions()
        if self.session_server is None:
            # Channel direction convention (names follow the receiver, not the sender):
            #   rollout_channel: env -> rollout  (env sends obs/RTC requests, rollout receives)
            #   env_channel:     rollout -> env  (rollout sends actions/RTC responses, env receives)
            env_decoupled_mode = self.cfg.runner.get("enable_decoupled_mode", False)
            if env_decoupled_mode:
                # The rollout-side decoupled loop is unbounded, so run it as a
                # worker-owned service and stop it before returning.
                self.rollout.ensure_evaluate_service(
                    input_channel=self.rollout_channel,
                    output_channel=self.env_channel,
                ).wait()
            try:
                env_handle: Handle = self.env.evaluate(
                    input_channel=self.env_channel,
                    rollout_channel=self.rollout_channel,
                )
                if not env_decoupled_mode:
                    rollout_handle: Handle = self.rollout.evaluate(
                        input_channel=self.rollout_channel,
                        output_channel=self.env_channel,
                    )

                    rollout_checked = False
                    while not env_handle.done():
                        if not rollout_checked and rollout_handle.done():
                            rollout_handle.wait()
                            rollout_checked = True
                        time.sleep(0.05)
                env_results = env_handle.wait()
                if not env_decoupled_mode:
                    rollout_results = rollout_handle.wait()
                    rollout_metrics_list = [
                        results for results in rollout_results if results is not None
                    ]
                    rollout_metrics = compute_evaluate_metrics(rollout_metrics_list)
                    rollout_metrics.pop("num_trajectories", None)
                else:
                    rollout_metrics = {}
            finally:
                if env_decoupled_mode:
                    self.rollout.stop_evaluate_service().wait()
        else:
            env_handle: Handle = self.env.evaluate(
                input_channel=self.env_channel,
                rollout_channel=self.rollout_channel,
            )
            env_results = self._wait_with_session_server(env_handle)
            rollout_metrics = {}

        finalized = self.env.execute_on(0).finalize_eval_results(env_results).wait()[0]
        if finalized is not None:
            eval_metrics, out_dir = finalized
            if out_dir is not None:
                self.logger.info(f"Wrote evaluation results to {out_dir}")
        else:
            env_metrics_list = [
                results for results in env_results if results is not None
            ]
            eval_metrics = compute_evaluate_metrics(env_metrics_list)
        eval_metrics.update(rollout_metrics)
        return eval_metrics

    def _finish_run(self, *, close_env_proxy: bool = True) -> None:
        errors: list[BaseException] = []
        if self.session_server is not None and not self._session_stopped:
            from rlinf.workers.rollout.sglang.launcher import (
                stop_embodied_session_server,
            )

            self._session_stopped = True
            serve_handles = list(self._session_serve_handles)
            self._session_serve_handles = []
            errors.extend(
                stop_embodied_session_server(
                    env_group=self.env,
                    session_server=self.session_server,
                    session_router=self.session_router,
                    rollout_group=self.rollout,
                    serve_handles=serve_handles,
                    logger=self.logger,
                    close_env_proxy=close_env_proxy,
                )
            )
        if not self._env_stopped:
            self._env_stopped = True
            try:
                self.env.shutdown()
            except BaseException as exc:
                self.logger.warning(f"Teardown step env.shutdown failed: {exc!r}")
                errors.append(exc)
        try:
            self.metric_logger.finish()
        except BaseException as exc:
            self.logger.warning(f"Teardown step metric_logger.finish failed: {exc!r}")
            errors.append(exc)
        if errors and sys.exc_info()[0] is None:
            raise errors[0]

    def run(self):
        start_time = time.time()
        cooperative = all(self.env.supports_cooperative_stop().wait())
        try:
            eval_metrics = self.evaluate()
            eval_metrics = {f"eval/{k}": v for k, v in eval_metrics.items()}
            self.logger.info(eval_metrics)
            self.metric_logger.log(step=0, data=eval_metrics)
            print_metrics_table(
                step=0,
                total_steps=1,
                start_time=start_time,
                metrics=eval_metrics,
                log_path=self.metric_logger.log_path,
            )
        except KeyboardInterrupt:
            if not cooperative:
                raise
        finally:
            try:
                if cooperative:
                    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
                    try:
                        self.env.close_eval_envs().wait()
                    finally:
                        signal.signal(signal.SIGINT, previous)
            finally:
                self._finish_run()
