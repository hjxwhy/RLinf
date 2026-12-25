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

"""End-to-end tests for runtime elastic scaling and fault tolerance.

Covers both single-node and real multi-node Ray clusters:
- Elastic ``scale_up`` / ``scale_down`` / forced eviction / rank reuse with active
  GPU/CPU point-to-point collectives and distributed ``Channel`` traffic.
- Automatic worker recovery across concurrent multi-rank crashes, async burst
  contention, and ``ChannelWorker`` crashes.
- Graceful degradation via ``failover=False`` and replacement ``scale_up``.
- Dynamic mid-run Ray node join, hard worker-node death (``SIGKILL``), surviving
  node continuity, and node rejoin reclaiming its configured ``RLINF_NODE_RANK``.
"""

import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import pytest
import ray
import torch

from rlinf.scheduler import (
    Channel,
    Cluster,
    ClusterRendezvous,
    ErrorPolicy,
    FlexiblePlacementStrategy,
    NodePlacementStrategy,
    Worker,
    WorkerAddress,
    WorkerGroupFuncExecutionError,
)
from rlinf.scheduler.trace import (
    TRACE_PATH_ENV,
    load_scheduler_trace,
)

_UNIT_TESTS_DIR = str(Path(__file__).resolve().parents[2] / "unit_tests")
if _UNIT_TESTS_DIR not in sys.path:
    sys.path.insert(0, _UNIT_TESTS_DIR)

from scheduler_spec import validate_scheduler_trace  # noqa: E402


def _alloc_free_ports(count: int) -> list[int]:
    sockets = []
    try:
        for _ in range(count):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("0.0.0.0", 0))
            sockets.append(sock)
        return [sock.getsockname()[1] for sock in sockets]
    finally:
        for sock in sockets:
            sock.close()


def _free_port() -> int:
    return _alloc_free_ports(1)[0]


def _wait_until(predicate, timeout_s: float, description: str) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.5)
    raise TimeoutError(f"Timed out after {timeout_s}s waiting for {description}")


def _global_gpu(cluster: Cluster, node_rank: int, local_gpu: int) -> int:
    offset = 0
    for rank in range(node_rank):
        offset += cluster.get_node_info(rank).num_accelerators
    return offset + local_gpu


def _alloc_worker_port_range(slot: int, width: int = 200) -> tuple[int, int]:
    # Stay outside Ray's default 10002-19999 pool and Linux ephemeral 32768-60999.
    base = 20000 + ((os.getpid() % 10) * 1000) + slot * (width + 20)
    return base, base + width


def _start_ray_node(
    tmp_root: str,
    node_rank: int,
    head_addr: Optional[str] = None,
    num_cpus: int = 4,
    num_gpus: int = 1,
    tag: str = "",
    port_slot: Optional[int] = None,
):
    # Keep temp dir path short so Ray's AF_UNIX plasma socket stays under 107 bytes.
    node_dir = os.path.join(tmp_root, f"n{node_rank}{tag}")
    os.makedirs(node_dir, exist_ok=True)
    slot = node_rank if port_slot is None else port_slot
    min_wport, max_wport = _alloc_worker_port_range(slot)
    if head_addr is None:
        (
            nm_port,
            om_port,
            da_grpc,
            da_listen,
            metrics_port,
            re_port,
            gcs_port,
            dash_port,
            client_port,
        ) = _alloc_free_ports(9)
    else:
        nm_port, om_port, da_grpc, da_listen, metrics_port, re_port = _alloc_free_ports(
            6
        )
        gcs_port = dash_port = client_port = 0

    env = os.environ.copy()
    if env.get("CUDA_VISIBLE_DEVICES") == "":
        num_gpus = 0
    env["RLINF_NODE_RANK"] = str(node_rank)
    env.pop("RAY_ADDRESS", None)
    env.setdefault("NCCL_IB_DISABLE", "1")

    ray_bin = os.path.join(os.path.dirname(sys.executable), "ray")
    if head_addr is None:
        cmd = [
            ray_bin,
            "start",
            "--head",
            "--block",
            "--disable-usage-stats",
            "--node-ip-address=127.0.0.1",
            f"--port={gcs_port}",
            f"--ray-client-server-port={client_port}",
            f"--node-manager-port={nm_port}",
            f"--object-manager-port={om_port}",
            f"--dashboard-agent-grpc-port={da_grpc}",
            f"--dashboard-agent-listen-port={da_listen}",
            f"--metrics-export-port={metrics_port}",
            f"--runtime-env-agent-port={re_port}",
            f"--min-worker-port={min_wport}",
            f"--max-worker-port={max_wport}",
            "--object-store-memory=268435456",
            "--include-dashboard=false",
            f"--dashboard-port={dash_port}",
            f"--temp-dir={node_dir}",
            f"--num-cpus={num_cpus}",
            f"--num-gpus={num_gpus}",
        ]
        addr = f"127.0.0.1:{gcs_port}"
    else:
        cmd = [
            ray_bin,
            "start",
            "--block",
            f"--address={head_addr}",
            "--node-ip-address=127.0.0.1",
            f"--node-manager-port={nm_port}",
            f"--object-manager-port={om_port}",
            f"--dashboard-agent-grpc-port={da_grpc}",
            f"--dashboard-agent-listen-port={da_listen}",
            f"--metrics-export-port={metrics_port}",
            f"--runtime-env-agent-port={re_port}",
            f"--min-worker-port={min_wport}",
            f"--max-worker-port={max_wport}",
            "--object-store-memory=268435456",
            f"--temp-dir={node_dir}",
            f"--num-cpus={num_cpus}",
            f"--num-gpus={num_gpus}",
        ]
        addr = head_addr

    log_file = open(os.path.join(node_dir, "ray.log"), "w")
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return proc, addr, log_file


def _stop_ray_node(proc: subprocess.Popen, log_file, hard: bool = False) -> None:
    if proc.poll() is None:
        sig = signal.SIGKILL if hard else signal.SIGTERM
        try:
            os.killpg(proc.pid, sig)
            proc.wait(timeout=5)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
            except Exception:
                pass
    if not log_file.closed:
        log_file.close()


class ElasticActorWorker(Worker):
    """Driver-side actor that syncs tensors via P2P collectives and reads results from a Channel."""

    def sync_and_collect(
        self,
        rollout_group_name: str,
        active_ranks: list[int],
        channel: Channel,
        step: int,
        use_cuda: bool = True,
    ) -> dict[int, tuple[int, float]]:
        device = (
            torch.device(
                f"{self.torch_device_type}:{self.torch_platform.current_device()}"
            )
            if (
                use_cuda and self.has_accelerator and self.torch_platform.is_available()
            )
            else torch.device("cpu")
        )
        weight = torch.full((128,), float(step + 1), dtype=torch.float32, device=device)
        send_works = [
            self.send(weight, rollout_group_name, rank, async_op=True)
            for rank in active_ranks
        ]
        for work in send_works:
            work.wait()

        results: dict[int, tuple[int, float]] = {}
        for _ in active_ranks:
            item = channel.get(key=f"step_{step}")
            results[item["rank"]] = (item["node_rank"], item["sum"])
        return results

    def send_burst(
        self,
        rollout_group_name: str,
        target_rank: int,
        count: int,
        step: int,
        use_cuda: bool = True,
    ) -> int:
        device = (
            torch.device(
                f"{self.torch_device_type}:{self.torch_platform.current_device()}"
            )
            if (
                use_cuda and self.has_accelerator and self.torch_platform.is_available()
            )
            else torch.device("cpu")
        )
        works = [
            self.send(
                torch.full(
                    (64,), float(step * 100 + i), dtype=torch.float32, device=device
                ),
                rollout_group_name,
                target_rank,
                async_op=True,
            )
            for i in range(count)
        ]
        for work in works:
            work.wait()
        return count

    def get_key(self, channel: Channel, key: str):
        return channel.get(key=key)


class ElasticRolloutWorker(Worker):
    """Rollout worker supporting deterministic crash injection for fault-recovery tests."""

    def __init__(self, crash_dir: Optional[str] = None):
        super().__init__()
        self._crash_dir = crash_dir

    def _maybe_crash(self, tag: str, crash_budget: int) -> None:
        if not self._crash_dir or crash_budget <= 0:
            return
        marker = os.path.join(self._crash_dir, f"{tag}_r{self._rank}.cnt")
        done = 0
        if os.path.exists(marker):
            with open(marker) as f:
                done = int(f.read().strip() or "0")
        if done < crash_budget:
            with open(marker, "w") as f:
                f.write(str(done + 1))
            os._exit(137)

    def whoami(self) -> tuple[int, int, int, int]:
        return (self._rank, self._cluster_node_rank, self._world_size, os.getpid())

    def rollout_step(
        self,
        actor_group_name: str,
        channel: Channel,
        step: int,
        crash_ranks: tuple[int, ...] = (),
        crash_budget: int = 0,
    ) -> tuple[int, int, float]:
        if self._rank in crash_ranks:
            self._maybe_crash(f"step_{step}", crash_budget)
        weight = self.recv(actor_group_name, 0)
        total = float(weight.float().sum().item())
        channel.put(
            {"rank": self._rank, "node_rank": self._cluster_node_rank, "sum": total},
            key=f"step_{step}",
        )
        return (self._rank, self._cluster_node_rank, total)

    def recv_burst(
        self,
        actor_group_name: str,
        count: int,
        crash_budget: int = 0,
        tag: str = "burst",
    ) -> list[float]:
        self._maybe_crash(tag, crash_budget)
        works = [self.recv(actor_group_name, 0, async_op=True) for _ in range(count)]
        return [float(work.wait().float()[0].item()) for work in works]

    def crash_always(self) -> None:
        os._exit(137)

    def hang_forever(self) -> int:
        time.sleep(120)
        return self._rank

    def put_key(self, channel: Channel, key: str, value) -> bool:
        channel.put(value, key=key)
        return True


def test_single_node_elastic_scaling_and_fault_recovery_e2e() -> None:
    """Single-node E2E: repeated scaling, multi-rank crashes, channel recovery, and failover=False."""
    orig_ray_init = ray.init
    orig_ray_address = os.environ.get("RAY_ADDRESS")
    orig_trace_path = os.environ.get(TRACE_PATH_ENV)
    with tempfile.TemporaryDirectory(prefix="rsn-") as tmpdir:
        crash_dir = os.path.join(tmpdir, "crashes")
        os.makedirs(crash_dir, exist_ok=True)
        trace_path = os.path.join(tmpdir, "scheduler_trace.jsonl")
        os.environ[TRACE_PATH_ENV] = trace_path

        def isolated_ray_init(*args, **kwargs):
            kwargs["address"] = "local"
            kwargs["_temp_dir"] = tmpdir
            kwargs["include_dashboard"] = True
            kwargs["dashboard_port"] = _free_port()
            kwargs["num_cpus"] = 12
            ctx = orig_ray_init(*args, **kwargs)
            os.environ["RAY_ADDRESS"] = ctx.address_info["gcs_address"]
            return ctx

        ray.init = isolated_ray_init
        try:
            cluster = Cluster(num_nodes=1)
            use_cuda = cluster.num_accelerators >= 4

            actor = ElasticActorWorker.create_group().launch(
                cluster=cluster,
                name="E2ESingleActor",
                placement_strategy=(
                    FlexiblePlacementStrategy([[0]])
                    if use_cuda
                    else NodePlacementStrategy([0])
                ),
            )
            rollout = ElasticRolloutWorker.create_group(crash_dir=crash_dir).launch(
                cluster=cluster,
                name="E2ESingleRollout",
                placement_strategy=(
                    FlexiblePlacementStrategy([[1]])
                    if use_cuda
                    else NodePlacementStrategy([0])
                ),
                max_restarts=-1,
                max_func_retries=-1,
            )
            channel = Channel.create(
                name="e2e_single_ch", distributed=True, auto_recovery=True
            )

            # 1. Multi-cycle elastic scale_up / scale_down / force scale_down / rank reuse.
            scale_plan = [
                ("up", [[2]], [0, 1]),
                ("up", [[3]], [0, 1, 2]),
                ("down", [1], [0, 2]),
                ("up", [[2]], [0, 1, 2]),
                ("force_down", [0], [1, 2]),
                ("up", [[1]], [0, 1, 2]),
            ]
            for step, (action, arg, expected_ranks) in enumerate(scale_plan):
                if action == "up":
                    strat = (
                        FlexiblePlacementStrategy(arg)
                        if use_cuda
                        else NodePlacementStrategy([0] * len(arg))
                    )
                    rollout.scale_up(strat)
                elif action == "down":
                    rollout.scale_down(arg)
                else:
                    rollout.scale_down(arg, force=True)

                actual_ranks = sorted(r for r, _, _, _ in rollout.whoami().wait())
                assert actual_ranks == expected_ranks

                actor_work = actor.sync_and_collect(
                    "E2ESingleRollout", expected_ranks, channel, step, use_cuda=use_cuda
                )
                rollout_work = rollout.rollout_step("E2ESingleActor", channel, step)
                received = actor_work.wait()[0]
                rollout_work.wait()
                expected_sum = 128.0 * (step + 1)
                assert sorted(received.keys()) == expected_ranks
                assert all(
                    abs(val - expected_sum) < 1e-3 for _, val in received.values()
                )

            # 2. Simultaneous 2-rank crashes + in-flight ChannelWorker crash & recovery.
            for step in range(100, 102):
                crash_pair = (step % 3, (step + 1) % 3)
                actor_work = actor.sync_and_collect(
                    "E2ESingleRollout", [0, 1, 2], channel, step, use_cuda=use_cuda
                )
                rollout_work = rollout.rollout_step(
                    "E2ESingleActor",
                    channel,
                    step,
                    crash_ranks=crash_pair,
                    crash_budget=1,
                )
                received = actor_work.wait()[0]
                rollout_work.wait()
                expected_sum = 128.0 * (step + 1)
                assert sorted(received.keys()) == [0, 1, 2]
                assert all(
                    abs(val - expected_sum) < 1e-3 for _, val in received.values()
                )

            # Kill ChannelWorker while Actor is waiting on get() across processes.
            pending_get = actor.get_key(channel, "e2e_ch_recover")
            time.sleep(0.3)
            ray.kill(channel._channel_actors_by_rank[0], no_restart=True)
            time.sleep(0.5)
            assert rollout.execute_on(0).put_key(
                channel, "e2e_ch_recover", {"recovered": True}
            ).wait() == [True]
            assert pending_get.wait() == [{"recovered": True}]

            # 3. Concurrent async burst across POOL_SIZE queues with 2x crash recovery
            #    while a sibling group concurrently scales up and down.
            sibling = ElasticRolloutWorker.create_group().launch(
                cluster=cluster,
                name="E2ESiblingScale",
                placement_strategy=NodePlacementStrategy([0]),
            )
            scale_errors: list[BaseException] = []

            def scale_sibling() -> None:
                try:
                    for _ in range(3):
                        sibling.scale_up(NodePlacementStrategy([0]))
                        assert sorted(r for r, _, _, _ in sibling.whoami().wait()) == [
                            0,
                            1,
                        ]
                        sibling.scale_down([1])
                        assert sorted(r for r, _, _, _ in sibling.whoami().wait()) == [
                            0
                        ]
                except BaseException as exc:
                    scale_errors.append(exc)

            scale_thread = threading.Thread(target=scale_sibling)
            scale_thread.start()
            actor_burst = actor.send_burst(
                "E2ESingleRollout", 2, 16, 200, use_cuda=use_cuda
            )
            rollout_burst = rollout.execute_on(2).recv_burst(
                "E2ESingleActor", 16, crash_budget=2, tag="e2e_burst"
            )
            assert actor_burst.wait() == [16]
            assert sorted(rollout_burst.wait()[0]) == [
                float(20000 + i) for i in range(16)
            ]
            scale_thread.join(timeout=60)
            assert not scale_errors, scale_errors

            # 4. failover=False budget exhaustion + replacement scale_up.
            fragile = ElasticRolloutWorker.create_group(crash_dir=crash_dir).launch(
                cluster=cluster,
                name="E2EFragileRollout",
                placement_strategy=(
                    FlexiblePlacementStrategy([[1], [2]])
                    if use_cuda
                    else NodePlacementStrategy([0, 0])
                ),
                max_restarts=1,
                max_func_retries=1,
                failover=False,
            )
            try:
                fragile.execute_on(1).crash_always().wait()
                raise AssertionError("Expected WorkerGroupFuncExecutionError")
            except WorkerGroupFuncExecutionError as err:
                assert err.failed_ranks == [1]
            fragile.sync_worker_state()
            assert sorted(r for r, _, _, _ in fragile.whoami().wait()) == [0]
            fragile.scale_up(
                FlexiblePlacementStrategy([[2]])
                if use_cuda
                else NodePlacementStrategy([0])
            )
            assert sorted(r for r, _, _, _ in fragile.whoami().wait()) == [0, 1]

            # 5. Evict a worker stuck in a long-running call using force=True.
            stuck = ElasticRolloutWorker.create_group().launch(
                cluster=cluster,
                name="E2EStuckRollout",
                placement_strategy=NodePlacementStrategy([0, 0]),
                failover=False,
            )
            t_start = time.monotonic()
            hang_work = stuck.execute_on(1).hang_forever()
            time.sleep(0.5)
            stuck.scale_down([1], force=True)
            assert time.monotonic() - t_start < 15.0
            assert hang_work.wait() == [None]
            assert sorted(r for r, _, _, _ in stuck.whoami().wait()) == [0]

            channel.close()
            records = load_scheduler_trace(trace_path)
            events = {r["event"] for r in records}
            for required in (
                "worker_register",
                "worker_unregister",
                "coll_group_register",
                "scale_down_start",
                "scale_down_end",
                "scale_up_start",
                "scale_up_end",
                "topology_snapshot",
            ):
                assert required in events, (
                    f"Single-node E2E trace missing '{required}'; saw {sorted(events)}"
                )
            validate_scheduler_trace(records)
        finally:
            ray.init = orig_ray_init
            if ray.is_initialized():
                ray.shutdown()
            if orig_ray_address is None:
                os.environ.pop("RAY_ADDRESS", None)
            else:
                os.environ["RAY_ADDRESS"] = orig_ray_address
            if orig_trace_path is None:
                os.environ.pop(TRACE_PATH_ENV, None)
            else:
                os.environ[TRACE_PATH_ENV] = orig_trace_path


@pytest.mark.parametrize(
    ("env_count", "rollout_count", "batch", "recover_rollout", "training_mode"),
    [
        (2, 1, 1, False, None),
        (2, 2, 1, False, None),
        (3, 1, 1, False, None),
        (3, 3, 1, False, None),
        (2, 3, 6, False, None),
        (3, 4, 8, False, None),
        (3, 4, 8, True, None),
        (3, 3, 1, True, None),
        (3, 3, 1, True, "episode"),
        (3, 4, 8, True, "native"),
    ],
    ids=[
        "shared",
        "dedicated",
        "multi_shared",
        "multi_dedicated",
        "split",
        "multi_split",
        "rollout_recovery",
        "robot_rollout_recovery",
        "online_rollout_recovery",
        "native_rollout_recovery",
    ],
)
def test_multi_node_elastic_interact_and_training(
    monkeypatch, env_count, rollout_count, batch, recover_rollout, training_mode
) -> None:
    """Keep training on one survivor while peers lose nodes and devices together."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from omegaconf import OmegaConf

    from rlinf.data.schema.elastic_rollout import (
        PolicyVersion,
        SyncRequired,
        SyncWeights,
    )
    from rlinf.data.schema.embodied_trajectory import (
        select_trajectory_collector,
        select_trajectory_dispatcher,
    )
    from rlinf.envs import EnvClient
    from rlinf.envs.env import VectorEnv
    from rlinf.envs.serving.client import EnvShardMismatchError
    from rlinf.hybrid_engines.weight_syncer import WeightSyncer
    from rlinf.runners.collection_runner import CollectionRunner
    from rlinf.scheduler.hardware.accelerators.accelerator import AcceleratorUtil
    from rlinf.utils.placement import HybridComponentPlacement
    from rlinf.workers.env.async_env_worker import AsyncEnvWorker
    from rlinf.workers.rollout.hf.async_huggingface_worker import (
        AsyncMultiStepRolloutWorker,
    )
    from rlinf.workers.rollout.hf.expo2_rollout_worker import Expo2RolloutWorker

    online = training_mode == "episode"
    native = training_mode == "native"

    def weights():
        modules = torch.nn.ModuleDict(
            {"head": torch.nn.Linear(1024, 1024), "improvement": torch.nn.Linear(2, 2)}
        )
        modules["improvement"].base_fingerprint = "test-base"
        return modules

    class Device(VectorEnv):
        num_envs = batch

        def __init__(self, rank, generation):
            self.state = torch.tensor(
                [[rank, generation, 0, row] for row in range(batch)], dtype=torch.float
            )
            self.failure = None

        def reset(self, **kwargs):
            return {"states": self.state.clone()}, {}

        def step(self, actions):
            if self.failure is not None:
                raise self.failure
            time.sleep(0.01)
            torch.testing.assert_close(
                torch.as_tensor(actions).reshape(batch, 4), self.state
            )
            self.state[:, 2] += 1
            done = torch.zeros(batch, 1, dtype=torch.bool)
            return [self.reset()[0]], torch.ones(batch, 1), done, done, [{}]

        def update_reset_state_ids(self):
            pass

    class Envs(AsyncEnvWorker):
        def __init__(self, cfg):
            super().__init__(cfg)
            if self._rank == 1 and fail_init.exists():
                remaining = int(fail_init.read_text()) - 1
                if remaining:
                    fail_init.write_text(str(remaining))
                else:
                    fail_init.unlink()
                raise ConnectionError("Injected disconnect in actor constructor")

        def update_state(self, world_size: int) -> None:
            super().update_state(world_size)
            if self._rank == 0 and world_size == env_count and fail_update.exists():
                fail_update.unlink()
                raise TimeoutError("Injected timeout on surviving worker")

        def _submit_request(self, channel, request):
            # Leave one pending action get on the old generation at node loss.
            if not recover_rollout and self._rank == 1 and not request.is_last:
                drop = Path(root) / "lose-request"
                if drop.exists():
                    if batch > 1:
                        # Deliver a real first shard and leave the rest unsent.
                        entries = self._request_plan.entries
                        assert len(entries) > 1
                        first = request.split([entry.batch_size for entry in entries])[
                            0
                        ]
                        channel.put(first, key=entries[0].key)
                    drop.unlink()
                    return
            super()._submit_request(channel, request)

        def _dispatch(self, pending, missing):
            # The survivor sends just the first fragment, then loses its
            # second inference replica. A retry must not resubmit the first.
            drop = Path(root) / "lose-request"
            if self._rank == 0 and drop.exists() and not pending.targets:
                if batch > 1:
                    assert len(missing) == 2
                    super()._dispatch(pending, missing[:1])
                    pending.write.wait()
                drop.unlink()
                return
            super()._dispatch(pending, missing)

        def _is_ready(self):
            # Hold one replacement until its peer is training, then fail this attempt.
            gate = Path(root) / f"fail-{self._rank}"
            if gate.exists():
                gate.with_suffix(".ready").write_text(str(self.generation))
                _wait_until(lambda: not gate.exists(), 90, "release rejoin failure")
                raise ConnectionError("Injected disconnect during rejoin")
            return super()._is_ready()

        def _setup_env_and_wrappers(self, *args, **kwargs):
            if self._rank == 1 and invalid_config.exists():
                raise EnvShardMismatchError("Invalid configuration for device 1")
            if self._rank == 1 and self.generation == 1:
                # The Ray node is up before its resident EnvServer is listening.
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    url = f"http://127.0.0.1:{sock.getsockname()[1]}"
                    with EnvClient(url, timeout_s=2).sync():
                        raise AssertionError("Connected to a non-listening socket")
            self.device_env = Device(self._rank, self.generation)
            root = EnvClient.launch(lambda: self.device_env, num_envs=batch).sync()
            self._root_env_clients.append(root)
            root.connect()
            return [root.slot(0)]

        def disconnect(self):
            self.device_env.failure = (
                ConnectionError("Injected device disconnect")
                if rollout_count == 1
                else TimeoutError("Injected device timeout")
            )

        def membership(self):
            return self._rank, self._world_size

        def tick(self):
            return self.device_env.state[0, 2].item()

        def invalid_call(self):
            raise ValueError("Injected programming error")

    class Rollout(Expo2RolloutWorker if online else AsyncMultiStepRolloutWorker):
        def __init__(self, cfg):
            with patch.object(
                AcceleratorUtil, "get_torch_platform", return_value=torch.cpu
            ):
                super().__init__(cfg)

        def init_worker(self):
            self.loaded = self.generation
            (Path(root) / f"replica-{self._rank}").write_text(str(self.loaded))
            _wait_until(lambda: not freeze.exists(), 60, "release model initialization")
            if native:
                self.hf_model = torch.nn.Linear(4, 4)
            if online:
                self.weights = weights()
                self.hf_model = SimpleNamespace(model=SimpleNamespace())

                def crash_during_apply(module, incompatible_keys):
                    marker = Path(root) / f"apply-{self._rank}"
                    if marker.exists():
                        marker.unlink()
                        os._exit(39)

                self.weights["head"].register_load_state_dict_post_hook(
                    crash_during_apply
                )
                return "test-base"

        def recv(self, src_group_name, *args, **kwargs):
            if online and src_group_name == "Learner":
                marker = Path(root) / f"transfer-{self._rank}"
                self.received_buckets += 1
                # Rank 1 dies before receiving any data, rank 2 after bucket 1.
                if self.interrupt_transfer and self.received_buckets == self._rank:
                    _wait_until(
                        marker.with_suffix(".sending").exists,
                        15,
                        "actor sending weights",
                    )
                    marker.unlink()
                    os._exit(40)
            return super().recv(src_group_name, *args, **kwargs)

        async def sync_model_from_actor(self):
            self.received_buckets = 0
            self.interrupt_transfer = (Path(root) / f"transfer-{self._rank}").exists()
            previous = self.version
            version = await super().sync_model_from_actor()
            if native:
                # Every initial incarnation fails during replay warmup.
                # A fresh replica must install step zero even on a cold start.
                if self.generation == 1:
                    raise ConnectionError("Lost replica before first inference")
                for tensor in self.hf_model.parameters():
                    assert (tensor == self.version + 5).all()
                (Path(root) / f"installed-{self._rank}-{self.version}").touch()
                return
            assert version > previous
            for tensor in self.weights.parameters():
                assert (tensor == version).all()
            (Path(root) / f"latest-{self._rank}").write_text(str(version))
            if not previous:
                (Path(root) / f"applied-{self._rank}-{self.generation}").write_text(
                    str(version)
                )
            return version

        async def _serve_elastic(self, requests, replies, actor):
            count = await super()._serve_elastic(requests, replies, actor)
            if recover_rollout and count:
                crash = Path(root) / f"after-{self._rank}"
                if crash.exists():
                    crash.unlink()
                    os._exit(38)
            return count

        def _predict_rollout_actions(self, policy_input, **kwargs):
            if native:
                assert self.generation > 1
                assert (self.hf_model.weight == self.version + 5).all()
            if online:
                assert self.version > 0
                assert self.hf_model.model.expo2_ft is self.weights["improvement"]
            if recover_rollout:
                assert self.loaded == self.generation
                if self._rank == 0:
                    stall = Path(root) / "stall"
                    if stall.exists():
                        stall.with_suffix(".busy").touch()
                        _wait_until(
                            lambda: not stall.exists(), 45, "release stalled inference"
                        )
                    elif stall.with_suffix(".busy").exists():
                        stall.with_suffix(".resumed").touch()
                crash = Path(root) / f"crash-{self._rank}"
                if crash.exists():
                    crash.unlink()
                    os._exit(37)
            actions = policy_input.obs["states"].unsqueeze(1)
            first = actions[:, 0, 2] == 0
            assert policy_input.dones[first].all()
            return actions, {"forward_inputs": {"action": actions.flatten(1)}}

    from rlinf.workers.actor.expo2_actor_worker import Expo2ActorWorker

    class Learner(Expo2ActorWorker if online else Worker):
        def __init__(self):
            if online:
                super().__init__(cfg)
            else:
                super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
            self.optimizer = torch.optim.SGD([self.weight], lr=0.01)
            self.steps = {}
            self.stopping = False
            if online:
                self.cfg = cfg
                self.weight_syncer = WeightSyncer.create(cfg.weight_syncer)
                modules = weights()
                self.trainer = SimpleNamespace(
                    learner=SimpleNamespace(
                        weights=modules, improvement=modules["improvement"], step=7
                    )
                )

        def send(self, obj, group, rank, **kwargs):
            if online and group == "RolloutGroup" and rank == 0:
                assert not (
                    (Path(root) / "stall").exists()
                    and (Path(root) / "stall.busy").exists()
                )
            work = super().send(obj, group, rank, **kwargs)
            if online and group == "RolloutGroup":
                marker = Path(root) / f"transfer-{rank}"
                if marker.exists():
                    marker.with_suffix(".sending").touch()
            return work

        def set_weights(self):
            learner = self.trainer.learner
            with torch.no_grad():
                for tensor in learner.weights.parameters():
                    tensor.fill_(learner.step)

        def published(self):
            return self.trainer.learner.step

        async def recv_rollout_trajectories(self, channel):
            while not self.stopping:
                trajectory = await channel.get(async_op=True).async_wait()
                if isinstance(trajectory, SyncRequired):
                    return trajectory
                rows = trajectory.actions.reshape(2, batch, 4)
                rank, generation, tick = map(int, rows[0, 0, :3])
                assert rows.tolist() == [
                    [[rank, generation, tick + step, row] for row in range(batch)]
                    for step in range(2)
                ]
                old_gen, old_tick = self.steps.get(rank, (-1, -1))
                assert generation >= old_gen
                if recover_rollout and generation == old_gen:
                    assert tick == old_tick + 2, (rank, generation, tick, old_tick)
                self.optimizer.zero_grad()
                (-self.weight * trajectory.rewards.mean()).backward()
                self.optimizer.step()
                self.steps[rank] = (generation, tick)
                if online and tick % 8 == 0 and not pause_updates.exists():
                    self.trainer.learner.step += 1
                    self.set_weights()
                    return PolicyVersion(self.published())

        def progress(self):
            return dict(self.steps), self.weight.item()

        def stop(self):
            self.stopping = True

    if native:
        from rlinf.data.storage.replay.buffer import TrajectoryReplayBuffer
        from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
        from rlinf.runners.async_embodied_runner import AsyncEmbodiedRunner
        from rlinf.workers.actor.async_fsdp_sac_policy_worker import (
            AsyncEmbodiedSACFSDPPolicy,
        )

        class NativeLearner(AsyncEmbodiedSACFSDPPolicy):
            def __init__(self):
                # The multi-node CPU fixture has no FSDP accelerator mesh.
                with patch.object(FSDPModelManager, "__init__", return_value=None):
                    super().__init__(cfg)

            def init_worker(self):
                self.model = torch.nn.Linear(4, 4)
                self.param_names_need_sync = list(self.model.state_dict())
                self.replay_buffer = TrajectoryReplayBuffer()
                self.buffer_dataset = self.replay_buffer

            async def stop(self):
                await super().stop()
                assert not self._recv_rollout_thread.is_alive()

            def get_rollout_state_dict(self):
                return {
                    name: torch.full_like(tensor, self.version + 5)
                    for name, tensor in self.model.state_dict().items()
                }

            async def run_training(self):
                if not await self._wait_for_replay_buffer_ready(0):
                    return {}
                assert len(self.replay_buffer) > 0
                # Hold the learner until all replacements install this step.
                if not all(
                    (Path(root) / f"installed-{i}-{self.version}").exists()
                    for i in range(rollout_count)
                ):
                    return {}
                self.update_step += 1
                self.version = self.update_step // 2
                return {"updates": self.update_step}

    rollout_placement = "0" if rollout_count == 1 else f"0:0-{rollout_count - 1}"
    if recover_rollout:
        rollout_placement = "0-2" if batch == 1 else "0:0,1:1,2:2-3"
    cfg = OmegaConf.create(
        {
            "cluster": {
                "num_nodes": env_count,
                "component_placement": {
                    "actor": {"node_group": "node", "placement": "0"},
                    "rollout": {
                        "node_group": "node",
                        "placement": rollout_placement,
                    },
                    "env": {"node_group": "node", "placement": f"0-{env_count - 1}"},
                },
            },
            "runner": {
                "enable_elastic_env": True,
                "enable_elastic_rollout": recover_rollout,
            },
            "env": {
                "train": {
                    "env_type": "real" if batch == 1 else "robotwin",
                    "total_num_envs": env_count * batch,
                    "rollout_epoch": 1,
                    "max_steps_per_rollout_epoch": 2,
                    "max_episode_steps": 2,
                    "auto_reset": False,
                    "ignore_terminations": False,
                    "video_cfg": {"save_video": False},
                }
            },
            "actor": {
                "group_name": "Learner",
                "model": {"model_type": "mlp", "action_dim": 4, "num_action_chunks": 1},
            },
            "rollout": {
                "group_name": "RolloutGroup",
                "pipeline_stage_num": 1,
                "collect_prev_infos": False,
                "collect_final_values": False,
            },
            "algorithm": {"loss_type": "embodied_sac"},
            "weight_syncer": {
                "type": "bucket",
                "bucket": {
                    "bucket_size": 8 if online else 1024,
                    "bucket_dtype": None,
                    "bucket_device": "cpu",
                    "is_agent": False,
                    "load_instant": not online,
                },
            },
        }
    )
    procs = {}
    with tempfile.TemporaryDirectory(prefix="rei-") as root:
        invalid_config = Path(root) / "invalid-config"
        fail_init = Path(root) / "fail-init"
        fail_update = Path(root) / "fail-update"
        freeze = Path(root) / "hold-initialization"
        pause_updates = Path(root) / "pause-updates"
        trace = os.path.join(root, "scheduler_trace.jsonl")
        monkeypatch.setenv(TRACE_PATH_ENV, trace)
        try:
            head, address, log = _start_ray_node(root, 0, num_gpus=0, num_cpus=6)
            procs[0] = head, log
            host, port = address.rsplit(":", 1)

            def ready():
                assert head.poll() is None
                with socket.socket() as sock:
                    return sock.connect_ex((host, int(port))) == 0

            _wait_until(ready, 30, "Ray head ready")
            peers = range(1, env_count)

            def start_peers(cycle=0):
                for rank in peers:
                    node, _, log = _start_ray_node(
                        root,
                        rank,
                        address,
                        num_gpus=0,
                        tag=f"r{cycle}" if cycle else "",
                        port_slot=rank + env_count * cycle,
                    )
                    procs[rank] = node, log

            def drop_peers():
                with ThreadPoolExecutor(max_workers=len(peers)) as pool:
                    stopped = [
                        pool.submit(_stop_ray_node, *procs.pop(r), hard=True)
                        for r in peers
                    ]
                    for task in stopped:
                        task.result()
                _wait_until(lambda: cluster.num_alive_nodes == 1, 45, "node loss")

            start_peers()
            time.sleep(2)
            monkeypatch.setenv("RAY_ADDRESS", address)
            cluster = Cluster(num_nodes=env_count)
            placement = HybridComponentPlacement(cfg, cluster)
            if native:
                cfg.runner.update(
                    {
                        "max_epochs": 3,
                        "weight_sync_interval": 1,
                        "save_interval": -1,
                        "val_check_interval": -1,
                        "logger": {"log_path": root, "logger_backends": []},
                    }
                )
                cfg.actor.update({"global_batch_size": 1, "micro_batch_size": 1})
                cfg.env.group_name = "EnvGroup"
                cfg.weight_syncer.bucket.bucket_size = 8
                cfg.rollout.gc_after_weight_sync = False
            actor = (
                (NativeLearner if native else Learner)
                .create_group()
                .launch(
                    cluster,
                    placement.get_strategy("actor"),
                    name="Learner",
                    failover=False,
                )
            )
            rollout = Rollout.create_group(cfg).launch(
                cluster,
                placement.get_strategy("rollout"),
                name="RolloutGroup",
                failover=False,
                **Rollout.recovery_options(cfg),
            )
            env = Envs.create_group(cfg).launch(
                cluster,
                placement.get_strategy("env"),
                name="EnvGroup",
                **Envs.recovery_options(cfg),
            )
            if native:
                runner = AsyncEmbodiedRunner(cfg, actor, rollout, env, reward=None)
                runner.init_workers()
                runner.run()
                assert runner.global_step == 3
                actor.shutdown()
                return
            env.init_worker().wait()
            requests = Channel.create("Rollout")
            if online:
                actor.set_weights().wait()
            replies, metrics = Channel.create("Env"), Channel.create("Metrics")
            data = Channel.create(
                "Actor",
                node_rank=0,
                collector=select_trajectory_collector(cfg),
                dispatcher=select_trajectory_dispatcher(cfg),
                cfg=cfg,
                producers=[rollout],
                consumers=[actor],
                hook_options={"initial_version": 7} if online else None,
            )
            handles = [
                env.on_error(ErrorPolicy.RECOVER_OR_PRUNE).interact(
                    data if recover_rollout else replies, requests, None, metrics
                ),
                (
                    rollout.on_error(ErrorPolicy.RECOVER_OR_PRUNE)
                    if recover_rollout
                    else rollout
                ).generate(requests, replies, data, metrics),
            ]
            training = Future()

            def train():
                runner = CollectionRunner(cfg, rollout, env, actor)
                runner._base_fingerprint, runner._version = (
                    "test-base",
                    PolicyVersion(7),
                )
                try:
                    receiving = actor.recv_rollout_trajectories(data)
                    while receiving is not None:
                        receiving = runner._poll_update(receiving, requests, data)
                        time.sleep(0.01)
                    training.set_result(None)
                except Exception as exc:
                    training.set_exception(exc)

            threading.Thread(target=train, daemon=True).start()

            def progress():
                if training.done():
                    training.result()
                    raise AssertionError("Training stopped early")
                for handle in handles:
                    if handle.done():
                        handle.wait()
                        raise AssertionError("Streaming worker exited early")
                return actor.progress().wait()[0]

            def rejoined(previous):
                steps, _ = progress()
                return all(steps[r][0] > previous[r][0] for r in peers)

            _wait_until(
                lambda: len(progress()[0]) == env_count, 60, "all sources training"
            )
            assert progress()[0][1][0] > 1
            # Both legs of requests and replies must use worker P2P connections.
            links = {
                event["pg_name"]
                for event in load_scheduler_trace(trace)
                if event["event"] == "pg_init_complete"
            }
            for group, count in (
                ("EnvGroup", env_count),
                ("RolloutGroup", rollout_count),
            ):
                for rank in range(count):
                    for name in ("Rollout", "Actor" if recover_rollout else "Env"):
                        peers_on_link = [
                            WorkerAddress(group, rank),
                            WorkerAddress(name, 0),
                        ]
                        assert (
                            ClusterRendezvous.default_name(sorted(peers_on_link))
                            in links
                        )
            if recover_rollout:
                if online:
                    for rank in range(rollout_count):
                        pair = [
                            WorkerAddress("Learner", 0),
                            WorkerAddress("RolloutGroup", rank),
                        ]
                        assert ClusterRendezvous.default_name(sorted(pair)) in links
                # A live process can stop responding without a Ray death event.
                stall = Path(root) / "stall"
                stall.touch()
                try:
                    _wait_until(
                        stall.with_suffix(".busy").exists, 15, "stalled rollout"
                    )
                    tick = progress()[0][0][1]
                    _wait_until(
                        lambda: progress()[0][0][1] > tick + 6, 25, "alternate rollout"
                    )
                    if online:
                        # Leave the last update outstanding and stop publishing.
                        # No observation can accumulate behind the stalled forward.
                        pause_updates.touch()
                        _wait_until(
                            lambda: requests.qsize(key=0) == 1, 10, "one pending update"
                        )
                        [queued] = requests._call_channel_actor(0, "peek_all", key=0)
                        assert isinstance(queued.item, SyncWeights)
                        # Replay a receipt from the same generation but an older step.
                        # The driver already has a get on this key. Inject
                        # directly so its own ordered get cannot block the put.
                        requests.put_nowait(
                            SyncWeights(
                                queued.item.target, "test-base", queued.item.version - 1
                            ),
                            key=SyncWeights,
                        )
                        tick = progress()[0][0][1]
                        _wait_until(
                            lambda: progress()[0][0][1] > tick + 4,
                            10,
                            "discard stale receipt",
                        )
                        published = actor.published().wait()[0]
                    else:
                        assert requests.qsize(key=0) == 0
                finally:
                    stall.unlink()
                _wait_until(
                    stall.with_suffix(".resumed").exists,
                    15,
                    "late reply restores rollout",
                )
                if online:
                    assert actor.published().wait()[0] == published
                    assert int((Path(root) / "latest-0").read_text()) == published
                # Kill two replicas with in-flight work, then after the result
                # has been accepted. Neither case may lose or duplicate a tick.
                for phase in (
                    ("crash", "after", "transfer", "apply")
                    if online
                    else ("crash", "after")
                ):
                    replicas = [Path(root) / f"replica-{r}" for r in (1, 2)]
                    previous = [int(path.read_text()) for path in replicas]
                    before, _ = progress()
                    for rank in (1, 2):
                        (Path(root) / f"{phase}-{rank}").touch()
                    _wait_until(
                        lambda: all(
                            int(p.read_text() or 0) > gen
                            for p, gen in zip(replicas, previous)
                        ),
                        50,
                        "two failed rollout processes reinitialized",
                    )
                    if online:
                        markers = [
                            Path(root) / f"applied-{rank}-{path.read_text()}"
                            for rank, path in zip((1, 2), replicas)
                        ]
                        if phase == "crash":
                            # A survivor serves all robots until the next sync.
                            tick = progress()[0][0][1]
                            _wait_until(
                                lambda: progress()[0][0][1] > tick + 8,
                                20,
                                "survivor training",
                            )
                            assert not any(marker.exists() for marker in markers)
                            pause_updates.unlink()
                        _wait_until(
                            lambda: all(marker.exists() for marker in markers),
                            35,
                            "replacement applied weights",
                        )
                    _wait_until(
                        lambda: all(
                            progress()[0][r][1] > before[r][1] + 4
                            for r in range(env_count)
                        ),
                        30,
                        "all envs progress after inference crashes",
                    )
                # Force a period with no replica ready. In-flight requests
                # must resume without restarting any of the source processes.
                freeze.touch()
                if online:
                    pause_updates.touch()
                before, _ = progress()
                workers = list(rollout.worker_info_list)
                assert len(workers) == rollout_count
                loaded = [Path(root) / f"replica-{w.rank}" for w in workers]
                generations = [int(path.read_text()) for path in loaded]
                try:
                    for info in workers:
                        ray.kill(info.worker, no_restart=True)
                    _wait_until(
                        lambda: all(
                            int(path.read_text() or 0) > gen
                            for path, gen in zip(loaded, generations)
                        ),
                        45,
                        "all replacement rollouts loading",
                    )
                    paused, _ = progress()
                    time.sleep(1.5)
                    assert progress()[0] == paused
                    if online:
                        published = actor.published().wait()[0]
                        assert published > 7
                finally:
                    freeze.unlink()
                _wait_until(
                    lambda: all(
                        progress()[0][r][1] > paused[r][1] + 4 for r in range(env_count)
                    ),
                    30,
                    "resume outstanding requests after total outage",
                )
                resumed, _ = progress()
                assert all(resumed[r][0] == before[r][0] for r in range(env_count))
                if online:
                    assert actor.published().wait()[0] == published
                    for info, marker in zip(workers, loaded):
                        path = Path(root) / f"applied-{info.rank}-{marker.read_text()}"
                        _wait_until(
                            lambda: (
                                path.exists()
                                and int(path.read_text() or 0) == published
                            ),
                            25,
                            "restore the last published weights",
                        )
                    pause_updates.unlink()
            for cycle in peers:
                drop = Path(root) / "lose-request"
                drop.touch()
                _wait_until(lambda: not drop.exists(), 10, "missing action request")
                drop_peers()
                before, weight = progress()
                tick = env.execute_on(0).tick().wait()[0]
                _wait_until(
                    lambda: progress()[0][0][1] > tick + 4,
                    20,
                    "new survivor trajectories during the outage",
                )
                assert progress()[1] > weight
                gate = Path(root) / f"fail-{cycle}"
                if len(peers) > 1:
                    gate.touch()
                start_peers(cycle)
                if len(peers) > 1:
                    marker = gate.with_suffix(".ready")
                    try:
                        _wait_until(marker.exists, 75, "replacement awaiting readiness")
                        _wait_until(
                            lambda: all(
                                progress()[0][r][0] > before[r][0]
                                for r in peers
                                if r != cycle
                            ),
                            60,
                            "peer training while one replacement is stalled",
                        )
                        peer_steps, _ = progress()
                        assert peer_steps[cycle][0] == before[cycle][0]
                    finally:
                        gate.unlink(missing_ok=True)
                _wait_until(
                    lambda: rejoined(before), 75, "all peers training after rejoin"
                )
                if len(peers) > 1:
                    steps, _ = progress()
                    assert steps[cycle][0] > int(marker.read_text())
                    assert all(
                        steps[r][0] == peer_steps[r][0] for r in peers if r != cycle
                    )
                assert env.membership().wait() == [
                    (r, env_count) for r in range(env_count)
                ]
            after, _ = progress()
            # Unlimited recovery must survive consecutive constructor failures
            # and a transient command failure on a healthy peer.
            fail_init.write_text("4" if len(peers) > 1 else "1")
            fail_update.touch()
            env.execute_on(*peers).disconnect().wait()
            _wait_until(
                lambda: rejoined(after), 45, "device reconnects without node loss"
            )
            assert progress()[0][0][0] == before[0][0]
            assert not fail_init.exists() and not fail_update.exists()
            assert env.membership().wait() == [(r, env_count) for r in range(env_count)]
            # Only the deliberate non-retryable call should return its error
            # to the test. The ongoing interact call keeps production failover.
            env.set_failover_mode(False)
            bad = env.execute_on(1).invalid_call()
            _wait_until(bad.done, 5, "programming error reported without replay")
            with pytest.raises(WorkerGroupFuncExecutionError):
                bad.wait()
            # One replacement has a permanent configuration error while the
            # other peers recover. The original interaction must stay live.
            invalid_config.touch()
            before, _ = progress()
            env.execute_on(*peers).disconnect().wait()
            _wait_until(
                lambda: (
                    len(env.worker_info_list) == env_count - 1
                    and not env._snapshot_pending_recovery_ranks()
                    and not env._snapshot_active_recovery_ranks()
                    and all(progress()[0][r][0] > before[r][0] for r in peers if r != 1)
                ),
                60,
                "one isolated rank and all other devices recovered",
            )
            assert env.membership().wait() == [
                (r, env_count - 1) for r in range(env_count) if r != 1
            ]
            steps, weight = progress()
            _wait_until(
                lambda: progress()[0][0][1] > steps[0][1] + 4,
                20,
                "survivor training after permanent failure",
            )
            assert progress()[1] > weight
            drop_peers()
            actor.stop().wait()
            training.result(timeout=20)
            env.shutdown()
            if not recover_rollout:
                rollout.stop().wait()
                handles[1].wait()
            rollout.shutdown()
            actor.shutdown()
            for channel in (data, metrics, requests, replies):
                channel.close()
        finally:
            ray.shutdown()
            for proc in reversed(procs.values()):
                _stop_ray_node(*proc)


def test_multi_node_dynamic_join_node_death_and_rejoin_e2e() -> None:
    """Multi-node E2E: 2-node start, dynamic node 2 join, worker crash, node 1 SIGKILL, and rejoin."""
    orig_ray_address = os.environ.get("RAY_ADDRESS")
    orig_trace_path = os.environ.get(TRACE_PATH_ENV)
    procs: dict[str, tuple[subprocess.Popen, object]] = {}
    with tempfile.TemporaryDirectory(prefix="rmn-") as tmp_root:
        crash_dir = os.path.join(tmp_root, "crashes")
        os.makedirs(crash_dir, exist_ok=True)
        trace_path = os.path.join(tmp_root, "scheduler_trace.jsonl")
        os.environ[TRACE_PATH_ENV] = trace_path
        try:
            # 1. Start 2-node Ray cluster (head=node 0, worker=node 1).
            p0, head_addr, l0 = _start_ray_node(tmp_root, 0, num_cpus=4, num_gpus=1)
            procs["n0"] = (p0, l0)
            head_host, head_port_str = head_addr.rsplit(":", 1)
            head_port = int(head_port_str)

            def _head_ready() -> bool:
                assert p0.poll() is None, (
                    f"Ray head node exited early with code {p0.returncode}"
                )
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.settimeout(0.5)
                    return sock.connect_ex((head_host, head_port)) == 0

            _wait_until(_head_ready, timeout_s=30.0, description="Ray head GCS ready")

            p1, _, l1 = _start_ray_node(
                tmp_root, 1, head_addr=head_addr, num_cpus=4, num_gpus=1
            )
            procs["n1"] = (p1, l1)
            time.sleep(2.0)
            assert p1.poll() is None, (
                f"Ray worker node 1 exited early with code {p1.returncode}"
            )

            os.environ["RAY_ADDRESS"] = head_addr
            cluster = Cluster(num_nodes=2)
            assert cluster.num_nodes == 2
            assert cluster.num_alive_nodes == 2
            use_cuda = cluster.get_node_info(0).num_accelerators >= 4

            actor = ElasticActorWorker.create_group().launch(
                cluster=cluster,
                name="E2EMNActor",
                placement_strategy=(
                    FlexiblePlacementStrategy([[_global_gpu(cluster, 0, 0)]])
                    if use_cuda
                    else NodePlacementStrategy([0])
                ),
            )
            rollout = ElasticRolloutWorker.create_group(crash_dir=crash_dir).launch(
                cluster=cluster,
                name="E2EMNRollout",
                placement_strategy=(
                    FlexiblePlacementStrategy(
                        [[_global_gpu(cluster, 0, 1)], [_global_gpu(cluster, 1, 2)]]
                    )
                    if use_cuda
                    else NodePlacementStrategy([0, 1])
                ),
                max_restarts=-1,
                max_func_retries=-1,
            )
            channel = Channel.create(name="e2e_mn_ch", distributed=True)
            assert [(r, nr) for r, nr, _, _ in rollout.whoami().wait()] == [
                (0, 0),
                (1, 1),
            ]

            a_w = actor.sync_and_collect(
                "E2EMNRollout", [0, 1], channel, 1, use_cuda=use_cuda
            )
            r_w = rollout.rollout_step("E2EMNActor", channel, 1)
            assert a_w.wait()[0] == {0: (0, 256.0), 1: (1, 256.0)}
            r_w.wait()

            # 2. Dynamically join Node 2 mid-run and scale up onto Node 2.
            p2, _, l2 = _start_ray_node(
                tmp_root, 2, head_addr=head_addr, num_cpus=4, num_gpus=1
            )
            procs["n2"] = (p2, l2)
            _wait_until(
                lambda: cluster.num_alive_nodes == 3,
                timeout_s=30,
                description="node 2 dynamic join discovery",
            )
            assert cluster.num_nodes == 3
            assert [cluster.get_node_info(i).alive for i in range(3)] == [
                True,
                True,
                True,
            ]

            rollout.scale_up(
                FlexiblePlacementStrategy([[_global_gpu(cluster, 2, 3)]])
                if use_cuda
                else NodePlacementStrategy([2])
            )
            assert [(r, nr) for r, nr, _, _ in rollout.whoami().wait()] == [
                (0, 0),
                (1, 1),
                (2, 2),
            ]

            # 3. Cross-node 2x crash recovery on Node 2 with active P2P + distributed Channel.
            a_w = actor.sync_and_collect(
                "E2EMNRollout", [0, 1, 2], channel, 2, use_cuda=use_cuda
            )
            r_w = rollout.rollout_step(
                "E2EMNActor", channel, 2, crash_ranks=(2,), crash_budget=2
            )
            assert a_w.wait()[0] == {0: (0, 384.0), 1: (1, 384.0), 2: (2, 384.0)}
            r_w.wait()

            # 4. Hard-kill Node 1 raylet and verify degradation onto surviving nodes [0, 2].
            resilient = ElasticRolloutWorker.create_group().launch(
                cluster=cluster,
                name="E2EMNResilient",
                placement_strategy=(
                    FlexiblePlacementStrategy(
                        [
                            [_global_gpu(cluster, 0, 1)],
                            [_global_gpu(cluster, 1, 2)],
                            [_global_gpu(cluster, 2, 3)],
                        ]
                    )
                    if use_cuda
                    else NodePlacementStrategy([0, 1, 2])
                ),
                max_restarts=0,
                max_func_retries=0,
                failover=False,
            )
            rollout.set_failover_mode(False)

            _stop_ray_node(*procs.pop("n1"), hard=True)
            _wait_until(
                lambda: (
                    cluster.num_alive_nodes == 2 and not cluster.get_node_info(1).alive
                ),
                timeout_s=45,
                description="node 1 death detected by NodeManager",
            )
            assert cluster.num_nodes == 3
            assert [cluster.get_node_info(i).alive for i in range(3)] == [
                True,
                False,
                True,
            ]

            partial = resilient.whoami().wait()
            assert partial[0][:2] == (0, 0)
            assert partial[1] is None
            assert partial[2][:2] == (2, 2)
            assert [(r, nr) for r, nr, _, _ in resilient.whoami().wait()] == [
                (0, 0),
                (2, 2),
            ]

            surviving_ch = Channel.create(name="e2e_mn_surviving_ch", distributed=True)
            a_w = actor.sync_and_collect(
                "E2EMNResilient", [0, 2], surviving_ch, 3, use_cuda=use_cuda
            )
            r_w = resilient.rollout_step("E2EMNActor", surviving_ch, 3)
            assert a_w.wait()[0] == {0: (0, 512.0), 2: (2, 512.0)}
            r_w.wait()

            # 5. Rejoin Node 1 (RLINF_NODE_RANK=1) -> reclaim node_rank=1 -> scale back to 3 nodes.
            p1_rejoin, _, l1_rejoin = _start_ray_node(
                tmp_root,
                1,
                head_addr=head_addr,
                num_cpus=4,
                num_gpus=1,
                tag="r",
                port_slot=3,
            )
            procs["n1r"] = (p1_rejoin, l1_rejoin)
            _wait_until(
                lambda: cluster.num_alive_nodes == 3 and cluster.get_node_info(1).alive,
                timeout_s=30,
                description="node 1 rejoin reclaiming node_rank=1",
            )
            assert cluster.num_nodes == 3

            resilient.scale_up(
                FlexiblePlacementStrategy([[_global_gpu(cluster, 1, 2)]])
                if use_cuda
                else NodePlacementStrategy([1])
            )
            assert [(r, nr) for r, nr, _, _ in resilient.whoami().wait()] == [
                (0, 0),
                (1, 1),
                (2, 2),
            ]

            a_w = actor.sync_and_collect(
                "E2EMNResilient", [0, 1, 2], surviving_ch, 4, use_cuda=use_cuda
            )
            r_w = resilient.rollout_step("E2EMNActor", surviving_ch, 4)
            assert a_w.wait()[0] == {0: (0, 640.0), 1: (1, 640.0), 2: (2, 640.0)}
            r_w.wait()

            channel.close()
            surviving_ch.close()
            records = load_scheduler_trace(trace_path)
            events = {r["event"] for r in records}
            for required in (
                "worker_register",
                "worker_unregister",
                "coll_group_register",
                "scale_up_start",
                "scale_up_end",
                "topology_snapshot",
            ):
                assert required in events, (
                    f"Multi-node E2E trace missing '{required}'; saw {sorted(events)}"
                )
            validate_scheduler_trace(records)
        except Exception:
            for name in sorted(os.listdir(tmp_root)):
                node_log = os.path.join(tmp_root, name, "ray.log")
                if os.path.isfile(node_log):
                    print(f"=== {node_log} ===", flush=True)
                    with open(node_log, errors="replace") as f:
                        print(f.read()[-2000:], flush=True)
            raise
        finally:
            if ray.is_initialized():
                ray.shutdown()
            for key in list(procs.keys())[::-1]:
                _stop_ray_node(*procs.pop(key), hard=False)
            if orig_ray_address is None:
                os.environ.pop("RAY_ADDRESS", None)
            else:
                os.environ["RAY_ADDRESS"] = orig_ray_address
            if orig_trace_path is None:
                os.environ.pop(TRACE_PATH_ENV, None)
            else:
                os.environ[TRACE_PATH_ENV] = orig_trace_path
