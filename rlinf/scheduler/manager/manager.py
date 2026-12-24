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

import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeVar

import ray
from ray._private import worker

from ..cluster import Cluster, ClusterEnvVar

ManagerClsType = TypeVar("ManagerClsType")
_rpc_budget: ContextVar[Callable[[], float] | None] = ContextVar(
    "manager_rpc_budget", default=None
)


def _wait_for_rpc(refs: Any) -> Any:
    """Poll the original submission so a slow reply never resends a command."""
    remaining = _rpc_budget.get()
    if remaining is None:
        return ray.get(refs)
    while True:
        try:
            return ray.get(refs, timeout=min(remaining(), 1.0))
        except ray.exceptions.GetTimeoutError:
            continue


@contextmanager
def manager_rpc_wait(remaining: Callable[[], float]) -> Iterator[Callable]:
    """Bound nested manager calls in this recovery task without changing other callers."""
    token = _rpc_budget.set(remaining)
    try:
        yield _wait_for_rpc
    finally:
        _rpc_budget.reset(token)


class ManagerProxy:
    """Singleton proxy for the Manager class to handle remote calls."""

    @staticmethod
    def _invoke(method, args, kwargs, timeout: float | None) -> Any:
        """Check cancellation before submitting a manager call, including retries."""
        remaining = _rpc_budget.get()
        if remaining is not None and timeout is None:
            remaining()
            return _wait_for_rpc(method.remote(*args, **kwargs))
        return ray.get(method.remote(*args, **kwargs), timeout=timeout)

    def __init__(self, manager_cls: "type[Manager]", no_wait: bool):
        """Launch the Manager class as a remote actor if not already running."""
        self._manager_cls = manager_cls

        if not ray.is_initialized():
            ray.init(
                address="auto",
                namespace=Cluster.NAMESPACE,
                logging_level=Cluster.LOGGING_LEVEL,
            )

        self._manager = self._wait_for_manager_actor(no_wait=no_wait)

        # Suppress warning for blocking get inside asyncio
        if (
            hasattr(worker.global_worker, "core_worker")
            and worker.global_worker.core_worker.current_actor_is_asyncio()
        ):
            worker.blocking_get_inside_async_warned = True

        # Attach Manager methods to the Proxy instance
        sched_fun_list = [
            func
            for func in dir(manager_cls)
            if callable(getattr(manager_cls, func)) and not func.startswith("_")
        ]

        class ProxyMethod:
            def __init__(self, func_name, manager_proxy: "ManagerProxy"):
                self._func_name = func_name
                self._manager_proxy = manager_proxy

            def __call__(self, *args, **kwargs):
                timeout = kwargs.pop("_manager_call_timeout", None)

                def invoke():
                    method = getattr(self._manager_proxy._manager, self._func_name)
                    return self._manager_proxy._invoke(method, args, kwargs, timeout)

                try:
                    return invoke()
                except ray.exceptions.GetTimeoutError:
                    raise
                except Exception as e:
                    message = str(e)
                    if (
                        "Can't find actor" not in message
                        and "ActorDiedError" not in message
                    ):
                        raise

                    # Manager actor may be restarted or replaced; reconnect once.
                    self._manager_proxy._manager = (
                        self._manager_proxy._wait_for_manager_actor(no_wait=True)
                    )
                    return invoke()

        for func in sched_fun_list:
            setattr(self, func, ProxyMethod(func, self))

    def _wait_for_manager_actor(self, no_wait: bool):
        """Resolve manager actor handle by name."""
        from ..worker import Worker

        count = 0
        while True:
            try:
                return ray.get_actor(
                    name=self._manager_cls.MANAGER_NAME,
                    namespace=Cluster.NAMESPACE,
                )
            except ValueError as e:
                if _rpc_budget.get() is not None:
                    raise ConnectionError(
                        f"Manager {self._manager_cls.MANAGER_NAME} is unavailable"
                    ) from e
                if no_wait:
                    raise e
                count += 1
                time.sleep(0.001)
                if count % Cluster.TIMEOUT_WARN_TIME == 0:
                    Worker.logger.warning(
                        f"Waiting for manager named {self._manager_cls.MANAGER_NAME} to be ready for {count // 1000} seconds..."
                    )


class Manager:
    """Ray-style global manager, which is launched from the driver process and offers a proxy singleton per worker process to access the global manager."""

    MANAGER_NAME = ""
    proxy: ManagerProxy = None
    PID = None
    ENV_LIST = [
        "RAY_ADDRESS",
        "CLUSTER_NAMESPACE",
        Cluster.get_full_env_var_name(ClusterEnvVar.SCHEDULER_TRACE_PATH),
    ]

    @classmethod
    def sync_cluster_namespace(cls) -> None:
        """Keep ``Cluster.NAMESPACE`` aligned with the runtime environment."""
        namespace = os.environ.get("CLUSTER_NAMESPACE")
        if namespace:
            Cluster.NAMESPACE = namespace

    def __init__(self):
        """Initialize manager process state shared by all subclasses."""
        self.sync_cluster_namespace()

    @classmethod
    def get_proxy(cls: type[ManagerClsType], no_wait: bool = False) -> ManagerClsType:
        """Get the singleton proxy for the Manager class.

        Args:
            no_wait (bool): If True, do not wait for the manager to be ready.

        Returns:
            ManagerProxy: The singleton proxy instance for the Manager class.

        """
        cls.sync_cluster_namespace()
        if (
            cls.proxy is None or os.getpid() != cls.PID
        ):  # Reinitialize if PID has changed
            cls.PID = os.getpid()
            cls.proxy = ManagerProxy(cls, no_wait)
        return cls.proxy

    @classmethod
    def get_runtime_env_vars(cls) -> dict:
        """Get the runtime environment variables required for the manager.

        Returns:
            dict: A dictionary of environment variables.
        """
        runtime_env = {}
        for var in cls.ENV_LIST:
            if var in os.environ:
                runtime_env[var] = os.environ[var]
        runtime_env["CLUSTER_NAMESPACE"] = Cluster.NAMESPACE
        return runtime_env
