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


"""Stream published robot commands and their feedback to a head-side episode log."""

import asyncio
import json
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import numpy as np

from rlinf.scheduler import Channel


@dataclass
class RobotChunk:
    """A contiguous executed prefix with camera observations at both boundaries."""

    session: str
    episode: str
    index: int
    arrays: dict[str, np.ndarray]


@dataclass
class RobotOutcome:
    """One operator decision for a released episode."""

    session: str
    episode: str
    success: bool


class RobotRecorder:
    """Copy feedback on the control thread and upload in order off that thread."""

    def __init__(self, session: str, send: Callable[[RobotChunk | RobotOutcome], None]):
        self.session = session
        self._send = send
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="robot-upload"
        )
        self._pending = deque()
        self._episode = None
        self._prediction = {}
        self._steps = []
        self._index = 0

    def _submit(self, event: RobotChunk | RobotOutcome) -> None:
        while self._pending and self._pending[0].done():
            self._pending.popleft().result()
        if len(self._pending) >= 8:
            raise RuntimeError(
                "Robot replay upload stalled with eight outstanding records."
            )
        self._pending.append(self._executor.submit(self._send, event))

    def set_prediction(self, request_id: str, timing: dict[str, float]) -> None:
        """Associate the next synchronous chunk with its inference RPC."""
        self._prediction = {
            "request_id": np.asarray(request_id),
            **{k: np.asarray(v) for k, v in timing.items()},
        }

    def record(
        self,
        before: dict,
        after: dict,
        action: np.ndarray,
        targets: dict[str, np.ndarray],
        task: str,
        size: int,
        elapsed_ms: float,
    ) -> None:
        """Append a published step after reading feedback. Flush a full chunk immediately."""
        if self._episode is None:
            self._episode = uuid4().hex
            self._index = 0
        if not self._steps:
            self._start = {key: value.copy() for key, value in before["frames"].items()}
            self._task = task
            self._chunk_prediction = self._prediction
        self._steps.append(
            {
                "state": before["state"]["proprio"].copy(),
                "next_state": after["state"]["proprio"].copy(),
                "prediction": action.copy(),
                "feedback_ns": time.monotonic_ns(),
                "execution_ms": elapsed_ms,
                **{key: np.array(value, copy=True) for key, value in targets.items()},
            }
        )
        self._end = after["frames"]
        if len(self._steps) == size:
            self._flush()

    def _flush(self) -> None:
        if not self._steps:
            return
        arrays = {
            k: np.stack([step[k] for step in self._steps]) for k in self._steps[0]
        }
        arrays.update(self._chunk_prediction)
        arrays["task"] = np.asarray(self._task)
        arrays.update({f"obs.{k}": v for k, v in self._start.items()})
        arrays.update({f"next_obs.{k}": v.copy() for k, v in self._end.items()})
        self._submit(RobotChunk(self.session, self._episode, self._index, arrays))
        self._index += 1
        self._steps.clear()

    def release(self) -> str | None:
        """Seal a partial chunk before offering the episode for labeling."""
        self._flush()
        episode, self._episode = self._episode, None
        return episode

    def label(self, episode: str, success: bool) -> None:
        """Queue an operator outcome behind the episode's final chunk."""
        self._submit(RobotOutcome(self.session, episode, success))

    def close(self) -> None:
        """Drain confirmed steps on cooperative shutdown."""
        try:
            self.release()
        finally:
            self._executor.shutdown()
        for pending in self._pending:
            pending.result()


@dataclass
class _Session:
    path: Path
    episode: str | None = None
    count: int = 0

    def finish(self, success: bool | None = None) -> None:
        if self.episode is None:
            return
        path = self.path / self.episode / "outcome.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"chunks": self.count, "success": success}))
        tmp.replace(path)
        self.episode = None
        self.count = 0


class RobotReplay:
    """Own the active sessions on the head. Only finalized episodes are readable."""

    def __init__(self, root: Path, checkpoint: str):
        self.root = root
        self.checkpoint = checkpoint
        self._sessions: dict[str, _Session] = {}

    def open(self, session: str, node_rank: int) -> None:
        """Assign a fresh directory to a physical node and worker incarnation."""
        path = self.root / uuid4().hex
        path.mkdir(parents=True)
        (path / "session.json").write_text(
            json.dumps(
                {
                    "session": session,
                    "node_rank": node_rank,
                    "checkpoint": self.checkpoint,
                }
            )
        )
        self._sessions[session] = _Session(path)

    def close(self, session: str) -> None:
        """Truncate any unlabeled tail and fence delayed messages."""
        state = self._sessions.pop(session, None)
        if state is not None:
            state.finish()

    def append(self, event: RobotChunk | RobotOutcome) -> None:
        """Persist ordered chunks atomically and attach at most one terminal label."""
        state = self._sessions.get(event.session)
        if state is None:
            return
        if isinstance(event, RobotOutcome):
            if state.episode == event.episode:
                state.finish(event.success)
            return
        path = state.path / UUID(event.episode).hex
        if state.episode != event.episode:
            if path.exists() or event.index != 0:
                return
            state.finish()
            path.mkdir()
            state.episode = event.episode
        if event.index != state.count:
            if event.index > state.count:
                state.finish()
            return
        target = path / f"{event.index:06d}.npz"
        tmp = target.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez(stream, **event.arrays)
        tmp.replace(target)
        state.count += 1

    def close_all(self) -> None:
        """Finalize outstanding sessions during driver shutdown."""
        for session in list(self._sessions):
            self.close(session)

    @staticmethod
    def read(path: Path) -> Iterator[dict[str, Any]]:
        """Yield executed chunks with sparse rewards and terminal flags per step."""
        outcome = json.loads((path / "outcome.json").read_text())
        for i in range(outcome["chunks"]):
            with np.load(path / f"{i:06d}.npz", allow_pickle=False) as data:
                chunk = dict(data)
            n = len(chunk["prediction"])
            rewards = np.zeros(n, dtype=np.float32)
            terminated = np.zeros(n, dtype=bool)
            truncated = np.zeros(n, dtype=bool)
            if i == outcome["chunks"] - 1:
                success = outcome["success"]
                rewards[-1] = float(bool(success))
                terminated[-1] = success is not None
                truncated[-1] = success is None
            yield dict(
                chunk, rewards=rewards, terminated=terminated, truncated=truncated
            )


@dataclass
class SessionBoundary:
    """Admission carries the physical rank. Removal carries just the session key."""

    session: str
    node_rank: int | None = None


def _receive_episodes(channel: Channel, replay: RobotReplay) -> None:
    """Serialize admissions, data and disconnects in one head-side FIFO."""
    try:
        while (event := channel.get()) is not None:
            if isinstance(event, SessionBoundary):
                if event.node_rank is None:
                    replay.close(event.session)
                else:
                    replay.open(event.session, event.node_rank)
            else:
                replay.append(event)
    finally:
        replay.close_all()


@contextmanager
def receive_episodes(channel: Channel, replay: RobotReplay) -> Iterator[Future[None]]:
    """Drain recorded steps and labels on the head before finalizing open episodes."""
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="robot-replay") as pool:
        receiver = pool.submit(_receive_episodes, channel, replay)
        try:
            yield receiver
        finally:
            # A blocking put would queue behind the driver's own pending get.
            while not receiver.done():
                try:
                    channel.put_nowait(None)
                    break
                except asyncio.QueueFull:
                    time.sleep(0.01)
            receiver.result()
