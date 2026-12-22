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

"""G1 wrist takeover and standalone Vuer controller bridge for the PICO host."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

_ENDPOINT = f"ipc://@rlinf-g1-pico-{os.getuid()}"
_HANDS = ("left", "right")


class PicoTakeover:
    """Apply independent controller displacements in the G1 wrist target frame."""

    def __init__(self) -> None:
        import zmq

        self._socket = zmq.Context.instance().socket(zmq.SUB)
        self._socket.setsockopt(zmq.CONFLATE, 1)
        self._socket.subscribe(b"")
        self._socket.connect(_ENDPOINT)
        self.reset()

    def reset(self) -> None:
        """Require both grips released after each execution permission change."""
        self._frame = None
        self._session = None
        self._anchors = {}
        self._released = {}

    @property
    def active(self) -> bool:
        """Whether either hand still owns its wrist and gripper."""
        return bool(self._anchors)

    def close(self) -> None:
        """Disconnect the local subscriber."""
        self._socket.close(linger=0)

    @staticmethod
    def _parse_hand(side: str, raw: Any) -> tuple[np.ndarray, float, float]:
        pose, grip, trigger = raw
        pose = np.asarray(pose, dtype=float)
        if (
            pose.shape != (4, 4)
            or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
            or np.linalg.det(pose[:3, :3]) < 0
            or not 0 <= grip <= 1
            or not 0 <= trigger <= 1
        ):
            raise ValueError(f"Invalid PICO pose or button reading for {side}.")
        return pose, grip, trigger

    @classmethod
    def _parse(cls, frame: dict[str, Any]) -> dict[str, Any]:
        """Validate a received frame once instead of on every control tick."""
        parsed = {"session": frame["session"], "time": frame["time"]}
        for side in _HANDS:
            parsed[side] = cls._parse_hand(side, frame[side])
        return parsed

    def apply(
        self, targets: dict[str, np.ndarray], measured: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        """Keep a released hand stationary until both hands return to the policy."""
        from scipy.spatial.transform import Rotation

        if self._socket.poll(0):
            self._frame = self._parse(self._socket.recv_json())
        frame = self._frame
        if frame is None or not 0 <= time.monotonic() - frame["time"] <= 0.25:
            raise TimeoutError("Expected a PICO controller event within 250 ms.")
        if self._session is not None and frame["session"] != self._session:
            raise RuntimeError("PICO connection changed during execution.")

        mask = np.zeros(2, dtype=bool)
        was_active = self.active
        for i, side in enumerate(_HANDS):
            pose, grip, trigger = frame[side]
            if self._session is None and grip > 0.5:
                raise RuntimeError("Release both PICO grips before enabling execution.")

            active = side in self._anchors
            mask[i] = grip > (0.5 if active else 0.8)
            if not active and not mask[i]:
                if side in self._released:
                    targets.update(self._released[side])
                continue
            wrist = measured[6 * i : 6 * i + 6].copy()
            opening = measured[12 + i]
            if mask[i]:
                # Anchor to measured FK, never to a prediction or the other hand.
                if not active:
                    self._released.pop(side, None)
                    self._anchors[side] = (
                        pose,
                        trigger,
                        wrist.copy(),
                        opening,
                        Rotation.from_euler("xyz", wrist[3:]),
                    )
                origin, start_trigger, start, start_opening, start_rotation = (
                    self._anchors[side]
                )
                delta = Rotation.from_matrix(pose[:3, :3] @ origin[:3, :3].T)
                position = start[:3] + pose[:3, 3] - origin[:3, 3]
                orientation = delta * start_rotation
                # Reject tracking jumps relative to feedback, including after inference.
                error = orientation * Rotation.from_euler("xyz", wrist[3:]).inv()
                if (
                    np.linalg.norm(position - wrist[:3]) > 0.08
                    or error.magnitude() > np.pi / 6
                ):
                    raise ValueError(
                        f"PICO {side} target exceeds 8 cm or 30 degrees from feedback."
                    )
                wrist[:3] = position
                wrist[3:] = orientation.as_euler("xyz")
                desired = start_opening - 4.2 * (trigger - start_trigger)
                opening += np.clip(desired - opening, -0.25, 0.25)
            else:
                del self._anchors[side]
            command = {
                f"action.{side}_ee_rpy": wrist,
                f"action.{side}_gripper": np.array(
                    [np.clip(opening, 0, 4.2)], np.float32
                ),
            }
            targets.update(command)
            if not mask[i]:
                self._released[side] = command
        self._session = frame["session"]
        if not self.active:
            self._released.clear()
        return mask, was_active and not self.active


def _serve() -> None:
    """Run directly with the robot PC's TeleVuer Python and TLS certificates."""
    import televuer
    import zmq
    from televuer.tv_wrapper import T_OPENXR_ROBOT, T_ROBOT_OPENXR
    from vuer import Vuer
    from vuer.schemas import MotionControllers

    pico_ip = os.environ["RLINF_PICO_IP"]
    root = Path(televuer.__file__).resolve().parents[2]

    class ControllerServer(Vuer):
        async def downlink(self, request: Any, ws: Any) -> None:
            if request.remote == pico_ip and not self.ws:
                await super().downlink(request, ws)

    with TemporaryDirectory() as empty, zmq.Context.instance().socket(zmq.PUB) as pub:
        pub.bind(_ENDPOINT)
        app = ControllerServer(
            host="0.0.0.0",
            cert=str(root / "cert.pem"),
            key=str(root / "key.pem"),
            static_root=empty,
            queries={"grid": False},
            queue_len=3,
        )

        @app.spawn(start=False)
        async def controllers(session: Any) -> None:
            session.upsert(
                MotionControllers(
                    stream=True, key="motionControllers", left=True, right=True
                ),
                to="bgChildren",
            )
            while session.CURRENT_WS_ID in app.ws:
                await asyncio.sleep(1)

        @app.add_handler("CONTROLLER_MOVE")
        async def publish(event: Any, session: Any) -> None:
            # Timestamp actual input events so polling cannot hide tracking loss.
            frame = {"session": str(session.CURRENT_WS_ID), "time": time.monotonic()}
            for side in _HANDS:
                # Vuer can send partial poses while entering or leaving VR.
                raw = np.asarray(event.value.get(side))
                if raw.size != 16:
                    return
                raw = raw.reshape(4, 4, order="F")
                pose = T_ROBOT_OPENXR @ raw @ T_OPENXR_ROBOT
                state = event.value[side + "State"]
                frame[side] = (
                    pose.tolist(),
                    state["squeezeValue"],
                    state["triggerValue"],
                )
            pub.send_json(frame)

        app.run()


if __name__ == "__main__":
    _serve()
