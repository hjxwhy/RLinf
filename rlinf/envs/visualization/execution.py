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

"""Short-lived local permission to publish a robot's policy outputs."""

import secrets
import threading
import time
from collections.abc import Callable
from typing import NamedTuple

from rlinf.utils.logging import get_logger


class _Confirmation(NamedTuple):
    command: str
    challenge: str
    expires: float


class ExecutionPermit:
    """Tie one execution interval to the confirming page and fresh policy progress."""

    def __init__(self, timeout: float, probe: Callable[[], None]) -> None:
        self._lock = threading.Lock()
        self._timeout = min(timeout, 0.5)
        self._probe = probe
        self._connected = threading.Event()
        self._browser_by = self._progress_by = 0.0
        self._confirmation: _Confirmation | None = None
        self._clear()

    def _clear(self, *, keep_hold: bool = False) -> None:
        self._confirmation = None
        if keep_hold and self._mode == "holding":
            return
        self._token = ""
        self._mode = "preview"
        self._pose_only = False

    def _check_expiry(self) -> float:
        """Use one clock reading for expiry and renewal under the publication lock."""
        now = time.monotonic()
        if self._token and now >= min(self._browser_by, self._progress_by):
            self._clear()
        return now

    def revoke(self, token: str | None = None, *, keep_hold: bool = False) -> None:
        """Cancel pending confirmation even when a stationary hold can continue."""
        with self._lock:
            if token is None or token == self._token:
                self._clear(keep_hold=keep_hold)

    def _issue(self, now: float, *, pose: bool) -> dict[str, str]:
        self._confirmation = None
        self._connected.clear()
        self._token = secrets.token_hex(24)
        self._pose_only = pose
        self._mode = "pending"
        self._browser_by = self._progress_by = now + self._timeout
        return {"token": self._token}

    @property
    def mode(self) -> str:
        """Report permission without exposing the browser's private token."""
        with self._lock:
            self._check_expiry()
            return self._mode

    def heartbeat(self, key: str) -> dict[str, str] | None:
        """Renew only the same live permit after a successful rollout probe."""
        if not key or self.current() != key:
            return None
        # The network round trip must not block publication or revocation.
        try:
            self._probe()
        except Exception:
            self.revoke(key)
            get_logger().exception("Lost the rollout channel. Revoked execution.")
            return None
        with self._lock:
            now = self._check_expiry()
            if key != self._token:
                return None
            self._browser_by = now + self._timeout
            self._connected.set()
            return {}

    def request(self, command: str, key: str) -> dict[str, str] | None:
        """Issue a fresh permit or hand a stationary hold over to the policy."""
        with self._lock:
            now = self._check_expiry()
            if command in ("return_pose", "stop_and_return"):
                if self._mode != "active" or key != self._token or self._pose_only:
                    return None
                return self._issue(now, pose=True)

            if command in ("prepare", "prepare_pose"):
                takeover = (
                    command == "prepare"
                    and self._mode == "holding"
                    and key == self._token
                )
                if self._mode != "preview" and not takeover:
                    return None
                self._confirmation = _Confirmation(
                    "confirm_pose" if command == "prepare_pose" else "confirm",
                    secrets.token_hex(24),
                    now + 15,
                )
                return {"challenge": self._confirmation.challenge}

            pending = self._confirmation
            if (
                not pending
                or command != pending.command
                or key != pending.challenge
                or now >= pending.expires
            ):
                return None
            if self._mode == "holding":
                self._confirmation = None
                self._pose_only = False
                self._mode = "handoff"
                self._progress_by = now + self._timeout
                return {"token": self._token}
            return self._issue(now, pose=command == "confirm_pose")

    def current(self, *, for_policy: bool = False) -> str:
        """Exclude pose-only permission when associating an observation with a policy."""
        with self._lock:
            self._check_expiry()
            return "" if for_policy and self._pose_only else self._token

    def begin_hold(self, token: str) -> bool:
        """Keep only the final initialization command eligible for publication."""
        with self._lock:
            self._check_expiry()
            if token != self._token or self._mode != "active" or not self._pose_only:
                return False
            self._mode = "holding"
            return True

    def repeat_hold(self, token: str, write: Callable[[], None]) -> bool:
        """A repeated pose must never extend the deadline for policy takeover."""
        with self._lock:
            now = self._check_expiry()
            if token != self._token or self._mode not in ("holding", "handoff"):
                return False
            write()
            if self._mode == "holding":
                self._progress_by = now + self._timeout
            return True

    def wait_for_connection(self, token: str) -> bool:
        """Require a successful round trip before initiating motion from idle."""
        return bool(
            token and self._connected.wait(self._timeout) and self.current() == token
        )

    def prepare_hardware(self, token: str) -> bool:
        """Allow time for local DDS discovery while the page is still connected."""
        with self._lock:
            now = self._check_expiry()
            if token != self._token or self._mode != "pending":
                return False
            self._progress_by = now + 8.0
            return True

    def expect_prediction(self, token: str) -> None:
        """Limit how long a fresh policy request can remain pending."""
        with self._lock:
            now = self._check_expiry()
            if token and token == self._token:
                self._progress_by = now + self._timeout

    def publish(self, token: str, write: Callable[[], None]) -> bool:
        """Serialize the final publication with revocation, bypassing stale chunks."""
        with self._lock:
            now = self._check_expiry()
            if not token or token != self._token or self._mode == "holding":
                return False
            write()
            self._progress_by = now + self._timeout
            self._mode = "active"
            return True
