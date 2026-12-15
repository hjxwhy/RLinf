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

from rlinf.utils.logging import get_logger


class ExecutionPermit:
    """Tie one execution interval to the confirming page and fresh policy progress."""

    def __init__(self, timeout: float, probe: Callable[[], None]) -> None:
        self._lock = threading.Lock()
        self._timeout = min(timeout, 0.5)
        self._probe = probe
        self._challenge = ""
        self._confirm_by = 0.0
        self._token = ""
        self._browser_by = self._progress_by = 0.0
        self._active = False

    def _expire(self, now: float) -> None:
        if now >= min(self._browser_by, self._progress_by):
            self._token = ""
            self._active = False

    def revoke(self) -> None:
        """Invalidate both the confirmation dialog and any outstanding actions."""
        with self._lock:
            self._token = self._challenge = ""
            self._active = False

    @property
    def mode(self) -> str:
        """Report permission without exposing the browser's private token."""
        with self._lock:
            self._expire(time.monotonic())
            if self._active:
                return "active"
            return "pending" if self._token else "preview"

    def request(self, command: str, key: str) -> dict[str, str] | None:
        """Accept one confirmation per challenge, renewed only by its own page."""
        if command == "heartbeat":
            if not key or self.current() != key:
                return None
            # The HTTP handler may block on Ray. Never hold the publication lock
            # or extend authorization while waiting for a network reply.
            try:
                self._probe()
            except Exception:
                self.revoke()
                get_logger().exception("Lost the rollout channel. Revoked execution.")
                return None
        with self._lock:
            now = time.monotonic()
            self._expire(now)
            if command == "prepare" and not self._token:
                self._challenge = secrets.token_hex(24)
                self._confirm_by = now + 15
                return {"challenge": self._challenge}
            if (
                command == "confirm"
                and key
                and key == self._challenge
                and now < self._confirm_by
            ):
                self._challenge = ""
                self._token = secrets.token_hex(24)
                self._browser_by = now + self._timeout
                self._progress_by = now + self._timeout
                return {"token": self._token}
            if command == "heartbeat" and key and key == self._token:
                self._browser_by = now + self._timeout
                return {}
            return None

    def current(self) -> str:
        """Return the local generation to associate with a fresh observation."""
        with self._lock:
            self._expire(time.monotonic())
            return self._token

    def prepare_hardware(self, token: str) -> bool:
        """Allow time for local DDS discovery while the page is still connected."""
        with self._lock:
            now = time.monotonic()
            self._expire(now)
            if not token or token != self._token or self._active:
                return False
            self._progress_by = now + 8.0
            return True

    def expect_prediction(self, token: str) -> None:
        """Limit how long a fresh policy request can remain pending."""
        with self._lock:
            now = time.monotonic()
            self._expire(now)
            if token and token == self._token:
                self._progress_by = now + self._timeout

    def publish(self, token: str, write: Callable[[], None]) -> bool:
        """Serialize the final publication with revocation, bypassing stale chunks."""
        with self._lock:
            now = time.monotonic()
            self._expire(now)
            if not token or token != self._token:
                return False
            write()
            self._progress_by = now + self._timeout
            self._active = True
            return True
