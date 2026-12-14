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

"""Bounded episode history and asynchronous camera previews."""

import threading
import time
from collections import deque
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np


class Telemetry:
    """Collect scalar signals and latest BGR images from one environment thread."""

    def __init__(self, history: int = 1800) -> None:
        self._frames = deque(maxlen=history)
        self._seq = 0
        self._images: dict[str, bytes] = {}
        self._lock = threading.Lock()
        self._encoder = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="PreviewJPEG"
        )
        self._pending: Future | None = None
        self._next_preview = 0.0

    def publish(
        self,
        values: Mapping[str, float],
        images: Mapping[str, np.ndarray] | None = None,
        *,
        elapsed: float = 0.0,
        executed: bool = True,
    ) -> None:
        """Record one sample. Use input.*, command.* and live.* for aligned curves.

        Preview frames have executed=False and do not advance the chart.
        Image encoding may skip stale previews but never drops scalar samples.
        """
        sample = {k: float(v) for k, v in values.items() if np.isfinite(v)}
        with self._lock:
            self._seq += 1
            self._frames.append(
                {
                    "seq": self._seq,
                    "time": float(elapsed),
                    "executed": executed,
                    "values": sample,
                }
            )
        if not images or time.monotonic() < self._next_preview:
            return
        if self._pending is not None:
            if not self._pending.done():
                return
            self._pending.result()
        self._pending = self._encoder.submit(
            self._encode, {k: v.copy() for k, v in images.items()}
        )
        self._next_preview = time.monotonic() + 0.15

    def _encode(self, images: dict[str, np.ndarray]) -> None:
        import cv2

        encoded = {}
        for name, image in images.items():
            height, width = image.shape[:2]
            if width > 640:
                image = cv2.resize(image, (640, max(1, round(height * 640 / width))))
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                encoded[name] = jpeg.tobytes()
        with self._lock:
            self._images.update(encoded)

    def since(self, after: int = 0) -> dict[str, Any]:
        """Return the retained frames after a client cursor and current camera names."""
        with self._lock:
            return {
                "frames": [f for f in self._frames if f["seq"] > after],
                "last_seq": self._seq,
                "cameras": list(self._images),
            }

    def image(self, camera: str) -> bytes | None:
        """Get the most recent JPEG, or None before the first preview."""
        with self._lock:
            return self._images.get(camera)

    def close(self) -> None:
        """Release the background encoder."""
        self._encoder.shutdown(wait=True, cancel_futures=True)
