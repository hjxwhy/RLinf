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

"""Resolve the stores selected by ``data_collection.export_format``."""

from typing import Any

from rlinf.utils.logging import get_logger

#: Per-episode stores CollectEpisode writes, each into its own subdirectory.
EPISODE_FORMATS = ("pickle_episode", "lerobot_dataset")
#: Every store a collection run can write. The replay buffer is written by the
#: real-robot collector, not by CollectEpisode.
EXPORT_FORMATS = ("replay_buffer", *EPISODE_FORMATS)
#: Earlier names of the episode formats, still accepted from older configs.
_DEPRECATED_FORMATS = {"pickle": "pickle_episode", "lerobot": "lerobot_dataset"}


def resolve_export_formats(value: Any) -> tuple[str, ...]:
    """Resolve ``data_collection.export_format`` to the stores it selects.

    Args:
        value: One store name, or a list of them.

    Returns:
        The selected stores in the order given, without repeats.

    Raises:
        ValueError: If a name is unknown, or both episode formats are selected.
    """
    values = [value] if isinstance(value, str) else list(value)
    selected: list[str] = []
    for raw in values:
        name = str(raw)
        if name in _DEPRECATED_FORMATS:
            get_logger().warning(
                "export_format %r is deprecated; use %r.",
                name,
                _DEPRECATED_FORMATS[name],
            )
            name = _DEPRECATED_FORMATS[name]
        if name not in EXPORT_FORMATS:
            raise ValueError(
                f"Unsupported export_format {raw!r}; expected one or more of "
                f"{EXPORT_FORMATS}."
            )
        if name not in selected:
            selected.append(name)
    episode_formats = [name for name in selected if name in EPISODE_FORMATS]
    if len(episode_formats) > 1:
        raise ValueError(
            "export_format can select replay_buffer plus one of "
            f"{EPISODE_FORMATS}, but got {episode_formats}."
        )
    return tuple(selected)
