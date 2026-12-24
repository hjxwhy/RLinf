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


"""Fine-tune a G1 policy on an immutable LeRobot archive."""

import hydra
from omegaconf import DictConfig

from rlinf.models.embodiment.starvla.expo2_ft import ReplayTrainer
from rlinf.utils.logging import get_logger


@hydra.main(
    version_base="1.3", config_path="config", config_name="realworld_g1_expo2_ft"
)
def main(cfg: DictConfig) -> None:
    """Run a fixed number of updates without starting Ray or any robots."""
    if not cfg.data.offline:
        raise ValueError("Expected data.offline to point to labeled LeRobot replay.")
    trainer = ReplayTrainer(cfg.model, cfg)
    try:
        trainer.train(cfg.runner.max_steps, get_logger().info)
    finally:
        trainer.close()


if __name__ == "__main__":
    main()
