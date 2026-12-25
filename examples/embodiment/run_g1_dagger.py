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


"""Launch elastic G1 DAgger collection with a collector or a learning actor."""

import hydra
import torch.multiprocessing as mp
from omegaconf import DictConfig

from rlinf.config import validate_embodied_cfg
from rlinf.runners.collection_runner import CollectionRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import EmbodiedComponentPlacement
from rlinf.workers.actor.collector_actor_worker import DataCollectorActorWorker
from rlinf.workers.env.async_env_worker import AsyncEnvWorker
from rlinf.workers.rollout.hf.async_huggingface_worker import (
    AsyncMultiStepRolloutWorker,
)


def validate_online(cfg: DictConfig) -> None:
    """Fail before launching a robot with an incompatible feedback protocol."""
    env = cfg.env.train
    if (
        not cfg.runner.enable_elastic_env
        or cfg.runner.only_eval
        or cfg.runner.rtc.enabled
        or not cfg.algorithm.dagger.online_lerobot.enabled
        or env.data_collection.enabled
        or env.override_cfg.observe_only
        or not env.override_cfg.dry_run
        or not env.manual_labels
        or not env.auto_reset
        or env.stop_on_done
        or env.ignore_terminations
        or env.max_episode_steps is not None
        or env.max_steps_per_rollout_epoch != cfg.actor.model.num_action_chunks
        or env.rollout_epoch != 1
    ):
        raise ValueError(
            "G1 collection requires dashboard preview, manual labels and one synchronous action chunk per elastic step."
        )
    if cfg.runner.get("enable_elastic_rollout", False) and cfg.rollout.model.get(
        "expo2_ft_follow", False
    ):
        raise ValueError(
            "Rollout recovery requires fixed weights or actor-owned updates."
        )
    if "ft" not in cfg:
        return
    if cfg.rollout.model.model_type != "starvla_qwen_mmdit":
        raise ValueError("Online EXPO²-FT requires a StarVLA Qwen MMDiT policy.")
    if cfg.rollout.model.get("expo2_ft_checkpoint") or cfg.rollout.model.get(
        "expo2_ft_follow"
    ):
        raise ValueError("Online EXPO²-FT requires actor-owned weights.")
    if (
        cfg.runner.get("enable_elastic_rollout", False)
        and cfg.weight_syncer.type == "patch"
    ):
        if cfg.weight_syncer.get("patch") is None:
            raise ValueError("Patch synchronization requires weight_syncer.patch.")
        return
    if cfg.weight_syncer.type != "bucket" or cfg.weight_syncer.bucket.load_instant:
        raise ValueError("Online rollout requires staged bucket weight updates.")


@hydra.main(version_base="1.3", config_path=None)
def main(cfg: DictConfig) -> None:
    """Launch the collection actor and inference workers for the selected robots."""
    validate_online(cfg)
    cluster = Cluster(cluster_cfg=cfg.cluster)
    validate_embodied_cfg(cfg)
    placement = EmbodiedComponentPlacement(cfg, cluster)
    if placement.get_world_size("actor") != 1:
        raise ValueError("Collection requires one actor.")
    if (
        not cfg.runner.get("enable_elastic_rollout", False)
        and placement.get_world_size("rollout") != 1
    ):
        raise ValueError(
            "Multiple rollout replicas require runner.enable_elastic_rollout."
        )
    if "ft" in cfg:
        from rlinf.workers.actor.expo2_actor_worker import Expo2ActorWorker
        from rlinf.workers.rollout.hf.expo2_rollout_worker import Expo2RolloutWorker

        rollout_cls = Expo2RolloutWorker
        actor_cls = Expo2ActorWorker
    else:
        rollout_cls = AsyncMultiStepRolloutWorker
        actor_cls = DataCollectorActorWorker
    actor = actor_cls.create_group(cfg).launch(
        cluster,
        name=cfg.actor.group_name,
        placement_strategy=placement.get_strategy("actor"),
    )
    rollout = rollout_cls.create_group(cfg, placement).launch(
        cluster,
        name=cfg.rollout.group_name,
        placement_strategy=placement.get_strategy("rollout"),
        **rollout_cls.recovery_options(cfg),
    )
    env = AsyncEnvWorker.create_group(cfg).launch(
        cluster,
        name=cfg.env.group_name,
        placement_strategy=placement.get_strategy("env"),
        **AsyncEnvWorker.recovery_options(cfg),
    )
    CollectionRunner(cfg, rollout, env, actor).run()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
