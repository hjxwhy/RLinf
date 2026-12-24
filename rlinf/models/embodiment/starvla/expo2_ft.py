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


"""EXPO²-FT on the Unitree QwenMMDiT policy and RLinf executed-action replay."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import asdict
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from rlinf.algorithms.expo2_ft import Expo2Config, Expo2FT
from rlinf.data.datasets.expo2_ft import ChunkReplay, ChunkTransition, sample_mixed

from . import unitree_wbc as wbc

if TYPE_CHECKING:
    from omegaconf import DictConfig

    from .action_heads.mmdit import MMDiTFlowmatchingActionHead
    from .starvla_qwen_mmdit import Conditioning, QwenMMDiTPolicy


def _trainable_head(head: MMDiTFlowmatchingActionHead, blocks: int) -> nn.ModuleDict:
    layers = head.model.transformer_blocks
    if not 0 <= blocks <= len(layers):
        raise ValueError(f"Expected 0 to {len(layers)} trainable blocks, got {blocks}")
    modules = nn.ModuleDict({"decoder": head.action_decoder})
    for i in range(len(layers) - blocks, len(layers)):
        modules[f"block_{i}"] = layers[i]
    return modules


def _base_fingerprint(
    head: MMDiTFlowmatchingActionHead, tuned: nn.Module, policy: QwenMMDiTPolicy
) -> str:
    """Identify all frozen checkpoint tensors and the selected normalization."""
    from safetensors import safe_open

    tuned_params = {id(param) for param in tuned.parameters()}
    replaced = {
        f"action_model.{name}"
        for name, param in head.named_parameters()
        if id(param) in tuned_params
    }
    digest = hashlib.sha256()
    # Both backends read this file, even when Qwen lives in a separate process.
    with safe_open(policy.model.model_path, framework="pt", device="cpu") as weights:
        for name in sorted(set(weights.keys()) - replaced):
            tensor = weights.get_tensor(name)
            digest.update(f"{name}{tuple(tensor.shape)}{tensor.dtype}".encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy())
    digest.update(policy.unnorm_key.encode())
    for key in ("state_offset", "state_scale", "action_offset", "action_scale"):
        digest.update(key.encode())
        digest.update(np.ascontiguousarray(getattr(policy, key), np.float32).tobytes())
    return digest.hexdigest()


class _PreActBlock(nn.Module):
    """Pre-activation ResNetV2 block with group normalization for small batches."""

    def __init__(self, inputs: int, width: int, stride: int):
        super().__init__()
        self.main = nn.Sequential(
            nn.GroupNorm(4, inputs),
            nn.ReLU(),
            nn.Conv2d(inputs, width, 3, stride, padding=1, bias=False),
            nn.GroupNorm(4, width),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
        )
        self.skip = (
            nn.Identity()
            if inputs == width
            else nn.Conv2d(inputs, width, 1, stride, bias=False)
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.main(x) + self.skip(x)


class _Encoder(nn.Module):
    """EXPO-FT visual and proprioceptive features private to one edit/critic set."""

    def __init__(self):
        super().__init__()
        layers = [nn.Conv2d(9, 64, 7, 2, padding=3, bias=False), nn.MaxPool2d(3, 2, 1)]
        inputs = 64
        for stage, count in enumerate((3, 4, 6, 3)):
            width = 64 << stage
            for _ in range(count):
                layers.append(_PreActBlock(inputs, width, 2 if inputs != width else 1))
                inputs = width
        self.image = nn.Sequential(
            *layers,
            nn.GroupNorm(4, 512),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 512),
            nn.LayerNorm(512),
            nn.Tanh(),
        )
        self.state = nn.Sequential(nn.Linear(35, 64), nn.LayerNorm(64), nn.Tanh())

    def forward(self, pixels: Tensor, states: Tensor) -> Tensor:
        return torch.cat((self.image(pixels), self.state(states)), dim=-1)


class UnitreeExpo2(Expo2FT):
    """Improve both wrists and grippers while retaining the winning base's WBC commands."""

    def __init__(
        self,
        config: Expo2Config,
        horizon: int,
        normalization: str,
        base_fingerprint: str,
    ):
        mask = np.zeros_like(wbc.build_unitree_fullbody_action_mask())
        for side in ("left", "right"):
            mask[wbc.SLICES[f"{side}_xyz_rotvec"]] = True
            mask[wbc.SLICES[f"{side}_gripper"]] = True
        slots = torch.from_numpy(np.flatnonzero(mask))
        super().__init__(config, 512 + 64, horizon, len(slots))
        self.encoders = nn.ModuleList(_Encoder() for _ in self.sets)
        self.register_buffer("slots", slots, persistent=False)
        self.normalization = normalization
        self.base_fingerprint = base_fingerprint
        self._follow: Path | None = None
        self._generation: tuple[int, int] | None = None
        self._blocks = 0

    @classmethod
    def build_modules(
        cls, policy: QwenMMDiTPolicy, config: Expo2Config, blocks: int
    ) -> nn.ModuleDict:
        """Pair the policy's tunable head with its matching improvement model."""
        head = policy.model.flow_head
        tuned = _trainable_head(head, blocks).float()
        improvement = cls(
            config,
            head.action_horizon,
            policy.unnorm_key,
            _base_fingerprint(head, tuned, policy),
        )
        return nn.ModuleDict({"head": tuned, "improvement": improvement})

    def features(self, examples: list[dict]) -> Tensor:
        """Channel-stack head and both wrists once, then encode once per set."""
        if any(len(e["image"]) != 3 for e in examples):
            raise ValueError(
                "G1 EXPO²-FT requires head, left wrist and right wrist RGB views."
            )
        views = np.stack([np.concatenate(e["image"], axis=-1) for e in examples])
        states = np.stack([e["state"][e["state_mask"]] for e in examples])
        pixels = torch.as_tensor(views, device=self.slots.device).permute(0, 3, 1, 2)
        pixels = F.interpolate(
            pixels.float(), (224, 224), mode="bilinear", align_corners=False
        )
        pixels = pixels / 127.5 - 1
        states = torch.as_tensor(states, dtype=torch.float32, device=self.slots.device)
        return torch.stack([encoder(pixels, states) for encoder in self.encoders])

    @torch.no_grad()
    def draw(self, head: MMDiTFlowmatchingActionHead, obs: Conditioning) -> Tensor:
        """Sample N full chunks per observation with a single Qwen encoding."""
        n = self.config.candidates
        with torch.autocast(obs.features.device.type, dtype=torch.bfloat16):
            actions = head.sample(
                obs.features.repeat_interleave(n, dim=0),
                obs.mask.repeat_interleave(n, dim=0),
                obs.body.repeat_interleave(n, dim=0),
                obs.attention.repeat_interleave(n, dim=0),
            )
        return actions.float().reshape(len(obs.features), n, self.horizon, -1)

    @torch.no_grad()
    def act(
        self, head: MMDiTFlowmatchingActionHead, obs: Conditioning, examples: list[dict]
    ) -> Tensor:
        """Cross-rank the same normalized samples that are decoded for execution."""
        # The policy lock spans both the reload and the entire multi-robot batch.
        if self._follow is not None:
            info = self._follow.stat()
            generation = (info.st_ino, info.st_mtime_ns)
            if generation != self._generation:
                state = torch.load(
                    self._follow, map_location="cpu", weights_only=True, mmap=True
                )
                self.restore(state, _trainable_head(head, self._blocks), self._blocks)
                self._generation = generation
        base = self.draw(head, obs)
        edits, indices = self.select(
            self.features(examples), base.index_select(-1, self.slots)
        )
        chosen = base[torch.arange(len(indices), device=indices.device), indices]
        chosen.index_copy_(-1, self.slots, edits)
        return chosen

    def restore(self, state: dict[str, Any], tuned: nn.Module, blocks: int) -> None:
        """Require identical improvement geometry and VLA action normalization."""
        if (
            state["config"] != asdict(self.config)
            or state["blocks"] != blocks
            or state["normalization"] != self.normalization
        ):
            raise ValueError(
                "EXPO²-FT checkpoint settings do not match the current policy."
            )
        if state["base_fingerprint"] != self.base_fingerprint:
            raise ValueError(
                f"Expected base weights {self.base_fingerprint}, "
                f"got checkpoint {state['base_fingerprint']}."
            )
        self.load_state_dict(state["improvement"])
        tuned.load_state_dict(state["head"])

    @classmethod
    def load(cls, policy: QwenMMDiTPolicy, path: Path, follow: bool) -> UnitreeExpo2:
        """Restore an improvement policy and its corresponding tuned base parameters."""
        info = path.stat()
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        blocks = state["blocks"]
        weights = cls.build_modules(policy, Expo2Config(**state["config"]), blocks)
        model = weights["improvement"]
        model._blocks = blocks
        model.restore(state, weights["head"], blocks)
        if follow:
            model._follow = path
            model._generation = (info.st_ino, info.st_mtime_ns)
        return model


class Expo2Learner:
    """Fine-tune an existing StarVLA policy without differentiating through sampling."""

    def __init__(
        self,
        policy: QwenMMDiTPolicy,
        config: Expo2Config,
        trainable_blocks: int,
        lr: float,
        base_lr: float,
    ):
        self.policy = policy.requires_grad_(False).eval()
        self.head = policy.model.flow_head
        self.blocks = trainable_blocks
        self.device = next(self.head.parameters()).device
        self.weights = UnitreeExpo2.build_modules(policy, config, trainable_blocks).to(
            self.device
        )
        self.tuned = self.weights["head"].requires_grad_(True)
        self.improvement = self.weights["improvement"]
        self.policy.model.expo2_ft = self.improvement
        self.critic_opt = torch.optim.Adam(
            chain(
                self.improvement.encoders.parameters(),
                *(group.critics.parameters() for group in self.improvement.sets),
            ),
            lr=lr,
        )
        self.edit_opt = torch.optim.Adam(
            (p for group in self.improvement.sets for p in group.editor.parameters()),
            lr=lr,
        )
        self.base_opt = torch.optim.AdamW(self.tuned.parameters(), lr=base_lr)
        self.step = 0

    @staticmethod
    def _optimize(optimizer: torch.optim.Optimizer, loss: Tensor) -> float:
        optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Expected a finite EXPO²-FT loss, got {loss.item()}"
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            optimizer.param_groups[0]["params"], float("inf"), error_if_nonfinite=True
        )
        optimizer.step()
        return loss.detach().item()

    def _prepare(self, batch: list[ChunkTransition]) -> tuple[list[dict], Tensor]:
        return self.policy.prepare_replay(
            [item.observation for item in batch],
            np.stack([item.actions for item in batch]),
        )

    def _update_critics(
        self, batch: list[ChunkTransition], examples: list[dict], executed: Tensor
    ) -> float:
        agent = self.improvement
        discounts = torch.tensor([item.discount for item in batch], device=self.device)
        next_features = next_base = None
        if (discounts > 0).any():
            next_examples, _ = self.policy.prepare_replay(
                [item.next_observation or item.observation for item in batch]
            )
            with torch.no_grad():
                next_base = agent.draw(
                    self.head, self.policy.model.encode(next_examples)
                )
                next_features = agent.features(next_examples)
            next_base = next_base.index_select(-1, agent.slots)
        loss = agent.critic_loss(
            agent.features(examples),
            executed,
            torch.tensor([item.reward for item in batch], device=self.device),
            discounts,
            next_features,
            next_base,
        )
        critic = self._optimize(self.critic_opt, loss)
        agent.update_targets()
        return critic / len(agent.sets)

    def update(
        self,
        batches: Iterable[list[ChunkTransition]],
        base_batch: list[ChunkTransition] | None,
    ) -> dict[str, float]:
        """Run REDQ updates and one editor and VLA update, as in EXPO-FT.

        A separate base batch restricts imitation to successes. An empty list
        defers imitation, while None reuses the final critic minibatch.
        """
        agent = self.improvement
        critic_losses = []
        for batch in batches:
            examples, actions = self._prepare(batch)
            executed = actions.index_select(-1, agent.slots)
            critic_losses.append(self._update_critics(batch, examples, executed))
        if not critic_losses:
            raise ValueError("EXPO²-FT needs at least one critic minibatch.")
        # Use the updated CNNs, stopping the editor gradient at their outputs.
        with torch.no_grad():
            features = agent.features(examples)
        loss = agent.editor_loss(features, executed)
        edit = self._optimize(self.edit_opt, loss)
        metrics = {
            "critic_loss": sum(critic_losses) / len(critic_losses),
            "editor_loss": edit / len(agent.sets),
        }
        if base_batch is None or base_batch:
            if base_batch is not None:
                examples, actions = self._prepare(base_batch)
            obs = self.policy.model.encode(examples)
            supervision = torch.zeros_like(actions, dtype=torch.bool)
            supervision.index_fill_(-1, agent.slots, True)
            self.tuned.train()
            try:
                with torch.autocast(self.device.type, dtype=torch.bfloat16):
                    loss = self.head.flow_loss(
                        obs.features,
                        obs.attention,
                        obs.body,
                        actions,
                        obs.mask,
                        supervision,
                    )
                metrics["flow_loss"] = self._optimize(self.base_opt, loss)
            finally:
                self.tuned.eval()
        self.step += 1
        return metrics

    def save(self, path: Path) -> None:
        """Atomically publish the trainable parameters and optimizer state together."""
        state = {
            "step": self.step,
            "config": asdict(self.improvement.config),
            "blocks": self.blocks,
            "normalization": self.policy.unnorm_key,
            "base_fingerprint": self.improvement.base_fingerprint,
            "improvement": self.improvement.state_dict(),
            "head": self.tuned.state_dict(),
            "optimizers": [
                opt.state_dict()
                for opt in (self.critic_opt, self.edit_opt, self.base_opt)
            ],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".partial")
        torch.save(state, temporary)
        temporary.replace(path)

    def resume(self, path: Path) -> None:
        """Continue a run against the same frozen checkpoint and replay."""
        state: dict[str, Any] = torch.load(
            path, map_location="cpu", weights_only=True, mmap=True
        )
        self.improvement.restore(state, self.tuned, self.blocks)
        for opt, saved in zip(
            (self.critic_opt, self.edit_opt, self.base_opt),
            state["optimizers"],
            strict=True,
        ):
            opt.load_state_dict(saved)
        self.step = state["step"]


def improvement_config(cfg: DictConfig) -> Expo2Config:
    """Resolve the same improvement architecture on the actor and rollout."""
    settings = dict(cfg.algorithm.improvement)
    settings["edit_scales"] = tuple(settings["edit_scales"])
    return Expo2Config(**settings)


class ReplayTrainer:
    """Own offline and live replay and the common EXPO²-FT update schedule."""

    def __init__(self, model: DictConfig, cfg: DictConfig):
        from rlinf.models import get_model

        self.cfg = cfg
        algo, runner, data = cfg.algorithm, cfg.runner, cfg.data
        if not 0 <= data.offline_ratio <= 1:
            raise ValueError(
                f"Expected offline_ratio in [0,1], got {data.offline_ratio}"
            )
        if (
            min(
                algo.batch_size,
                algo.utd_ratio,
                runner.save_interval,
                runner.max_steps,
                runner.updates_per_episode,
                data.replay_episodes,
            )
            < 1
        ):
            raise ValueError("Expected positive batch, replay and update limits.")
        self.checkpoint = Path(runner.checkpoint)
        if self.checkpoint.exists() and not runner.resume:
            raise FileExistsError(
                f"{self.checkpoint} exists. Resume or choose a new checkpoint."
            )
        self.offline = ChunkReplay(model.num_action_chunks, algo.gamma)
        self.online = ChunkReplay(model.num_action_chunks, algo.gamma)
        if data.offline and not self.offline.refresh(Path(data.offline)):
            raise ValueError(f"No labeled full chunks in {data.offline}")
        torch.manual_seed(runner.seed)
        policy = get_model(model)
        try:
            self.learner = Expo2Learner(
                policy,
                improvement_config(cfg),
                algo.trainable_blocks,
                algo.lr,
                algo.base_lr,
            )
            if runner.resume:
                self.learner.resume(self.checkpoint)
        except BaseException:
            policy.model.close()
            raise

    def train(self, updates: int, log: Callable[[str], None]) -> int:
        """Apply a bounded update budget and return the resulting policy version."""
        algo, runner, data = self.cfg.algorithm, self.cfg.runner, self.cfg.data
        learner = self.learner
        budget = min(learner.step + updates, runner.max_steps)
        while learner.step < budget:
            torch.manual_seed(runner.seed + learner.step)
            np.random.seed(runner.seed + learner.step)
            args = self.offline, self.online, data.offline_ratio, algo.batch_size
            batches = (sample_mixed(*args) for _ in range(algo.utd_ratio))
            base_batch = (
                sample_mixed(*args, success_only=True)
                if algo.actor_success_only
                else None
            )
            metrics = learner.update(batches, base_batch)
            log(f"EXPO²-FT step={learner.step} online={len(self.online)} {metrics}")
            if (
                learner.step % runner.save_interval == 0
                or learner.step == runner.max_steps
            ):
                learner.save(self.checkpoint)
        return learner.step

    def close(self) -> None:
        """Flush a partial checkpoint interval and close the policy."""
        try:
            step = self.learner.step
            if (
                step % self.cfg.runner.save_interval
                and step < self.cfg.runner.max_steps
            ):
                self.learner.save(self.checkpoint)
        finally:
            self.learner.policy.model.close()
