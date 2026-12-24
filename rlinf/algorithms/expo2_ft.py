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


"""EXPO² improvement for pretrained chunk policies (arXiv:2612.09497, §4).

Inputs are per-set features and normalized action chunks. The base policy only
receives supervised gradients. Cross-critic selection is exclusive to acting.
"""

import copy
import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Expo2Config:
    """One scale per independent edit/critic set. All sets share N base draws."""

    edit_scales: tuple[float, ...] = (0.05, 0.05, 0.05)
    candidates: int = 8
    critics: int = 10
    subset: int = 2
    hidden_dim: int = 256
    tau: float = 0.005

    def __post_init__(self) -> None:
        if not self.edit_scales or any(
            not math.isfinite(beta) or beta <= 0 for beta in self.edit_scales
        ):
            raise ValueError(
                f"Expected positive finite edit scales, got {self.edit_scales}"
            )
        if (
            not 1 <= self.subset <= self.critics
            or self.candidates < 1
            or self.hidden_dim < 1
        ):
            raise ValueError(
                f"Invalid REDQ subset, candidate count or hidden width in {self}"
            )
        if not 0 < self.tau <= 1:
            raise ValueError(f"Expected target rate in (0, 1], got {self.tau}")


def _mlp(inputs: int, width: int, outputs: int) -> nn.Sequential:
    layers = []
    for _ in range(3):
        layers.extend((nn.Linear(inputs, width), nn.LayerNorm(width), nn.SiLU()))
        inputs = width
    return nn.Sequential(*layers, nn.Linear(width, outputs))


class _EditSet(nn.Module):
    def __init__(self, features: int, size: int, width: int, count: int, beta: float):
        super().__init__()
        self.beta = beta
        self.editor = _mlp(features + 2 * size, width, size)
        self.critics = nn.ModuleList(
            _mlp(features + size, width, 1) for _ in range(count)
        )
        self.targets = copy.deepcopy(self.critics).requires_grad_(False)

    def edit(self, obs: Tensor, actions: Tensor) -> Tensor:
        # One-step noise-conditioned flow. Each residual is bounded in model space.
        inputs = torch.cat((obs, actions, torch.randn_like(actions)), dim=-1)
        return actions + self.beta * self.editor(inputs).tanh()

    def score(
        self, obs: Tensor, actions: Tensor, target_subset: int | None = None
    ) -> Tensor:
        # Eq. 10 uses online critics. Only the TD backup samples target critics.
        critics = self.critics
        if target_subset is not None:
            indices = torch.randperm(len(self.targets), device="cpu")[:target_subset]
            critics = [self.targets[i] for i in indices.tolist()]
        inputs = torch.cat((obs, actions), dim=-1)
        return torch.cat([critic(inputs) for critic in critics], dim=-1).amin(-1)


class Expo2FT(nn.Module):
    """Train independent improvement sets and rank their nominees for execution.

    Features are [K,B,F], replay actions [B,H,D], and shared samples [B,N,H,D].
    Only the current-state TD loss trains the corresponding feature encoder.
    """

    def __init__(
        self, config: Expo2Config, feature_dim: int, horizon: int, action_dim: int
    ):
        super().__init__()
        self.config = config
        self.horizon = horizon
        self.action_dim = action_dim
        self.sets = nn.ModuleList(
            _EditSet(
                feature_dim,
                horizon * action_dim,
                config.hidden_dim,
                config.critics,
                beta,
            )
            for beta in config.edit_scales
        )

    def _candidates(self, features: Tensor, base: Tensor) -> tuple[Tensor, Tensor]:
        if features.ndim != 3 or features.shape[0] != len(self.sets):
            raise ValueError(
                f"Expected [K,B,F] features for {len(self.sets)} sets, got {features.shape}"
            )
        expected = (
            features.size(1),
            self.config.candidates,
            self.horizon,
            self.action_dim,
        )
        if base.shape != expected:
            raise ValueError(
                f"Expected shared base samples {expected}, got {tuple(base.shape)}"
            )
        return features.unsqueeze(2).expand(-1, -1, base.size(1), -1), base.flatten(2)

    @torch.no_grad()
    def select(self, features: Tensor, base: Tensor) -> tuple[Tensor, Tensor]:
        """Return the winning chunk and its base draw index, preserving unedited slots."""
        obs, actions = self._candidates(features, base)
        rows = torch.arange(len(base), device=base.device)
        nominees, sources = [], []
        # Nominate within each set over the union of N original and N edited draws.
        for group, view in zip(self.sets, obs, strict=True):
            candidates = torch.cat((actions, group.edit(view, actions)), dim=1)
            best = group.score(view.repeat(1, 2, 1), candidates).argmax(dim=1)
            nominees.append(candidates[rows, best])
            sources.append(best % actions.size(1))

        # Each ensemble votes on every nominee. Pick the largest worst vote.
        nominees = torch.stack(nominees, dim=1)
        votes = features.unsqueeze(2).expand(-1, -1, len(self.sets), -1)
        scores = torch.stack(
            [
                group.score(view, nominees)
                for group, view in zip(self.sets, votes, strict=True)
            ]
        )
        winner = scores.amin(dim=0).argmax(dim=1)
        selected = nominees[rows, winner].reshape(-1, self.horizon, self.action_dim)
        return selected, torch.stack(sources, dim=1)[rows, winner]

    @torch.no_grad()
    def bootstrap(self, next_features: Tensor, next_base: Tensor) -> Tensor:
        """Compute K local max-min backups [K,B] with independent REDQ subsets."""
        obs, actions = self._candidates(next_features, next_base)
        values = []
        for group, view in zip(self.sets, obs, strict=True):
            candidates = torch.cat((actions, group.edit(view, actions)), dim=1)
            scores = group.score(view.repeat(1, 2, 1), candidates, self.config.subset)
            values.append(scores.amax(dim=1))
        return torch.stack(values)

    def critic_loss(
        self,
        features: Tensor,
        executed: Tensor,
        returns: Tensor,
        discounts: Tensor,
        next_features: Tensor | None = None,
        next_base: Tensor | None = None,
    ) -> Tensor:
        """Fit all M critics of set k to its own discounted H-step target.

        Bootstrap is skipped when every transition is terminal, and terminal
        rows never contribute critic values to their target.
        """
        if returns.shape != (len(executed),) or discounts.shape != returns.shape:
            raise ValueError(
                f"Expected [B] returns and discounts, got {returns.shape}, {discounts.shape}"
            )
        if next_base is None:
            targets = returns[None].expand(len(self.sets), -1)
        else:
            next_values = self.bootstrap(next_features, next_base)
            targets = torch.where(
                (discounts > 0)[None],
                returns + discounts * next_values,
                returns,
            )
        losses = []
        for group, view, target in zip(self.sets, features, targets, strict=True):
            inputs = torch.cat((view, executed.detach().flatten(1)), dim=-1)
            values = torch.cat([critic(inputs) for critic in group.critics], dim=1)
            losses.append(F.mse_loss(values, target[:, None].expand_as(values)))
        return torch.stack(losses).sum()

    def editor_loss(self, features: Tensor, executed: Tensor) -> Tensor:
        """Maximize each editor's own mean online Q on replay actions (Eq. 9)."""
        actions = executed.detach().flatten(1)
        losses = []
        for group, obs in zip(self.sets, features.detach(), strict=True):
            inputs = torch.cat((obs, group.edit(obs, actions)), dim=-1)
            # Differentiate Q with respect to the edited action alone.
            values = [
                torch.func.functional_call(critic, critic.state_dict(), (inputs,))
                for critic in group.critics
            ]
            losses.append(-torch.stack(values).mean())
        return torch.stack(losses).sum()

    @torch.no_grad()
    def update_targets(self) -> None:
        """Polyak-average each target after its critic update."""
        for group in self.sets:
            for target, online in zip(
                group.targets.parameters(), group.critics.parameters(), strict=True
            ):
                target.lerp_(online, self.config.tau)
