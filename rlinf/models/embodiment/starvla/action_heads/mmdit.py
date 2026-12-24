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

# Adapted from StarVLA (MIT). See LICENSE.starvla in the starvla package.
# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Flow matching for the StarVLA MMDiT action head."""

import torch
import torch.nn.functional as F
from torch import nn

from .mmdit_transformer import DiT


def swish(x):
    return x * torch.sigmoid(x)


class SinusoidalPositionalEncoding(nn.Module):
    """
    Produces a sinusoidal encoding of shape (B, T, w)
    given timesteps of shape (B, T).
    """

    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, timesteps):
        timesteps = timesteps.float()  # ensure float

        B, T = timesteps.shape
        device = timesteps.device

        half_dim = self.embedding_dim // 2
        exponent = -torch.arange(half_dim, dtype=torch.float, device=device) * (
            torch.log(torch.tensor(10000.0)) / half_dim
        )
        freqs = timesteps.unsqueeze(-1) * exponent.exp()  # (B, T, half_dim)

        sin = torch.sin(freqs)
        cos = torch.cos(freqs)
        enc = torch.cat([sin, cos], dim=-1)  # (B, T, w)

        return enc


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


class ActionEncoder(nn.Module):
    """Encode a (noised) action trajectory together with its diffusion time.

    `timesteps` may be:
      - `[B]`    : one diffusion time per batch item (standard flow matching),
                   replicated across the `T` action steps,
      - `[B, T]` : one diffusion time per action step (RTC), used as-is.
    Returns `[B, T, hidden_size]`.
    """

    def __init__(self, action_dim, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.layer1 = nn.Linear(action_dim, hidden_size, bias=False)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps):
        B, T, _ = actions.shape

        if timesteps.dim() == 1:
            timesteps = timesteps.unsqueeze(1).expand(-1, T)  # [B] -> [B, T]
        elif timesteps.dim() == 2:
            if timesteps.shape != (B, T):
                raise ValueError(
                    f"Expected RTC timesteps {(B, T)}, got {tuple(timesteps.shape)}"
                )
        else:
            raise ValueError("`timesteps` must have shape [B] or [B, T].")

        a_emb = self.layer1(actions)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)  # [B, T, w]
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.layer2(x))
        x = self.layer3(x)
        return x


# Head dims for the MMDiT backbone (inner_dim = num_heads * head_dim).
DiTConfig = {
    "DiT-B": {
        "input_embedding_dim": 768,
        "attention_head_dim": 64,
        "num_attention_heads": 12,
    },
    "DiT-L": {
        "input_embedding_dim": 1536,
        "attention_head_dim": 48,
        "num_attention_heads": 32,
    },
}

# The checkpoint reserves index 0 for unknown robots. Keep this order stable.
DEFAULT_EMBODIMENT_TYPES = [
    "unitree",
    "aloha",
    "fractal",
    "franka",
    "bridge",
    "robochallenge_single",
    "robochallenge_dual",
]


def build_embodiment_map(embodiment_types) -> dict:
    """Map robot_type string -> embedding index. Index 0 is reserved for unknown."""
    return {name: i + 1 for i, name in enumerate(embodiment_types)}


class MMDiTFlowmatchingActionHead(nn.Module):
    def __init__(self, full_config):
        super().__init__()
        config = full_config.framework.action_model

        action_model_type = config.action_model_type
        action_model_cfg = DiTConfig[action_model_type]
        self.input_embedding_dim = action_model_cfg["input_embedding_dim"]
        self.model = DiT(**{**config.diffusion_model_cfg, **action_model_cfg})

        self.action_horizon = int(config.action_horizon)

        self.action_output_dim = config.action_dim  # raw robot DoF
        encoder_action_dim = config.action_dim * 2  # action + mask concatenated

        self.action_encoder = ActionEncoder(
            action_dim=encoder_action_dim,
            hidden_size=self.input_embedding_dim,
        )

        self.num_inference_timesteps = config.num_inference_timesteps
        self.hidden_size = config.hidden_size

        self.action_decoder = MLP(
            input_dim=self.model.config.output_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.action_output_dim,
        )

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(
                config.max_seq_len, self.input_embedding_dim
            )
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.num_timestep_buckets = config.num_timestep_buckets

        self.rtc = bool(config.get("rtc", False))
        self.max_delay = int(config.get("max_delay", 1))

        self.embodiment_types = list(
            config.get("embodiment_types", DEFAULT_EMBODIMENT_TYPES)
        )
        self.embodiment_map = build_embodiment_map(self.embodiment_types)
        out_dim = self.model.config.output_dim
        self.embodiment_embedding = nn.Embedding(
            len(self.embodiment_types) + 1, self.input_embedding_dim
        )
        self.embodiment_film_pre = nn.Linear(
            self.input_embedding_dim, 2 * self.input_embedding_dim
        )
        self.embodiment_film_dec = nn.Linear(self.input_embedding_dim, 2 * out_dim)
        for film in (self.embodiment_film_pre, self.embodiment_film_dec):
            nn.init.zeros_(film.weight)
            nn.init.zeros_(film.bias)

        self.config = config

    @staticmethod
    def _apply_film(x, film_out):
        """Affine FiLM modulation broadcast over the token axis.

        x: (B, L, C); film_out: (B, 2C) -> split into (scale, shift). Returns x*(1+scale)+shift.
        """
        scale, shift = film_out.chunk(2, dim=-1)
        return x * (1 + scale[:, None, :].to(x.dtype)) + shift[:, None, :].to(x.dtype)

    def _add_embodiment_embed(self, action_features, body_type_ids):
        """Pre-DiT FiLM on the action tokens (broadcast over H).

        action_features: (B, H, embed_dim); body_type_ids: (B,) long, or None.
        """
        if body_type_ids is None:
            return action_features
        emb = self.embodiment_embedding(body_type_ids)  # (B, embed_dim)
        return self._apply_film(action_features, self.embodiment_film_pre(emb))

    def _add_embodiment_embed_dec(self, model_output, body_type_ids):
        """Pre-decoder FiLM on the DiT output (broadcast over S+H).

        model_output: (B, S+H, out_dim); body_type_ids: (B,) long, or None. Modulates all
        tokens; only the trailing H action rows are kept after the decoder.
        """
        if body_type_ids is None:
            return model_output
        emb = self.embodiment_embedding(body_type_ids)  # (B, embed_dim) — SAME table
        return self._apply_film(model_output, self.embodiment_film_dec(emb))

    def _add_action_pos_embed(self, action_features, device):
        if self.config.add_pos_embed:
            pos_ids = torch.arange(
                action_features.shape[1], dtype=torch.long, device=device
            )
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs
        return action_features

    def _timestep(self, step: int) -> int:
        return int(step / self.num_inference_timesteps * self.num_timestep_buckets)

    def graph_modulations(
        self, features: torch.Tensor, rtc: bool
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Prepare the fixed denoising schedule and the clean RTC timestep."""
        shape = (len(features), self.action_horizon) if rtc else (len(features),)
        return [
            self.model.project_timestep(
                torch.full(shape, self._timestep(step), device=features.device)
            )
            for step in range(self.num_inference_timesteps + int(rtc))
        ]

    def _velocity(
        self,
        actions,
        mask,
        times,
        body,
        text,
        encoder_attention_mask,
        modulation=None,
        text_lengths=None,
    ):
        hidden = self.action_encoder(torch.cat([actions, mask], dim=-1), times)
        hidden = self._add_action_pos_embed(hidden, actions.device)
        hidden = self._add_embodiment_embed(hidden, body)
        output = self.model(
            hidden_states=hidden,
            projected_text=text,
            modulation=modulation,
            text_lengths=text_lengths,
            encoder_attention_mask=encoder_attention_mask,
            timestep=times,
        )
        output = self._add_embodiment_embed_dec(output, body)
        return self.action_decoder(output)

    def flow_loss(
        self,
        features: torch.Tensor,
        attention: torch.Tensor,
        body: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        supervision: torch.Tensor,
    ) -> torch.Tensor:
        """Train on normalized replay chunks using StarVLA's noise-to-data path.

        The embodiment mask conditions the network. Supervision independently
        excludes dimensions without an expert target and committed RTC steps.
        """
        cfg = self.config
        batch, horizon, _ = actions.shape
        noise = torch.randn_like(actions)
        beta = torch.distributions.Beta(
            cfg.get("noise_beta_alpha", 1.5), cfg.get("noise_beta_beta", 1.0)
        )
        noise_s = cfg.get("noise_s", 0.999)
        t = noise_s * (1 - beta.sample((batch,)).to(actions.device).clamp(max=noise_s))
        mask = action_mask[:, None].expand_as(actions)
        weights = supervision & mask
        if self.rtc:
            delays = torch.arange(min(self.max_delay, horizon), device=actions.device)
            delay_alpha = cfg.get("delay_alpha", 1.0)
            probs = torch.softmax(-delay_alpha * delays.float(), dim=0)
            delay = torch.multinomial(probs, batch, replacement=True)
            prefix = torch.arange(horizon, device=actions.device) < delay[:, None]
            weights = weights & ~prefix[..., None]
            t = torch.where(prefix, 1.0, t[:, None])
        noisy = torch.lerp(noise, actions, t.reshape(batch, -1, 1)) * mask
        velocity = self._velocity(
            noisy,
            mask.float(),
            (t * self.num_timestep_buckets).long(),
            body,
            self.model.project_text(features),
            attention,
        )
        error = (velocity.float() - (actions - noise)).square()
        return (error * weights).sum() / weights.sum().clamp_min(1)

    def sample(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        body: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None = None,
        prefix: torch.Tensor | None = None,
        committed: torch.Tensor | None = None,
        modulations: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        text_lengths: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """Euler-integrate free actions, holding each committed RTC step at clean time."""
        batch = features.shape[0]
        device = features.device
        actions = torch.randn(
            (batch, self.action_horizon, self.action_output_dim),
            dtype=features.dtype,
            device=device,
        )
        mask = mask.float().unsqueeze(1).expand_as(actions).contiguous()
        actions = actions * mask
        if committed is not None:
            actions = torch.where(committed[None, :, None], prefix, actions) * mask
        text = self.model.project_text(features)
        steps = self.num_inference_timesteps
        for step in range(steps):
            time = self._timestep(step)
            modulation = modulations[step] if modulations is not None else None
            if committed is None:
                times = torch.full((batch,), time, device=device)
            else:
                times = torch.where(committed, self.num_timestep_buckets, time)[
                    None
                ].expand(batch, -1)
                if modulation is not None:
                    # The prefix length changes on replay. Text uses the last action's time.
                    clean_action, clean_text = modulations[-1]
                    modulation = (
                        torch.where(committed[:, None], clean_action, modulation[0]),
                        torch.where(committed[-1], clean_text, modulation[1]),
                    )
            velocity = self._velocity(
                actions,
                mask,
                times,
                body,
                text,
                encoder_attention_mask,
                modulation,
                text_lengths,
            )
            updated = (actions + (1.0 / steps) * velocity) * mask
            actions = (
                updated
                if committed is None
                else torch.where(committed[None, :, None], actions, updated)
            )
        return actions

    def predict_action(
        self,
        vl_embs: torch.Tensor,
        *,
        action_mask: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        body_type_ids: torch.Tensor,
        action_prefix: torch.Tensor | None,
        inference_delay: int,
    ) -> torch.Tensor:
        """Predict a chunk with an optional re-anchored prefix."""
        prefix, committed = self.rtc_inputs(action_prefix, inference_delay)
        return self.sample(
            vl_embs,
            action_mask,
            body_type_ids,
            encoder_attention_mask,
            prefix,
            committed,
        )

    def rtc_inputs(
        self, prefix: torch.Tensor | None, delay: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Convert a variable-length prefix into fixed-size graph inputs."""
        if not delay:
            return None, None
        padded = F.pad(prefix.float(), (0, 0, 0, self.action_horizon - delay))
        return padded, torch.arange(self.action_horizon, device=prefix.device) < delay
