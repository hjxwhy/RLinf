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
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Action-first double-stream transformer from StarVLA DiT_modules/mmdit.py."""

from typing import Any, Optional

import torch
import torch.nn.functional as F
from diffusers import ConfigMixin, ModelMixin
from diffusers.configuration_utils import register_to_config
from diffusers.models.attention import Attention, FeedForward
from diffusers.models.attention_dispatch import (
    AttentionBackendName,
    dispatch_attention_fn,
)
from diffusers.models.embeddings import (
    TimestepEmbedding,
    Timesteps,
    get_1d_rotary_pos_embed,
)
from diffusers.models.normalization import RMSNorm
from torch import nn


class TimestepEncoder(nn.Module):
    def __init__(self, embedding_dim, compute_dtype=torch.float32):
        super().__init__()
        self.time_proj = Timesteps(
            num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1
        )
        self.timestep_embedder = TimestepEmbedding(
            in_channels=256, time_embed_dim=embedding_dim
        )

    def forward(self, timesteps):
        """Embed timesteps.

        Supports both the standard flow-matching schedule (a single scalar per
        batch item, shape ``[B]``) and the RTC schedule where every action step
        carries its own diffusion time (shape ``[B, H]``). For the 2D case the
        ``H`` axis is flattened, embedded, then restored so the output is
        ``[B, H, D]``; the 1D case returns ``[B, D]`` unchanged.
        """
        dtype = next(self.parameters()).dtype
        if timesteps.dim() == 2:
            b, h = timesteps.shape
            flat = timesteps.reshape(b * h)
            timesteps_proj = self.time_proj(flat).to(dtype)
            timesteps_emb = self.timestep_embedder(timesteps_proj)  # (B*H, D)
            return timesteps_emb.reshape(b, h, -1)  # (B, H, D)
        timesteps_proj = self.time_proj(timesteps).to(dtype)
        timesteps_emb = self.timestep_embedder(timesteps_proj)  # (N, D)
        return timesteps_emb


class QwenActionTextRotaryEmbed(nn.Module):
    """Produce 1D RoPE freqs for the joint (text + action) attention stream.

    Positions are assigned on a single continuous axis with **action first**:
    action tokens occupy ``0 .. S_act-1`` and text tokens continue at
    ``S_act .. S_act+S_txt-1``.

    Action-first is deliberate: the action block length ``S_act`` is fixed (the
    action horizon), while the text length ``S_txt`` varies between training
    (context + assistant turn + right-padding) and inference (context only).
    Anchoring action at ``0`` makes the action stream's rotary positions
    identical train/inference, removing the position shift. The assistant turn
    and padding sit at the tail of the text block and are masked out of the
    keys, so the masked positions they consume are never attended to.

    The returned (cos, sin) real tensors each have shape ``[S, head_dim]`` and
    are consumed by :func:`apply_rotary_emb_qwen` with ``use_real=True`` — the
    real-valued formulation is used (instead of the mathematically equivalent
    complex ``view_as_complex``/``view_as_real`` path) because complex tensors
    have no ONNX/TensorRT representation.
    """

    def __init__(self, head_dim: int, theta: int = 10000):
        super().__init__()
        if head_dim % 2:
            raise ValueError(f"Expected even RoPE head dimension, got {head_dim}.")
        self.head_dim = head_dim
        self.theta = theta

    def forward(self, seq_txt: int, seq_action: int, device: torch.device):
        total = seq_txt + seq_action
        pos = torch.arange(total, device=device, dtype=torch.float32)
        freqs_cos, freqs_sin = get_1d_rotary_pos_embed(
            self.head_dim, pos, theta=self.theta, use_real=True
        )  # [total, D] real
        action_freqs = (
            freqs_cos[:seq_action],
            freqs_sin[:seq_action],
        )  # action first: positions 0 .. S_act-1
        txt_freqs = (
            freqs_cos[seq_action:],
            freqs_sin[seq_action:],
        )  # text continues: S_act .. S_act+S_txt-1
        return action_freqs, txt_freqs


def apply_rotary_emb_qwen(
    x: torch.Tensor, freqs_cis: tuple[torch.Tensor, torch.Tensor]
) -> torch.Tensor:
    """Rotate adjacent features in the [batch, sequence, heads, channels] layout."""
    cos, sin = freqs_cis
    real, imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
    rotated = torch.stack([-imag, real], dim=-1).reshape_as(x)
    return (
        x.float() * cos[None, :, None, :] + rotated.float() * sin[None, :, None, :]
    ).to(x.dtype)


class QwenDoubleStreamAttnProcessor2_0:
    """
    Attention processor for Qwen double-stream architecture, matching DoubleStreamLayerMegatron logic. This processor
    implements joint attention computation where text and image streams are processed together.
    """

    _attention_backend = None
    _parallel_config = None

    def __init__(self):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(
                "QwenDoubleStreamAttnProcessor2_0 requires PyTorch 2.0, to use it, please upgrade PyTorch to 2.0."
            )

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.FloatTensor,  # Image stream
        encoder_hidden_states: torch.FloatTensor = None,  # Text stream
        encoder_hidden_states_mask: torch.FloatTensor = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
        text_lengths: tuple[int, ...] | None = None,
        update_text: bool = True,
    ) -> torch.FloatTensor:
        if encoder_hidden_states is None:
            raise ValueError(
                "QwenDoubleStreamAttnProcessor2_0 requires encoder_hidden_states (text stream)"
            )

        seq_action = hidden_states.shape[1]

        action_query = attn.to_q(hidden_states)
        action_key = attn.to_k(hidden_states)
        action_value = attn.to_v(hidden_states)

        txt_query = attn.add_q_proj(encoder_hidden_states)
        txt_key = attn.add_k_proj(encoder_hidden_states)
        txt_value = attn.add_v_proj(encoder_hidden_states)

        action_query = action_query.unflatten(-1, (attn.heads, -1))
        action_key = action_key.unflatten(-1, (attn.heads, -1))
        action_value = action_value.unflatten(-1, (attn.heads, -1))

        txt_query = txt_query.unflatten(-1, (attn.heads, -1))
        txt_key = txt_key.unflatten(-1, (attn.heads, -1))
        txt_value = txt_value.unflatten(-1, (attn.heads, -1))

        if attn.norm_q is not None:
            action_query = attn.norm_q(action_query)
        if attn.norm_k is not None:
            action_key = attn.norm_k(action_key)
        if attn.norm_added_q is not None:
            txt_query = attn.norm_added_q(txt_query)
        if attn.norm_added_k is not None:
            txt_key = attn.norm_added_k(txt_key)

        if image_rotary_emb is not None:
            action_freqs, txt_freqs = image_rotary_emb
            action_query = apply_rotary_emb_qwen(action_query, action_freqs)
            action_key = apply_rotary_emb_qwen(action_key, action_freqs)
            txt_query = apply_rotary_emb_qwen(txt_query, txt_freqs)
            txt_key = apply_rotary_emb_qwen(txt_key, txt_freqs)

        # FlashAttention packs a contiguous prefix. Action tokens must precede right-padded text.
        joint_query = torch.cat([action_query, txt_query], dim=1)
        joint_key = torch.cat([action_key, txt_key], dim=1)
        joint_value = torch.cat([action_value, txt_value], dim=1)

        orig_dtype = joint_query.dtype
        flash_backends = (AttentionBackendName.FLASH, AttentionBackendName.FLASH_VARLEN)
        default_backend = (
            AttentionBackendName.FLASH
            if attention_mask is None
            else AttentionBackendName.FLASH_VARLEN
        )
        if joint_query.device.type != "cuda":
            default_backend = AttentionBackendName.NATIVE
        backend = self._attention_backend or default_backend

        if backend in flash_backends:
            q = joint_query.to(torch.bfloat16)
            k = joint_key.to(torch.bfloat16)
            v = joint_value.to(torch.bfloat16)
        else:
            q, k, v = joint_query, joint_key, joint_value

        if text_lengths is not None:
            # Diffusers reads variable lengths back to the host, which breaks
            # CUDA graph capture. Slice the same valid KV prefixes at capture.
            joint_hidden_states = torch.cat(
                [
                    dispatch_attention_fn(
                        q[i : i + 1],
                        k[i : i + 1, : seq_action + length],
                        v[i : i + 1, : seq_action + length],
                        dropout_p=0.0,
                        is_causal=False,
                        backend=backend,
                    )
                    for i, length in enumerate(text_lengths)
                ]
            )
        elif attention_mask is None:
            joint_hidden_states = dispatch_attention_fn(
                q,
                k,
                v,
                dropout_p=0.0,
                is_causal=False,
                backend=backend,
            )
        else:
            joint_hidden_states = dispatch_attention_fn(
                q,
                k,
                v,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
                backend=backend,
            )

        joint_hidden_states = joint_hidden_states.to(orig_dtype)

        joint_hidden_states = joint_hidden_states.reshape(
            *joint_hidden_states.shape[:2], -1
        )
        joint_hidden_states = joint_hidden_states.to(joint_query.dtype)

        action_attn_output = joint_hidden_states[:, :seq_action, :]
        txt_attn_output = joint_hidden_states[:, seq_action:, :]

        action_attn_output = attn.to_out[0](action_attn_output.contiguous())
        if len(attn.to_out) > 1:
            action_attn_output = attn.to_out[1](action_attn_output)  # dropout

        if update_text:
            txt_attn_output = attn.to_add_out(txt_attn_output.contiguous())

        return action_attn_output, txt_attn_output


class QwenImageTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        qk_norm: str = "rms_norm",
        eps: float = 1e-6,
        zero_cond_t: bool = False,
    ):
        super().__init__()

        self.dim = dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim

        self.action_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                dim, 6 * dim, bias=True
            ),  # For scale, shift, gate for norm1 and norm2
        )
        self.action_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = Attention(
            query_dim=dim,
            cross_attention_dim=None,  # Enable cross attention for joint computation
            added_kv_proj_dim=dim,  # Enable added KV projections for text stream
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            out_dim=dim,
            context_pre_only=False,
            bias=True,
            processor=QwenDoubleStreamAttnProcessor2_0(),
            qk_norm=qk_norm,
            eps=eps,
        )
        self.action_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.action_mlp = FeedForward(
            dim=dim, dim_out=dim, activation_fn="gelu-approximate"
        )

        self.txt_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                dim, 6 * dim, bias=True
            ),  # For scale, shift, gate for norm1 and norm2
        )
        self.txt_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.txt_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.txt_mlp = FeedForward(
            dim=dim, dim_out=dim, activation_fn="gelu-approximate"
        )

        self.zero_cond_t = zero_cond_t

    def _modulate(self, x, mod_params):
        """Apply AdaLN modulation to ``x`` (shape ``[B, L, dim]``).

        ``mod_params`` is the concatenation of ``shift, scale, gate``:
          - ``[B, 3*dim]``        -> shared across the whole sequence (broadcast over L)
          - ``[B, L, 3*dim]``     -> RTC per-step modulation, one set per position
        """
        shift, scale, gate = mod_params.chunk(3, dim=-1)
        if shift.dim() == 2:  # [B, dim] -> broadcast over sequence
            shift = shift.unsqueeze(1)
            scale = scale.unsqueeze(1)
            gate = gate.unsqueeze(1)
        return x * (1 + scale) + shift, gate

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        action_mod_params: torch.Tensor,
        txt_mod_params: torch.Tensor,
        update_text: bool = True,
        encoder_hidden_states_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        joint_attention_kwargs: Optional[dict[str, Any]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        action_mod1, action_mod2 = action_mod_params.chunk(
            2, dim=-1
        )  # Each [B, (H,) 3*dim]
        txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)  # Each [B, 3*dim]

        action_normed = self.action_norm1(hidden_states)
        action_modulated, action_gate1 = self._modulate(action_normed, action_mod1)

        txt_normed = self.txt_norm1(encoder_hidden_states)
        txt_modulated, txt_gate1 = self._modulate(txt_normed, txt_mod1)

        joint_attention_kwargs = joint_attention_kwargs or {}
        attn_output = self.attn(
            hidden_states=action_modulated,  # Image stream (will be processed as "sample")
            update_text=update_text,
            encoder_hidden_states=txt_modulated,  # Text stream (will be processed as "context")
            encoder_hidden_states_mask=encoder_hidden_states_mask,
            attention_mask=attention_mask,
            image_rotary_emb=image_rotary_emb,
            **joint_attention_kwargs,
        )

        action_attn_output, txt_attn_output = attn_output

        hidden_states = hidden_states + action_gate1 * action_attn_output

        action_normed2 = self.action_norm2(hidden_states)
        action_modulated2, action_gate2 = self._modulate(action_normed2, action_mod2)
        action_mlp_output = self.action_mlp(action_modulated2)
        hidden_states = hidden_states + action_gate2 * action_mlp_output

        # Only the next block consumes the updated text stream.
        if update_text:
            encoder_hidden_states = encoder_hidden_states + txt_gate1 * txt_attn_output
            txt_normed2 = self.txt_norm2(encoder_hidden_states)
            txt_modulated2, txt_gate2 = self._modulate(txt_normed2, txt_mod2)
            txt_mlp_output = self.txt_mlp(txt_modulated2)
            encoder_hidden_states = encoder_hidden_states + txt_gate2 * txt_mlp_output

        if encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)

        return encoder_hidden_states, hidden_states


class DiT(ModelMixin, ConfigMixin):
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        num_attention_heads: int = 8,
        attention_head_dim: int = 64,
        output_dim: int = 26,
        num_layers: int = 12,
        dropout: float = 0.1,
        attention_bias: bool = True,
        activation_fn: str = "gelu-approximate",
        num_embeds_ada_norm: Optional[int] = 1000,
        upcast_attention: bool = False,
        norm_type: str = "ada_norm",
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-5,
        max_num_positional_embeddings: int = 512,
        compute_dtype=torch.float32,
        final_dropout: bool = True,
        positional_embeddings: Optional[str] = "sinusoidal",
        interleave_self_attention=False,
        cross_attention_dim: Optional[int] = None,
        use_vlm_intermediate_layers: bool = False,
        num_vlm_intermediate_layers: int = 3,
        **kwargs,
    ):
        super().__init__()
        self.attention_head_dim = attention_head_dim
        self.inner_dim = (
            self.config.num_attention_heads * self.config.attention_head_dim
        )
        self.gradient_checkpointing = False

        txt_in_dim = (
            cross_attention_dim if cross_attention_dim is not None else self.inner_dim
        )
        self.txt_norm = RMSNorm(txt_in_dim, eps=1e-6)
        self.txt_in = nn.Linear(txt_in_dim, self.inner_dim)
        compute_dtype = getattr(self.config, "compute_dtype", torch.float32)
        self.timestep_encoder = TimestepEncoder(
            embedding_dim=self.inner_dim, compute_dtype=compute_dtype
        )

        self.rope = QwenActionTextRotaryEmbed(
            head_dim=self.config.attention_head_dim, theta=10000
        )

        self.transformer_blocks = nn.ModuleList(
            [
                QwenImageTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=self.config.num_attention_heads,
                    attention_head_dim=self.config.attention_head_dim,
                    zero_cond_t=False,
                )
                for _ in range(self.config.num_layers)
            ]
        )

        self.norm_out = nn.LayerNorm(self.inner_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out_1 = nn.Linear(self.inner_dim, 2 * self.inner_dim)
        self.proj_out_2 = nn.Linear(self.inner_dim, self.config.output_dim)

    def project_text(self, features: torch.Tensor) -> torch.Tensor:
        """Project the observation once for all denoising steps."""
        return self.txt_in(self.txt_norm(features.contiguous()))

    def project_timestep(
        self, timestep: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-block modulation for one uniform graph timestep."""
        temb = self.timestep_encoder(timestep)
        text = temb[:, -1] if temb.ndim == 3 else temb
        # Use the same projection shapes as inference, including the RTC horizon.
        # All action positions have the same time here, so retain only one row.
        action = torch.stack(
            [block.action_mod(temb) for block in self.transformer_blocks]
        )
        if temb.ndim == 3:
            action = action[:, :, :1].contiguous()
        return action, torch.stack(
            [block.txt_mod(text) for block in self.transformer_blocks]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,  # Shape: (B, T, D)
        projected_text: torch.Tensor,
        timestep: Optional[torch.LongTensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        modulation: tuple[torch.Tensor, torch.Tensor] | None = None,
        text_lengths: tuple[int, ...] | None = None,
    ):
        temb = self.timestep_encoder(timestep)
        # RTC assigns each action a timestep. Text uses the last uncommitted step.
        if temb.dim() == 3:
            txt_temb = temb[:, -1]  # [B, D]
        else:
            txt_temb = temb

        hidden_states = hidden_states.contiguous()
        encoder_hidden_states = projected_text

        seq_txt = encoder_hidden_states.shape[1]
        seq_action = hidden_states.shape[1]
        image_rotary_emb = self.rope(seq_txt, seq_action, hidden_states.device)

        attention_mask = None
        if encoder_attention_mask is not None:
            txt_mask = encoder_attention_mask.to(dtype=torch.bool)  # [B, S_txt]
            action_mask = torch.ones(
                txt_mask.shape[0], seq_action, dtype=torch.bool, device=txt_mask.device
            )
            joint_mask = torch.cat([action_mask, txt_mask], dim=1)  # [B, S_act+S_txt]
            attention_mask = joint_mask[:, None, None, :]

        for index, block in enumerate(self.transformer_blocks):
            encoder_hidden_states, hidden_states = block(
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                action_mod_params=block.action_mod(temb)
                if modulation is None
                else modulation[0][index],
                txt_mod_params=block.txt_mod(txt_temb)
                if modulation is None
                else modulation[1][index],
                update_text=index + 1 < len(self.transformer_blocks),
                joint_attention_kwargs={"text_lengths": text_lengths},
                image_rotary_emb=image_rotary_emb,
                attention_mask=attention_mask,
            )

        conditioning = temb
        shift, scale = self.proj_out_1(F.silu(conditioning)).chunk(2, dim=-1)
        if scale.dim() == 2:  # [B, D] -> broadcast over the action sequence
            shift, scale = shift[:, None], scale[:, None]
        hidden_states = self.norm_out(hidden_states) * (1 + scale) + shift
        return self.proj_out_2(hidden_states)
