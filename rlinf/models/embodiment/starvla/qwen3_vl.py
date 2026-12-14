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

# Adapted from StarVLA (MIT). See LICENSE.starvla.

"""Qwen3-VL prompt and state injection for Unitree QwenMMDiT inference."""

from typing import Any

import torch
from omegaconf import DictConfig
from torch import nn
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.modeling_outputs import CausalLMOutputWithPast


class RobotStateProjector(nn.Module):
    """Project the concatenated robot state and validity mask into one Qwen token."""

    def __init__(
        self, state_dim: int, hidden_size: int, projector_hidden_size: int | None = None
    ):
        super().__init__()
        width = projector_hidden_size or hidden_size
        self.net = nn.Sequential(
            nn.Linear(state_dim, width), nn.SiLU(), nn.Linear(width, hidden_size)
        )

    @property
    def device(self) -> torch.device:
        return self.net[0].weight.device

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.net(states)


class Qwen3VLInterface(nn.Module):
    """Format Unitree camera prompts for both backends."""

    def __init__(self, config: DictConfig, *, cache_prompts: bool = False) -> None:
        super().__init__()
        base = config.framework.qwenvl.base_vlm
        self.processor = AutoProcessor.from_pretrained(base)
        self.processor.tokenizer.padding_side = "right"
        self._cache_prompts = cache_prompts
        self._prompts = {}

    def _apply(self, fn, recurse=True):
        self._prompts.clear()
        return super()._apply(fn, recurse=recurse)

    def build_qwenvl_inputs(
        self,
        images: list,
        instructions: list[str],
        *,
        image_roles: list,
        arm_types: list[str],
        add_generation_prompt: bool,
    ) -> dict[str, torch.Tensor]:
        """Reuse tokenized prompts for repeated camera layouts, always encoding fresh pixels."""
        key = (
            tuple(instructions),
            tuple(tuple(roles) for roles in image_roles),
            tuple(arm_types),
            add_generation_prompt,
            tuple(tuple(view.size for view in views) for views in images),
        )
        if key in self._prompts:
            pixels = self.processor.image_processor(
                images=[view for views in images for view in views],
                device=self.model.device,
                return_tensors="pt",
            )
            return dict(self._prompts[key], pixel_values=pixels.pixel_values)
        inputs = self._format_inputs(
            images,
            instructions,
            image_roles=image_roles,
            arm_types=arm_types,
            add_generation_prompt=add_generation_prompt,
        )
        if not self._cache_prompts:
            return inputs
        if len(self._prompts) >= 8:
            self._prompts.pop(next(iter(self._prompts)))
        self._prompts[key] = {k: v for k, v in inputs.items() if k != "pixel_values"}
        return inputs

    def _format_inputs(
        self,
        images: list,
        instructions: list[str],
        *,
        image_roles: list,
        arm_types: list[str],
        add_generation_prompt: bool,
    ) -> dict[str, torch.Tensor]:
        """Match the checkpoint's role labels, state token pair and control mode."""
        messages = []
        for views, instruction, roles, arm in zip(
            images, instructions, image_roles, arm_types, strict=True
        ):
            content = []
            for role, view in zip(roles, views, strict=True):
                prefix = "\n" if content else ""
                content.append({"type": "text", "text": f"{prefix}{role}: "})
                content.append({"type": "image", "image": view})
            text = (
                f"\nTask: {instruction}\n"
                "State: <|robot_state_implicit_stats|><|robot_state|>\n"
                "Control Mode: Arms: EE"
            )
            if arm == "dual_with_legs":
                text += ", LOW BODY: JOINT"
            content.append({"type": "text", "text": text})
            messages.append([{"role": "user", "content": content}])
        batch = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=True,
            processor_kwargs={"padding": True, "return_tensors": "pt"},
        )
        return batch.to(self.model.device)


class EagerQwen3VL(Qwen3VLInterface):
    """Inject the projected state without replacing the image placeholder IDs."""

    def __init__(self, config: DictConfig, *, cache_prompts: bool = False) -> None:
        super().__init__(config, cache_prompts=cache_prompts)
        vlm = config.framework.qwenvl
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            vlm.base_vlm,
            attn_implementation=vlm.get("attn_implementation", "sdpa"),
            dtype=torch.bfloat16,
        )
        projector = config.framework.robot_state_projector
        self.model.robot_state_projector = RobotStateProjector(
            projector.input_dim,
            self.model.config.text_config.hidden_size,
            projector.get("projector_hidden_size"),
        ).to(dtype=self.model.dtype)
        self.state_token_id = self.processor.tokenizer.convert_tokens_to_ids(
            "<|robot_state|>"
        )

    def forward(
        self, robot_states: torch.Tensor, **kwargs: Any
    ) -> CausalLMOutputWithPast:
        """Replace exactly one state embedding per observation during the Qwen forward."""

        def inject_state(module, args, output):
            mask = args[0] == self.state_token_id
            if not torch.all(mask.sum(dim=1) == 1):
                raise ValueError(
                    f"Expected one state token per sample, got {mask.sum(dim=1).tolist()}."
                )
            projector = self.model.robot_state_projector
            states = projector(robot_states.to(next(projector.parameters())))
            return output.masked_scatter(
                mask.unsqueeze(-1).expand_as(output), states.to(output)
            )

        handle = self.model.get_input_embeddings().register_forward_hook(inject_state)
        try:
            return self.model(**kwargs)
        finally:
            handle.remove()
