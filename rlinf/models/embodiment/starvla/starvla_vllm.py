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

"""StarVLA policy-side interface to the vLLM token-embedding engine."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
from multiprocessing.connection import Connection
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from omegaconf import DictConfig
from safetensors import safe_open
from transformers import AutoConfig

from .qwen3_vl import Qwen3VLInterface, RobotStateProjector


class _EngineClient:
    """Own the local engine process and serialize transactions on its private socket."""

    def __init__(self, cfg: DictConfig, base_model: str, vision_attention: str) -> None:
        self.python = cfg.get("vllm_python") or sys.executable
        self.args = [
            str(Path(__file__).with_name("starvla_vllm_engine.py")),
            str(Path(cfg.model_path).resolve()),
            base_model,
            str(cfg.vllm_gpu_memory_utilization),
            str(cfg.vllm_max_model_len),
            vision_attention,
        ]
        self.connection: Connection | None = None
        self.process: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.device: torch.device | None = None

    def _start(self, device: torch.device) -> None:
        if device.type != "cuda" or device.index is None:
            raise ValueError(f"Expected an indexed CUDA device for vLLM, got {device}.")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        gpu = visible.split(",")[device.index] if visible else str(device.index)
        env = dict(
            os.environ, CUDA_VISIBLE_DEVICES=gpu, VLLM_ENABLE_V1_MULTIPROCESSING="0"
        )
        # A rollout worker's distributed ranks belong to RLinf. This engine owns one GPU.
        for key in (
            "RANK",
            "LOCAL_RANK",
            "WORLD_SIZE",
            "LOCAL_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
        ):
            env.pop(key, None)
        parent_socket, child_socket = socket.socketpair()
        with parent_socket, child_socket:
            fd = child_socket.fileno()
            self.process = subprocess.Popen(
                [self.python, *self.args, str(fd)], pass_fds=(fd,), env=env
            )
            self.connection = Connection(parent_socket.detach())
        self.device = device

    def encode(self, batch: tuple, device: torch.device) -> list:
        with self.lock:
            if self.connection is None:
                self._start(device)
            if self.device != device:
                raise ValueError(
                    f"Active vLLM engine is on {self.device}, got {device}."
                )
            try:
                self.connection.send(batch)
                result = self.connection.recv()
            except (EOFError, OSError) as exc:
                self._close()
                raise RuntimeError(
                    "The vLLM backbone process exited. See its engine log."
                ) from exc
            if isinstance(result, str):
                self._close()
                raise RuntimeError(f"vLLM backbone failed:\n{result}")
            return result

    def close(self) -> None:
        with self.lock:
            self._close()

    def _close(self) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.process is not None:
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None
        self.device = None


class _VllmInterface(Qwen3VLInterface):
    """Reuse StarVLA prompt construction and substitute vLLM for the Qwen forward."""

    def __init__(self, config: DictConfig, cfg: DictConfig) -> None:
        super().__init__(config)
        base = config.framework.qwenvl.base_vlm
        text_config = AutoConfig.from_pretrained(base).text_config
        projector = config.framework.robot_state_projector
        self.model = RobotStateProjector(
            projector.input_dim,
            text_config.hidden_size,
            projector.get("projector_hidden_size"),
        )
        prefix = "qwen_vl_interface.model.robot_state_projector."
        with safe_open(cfg.model_path, framework="pt") as weights:
            self.model.load_state_dict(
                {
                    key.removeprefix(prefix): weights.get_tensor(key)
                    for key in weights.keys()
                    if key.startswith(prefix)
                },
                strict=True,
            )
        self._prompts = {}
        self.engine = _EngineClient(
            cfg, base, config.framework.qwenvl.get("attn_implementation", "sdpa")
        )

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
        inputs = super().build_qwenvl_inputs(
            images,
            instructions,
            image_roles=image_roles,
            arm_types=arm_types,
            add_generation_prompt=add_generation_prompt,
        )
        if len(self._prompts) >= 8:
            self._prompts.pop(next(iter(self._prompts)))
        self._prompts[key] = {k: v for k, v in inputs.items() if k != "pixel_values"}
        return inputs

    def _apply(self, fn, recurse=True):
        self._prompts.clear()
        super()._apply(fn, recurse=recurse)
        if self.engine.device is not None and self.model.device != self.engine.device:
            self.engine.close()
        return self

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        robot_states: torch.Tensor,
        **kwargs: Any,
    ) -> SimpleNamespace:
        """Return final Qwen features in the same padded positions as the input batch."""
        projected = self.model(robot_states.to(next(self.model.parameters())))
        device = projected.device
        rows = self.engine.encode(
            (
                input_ids.cpu().numpy(),
                attention_mask.bool().cpu().numpy(),
                image_grid_thw.cpu().numpy(),
                pixel_values.to(torch.bfloat16).view(torch.int16).cpu().numpy(),
                projected.to(torch.bfloat16).view(torch.int16).cpu().numpy(),
            ),
            device,
        )
        hidden = projected.new_zeros(
            (*input_ids.shape, projected.shape[-1]), dtype=torch.bfloat16
        )
        for idx, row in enumerate(rows):
            hidden[idx, attention_mask[idx].bool()] = (
                torch.from_numpy(row).view(torch.bfloat16).to(device)
            )
        return SimpleNamespace(hidden_states=(hidden,))


class _GraphActionHead(torch.nn.Module):
    """Replay singleton, unpadded action chunks with a dynamic RTC prefix."""

    def __init__(self, head: torch.nn.Module) -> None:
        super().__init__()
        self.head = head
        self.graphs = {}

    def _apply(self, fn, recurse=True):
        self.graphs = {}
        return super()._apply(fn, recurse=recurse)

    def _sample(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {"actions": self.head.sample(**inputs)}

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
        """Use the native padded sampler for batches with multiple observations."""
        from rlinf.utils.cuda_graph import (
            CUDAGraphManager,
            GraphCaptureSpec,
            clone_tensor_tree,
        )

        head = self.head
        if vl_embs.shape[0] != 1 or not encoder_attention_mask.all():
            return head.predict_action(
                vl_embs,
                action_mask=action_mask,
                encoder_attention_mask=encoder_attention_mask,
                body_type_ids=body_type_ids,
                action_prefix=action_prefix,
                inference_delay=inference_delay,
            )
        if not self.graphs:
            # StarVLA runs these projections under FP32 autocast. Convert once to
            # avoid recasting the same BF16 weights on every denoising step.
            for layer in head.model.transformer_blocks.modules():
                if isinstance(layer, torch.nn.Linear):
                    layer.float()

        length = vl_embs.shape[1]
        inputs = {"features": vl_embs, "mask": action_mask, "body": body_type_ids}
        if length not in self.graphs:
            manager = CUDAGraphManager(vl_embs.device, create_graph_pool=False)

            def capture(name: str, data: dict[str, torch.Tensor]) -> None:
                manager.capture(
                    GraphCaptureSpec(
                        name=name,
                        func=self._sample,
                        inputs=clone_tensor_tree(data),
                        external_inputs=set(data),
                        warmup_iters=1,
                    )
                )

            # Warm both modes before the first replan, preserving the caller's RNG.
            with torch.random.fork_rng(devices=[vl_embs.device]):
                capture("regular", inputs)
                if head.rtc and head.max_delay > 0:
                    capture(
                        "rtc",
                        dict(
                            inputs,
                            prefix=vl_embs.new_zeros(
                                (1, head.action_horizon, head.action_output_dim),
                                dtype=torch.float32,
                            ),
                            committed=vl_embs.new_zeros(
                                head.action_horizon, dtype=torch.bool
                            ),
                        ),
                    )
            if len(self.graphs) >= 4:
                self.graphs.pop(next(iter(self.graphs)))
            self.graphs[length] = manager

        manager = self.graphs[length]
        if inference_delay:
            inputs["prefix"], inputs["committed"] = head.rtc_inputs(
                action_prefix, inference_delay
            )
            return manager.replay("rtc", inputs)["actions"]
        return manager.replay("regular", inputs)["actions"]


def build_vllm_components(
    config: DictConfig, cfg: DictConfig, head: torch.nn.Module
) -> tuple[torch.nn.Module, torch.nn.Module]:
    """Load just the policy-side weights. The engine owns the Qwen backbone."""
    prefix = "action_model."
    with safe_open(cfg.model_path, framework="pt") as weights:
        head.load_state_dict(
            {
                key.removeprefix(prefix): weights.get_tensor(key)
                for key in weights.keys()
                if key.startswith(prefix)
            },
            strict=True,
        )
    return _VllmInterface(config, cfg), _GraphActionHead(head)
