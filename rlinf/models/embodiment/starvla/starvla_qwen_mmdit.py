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

"""Unitree WBC inference with the starVLA QwenMMDiT checkpoint."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.data.schema.embodied_types import RTCGuidanceContext
from rlinf.models.embodiment.base_policy import BasePolicy

from . import unitree_wbc as wbc

# Input state fields follow the WBC observation order, with lower_body split
# into the two six-joint legs and the three-joint waist.
_STATE_FIELDS = (
    "left_xyz_rot6d",
    "right_xyz_rot6d",
    "left_gripper",
    "right_gripper",
    "left_leg_joint",
    "right_leg_joint",
    "waist_joint",
)


def _array(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _decode_actions(chunk: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    def ee(side: str) -> np.ndarray:
        pose = wbc._compose_ee9(
            anchor[wbc.STATE_SLICES[f"{side}_xyz_rot6d"]],
            chunk[:, wbc.SLICES[f"{side}_xyz_rotvec"]],
        )
        rpy = Rotation.from_matrix(wbc._rot6d_to_matrix(pose[:, 3:])).as_euler("xyz")
        return np.concatenate((pose[:, :3], rpy), axis=-1)

    def slot(name: str) -> np.ndarray:
        return chunk[:, wbc.SLICES[name]]

    waist = slot("waist_joint")
    velocity = np.concatenate((slot("base_vx_vy"), slot("base_vw")), axis=-1)
    return np.concatenate(
        (
            ee("left"),
            ee("right"),
            slot("left_gripper"),
            slot("right_gripper"),
            slot("left_leg_joint"),
            slot("right_leg_joint"),
            waist,
            velocity,
            slot("height"),
            velocity,
            waist[:, [0, 2, 1]],
            slot("height"),
        ),
        axis=-1,
    ).astype(np.float32)


class QwenMMDiTPolicy(torch.nn.Module, BasePolicy):
    """Map batched RGB observations and Unitree WBC states to WBC action chunks."""

    def __init__(self, model: torch.nn.Module, cfg: DictConfig, stats: dict) -> None:
        super().__init__()

        self.model = model
        head = model.config.framework.action_model
        expected = (head.action_horizon, 40, 54)
        if (cfg.num_action_chunks, cfg.action_dim, head.action_dim) != expected:
            raise ValueError(
                f"Expected {head.action_horizon} WBC steps of width 40 and model width 54, "
                f"got {cfg.num_action_chunks} steps, WBC width {cfg.action_dim}, model width {head.action_dim}."
            )
        self.max_delay = head.max_delay if head.rtc else 0
        if cfg.unnorm_key not in stats:
            raise ValueError(
                f"Expected unnorm_key in {list(stats)}, got {cfg.unnorm_key!r}."
            )
        self.unnorm_key = cfg.unnorm_key
        norm = stats[self.unnorm_key]
        self.state_offset = np.asarray(norm["state"]["offset"], dtype=np.float32)
        self.state_scale = np.asarray(norm["state"]["scale"], dtype=np.float32)
        self.action_offset = np.asarray(norm["action"]["offset"], dtype=np.float32)
        self.action_scale = np.asarray(norm["action"]["scale"], dtype=np.float32)
        self.image_size = tuple(cfg.image_size)
        self.action_mask = wbc.build_unitree_fullbody_action_mask()

    def inference_fingerprint(self) -> str:
        """Include the external vLLM backbone and the active WBC normalization."""
        digest = hashlib.sha256(super().inference_fingerprint().encode())
        if self.model._uses_vllm:
            # The backbone lives outside this process and reads the same checkpoint.
            with Path(self.model.model_path).open("rb") as stream:
                while block := stream.read(8 << 20):
                    digest.update(block)
        for value in (
            self.state_offset,
            self.state_scale,
            self.action_offset,
            self.action_scale,
        ):
            digest.update(value.tobytes())
        return digest.hexdigest()

    def default_forward(self, **kwargs: Any) -> None:
        """EXPO²-FT trains the flow head directly from replay."""
        raise NotImplementedError("Use Expo2Learner for QwenMMDiT fine-tuning.")

    def _build_examples(
        self, env_obs: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], np.ndarray]:
        import cv2

        states = _array(env_obs["states"])
        if states.ndim != 2 or states.shape[1] != 35:
            raise ValueError(f"Expected Unitree WBC states [B,35], got {states.shape}.")
        anchors = np.zeros((len(states), 60), dtype=np.float32)
        state_mask = np.zeros(60, dtype=bool)
        start = 0
        for name in _STATE_FIELDS:
            slot = wbc.STATE_SLICES[name]
            end = start + slot.stop - slot.start
            anchors[:, slot] = states[:, start:end]
            state_mask[slot] = True
            start = end

        head_images = _array(env_obs["main_images"])
        wrists = env_obs.get("wrist_images")
        if wrists is None:
            wrists = env_obs.get("extra_view_images")
        views = [head_images]
        if wrists is not None:
            wrists = _array(wrists)
            if wrists.ndim != 5 or wrists.shape[1] not in (1, 2):
                raise ValueError(
                    f"Expected wrist_images [B,1 or 2,H,W,3], got {wrists.shape}."
                )
            views.extend(wrists[:, i] for i in range(wrists.shape[1]))
        examples = []
        for *images, state, instruction in zip(
            *views, anchors, env_obs["task_descriptions"], strict=True
        ):
            examples.append(
                {
                    "image": [
                        cv2.resize(
                            img, self.image_size[::-1], interpolation=cv2.INTER_LINEAR
                        )
                        for img in images
                    ],
                    "image_roles": wbc.WBC_IMAGE_ROLES[: len(images)],
                    "lang": instruction,
                    "robot_type": "unitree",
                    "arm_type": "dual_with_legs",
                    "action_mask": self.action_mask,
                    "state_mask": state_mask,
                    "state": (state - self.state_offset) / (self.state_scale + 1e-8),
                }
            )

        return examples, anchors

    def prepare_replay(
        self, frames: list[dict[str, Any]], actions: np.ndarray | None = None
    ) -> tuple[list[dict], torch.Tensor | None]:
        """Use the rollout camera order, state anchor and statistics for LeRobot FT."""
        examples, anchors = self._build_examples(
            {
                "states": np.stack([frame["state"] for frame in frames]),
                "main_images": np.stack([frame["image"] for frame in frames]),
                "wrist_images": np.stack(
                    [
                        [frame["extra_view_image-0"], frame["extra_view_image-1"]]
                        for frame in frames
                    ]
                ),
                "task_descriptions": [frame["task"] for frame in frames],
            }
        )
        if actions is None:
            return examples, None
        encoded = wbc.encode_executed_actions(actions, anchors)
        normalized = wbc.normalize_executed_actions(
            encoded, self.action_offset, self.action_scale, self.action_mask
        )
        device = next(self.model.flow_head.parameters()).device
        return examples, torch.as_tensor(normalized, device=device)

    def _action_prefix(
        self, context: RTCGuidanceContext, anchors: np.ndarray
    ) -> torch.Tensor | None:
        if self.max_delay <= 0:
            raise ValueError(
                f"RTC requires a trained prefix with positive max_delay, got {self.max_delay}."
            )
        remaining = context.get_prev_remaining()
        if remaining is None or context.delay_steps <= 0:
            return None
        delay = min(context.delay_steps, self.max_delay, remaining.shape[1])
        if context.prev_anchor is None:
            raise ValueError(
                "A Unitree RTC prefix requires the previous WBC state anchor."
            )
        rows = [
            wbc.reanchor_relative_prefix(
                row, old, new, self.action_offset, self.action_scale
            )
            for row, old, new in zip(
                _array(remaining[:, :delay]),
                _array(context.prev_anchor),
                anchors,
                strict=True,
            )
        ]
        return torch.as_tensor(
            np.stack(rows), device=next(self.model.parameters()).device
        )

    @torch.inference_mode()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: str = "eval",
        rtc_context: RTCGuidanceContext | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Predict WBC commands, optionally pinning the re-anchored unexecuted prefix."""
        if mode != "eval":
            raise ValueError(f"QwenMMDiTPolicy expects eval mode, got {mode!r}.")
        examples, anchors = self._build_examples(env_obs)
        prefix = (
            self._action_prefix(rtc_context, anchors)
            if rtc_context is not None
            else None
        )
        delay = prefix.shape[1] if prefix is not None else 0
        out = self.model.predict_action(
            examples=examples,
            action_prefix=prefix,
            inference_delay=delay,
            inference_timings=kwargs.get("inference_timings"),
        )
        normalized = torch.from_numpy(out["normalized_actions"])
        actions = torch.from_numpy(
            np.stack(
                [
                    _decode_actions(
                        row * self.action_scale + self.action_offset, anchor
                    )
                    for row, anchor in zip(
                        out["normalized_actions"], anchors, strict=True
                    )
                ]
            )
        )
        return actions, {
            "model_actions": normalized,
            "rtc_anchor": torch.from_numpy(anchors),
            "guidance_applied": delay > 0,
            "prev_values": None,
            "prev_logprobs": None,
            "forward_inputs": {
                "action": actions.flatten(1),
                "model_action": normalized.flatten(1),
            },
        }


class _GraphActionHead(torch.nn.Module):
    """Replay action batches or a single action chunk with a dynamic RTC prefix."""

    def __init__(self, head: torch.nn.Module, precision: str | None) -> None:
        super().__init__()
        self.head = head
        self.precision = precision
        self.graphs = {}
        self.register_load_state_dict_post_hook(self._weights_loaded)

    def _weights_loaded(self, module: torch.nn.Module, incompatible_keys: Any) -> None:
        # Captured timestep projections contain values derived from the old weights.
        self.graphs.clear()

    def _apply(self, fn, recurse=True):
        self.graphs = {}
        return super()._apply(fn, recurse=recurse)

    @contextmanager
    def _capture_precision(self) -> Iterator[None]:
        # The graph retains the chosen GEMM kernels after the worker restores its settings.
        if self.precision is None:
            yield
            return
        previous = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision(
                "high" if self.precision == "tf32" else "highest"
            )
            yield
        finally:
            torch.set_float32_matmul_precision(previous)

    def _sample(self, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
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
        """Capture by prompt lengths so right padding stays outside attention."""
        from rlinf.utils.cuda_graph import (
            CUDAGraphManager,
            GraphCaptureSpec,
            clone_tensor_tree,
        )

        head = self.head
        if vl_embs.device.type != "cuda" or (vl_embs.shape[0] != 1 and inference_delay):
            return head.predict_action(
                vl_embs,
                action_mask=action_mask,
                encoder_attention_mask=encoder_attention_mask,
                body_type_ids=body_type_ids,
                action_prefix=action_prefix,
                inference_delay=inference_delay,
            )
        if not self.graphs:
            # Only the projections replayed at every step need resident FP32
            # weights. The timestep projections run once during graph setup.
            for block in head.model.transformer_blocks:
                for module in (block.attn, block.action_mlp, block.txt_mlp):
                    for layer in module.modules():
                        if isinstance(layer, torch.nn.Linear):
                            layer.float()

        # Qwen right-pads each row. Reversing two prompts changes the KV slices.
        lengths = tuple(encoder_attention_mask.sum(dim=1).tolist())
        shape = (vl_embs.shape[1], lengths)
        inputs = {"features": vl_embs, "mask": action_mask, "body": body_type_ids}
        if shape not in self.graphs:
            manager = CUDAGraphManager(vl_embs.device, create_graph_pool=False)

            def capture(name: str, data: dict[str, torch.Tensor]) -> None:
                # Keep schedule tensors alive with their graph, outside replay copies.
                buffers = clone_tensor_tree(data)
                buffers["modulations"] = head.graph_modulations(
                    vl_embs, "committed" in data
                )
                if min(lengths) < vl_embs.shape[1]:
                    buffers["text_lengths"] = lengths
                manager.capture(
                    GraphCaptureSpec(
                        name=name,
                        func=self._sample,
                        inputs=buffers,
                        external_inputs=set(data),
                        warmup_iters=1,
                    )
                )

            # Warm both modes before the first replan, preserving the caller's RNG.
            with (
                torch.random.fork_rng(devices=[vl_embs.device]),
                self._capture_precision(),
            ):
                capture("regular", inputs)
                if len(vl_embs) == 1 and head.rtc and head.max_delay > 0:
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
            self.graphs[shape] = manager

        manager = self.graphs[shape]
        if inference_delay:
            inputs["prefix"], inputs["committed"] = head.rtc_inputs(
                action_prefix, inference_delay
            )
            return manager.replay("rtc", inputs)["actions"]
        return manager.replay("regular", inputs)["actions"]


@dataclass
class Conditioning:
    """Frozen multimodal features and the masks used by the action head."""

    features: torch.Tensor
    attention: torch.Tensor
    mask: torch.Tensor
    body: torch.Tensor


class QwenMMDiT(torch.nn.Module):
    """Run the Qwen state-token backbone and the Unitree flow-matching head."""

    def __init__(self, config: DictConfig, cfg: DictConfig):
        super().__init__()
        from .action_heads.mmdit import MMDiTFlowmatchingActionHead

        self.config = config
        self.model_path = cfg.model_path
        self.expo2_ft = None
        self._inference_lock = threading.Lock()
        framework = config.framework
        if not framework.get("robot_state_projector", {}).get(
            "enabled"
        ) or framework.get("omnivggt_fusion", {}).get("enabled"):
            raise ValueError(
                "Unitree QwenMMDiT requires the robot state projector and disabled OmniVGGT fusion."
            )
        backend = cfg.get("backbone_backend", "eager")
        graph = cfg.get("action_head_graph")
        if graph not in (None, "fp32", "tf32"):
            raise ValueError(
                f"Expected action_head_graph to be null, fp32 or tf32, got {graph!r}."
            )
        head = MMDiTFlowmatchingActionHead(config)
        self.body_id = head.embodiment_map["unitree"]
        if backend == "vllm":
            from .starvla_vllm import build_vllm_interface

            self.qwen_vl_interface = build_vllm_interface(config, cfg, head)
        elif backend == "eager":
            from safetensors.torch import load_file

            from .qwen3_vl import EagerQwen3VL

            self.qwen_vl_interface = EagerQwen3VL(
                config, cache_prompts=graph is not None
            )
            self.action_model = head
            self.load_state_dict(load_file(cfg.model_path), strict=True)
        else:
            raise ValueError(
                f"Expected eager or vllm backbone_backend, got {backend!r}."
            )
        self._uses_vllm = backend == "vllm"
        if self._uses_vllm or graph is not None:
            self.action_model = _GraphActionHead(head, graph)

    @property
    def flow_head(self) -> torch.nn.Module:
        """Return the underlying flow head for fine-tuning and adapter loading."""
        if isinstance(self.action_model, _GraphActionHead):
            return self.action_model.head
        return self.action_model

    @torch.no_grad()
    def encode(self, examples: list[dict]) -> Conditioning:
        """Encode each observation once for all action samples and edit sets."""
        from PIL import Image

        inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            images=[[Image.fromarray(view) for view in e["image"]] for e in examples],
            instructions=[e["lang"] for e in examples],
            image_roles=[e["image_roles"] for e in examples],
            arm_types=[e["arm_type"] for e in examples],
            add_generation_prompt=False,
        )
        device = inputs["input_ids"].device
        states = torch.as_tensor(
            np.stack([np.concatenate([e["state"], e["state_mask"]]) for e in examples]),
            dtype=torch.float32,
            device=device,
        )
        with torch.autocast(device.type, dtype=torch.bfloat16):
            features = self.qwen_vl_interface(
                **inputs,
                robot_states=states,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            ).hidden_states[-1]
        mask = torch.as_tensor(
            np.stack([e["action_mask"] for e in examples]), device=device
        )
        body = torch.full(
            (len(examples),), self.body_id, dtype=torch.long, device=device
        )
        return Conditioning(features, inputs["attention_mask"].bool(), mask, body)

    def predict_action(
        self,
        examples: list[dict],
        action_prefix: torch.Tensor | None,
        inference_delay: int,
        inference_timings: dict[str, float] | None = None,
    ) -> dict[str, np.ndarray]:
        """Keep the temporary embedding hook and CUDA graph buffers exclusive through the CPU copy."""
        with self._inference_lock:
            device = next(self.action_model.parameters()).device
            profile = inference_timings is not None and device.type == "cuda"
            if profile:
                from rlinf.scheduler import Worker

                start, middle, end = [
                    Worker.torch_platform.Event(enable_timing=True) for _ in range(3)
                ]
                start.record()
            condition = self.encode(examples)
            if profile:
                middle.record()
            if self.expo2_ft is not None:
                if inference_delay:
                    raise ValueError(
                        "EXPO²-FT requires synchronous chunks without an RTC prefix."
                    )
                actions = self.expo2_ft.act(self.flow_head, condition, examples)
            else:
                with torch.autocast(device.type, dtype=torch.float32):
                    actions = self.action_model.predict_action(
                        condition.features,
                        action_mask=condition.mask.to(condition.features.dtype),
                        encoder_attention_mask=condition.attention,
                        body_type_ids=condition.body,
                        action_prefix=action_prefix,
                        inference_delay=inference_delay,
                    )
            if profile:
                end.record()
            result = actions.detach().cpu().numpy()
            if profile:
                # The host copy already waits for the stream containing both stages.
                inference_timings.update(
                    backbone_ms=start.elapsed_time(middle),
                    action_head_ms=middle.elapsed_time(end),
                )
            return {"normalized_actions": result}

    def close(self) -> None:
        """Release captured graphs and any private vLLM engine."""
        with self._inference_lock:
            if isinstance(self.action_model, _GraphActionHead):
                self.action_model.graphs.clear()
            if self._uses_vllm:
                self.qwen_vl_interface.engine.close()


def get_model(
    cfg: DictConfig, torch_dtype: torch.dtype | None = None
) -> QwenMMDiTPolicy:
    """Load a Unitree checkpoint and its adjacent run configuration and statistics."""
    run = Path(cfg.model_path).parents[1]
    config = OmegaConf.load(run / "config.yaml")
    with (run / "dataset_statistics.json").open() as stream:
        stats = json.load(stream)
    if config.framework.name != "QwenMMDiT":
        raise ValueError(
            f"Expected QwenMMDiT checkpoint, got {config.framework.name!r}."
        )
    if cfg.get("base_vlm"):
        config = OmegaConf.merge(
            config, {"framework": {"qwenvl": {"base_vlm": cfg.base_vlm}}}
        )
    model = QwenMMDiT(config, cfg)
    policy = QwenMMDiTPolicy(model.to(dtype=torch_dtype), cfg, stats)
    if cfg.get("expo2_ft_checkpoint"):
        from .expo2_ft import UnitreeExpo2

        model.expo2_ft = UnitreeExpo2.load(
            policy, Path(cfg.expo2_ft_checkpoint), cfg.get("expo2_ft_follow", False)
        )
    return policy.eval()
