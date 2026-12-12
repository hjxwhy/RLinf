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

"""Private vLLM process for a single RLinf Unitree policy worker."""

from __future__ import annotations

import copy
import itertools
import sys
import time
import traceback
from multiprocessing.connection import Connection
from typing import Iterator

import numpy as np
import torch


def _make_engine(
    checkpoint: str, base: str, memory: float, max_len: int, vision_attention: str
):
    from safetensors import safe_open
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
    from vllm import LLM, ModelRegistry
    from vllm.config import PoolerConfig
    from vllm.model_executor.model_loader import (
        DefaultModelLoader,
        register_model_loader,
    )
    from vllm.model_executor.models.qwen3_vl import Qwen3VLForConditionalGeneration

    class VisionTower(Qwen3VLVisionModel):
        _grid = None
        _graphs = None

        def _capture(self, pixels: torch.Tensor, grid: torch.Tensor):
            from flash_attn import flash_attn_varlen_func
            from transformers.models.qwen3_vl.modeling_qwen3_vl import (
                apply_rotary_pos_emb_vision,
            )

            from rlinf.utils.cuda_graph import CUDAGraphManager, GraphCaptureSpec

            # Qwen computes the grid and the FlashAttention sequence bounds on
            # the host. Keep those shape-dependent operations outside capture.
            rotary = self.rot_pos_emb(grid).repeat(1, 2)
            sizes = grid.prod(-1)
            longest = int(sizes.max())
            inputs = {
                "pixels": pixels.clone(),
                "bias": self.fast_pos_embed_interpolate(grid),
                "cos": rotary.cos(),
                "sin": rotary.sin(),
                "offsets": torch.nn.functional.pad(
                    sizes.cumsum(0, dtype=torch.int32), (1, 0)
                ),
            }

            def encode(data):
                hidden = self.patch_embed(data["pixels"]) + data["bias"]
                deepstack = []
                for index, block in enumerate(self.blocks):
                    attention = block.attn
                    qkv = attention.qkv(block.norm1(hidden))
                    q, k, v = qkv.view(len(hidden), 3, attention.num_heads, -1).unbind(
                        1
                    )
                    q, k = apply_rotary_pos_emb_vision(q, k, data["cos"], data["sin"])
                    attended = flash_attn_varlen_func(
                        q, k, v, data["offsets"], data["offsets"], longest, longest
                    )
                    hidden = hidden + attention.proj(attended.flatten(1))
                    hidden = hidden + block.mlp(block.norm2(hidden))
                    if index in self.deepstack_visual_indexes:
                        deepstack.append(
                            self.deepstack_merger_list[len(deepstack)](hidden)
                        )
                return {
                    "features": torch.cat([self.merger(hidden), *deepstack], dim=-1)
                }

            graphs = CUDAGraphManager(pixels.device, create_graph_pool=False)
            graphs.capture(
                GraphCaptureSpec(
                    name="vision",
                    func=encode,
                    inputs=inputs,
                    external_inputs={"pixels"},
                    warmup_iters=1,
                )
            )
            return graphs

        def forward(
            self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
        ) -> torch.Tensor:
            grid = torch.as_tensor(grid_thw)
            if vision_attention != "flash_attention_2" or len(grid) > 3:
                out = super().forward(
                    pixel_values,
                    grid_thw=grid.to(pixel_values.device),
                    return_dict=True,
                )
                return torch.cat([out.pooler_output, *out.deepstack_features], dim=-1)
            layout = grid.tolist()
            if self._grid != layout:
                self._graphs = self._capture(pixel_values, grid.to(pixel_values.device))
                self._grid = layout
            # vLLM can retain the result until it has assembled all requests.
            return self._graphs.replay("vision", {"pixels": pixel_values})[
                "features"
            ].clone()

    class StarVLAQwen3VL(Qwen3VLForConditionalGeneration):
        def __init__(self, *, vllm_config, prefix="model"):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            vision_config = copy.deepcopy(self.config.vision_config)
            vision_config._attn_implementation = vision_attention
            # StarVLA's BF16 conversion includes the nonpersistent vision RoPE frequencies.
            # vLLM's default dtype alone leaves those frequencies in FP32.
            self.visual = VisionTower(vision_config).to(
                dtype=vllm_config.model_config.dtype
            )

    ModelRegistry.register_model("StarVLAQwen3VL", StarVLAQwen3VL)

    @register_model_loader("starvla_qwen_mmdit")
    class BackboneLoader(DefaultModelLoader):
        def get_all_weights(
            self, model_config, model
        ) -> Iterator[tuple[str, torch.Tensor]]:
            prefix = "qwen_vl_interface.model."
            self.counter_before_loading_weights = time.perf_counter()
            with safe_open(checkpoint, framework="pt") as weights:
                for name in weights.keys():
                    if name.startswith((prefix + "model.", prefix + "lm_head.")):
                        yield name.removeprefix(prefix), weights.get_tensor(name)

    return LLM(
        model=base,
        hf_overrides={"architectures": ["StarVLAQwen3VL"]},
        load_format="starvla_qwen_mmdit",
        runner="pooling",
        convert="embed",
        pooler_config=PoolerConfig(task="token_embed", use_activation=False),
        dtype="bfloat16",
        max_model_len=max_len,
        max_num_seqs=8,
        # Use uncompiled decoder kernels for BF16 token and action parity with StarVLA.
        enforce_eager=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=memory,
        mm_processor_cache_gb=0,
        limit_mm_per_prompt={"image": 4, "video": 0},
        skip_mm_profiling=True,
        distributed_executor_backend="uni",
    )


def _requests(batch, config, request_ids):
    from vllm.inputs.engine import mm_input
    from vllm.model_executor.models.qwen2_vl import _create_qwen2vl_field_factory
    from vllm.multimodal.inputs import MultiModalKwargsItems, PlaceholderRange

    token_ids, masks, grids, pixels, states = batch
    merge = config.vision_config.spatial_merge_size
    levels = len(config.vision_config.deepstack_visual_indexes)
    fields = _create_qwen2vl_field_factory(merge)

    def item(**features):
        return MultiModalKwargsItems.from_hf_inputs(features, fields(features))[
            "image"
        ][0]

    pixels = torch.from_numpy(pixels).view(torch.bfloat16)
    grids = iter(torch.from_numpy(grids))
    pixel_offset = 0
    for ids, mask, state in zip(token_ids, masks, states, strict=True):
        ids = ids[mask]
        state_offsets = np.flatnonzero(ids == config.robot_state_token_id)
        if len(state_offsets) != 1:
            raise ValueError(
                f"Expected one robot state token, got {len(state_offsets)}."
            )
        ranges, items = [], []
        for is_image, group in itertools.groupby(
            enumerate(ids), lambda pair: pair[1] == config.image_token_id
        ):
            if not is_image:
                continue
            offsets = [index for index, _ in group]
            grid = next(grids)
            count = int(grid.prod())
            if count != len(offsets) * merge**2:
                raise ValueError(
                    f"Image grid {grid.tolist()} does not match {len(offsets)} tokens."
                )
            items.append(
                item(
                    image_grid_thw=grid[None],
                    pixel_values=pixels[pixel_offset : pixel_offset + count],
                )
            )
            ranges.append(PlaceholderRange(offsets[0], len(offsets)))
            pixel_offset += count

        # One merged patch has exactly the M-RoPE position of a text token.
        # Zero DeepStack residuals keep the state out of the visual residual stream.
        state_features = torch.nn.functional.pad(
            torch.from_numpy(state).view(torch.bfloat16), (0, levels * len(state))
        )
        pos = int(state_offsets[0])
        insert_at = sum(r.offset < pos for r in ranges)
        ranges.insert(insert_at, PlaceholderRange(pos, 1))
        items.insert(
            insert_at,
            item(
                image_grid_thw=torch.tensor([[1, merge, merge]]),
                image_embeds=state_features[None],
            ),
        )
        request_id = str(next(request_ids))
        yield (
            request_id,
            mm_input(
                ids.tolist(),
                MultiModalKwargsItems({"image": items}),
                {"image": [f"{request_id}-{i}" for i in range(len(items))]},
                {"image": ranges},
            ),
        )
    if pixel_offset != len(pixels) or next(grids, None) is not None:
        raise ValueError("Image grids and prompt placeholders have different lengths.")


def _serve(
    connection: Connection,
    checkpoint: str,
    base: str,
    memory: float,
    max_len: int,
    vision_attention: str,
) -> None:
    from vllm import PoolingParams

    engine = None
    sequence = itertools.count()
    try:
        while True:
            try:
                batch = connection.recv()
            except EOFError:
                return
            try:
                if engine is None:
                    engine = _make_engine(
                        checkpoint, base, memory, max_len, vision_attention
                    )
                config = engine.llm_engine.model_config.hf_config
                ids = []
                for request_id, prompt in _requests(batch, config, sequence):
                    ids.append(request_id)
                    engine.llm_engine.add_request(
                        request_id,
                        prompt,
                        PoolingParams(task="token_embed", use_activation=False),
                    )
                outputs = engine.wait_for_completion(use_tqdm=False)
                by_id = {
                    o.request_id: o.outputs.data.to(torch.bfloat16)
                    .contiguous()
                    .view(torch.int16)
                    .cpu()
                    .numpy()
                    for o in outputs
                }
                connection.send([by_id[key] for key in ids])
            except Exception:
                connection.send(traceback.format_exc())
                return
    finally:
        if engine is not None:
            engine.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    checkpoint, base, memory, max_len, vision_attention, fd = sys.argv[1:]
    with Connection(int(fd)) as connection:
        _serve(
            connection, checkpoint, base, float(memory), int(max_len), vision_attention
        )
