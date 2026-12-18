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

# Observation generation adapted from StarVLA (MIT). See the model package LICENSE.starvla.

"""Check the Unitree 90k policy against saved eager WBC server outputs."""

import gc
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.data.schema.embodied_types import RTCGuidanceContext
from rlinf.models import get_model
from rlinf.scheduler import Worker


def _random_rot6d(rng) -> np.ndarray:
    """A valid rot6d (first two columns of a random rotation matrix)."""
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    return R[:, :2].T.reshape(6)


def _make_obs(rng, h=240, w=320) -> dict:
    """Recreate the synthetic request used to record the WBC server output."""

    def img():
        return rng.integers(0, 255, size=(1, h, w, 3), dtype=np.uint8)

    left = np.concatenate([rng.normal(size=3) * 0.3, _random_rot6d(rng)]).astype(
        np.float32
    )
    right = np.concatenate([rng.normal(size=3) * 0.3, _random_rot6d(rng)]).astype(
        np.float32
    )
    obs = {
        "observation.images.cam_left_high": img(),
        "observation.images.cam_left_wrist": img(),
        "observation.images.cam_right_wrist": img(),
        "observation.state.left_ee_6d": left[None],
        "observation.state.right_ee_6d": right[None],
        "observation.state.left_gripper": np.array([[1.0]], dtype=np.float32),
        "observation.state.right_gripper": np.array([[1.0]], dtype=np.float32),
        "observation.state.lower_body": rng.normal(size=(1, 15)).astype(np.float32)
        * 0.05,
    }
    return obs


def _policy_obs(obs):
    images = [
        np.ascontiguousarray(obs[f"observation.images.{key}"][..., ::-1])
        for key in ("cam_left_high", "cam_left_wrist", "cam_right_wrist")
    ]
    states = np.concatenate(
        [
            obs[f"observation.state.{key}"]
            for key in (
                "left_ee_6d",
                "right_ee_6d",
                "left_gripper",
                "right_gripper",
                "lower_body",
            )
        ],
        axis=-1,
    )
    return {
        "main_images": torch.from_numpy(images[0]),
        "wrist_images": torch.from_numpy(np.stack(images[1:], axis=1)),
        "states": torch.from_numpy(states),
        "task_descriptions": [obs["instruction"]],
    }


@pytest.fixture
def unitree_cfg():
    if not os.getenv("STARVLA_MMDIT_CHECKPOINT"):
        pytest.skip("Requires Unitree QwenMMDiT weights and its CUDA runtime.")
    repo = Path(__file__).resolve().parents[2]
    cfg = OmegaConf.load(
        repo / "examples/embodiment/config/model/starvla_qwen_mmdit.yaml"
    )
    cfg.model_path = str(Path(os.environ["STARVLA_MMDIT_CHECKPOINT"]).absolute())
    cfg.base_vlm = os.getenv("STARVLA_MMDIT_BASE_VLM")
    return cfg


def test_unitree_wbc_inference_matches_starvla(unitree_cfg):
    """Replay regular, RTC and batched requests recorded from StarVLA 585dd40."""
    cfg = unitree_cfg
    rng = np.random.default_rng(42)
    # Replan on fresh observations, then start a new episode after exhausting the tail.
    cursors = [None, (7, 4), (2, 15), (28, 6), (30, 4), None]
    observations = [
        dict(_make_obs(rng), instruction="Pick up the object.") for _ in cursors
    ]

    with np.load(Path(__file__).with_name("starvla_unitree_90k.npz")) as reference:
        expected = reference["actions"]
        normalized = reference["normalized"]
        batch_expected = reference["batch"]
        delays = reference["delays"]
    policy = get_model(cfg)
    result = {}
    for i, (obs, cursor, delay) in enumerate(
        zip(observations, cursors, delays, strict=True)
    ):
        context = (
            None
            if cursor is None
            else RTCGuidanceContext(
                prev_model_actions=result["model_actions"],
                prev_anchor=result["rtc_anchor"],
                executed_horizon=cursor[0],
                delay_steps=cursor[1],
            )
        )
        torch.manual_seed(713 + i)
        actions, result = policy.predict_action_batch(
            _policy_obs(obs), rtc_context=context
        )
        assert result["guidance_applied"] == (delay > 0)
        np.testing.assert_array_equal(actions.numpy(), expected[i])
        np.testing.assert_array_equal(result["model_actions"][0].numpy(), normalized[i])

    first, second = (_policy_obs(obs) for obs in observations[:2])
    batch = {
        key: torch.cat((first[key], second[key]))
        for key in ("states", "main_images", "wrist_images")
    }
    batch["task_descriptions"] = (
        first["task_descriptions"] + second["task_descriptions"]
    )
    # RealWorldEnv stacks the left and right wrists as extra camera views.
    batch["extra_view_images"] = batch.pop("wrist_images")
    torch.manual_seed(811)
    actions, result = policy.predict_action_batch(batch)
    assert actions.shape == (2, cfg.num_action_chunks, cfg.action_dim)
    np.testing.assert_array_equal(result["model_actions"].numpy(), batch_expected)


def test_unitree_action_graph_replays_fresh_observations(unitree_cfg):
    """Compare graph replay against eager for RTC and right-padded batches."""
    rng = np.random.default_rng(42)
    observations = [
        _policy_obs(dict(_make_obs(rng), instruction="Pick up the object."))
        for _ in range(4)
    ]
    long_prompt = _policy_obs(
        dict(_make_obs(rng), instruction="Put the object into the basket on the left.")
    )
    # The same padded shape can have different valid key lengths in each row.
    for first, second in (
        (observations[0], observations[1]),
        (observations[0], long_prompt),
        (long_prompt, observations[0]),
        (observations[1], long_prompt),
    ):
        observations.append(
            {
                k: torch.cat([v, second[k]])
                if isinstance(v, torch.Tensor)
                else v + second[k]
                for k, v in first.items()
            }
        )
    precision = torch.get_float32_matmul_precision()

    def run(graph):
        unitree_cfg.action_head_graph = graph
        policy = get_model(unitree_cfg).to("cuda").eval()
        outputs = []
        try:
            for i, delay in enumerate((0, 0, 4, 2, 0, 0, 0, 0)):
                context = None
                if delay:
                    context = RTCGuidanceContext(
                        outputs[-1]["model_actions"],
                        7,
                        delay,
                        outputs[-1]["rtc_anchor"],
                    )
                torch.manual_seed(713 + i)
                _, result = policy.predict_action_batch(
                    observations[i], rtc_context=context
                )
                assert torch.get_float32_matmul_precision() == precision
                assert result["guidance_applied"] == bool(delay)
                outputs.append(result)
            if graph:
                action_model = policy.model.action_model
                assert len(action_model.graphs) == 4
                action_model.load_state_dict(action_model.state_dict())
                assert not action_model.graphs
                torch.manual_seed(713)
                _, reloaded = policy.predict_action_batch(observations[0])
                torch.testing.assert_close(
                    reloaded["model_actions"],
                    outputs[0]["model_actions"],
                    rtol=0,
                    atol=0,
                )
            return torch.cat([out["model_actions"] for out in outputs])
        finally:
            policy.model.close()

    reference = run(None)
    torch.testing.assert_close(run("fp32"), reference, rtol=0, atol=0)
    fast = run("tf32")
    assert (reference - fast).norm() / reference.norm() < 0.02


@pytest.mark.skipif(
    not os.getenv("STARVLA_VLLM_PYTHON"),
    reason="Requires the vLLM interpreter.",
)
def test_unitree_vllm_backbone_and_actions(unitree_cfg):
    cfg = unitree_cfg
    cfg.vllm_python = os.environ["STARVLA_VLLM_PYTHON"]
    rng = np.random.default_rng(42)
    first, second = [
        _policy_obs(dict(_make_obs(rng), instruction=instruction))
        for instruction in (
            "Pick up the object.",
            "Put the item on the table to the left of the basket.",
        )
    ]
    batch = {
        k: torch.cat([v, second[k]]) if isinstance(v, torch.Tensor) else v + second[k]
        for k, v in first.items()
    }
    changed_state = dict(first, states=first["states"] + 0.1)
    # Reuse the second prompt and RTC graph with different pixels and a shorter prefix.
    changed_cameras = dict(
        second,
        main_images=first["main_images"],
        wrist_images=None,
        extra_view_images=first["wrist_images"],
    )
    observations = (first, second, batch, changed_state, changed_cameras)
    delays = (0, 4, 0, 0, 2)

    def run(backend):
        cfg.backbone_backend = backend
        policy = get_model(cfg).to("cuda").eval()
        rows = []
        result = {}
        features = []

        def capture(module, args, kwargs, output):
            ids = kwargs["input_ids"]
            mask = kwargs["attention_mask"].bool()
            features.append(
                (ids.cpu(), mask.cpu(), output.hidden_states[-1][mask].float().cpu())
            )

        hook = policy.model.qwen_vl_interface.register_forward_hook(
            capture, with_kwargs=True
        )
        try:
            for i, (obs, delay) in enumerate(zip(observations, delays, strict=True)):
                context = None
                if delay:
                    context = RTCGuidanceContext(
                        result["model_actions"], 7, delay, result["rtc_anchor"]
                    )
                    _, anchors = policy._build_examples(obs)
                    prefix = policy._action_prefix(context, anchors).float().cpu()
                torch.manual_seed(713 + i)
                wbc, result = policy.predict_action_batch(obs, rtc_context=context)
                assert result["guidance_applied"] == bool(delay)
                if context is not None:
                    torch.testing.assert_close(
                        result["model_actions"][:, :delay], prefix, rtol=0, atol=0
                    )
                rows.append((wbc, result["model_actions"]))
        finally:
            hook.remove()
            if backend == "vllm":
                policy.model.close()
        return features, rows

    reference, actions = run("eager")
    gc.collect()
    # The vLLM subprocess needs the memory held by the eager allocator.
    Worker.torch_platform.empty_cache()
    actual, predicted = run("vllm")
    for (ids, mask, h), (other_ids, other_mask, v) in zip(
        reference, actual, strict=True
    ):
        torch.testing.assert_close(ids, other_ids)
        torch.testing.assert_close(mask, other_mask)
        cosine = torch.nn.functional.cosine_similarity(h, v)
        assert cosine.min() > 0.90
        assert cosine.mean() > 0.999
        assert torch.quantile(cosine, 0.01) > 0.99
        assert torch.linalg.vector_norm(v - h) / torch.linalg.vector_norm(h) < 0.04
    # Changing only state must first affect the trained state token, including its magnitude.
    delta = reference[3][2] - reference[0][2]
    observed = actual[3][2] - actual[0][2]
    changed = torch.any(delta != 0, dim=-1)
    torch.testing.assert_close(torch.any(observed != 0, dim=-1), changed)
    assert (
        torch.nn.functional.cosine_similarity(
            observed[changed][0], delta[changed][0], dim=0
        )
        > 0.99
    )
    for i, ((wbc, norm), (other_wbc, other_norm)) in enumerate(
        zip(actions, predicted, strict=True)
    ):
        assert (wbc - other_wbc).abs().mean() < 0.003
        assert (wbc - other_wbc).abs().max() < (0.05 if delays[i] else 0.01)
        assert (norm - other_norm).norm() / norm.norm() < 0.02
