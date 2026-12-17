# Copyright 2025 The RLinf Authors.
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

"""Real-Time Control (RTC) env worker for embodied evaluation.

This subclass overrides the evaluation loop so that actions are executed
step-by-step while the next action chunk is requested asynchronously from the
rollout worker, hiding inference latency behind control execution.
"""

import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from omegaconf.omegaconf import DictConfig

from rlinf.data.schema.embodied_types import (
    EnvOutput,
    EnvTransition,
    RTCActionResponse,
    RTCRequest,
)
from rlinf.envs import SupportedEnvType
from rlinf.envs.action_utils import prepare_actions
from rlinf.envs.layout import EnvLayout
from rlinf.envs.utils import get_env_attr
from rlinf.scheduler import AsyncRouteWork, Channel
from rlinf.workers.env.env_worker import EnvWorker
from rlinf.workers.rollout.hf.eval_session import EvalWork


@dataclass
class _PendingReplan:
    """Keep the send acknowledgement off the control path and surface send failures."""

    request: AsyncRouteWork
    response: AsyncRouteWork

    def done(self) -> bool:
        if not self.request.done():
            return False
        # A failed send will never produce a response.
        self.request.wait()
        return self.response.done()

    def wait(self) -> RTCActionResponse:
        self.request.wait()
        return self.response.wait()


@dataclass
class RTCActionBuffer:
    """Track one uninterrupted sequence of RTC chunks and inference delays."""

    actions: torch.Tensor | np.ndarray
    chunk_id: int
    delays: deque[int]
    index: int = 0

    def replan_request(self, obs: dict[str, Any]) -> RTCRequest:
        """Predict delay from the slowest recent response."""
        return RTCRequest(
            obs=obs,
            request_type="replan",
            executed_horizon=self.index,
            predicted_delay_steps=max(self.delays),
            chunk_id=self.chunk_id + 1,
        )

    def replace(
        self, actions: torch.Tensor | np.ndarray, chunk_id: int, delay: int
    ) -> None:
        """Skip actions whose control steps elapsed during inference."""
        self.actions = actions
        self.chunk_id = chunk_id
        self.index = delay
        self.delays.append(delay)

    @property
    def exhausted(self) -> bool:
        """Return whether this chunk has run out of new actions."""
        return self.index >= self.actions.shape[1]

    def next_action(self) -> torch.Tensor | np.ndarray:
        """Advance the cursor, repeating the final action if allowed by the caller."""
        action = self.actions[:, min(self.index, self.actions.shape[1] - 1)]
        self.index += 1
        return action


class RTCEnvWorker(EnvWorker):
    """Env worker that drives real-time-control evaluation.

    Channel convention (same as the base class): ``input_channel`` carries
    data received from the rollout worker (RTC action responses) and
    ``rollout_channel`` carries data sent to the rollout worker (RTC
    requests).
    """

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        rtc_cfg = self.cfg.runner.get("rtc", {})
        self.eval_chunk_pause_seconds = float(rtc_cfg.get("chunk_pause_seconds", 0.0))
        self._assert_rtc_eval_supported()

    def _assert_rtc_eval_supported(self):
        rtc_cfg = self.cfg.runner.get("rtc", {})
        if not rtc_cfg.get("enabled", False):
            return
        if self.model_cfg.model_type not in {"openpi", "starvla_qwen_mmdit"}:
            raise ValueError(
                f"RTC evaluation requires openpi or starvla_qwen_mmdit, got {self.model_cfg.model_type}."
            )
        assert self.stage_num == 1, (
            "RTC real-world evaluation currently supports a single pipeline stage."
        )
        assert self.eval_num_envs_per_stage == 1, (
            "RTC real-world evaluation currently supports a single env per worker."
        )
        # The RTC rollout picks its delay model from env.eval.env_type.
        assert not EnvLayout.is_heterogeneous(self.cfg.env.eval), (
            "RTC evaluation needs a homogeneous env.eval, but env.eval.envs lists "
            f"{list(self.cfg.env.eval.envs)}."
        )

        from rlinf.envs import EnvRegistry

        env_type = self.eval_assignment.cfg.env_type
        env_dir = (
            self.eval_assignment.cfg.get("dir", None)
            or self.cfg.env.eval.get("dir", None)
            or self.cfg.env.get("dir", None)
            or ".rlinf"
        )
        chunk_pause_seconds = float(rtc_cfg.get("chunk_pause_seconds", 0.0))
        inject_delay_ms = float(rtc_cfg.get("inject_delay_ms", 0.0))
        fixed_delay_steps = int(rtc_cfg.get("fixed_delay_steps", 0))

        if (
            EnvRegistry.resolve_supported_env_type(env_type, env_dir=env_dir)
            is SupportedEnvType.REAL
        ):
            assert chunk_pause_seconds == 0.0, (
                f"RTC real-world evaluation: chunk_pause_seconds must be 0.0 "
                f"(real robot has real execution time), got {chunk_pause_seconds}."
            )
            assert fixed_delay_steps == 0, (
                f"RTC real-world evaluation: fixed_delay_steps must be 0 "
                f"(only available in simulation with chunk_pause_seconds), got {fixed_delay_steps}."
            )
        else:
            assert inject_delay_ms == 0.0, (
                f"RTC simulation evaluation: inject_delay_ms must be 0.0 "
                f"(use chunk_pause_seconds to simulate delay instead), got {inject_delay_ms}."
            )

    def send_rtc_request(
        self, rollout_channel: Channel, rtc_request: RTCRequest, mode: str = "eval"
    ) -> AsyncRouteWork | None:
        """Return a send handle for replans and finish bootstrap and stop sends inline."""
        assert mode == "eval", "RTC requests are only supported in eval mode."
        return self.send_to(
            group_name=self.cfg.rollout.group_name,
            channel=rollout_channel,
            data=rtc_request,
            async_op=rtc_request.request_type == "replan",
            mode=mode,
            tag="rtc",
            route_key=0,
            batch_size=self.cfg.env.eval.total_num_envs,
            split_fn=lambda data, sizes: [data],
        )

    def recv_rtc_response(
        self, input_channel: Channel, mode: str = "eval", async_op: bool = False
    ):
        """Receive an RTC action response from the mapped rollout worker."""
        assert mode == "eval", "RTC responses are only supported in eval mode."
        work = self.recv_from(
            group_name=self.cfg.rollout.group_name,
            channel=input_channel,
            tag=f"{mode}_rtc",
            route_key=0,
            async_op=True,
            batch_size=self.cfg.env.eval.total_num_envs,
            merge_fn=lambda items: items[0],
            infer_batch_size_fn=lambda data: 1,
        )
        if async_op:
            return work
        return work.wait()

    def _submit_rtc(
        self, rollout_channel: Channel, input_channel: Channel, request: RTCRequest
    ) -> AsyncRouteWork | _PendingReplan | EvalWork:
        if self._eval_client is not None:
            return self._eval_client.submit(request)
        send = self.send_rtc_request(rollout_channel, request)
        reply = self.recv_rtc_response(input_channel, async_op=True)
        return _PendingReplan(send, reply) if send is not None else reply

    def _wait_for_response(
        self, work: AsyncRouteWork | _PendingReplan | EvalWork, cooperative: bool
    ) -> RTCActionResponse | None:
        """Let closing an env interrupt an outstanding rollout receive."""
        while cooperative and not work.done():
            if self.should_stop:
                return None
            time.sleep(0.001)
        if cooperative and self.should_stop:
            return None
        return work.wait()

    def _copy_rtc_obs(self, obs):
        if isinstance(obs, torch.Tensor):
            return obs.clone()
        if isinstance(obs, dict):
            return {key: self._copy_rtc_obs(value) for key, value in obs.items()}
        if isinstance(obs, list):
            return [self._copy_rtc_obs(value) for value in obs]
        if isinstance(obs, tuple):
            return tuple(self._copy_rtc_obs(value) for value in obs)
        return obs

    def _maybe_rewrite_eval_chunk_gripper(self, chunk_actions):
        rewrite_chunk_gripper = bool(self.model_cfg.get("rewrite_chunk_gripper", False))
        if not rewrite_chunk_gripper:
            return chunk_actions

        # Keep the gripper command stable within a chunk. If the policy predicts
        # fewer than two open commands, close for the whole chunk; otherwiseopen.
        gripper = chunk_actions[..., -1]
        if isinstance(gripper, torch.Tensor):
            gripper_binary = (gripper > 0.5).to(dtype=gripper.dtype)
            zeros_count = (1.0 - gripper_binary).sum(dim=1, keepdim=True)
            final_gripper = (zeros_count < 2).to(dtype=gripper.dtype)
            chunk_actions[..., -1] = final_gripper
        else:
            gripper_np = np.asarray(gripper)
            gripper_binary = (gripper_np > 0.5).astype(gripper_np.dtype)
            zeros_count = (1.0 - gripper_binary).sum(axis=1, keepdims=True)
            final_gripper = (zeros_count < 2).astype(gripper_np.dtype)
            chunk_actions[..., -1] = final_gripper
        return chunk_actions

    def _evaluate_rtc_action(
        self, env_action: torch.Tensor | np.ndarray, stage_id: int
    ) -> tuple[EnvOutput, dict[str, Any]]:
        """Execute exactly one real-world action during RTC evaluation."""
        extracted_obs, step_reward, terminations, truncations, infos = (
            self.eval_env_list[stage_id].step(env_action)
        )

        env_info = {}
        dones = torch.logical_or(terminations, truncations)
        final_obs = (
            infos["final_observation"]
            if isinstance(infos, dict) and "final_observation" in infos
            else None
        )

        if isinstance(infos, dict):
            if dones.any():
                if "episode" in infos:
                    for key in infos["episode"]:
                        env_info[key] = infos["episode"][key].cpu()
                if "final_info" in infos:
                    final_info = infos["final_info"]
                    if "episode" in final_info:
                        for key in final_info["episode"]:
                            env_info[key] = final_info["episode"][key][dones].cpu()
        env_output = EnvOutput(
            obs=extracted_obs,
            final_obs=final_obs,
            env_infos={"restart_policy": infos["restart_policy"]}
            if isinstance(infos, dict) and "restart_policy" in infos
            else None,
            transition=EnvTransition(
                rewards=step_reward,
                dones=dones,
                terminations=terminations,
                truncations=truncations,
            ),
        )
        return env_output, env_info

    @staticmethod
    def _success_from_info(env_info: dict[str, Any]) -> bool:
        """Check whether an episode succeeded based on env_info keys."""
        for key in ("success_once", "success_at_end", "success"):
            value = env_info.get(key)
            if value is None:
                continue
            if isinstance(value, torch.Tensor):
                return bool(value.any().item())
            return bool(np.asarray(value).any())
        return False

    def _prepare_rtc_actions(self, rtc_response: RTCActionResponse):
        """Prepare and optionally rewrite gripper actions from an RTC response."""
        chunk_actions = prepare_actions(
            raw_chunk_actions=rtc_response.actions,
            env_type=self.eval_assignment.cfg.env_type,
            model_type=self.model_cfg.model_type,
            num_action_chunks=self.model_cfg.num_action_chunks,
            action_dim=self.model_cfg.action_dim,
            policy=self.model_cfg.get("policy_setup", None),
            wm_env_type=self.eval_assignment.cfg.get("wm_env_type", None),
            env_cfg=self.eval_assignment.cfg,
            env_dir=(
                self.eval_assignment.cfg.get("dir", None)
                or self.cfg.env.eval.get("dir", None)
                or self.cfg.env.get("dir", None)
                or ".rlinf"
            ),
        )
        actions = self._maybe_rewrite_eval_chunk_gripper(chunk_actions)
        on_chunk = get_env_attr(self.eval_env_list[0], "on_action_chunk_begin")
        if on_chunk is not None:
            on_chunk()
        return actions

    def _evaluate(
        self,
        input_channel: Channel,
        rollout_channel: Channel,
        cooperative: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run real-time-control evaluation.

        Args:
            input_channel: Channel carrying RTC action responses from the
                rollout worker.
            rollout_channel: Channel used to send RTC requests to the rollout
                worker.
            cooperative: Stop the robot before waiting for pending replans.
        """
        if self._eval_client is None and self.cfg.cluster.num_nodes > 1:
            # Ray transfers each CPU message without a collective per tensor.
            input_channel = Channel.connect(input_channel.name, None)
            rollout_channel = Channel.connect(rollout_channel.name, None)

        rtc_cfg = self.cfg.runner.get("rtc", {})
        min_exec_horizon = int(rtc_cfg.get("min_exec_horizon", 2))
        initial_delay_steps = int(rtc_cfg.get("initial_delay_steps", 1))
        delay_buffer_size = int(rtc_cfg.get("delay_buffer_size", 8))

        eval_metrics = defaultdict(list)
        stage_id = 0
        stop_eval_on_success = bool(
            self.cfg.runner.get("stop_eval_on_keyboard_success", False)
        )

        first_epoch = -1 if self.eval_assignment.cfg.get("warmup_policy", False) else 0
        env = self.eval_env_list[stage_id]
        policy_observation = get_env_attr(env, "policy_observation")
        max_eval_steps = self.cfg.env.eval.max_steps_per_rollout_epoch
        if self.eval_rollout_epoch > 0:
            self._set_eval_budget(max_eval_steps)

        def bootstrap_policy(output: EnvOutput) -> RTCActionResponse | None:
            bootstrap = self._submit_rtc(
                rollout_channel,
                input_channel,
                RTCRequest(
                    obs=self._eval_policy_obs_spec.apply(output.to_dict()["obs"]),
                    request_type="bootstrap",
                    executed_horizon=0,
                    predicted_delay_steps=initial_delay_steps,
                    chunk_id=0,
                ),
            )
            return self._wait_for_response(bootstrap, cooperative)

        stop_on_exhaustion = rtc_cfg.get("stop_on_chunk_exhaustion", False)
        for epoch in range(first_epoch, self.eval_rollout_epoch):
            if cooperative and self.should_stop:
                return {}
            if epoch < 0:
                warmup = EnvOutput(obs=get_env_attr(env, "get_warmup_observation")())
                if bootstrap_policy(warmup) is None:
                    return {}
                continue

            env.is_start = True
            obs, infos = env.reset()
            if np.any(infos.get("operator_truncated", False)):
                break
            output = EnvOutput(obs=obs, final_obs=infos.get("final_observation"))
            steps = 0
            done = False
            buffer = None
            episode_success = False
            pending = None
            request_start = 0

            while steps < max_eval_steps and not done:
                if cooperative and self.should_stop:
                    return {}
                if buffer is None:
                    # Drain the stale reply before reusing the transport for bootstrap.
                    if (
                        pending is not None
                        and self._wait_for_response(pending, cooperative) is None
                    ):
                        return {}
                    pending = None
                    response = bootstrap_policy(output)
                    if response is None:
                        return {}
                    buffer = RTCActionBuffer(
                        actions=self._prepare_rtc_actions(response),
                        chunk_id=response.chunk_id,
                        delays=deque([initial_delay_steps], maxlen=delay_buffer_size),
                    )

                if self.eval_chunk_pause_seconds > 0:
                    step_start = time.monotonic()
                if pending is not None and pending.done():
                    response = pending.wait()
                    buffer.replace(
                        self._prepare_rtc_actions(response),
                        response.chunk_id,
                        delay=steps - request_start,
                    )
                    pending = None

                if buffer.exhausted and stop_on_exhaustion:
                    # Repeating a velocity command would keep a mobile base moving.
                    if cooperative:
                        get_env_attr(env, "request_stop")()
                    raise TimeoutError(
                        f"RTC chunk {buffer.chunk_id} exhausted after {buffer.actions.shape[1]} steps "
                        "without a fresh action."
                    )

                if pending is None and buffer.index >= min_exec_horizon:
                    obs = output.to_dict()["obs"]
                    if policy_observation is not None:
                        obs = policy_observation(obs)
                    obs = self._eval_policy_obs_spec.apply(obs)
                    pending = self._submit_rtc(
                        rollout_channel,
                        input_channel,
                        buffer.replan_request(self._copy_rtc_obs(obs)),
                    )
                    request_start = steps

                output, info = self._evaluate_rtc_action(buffer.next_action(), stage_id)
                for key, value in info.items():
                    eval_metrics[key].append(value)
                episode_success = episode_success or self._success_from_info(info)
                done = bool(output.dones.any())
                if np.any((output.env_infos or {}).get("restart_policy", False)):
                    buffer = None
                else:
                    steps += 1

                if self.eval_chunk_pause_seconds > 0:
                    remaining = self.eval_chunk_pause_seconds - (
                        time.monotonic() - step_start
                    )
                    if remaining > 0:
                        time.sleep(remaining)

            if cooperative:
                get_env_attr(env, "request_stop")()
            if (
                pending is not None
                and self._wait_for_response(pending, cooperative) is None
            ):
                return {}

            if not done:
                for key, values in eval_metrics.items():
                    value = steps if key == "episode_len" else 0
                    values.append(torch.tensor([value], dtype=torch.float32))
            self.finish_rollout(mode="eval")
            if stop_eval_on_success and episode_success:
                break

        if self._eval_client is None:
            self.send_rtc_request(
                rollout_channel, RTCRequest(obs={}, request_type="stop")
            )

        return self._eval_results(eval_metrics)
