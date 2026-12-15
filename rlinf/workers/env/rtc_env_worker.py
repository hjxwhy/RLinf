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
from rlinf.scheduler import Channel
from rlinf.scheduler.collective import AsyncRouteWork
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

        env_type = self.eval_assignment.cfg.env_type
        chunk_pause_seconds = float(rtc_cfg.get("chunk_pause_seconds", 0.0))
        inject_delay_ms = float(rtc_cfg.get("inject_delay_ms", 0.0))
        fixed_delay_steps = int(rtc_cfg.get("fixed_delay_steps", 0))

        if SupportedEnvType(env_type) is SupportedEnvType.REAL:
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
            env_infos={"restart_policy": True}
            if isinstance(infos, dict) and np.any(infos.get("restart_policy", False))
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
        )
        return self._maybe_rewrite_eval_chunk_gripper(chunk_actions)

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

        for eval_rollout_epoch in range(first_epoch, self.eval_rollout_epoch):
            if cooperative and self.should_stop:
                return {}
            if eval_rollout_epoch < 0:
                extracted_obs = get_env_attr(env, "get_warmup_observation")()
                infos = {}
            else:
                env.is_start = True
                extracted_obs, infos = env.reset()
                if self._eval_client is not None and np.any(
                    infos.get("operator_truncated", False)
                ):
                    return {}
            env_output = EnvOutput(
                obs=extracted_obs,
                final_obs=(
                    infos["final_observation"] if "final_observation" in infos else None
                ),
            )

            chunk_id = 0
            episode_step = 0
            episode_success = False
            episode_done = False
            delay_buffer = deque([initial_delay_steps], maxlen=delay_buffer_size)

            rtc_response = bootstrap_policy(env_output)
            if rtc_response is None:
                return {}
            if eval_rollout_epoch < 0:
                continue
            current_chunk_actions = self._prepare_rtc_actions(rtc_response)
            on_chunk = get_env_attr(env, "on_action_chunk_begin")
            if on_chunk is not None:
                on_chunk()
            current_chunk_index = 0
            current_chunk_len = current_chunk_actions.shape[1]
            pending_rtc_response = None
            request_start_step = 0

            while episode_step < max_eval_steps:
                if cooperative and self.should_stop:
                    return {}
                if self.eval_chunk_pause_seconds > 0:
                    step_start = time.time()

                # A local mode change invalidates both queued actions and RTC history.
                if env_output.env_infos and env_output.env_infos.get("restart_policy"):
                    if pending_rtc_response is not None:
                        if (
                            self._wait_for_response(pending_rtc_response, cooperative)
                            is None
                        ):
                            return {}
                    delay_buffer.clear()
                    delay_buffer.append(initial_delay_steps)
                    rtc_response = bootstrap_policy(env_output)
                    if rtc_response is None:
                        return {}
                    current_chunk_actions = self._prepare_rtc_actions(rtc_response)
                    if on_chunk is not None:
                        on_chunk()
                    current_chunk_index = chunk_id = 0
                    current_chunk_len = current_chunk_actions.shape[1]
                    pending_rtc_response = None

                if pending_rtc_response is not None and pending_rtc_response.done():
                    rtc_response = pending_rtc_response.wait()
                    observed_delay_steps = max(episode_step - request_start_step, 0)
                    delay_buffer.append(observed_delay_steps)
                    current_chunk_actions = self._prepare_rtc_actions(rtc_response)
                    if on_chunk is not None:
                        on_chunk()
                    current_chunk_len = current_chunk_actions.shape[1]
                    current_chunk_index = observed_delay_steps
                    pending_rtc_response = None
                    chunk_id = rtc_response.chunk_id

                if current_chunk_index >= current_chunk_len and rtc_cfg.get(
                    "stop_on_chunk_exhaustion", False
                ):
                    # Repeating a velocity command would keep a mobile base moving.
                    if cooperative:
                        get_env_attr(self.eval_env_list[stage_id], "request_stop")()
                    raise TimeoutError(
                        f"RTC chunk {chunk_id} exhausted after {current_chunk_len} steps "
                        "without a fresh action."
                    )

                if (
                    pending_rtc_response is None
                    and current_chunk_index >= min_exec_horizon
                ):
                    predicted_delay_steps = int(max(delay_buffer))
                    # Request the next chunk without blocking control execution.
                    pending_rtc_response = self._submit_rtc(
                        rollout_channel,
                        input_channel,
                        RTCRequest(
                            obs=self._copy_rtc_obs(
                                self._eval_policy_obs_spec.apply(
                                    env_output.to_dict()["obs"]
                                )
                            ),
                            request_type="replan",
                            executed_horizon=current_chunk_index,
                            predicted_delay_steps=predicted_delay_steps,
                            chunk_id=chunk_id + 1,
                        ),
                    )
                    request_start_step = episode_step

                action_index = current_chunk_index
                if action_index >= current_chunk_len:
                    action_index = current_chunk_len - 1

                env_action = current_chunk_actions[:, action_index]
                env_output, env_info = self._evaluate_rtc_action(env_action, stage_id)

                for key, value in env_info.items():
                    eval_metrics[key].append(value)
                episode_success = episode_success or self._success_from_info(env_info)

                episode_step += 1
                current_chunk_index += 1

                episode_done = env_output.dones is not None and bool(
                    env_output.dones.any()
                )

                if self.eval_chunk_pause_seconds > 0:
                    step_elapsed = time.time() - step_start
                    remaining = self.eval_chunk_pause_seconds - step_elapsed
                    if remaining > 0:
                        time.sleep(remaining)

                if episode_done:
                    break

            if cooperative:
                get_env_attr(self.eval_env_list[stage_id], "request_stop")()
            if pending_rtc_response is not None:
                if self._wait_for_response(pending_rtc_response, cooperative) is None:
                    return {}
                pending_rtc_response = None

            if not episode_done:
                existing_keys = set(eval_metrics.keys())
                default_values = {
                    "success_once": 0.0,
                    "return": 0.0,
                    "episode_len": float(episode_step),
                    "reward": 0.0,
                    "intervened_once": 0.0,
                    "intervened_steps": 0.0,
                    "success_no_intervened": 0.0,
                }
                for key in existing_keys:
                    value = default_values.get(key, 0.0)
                    eval_metrics[key].append(torch.tensor([value], dtype=torch.float32))
            self.finish_rollout(mode="eval")
            if stop_eval_on_success and episode_success:
                break

        if self._eval_client is None:
            self.send_rtc_request(
                rollout_channel, RTCRequest(obs={}, request_type="stop")
            )

        for stage_id in range(self.stage_num):
            if self.eval_enable_offload and hasattr(
                self.eval_env_list[stage_id], "offload"
            ):
                self.eval_env_list[stage_id].offload()

        for key, value in eval_metrics.items():
            eval_metrics[key] = torch.cat(value, dim=0).contiguous().cpu()

        return {**eval_metrics, **self.eval_assignment.scoped(eval_metrics)}
