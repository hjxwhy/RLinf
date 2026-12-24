# Run inference for one or two G1 robots on one GPU server

Run Ray and StarVLA on the GPU server. Use the local dashboard on robot-1 to preview predictions and control execution. [中文](README.zh-CN.md)

## Start with one robot

Use the same RLinf checkout on both machines. Keep the first two terminals open. Skip either Ray startup step if that node is already running.

**1. GPU server, terminal A.** Start the Ray head. Use the same Ray version and private token on all machines. See [environment settings](#use-another-machine-or-environment).

```bash
cd /home/jensen/codes/RLinf
bash evaluations/realworld/g1/gpu.sh --head-only
```

**2. Robot PC.** Connect to the private network and check that `ip -br -4 addr` lists `10.20.21.26`. If the address changed, set `G1_ROBOT_IP` on both machines. Keep the camera publisher running.

```bash
cd /home/unitree/jensen/RLinf
bash evaluations/realworld/g1/join.sh
```

**3. GPU server, terminal B.** Once robot-1 joins, load the default 50k checkpoint with RTC enabled.

```bash
cd /home/jensen/codes/RLinf
bash evaluations/realworld/g1/gpu.sh --rtc
```

Omit `--rtc` to execute full action chunks. Add `--observe-only` to disable robot commands for the entire run. Exit the current evaluation before switching modes.

By default, the Qwen backbone runs with vLLM from the virtual environment specified by `G1_GPU_VENV`. To compare with eager inference, run `export G1_BACKBONE_BACKEND=eager` before launch. Both backends default to FP32 CUDA graphs for the action head with or without RTC.

To compare FP32 and TF32 predictions, run `bash evaluations/realworld/g1/gpu.sh --observe-only` in terminal B. Exit the evaluation, then repeat with `G1_ACTION_HEAD_GRAPH=tf32` before `bash`. TF32 can change the predicted commands. Compare both previews on the dashboard before enabling execution.

## Run robot-1 and robot-2 together

Keep the Ray head from step 1. For step 2, run `cd /home/unitree/jensen/RLinf && bash joint.sh` on each preconfigured robot PC. These machine-local scripts assign ranks 1 and 2 respectively. The repository's `g1/join.sh` always uses rank 1. If the local scripts are unavailable, use [join_robot.sh](../join_robot.sh) with `--node-rank 1` and `--node-rank 2` respectively.

Once both robots join, run the following command in terminal B. Both robots share one inference service. Each dashboard can start and pause inference independently. This command disables robot commands.

```bash
bash evaluations/realworld/g1/gpu.sh --robots 2 --rtc --observe-only
```

With `--rtc` or a single session, the server handles each request immediately. During synchronous evaluation and collection with two robots, it waits up to 3 ms after the first request and runs both together as soon as the second arrives.

Both modes compress camera images losslessly. Evaluation logs round-trip, queue and inference times. Synchronous evaluation also reports backbone and action head times.

The GPU launcher assigns DDS interfaces by rank. It uses `G1_DDS_INTERFACE` for robot-1 and `G1_ROBOT_2_DDS_INTERFACE` (default `enx9c69d38a75a7`) for robot-2. Each PC reaches its own camera at `192.168.123.164:5555` over a separate wired network. Omitting `--robots` selects robot-1 alone.

## Collect and label real episodes

After both robots join Ray, run this command in terminal B. For robot-1 alone, omit `--robots 2`.

```bash
bash evaluations/realworld/g1/gpu.sh --robots 2 --collect
```

Install LeRobot on the GPU host. Both `--collect` and its alias `--lerobot` run inference and send DAgger episodes to a collection actor. It saves the data without loading a training model or updating weights. Collection uses synchronous chunks and does not support `--rtc`. To check connectivity, run `--observe-only` on its own.

Authorize execution on each dashboard. Pause or release control, then choose **成功** or **失败** before enabling execution again. The actor saves only labeled executions. Preview, initialization and return motions are excluded.

If a robot disconnects, the other can continue collecting. Rejoin Ray with the same node rank, reopen the dashboard and authorize execution again. Recovery drops the disconnected robot’s unfinished episode. Use **退出客户端** on each connected robot to finish. A disconnected worker can still be waiting to rejoin.

The actor writes one shard per labeled episode under `logs/<run>/online_lerobot/rank_0/id_<n>/` by default. The directory rank identifies the collection actor. Each frame records the source worker in `env_rank`. Parquet files contain all three camera views. The final frame has `done` set and `is_success` records the episode label. Use `RobotReplay.read(path)` for older NPZ archives.

### Collect DAgger episodes with PICO

Use the same revision on both hosts. Once Ray is running, start the bridge on the robot PC and keep it open. Replace the example address with the headset's current IPv4 address. Set `G1_PICO_PYTHON` if your TeleVuer interpreter differs from `~/miniconda3/envs/tv/bin/python`.

```bash
bash evaluations/realworld/g1/pico.sh 192.168.123.106
```

On the GPU server, start inference with fixed weights. Install LeRobot in the GPU environment. If Ray on the robot uses a different checkout, set `G1_ROBOT_PYTHONPATH` on the GPU server to the updated repository path on the robot.

```bash
bash evaluations/realworld/g1/gpu.sh --pico
```

`--pico` includes `--collect` and requires synchronous execution feedback. Omit `--rtc` and `--observe-only`. Connect the headset to the bridge, enter VR and release both grips before using the dashboard below. Each grip takes over its arm independently. The trigger controls the gripper. Releasing both grips requests a new prediction from fresh observations.

Each executed step includes three pre-action views, state, the 40-dimensional command sent to the robot, `intervene_flag` and a left/right `intervention_mask`. Brief corrections and holds that span chunks are preserved. Use `--robots 2 --pico` to collect from two robots.

## Use the dashboard on each robot

Open the [dashboard](http://127.0.0.1:8765) on each robot PC once the evaluation creates the environment. Running `join.sh` alone only joins Ray. Check the session with `bash evaluations/realworld/robot_dashboard.sh status`.

- Enter the task, click **应用指令**, then **开始推理**. Predictions start in preview mode. You can pause and resume.
- **初始化姿态** moves both arms and opens the grippers. Model control requires confirmation through **开启真机下发** or **允许模型接管**.
- **停止下发并回位** returns the arms to the initial pose, holds them there and opens both grippers while predictions continue. **停止推理并回位** also stops predictions. Both actions move the robot. Even when both robots stop inference, the workers stay ready and the model stays loaded.
- **退出客户端** ends the current robot's session. The last exit ends the run, including collection. If all Ray nodes are still online, repeat step 3 to start another run.

## Fine-tune StarVLA with EXPO²-FT

This G1 adaptation combines [EXPO² action selection](https://arxiv.org/pdf/2612.09497#page=6) with [EXPO-FT visual replay](https://github.com/pd-perry/expo-ft). Each of three independent sets has a ResNetV2, a one-step editor and ten critics. The critics train their set's encoder on head and wrist views. Each set nominates one chunk, then all sets score the nominees. Only wrist poses and grippers receive edits.

### Train during robot sessions

Once the GPU head and both robots have joined Ray, run this on the GPU head. For one robot, use `--robots 1`. Add `--pico` before `--` for takeover with the PICO bridge.

```bash
bash evaluations/realworld/g1/gpu.sh --online-expo2-ft --robots 2 -- \
    ft.runner.max_steps=10 ft.runner.checkpoint=outputs/expo2_ft/online.pt
```

Both robots start in preview. Each labeled episode with a complete window triggers an update, even if the other robot is idle. Each robot returns the executed commands and observations to rollout. Rollout forwards predictions and feedback to the same Actor channel used by `--collect`. The learning actor uses the same LeRobot dataset and archive as the collection actor. It samples from memory and sends updated weights to rollout. The next prediction can use new weights mid-episode. The first update activates EXPO², so check the new predictions in preview before authorizing further commands.

By default the actor and rollout each load a model on GPU 0. For separate GPUs, start the head with both GPUs visible and `G1_HEAD_GPUS=2`, then run the command with `G1_ACTOR_GPU=1`. Set `ft.data.offline` to mix archived data with live replay. At the update limit, collection continues until the last session exits. To resume, set `ft.runner.resume=true` and increase `ft.runner.max_steps`. The live buffer starts empty.

### Train from an archive

Point `data.offline` at the `online_lerobot` directory from a labeled `--lerobot` or `--pico` run. Replace `<run>` below. The single-GPU learner runs without Ray or robot connections.

```bash
bash evaluations/realworld/g1/gpu.sh --train-expo2-ft \
    data.offline=logs/<run>/online_lerobot runner.max_steps=10
```

The learner samples complete 30-step windows of executed commands. It skips unlabeled episodes and unfinished shards. Both outcomes train the critics and editors. By default, the MMDiT decoder learns from all successful windows, including autonomous actions. With no successes, that update waits. Qwen stays frozen. See the [training config](../../../examples/embodiment/config/ft/expo2_ft.yaml) for the candidate count, batch size and optional trainable DiT blocks.

Keep the same base weights and `G1_UNNORM_KEY` for training and rollout. Append `runner.resume=true runner.max_steps=20` to continue to 20 total steps.

After the two robots join Ray, preview the saved weights without sending commands.

```bash
bash evaluations/realworld/g1/gpu.sh --robots 2 --observe-only \
    --expo2-ft outputs/expo2_ft/latest.pt
```

For standalone evaluation, to load new checkpoints between predictions, replace `--expo2-ft` with `--follow-expo2-ft` and use a path visible to both processes. A reload can occur mid-episode and increase latency. Check end-to-end timing in preview first. EXPO²-FT uses synchronous chunks and does not support `--rtc`.

## Configure transport for RL training

To train a Hugging Face policy, append `+transport=realworld` to your [synchronous](../../../examples/embodiment/run_realworld.sh) or [asynchronous](../../../examples/embodiment/run_realworld_async.sh) training command.

Install `zstandard` on the rollout and robot machines. Use one pipeline stage and at least as many environment workers as rollout workers.

For a new cluster, use `bash ray_utils/realworld/start_head.sh` in place of `ray start --head` with your usual Ray arguments to raise the inline RPC limits. The [transport profile](../../../examples/embodiment/config/transport/realworld.yaml) cannot change these limits on a running head.

Training groups compatible requests for up to 3 ms after the first arrives. Set `rollout.batch_window_ms=0` to serve each immediately. The default step-counted transport waits for all workers. G1 collection and online fine-tuning use independent elastic requests instead.

## Use another machine or environment

Override the [cluster settings](cluster.env) in your shell before launch. Ray uses `10.20.19.97:27679`, DDS uses `enx9c69d37c264d` on robot-1, and the camera publisher runs at `192.168.123.164:5555`.

The GPU server uses `$HOME/codes/starVLA/.venv` and the checkpoint paths in [gpu.sh](gpu.sh). Override them with `G1_GPU_VENV`, `G1_CHECKPOINT` and `G1_BASE_VLM`. The default `G1_UNNORM_KEY` is `410_g1_without_ir_rec`. Install a compatible `g1_deploy` package in the robot PC's RLinf `.venv`.

Set `G1_GPU_PYTHONPATH` in both GPU terminals if you need extra Python packages outside the virtual environment. Put the same private Ray token in `$HOME/.local/share/rlinf/g1/token` on each host. To change the runtime directory, set `G1_RUNTIME_DIR`. The launcher reads `$G1_RUNTIME_DIR/token` unless you set `G1_TOKEN_FILE`. Keep the token outside the repository.
