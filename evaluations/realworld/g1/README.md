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

During evaluation and collection, each robot sends losslessly compressed camera images and logs round-trip, queue and inference times. Synchronous runs also report backbone and action head times. The transport estimate includes serialization and reply handling.

The GPU launcher assigns DDS interfaces by rank. It uses `G1_DDS_INTERFACE` for robot-1 and `G1_ROBOT_2_DDS_INTERFACE` (default `enx9c69d38a75a7`) for robot-2. Each PC reaches its own camera at `192.168.123.164:5555` over a separate wired network. Omitting `--robots` selects robot-1 alone.

## Collect and label real episodes

After both robots join Ray, run this command in terminal B. For robot-1 alone, omit `--robots 2`.

```bash
bash evaluations/realworld/g1/gpu.sh --robots 2 --collect
```

Collection uses synchronous chunks. Leave out `--rtc`. Add `--observe-only` to check connectivity without sending commands or recording actions.

Use the dashboard controls below to authorize execution. Release control or pause, then choose **成功** or **失败** before starting another execution or closing the dashboard. Label each episode once. Success gives a final reward of 1 and failure gives 0. Unlabeled episodes end as truncated. Collection keeps the policy fixed.

The server writes to `logs/<run>/episodes/<session>/<episode>/`. Each NPZ file contains the prediction, published command fields, feedback before and after each step, execution timing and camera views at both ends of the chunk. A feedback read confirms that the controller returned data after publication. It cannot establish that the robot reached the target. The server skips previews, initialization and return motions. If a worker disappears, only chunks received by the head survive.

Read a finalized episode with `RobotReplay.read(path)` from `rlinf.data.storage.replay.robot`. Pass the directory containing `outcome.json`. The iterator returns variable-length chunks with per-step rewards and termination and truncation flags. The parent directory's `session.json` records the robot node rank and checkpoint path.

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

The GPU server keeps the NPZ files and writes one LeRobot shard per episode under `logs/<run>/online_lerobot/rank_0/id_<n>/`. Each executed step includes three pre-action views, state, the 40-dimensional command, `intervene_flag` and a left/right `intervention_mask`. Even brief corrections are recorded. Labeled episodes have `done` on the last frame. Unlabeled episodes keep `done` false throughout and `success` null in `outcome.json`. Its `lerobot` field gives the shard path relative to the run directory. Collection runs without training.

## Use the dashboard on each robot

Open the [dashboard](http://127.0.0.1:8765) on each robot PC once the evaluation creates the environment. Running `join.sh` alone only joins Ray. Check the session with `bash evaluations/realworld/robot_dashboard.sh status`.

- Enter the task, click **应用指令**, then **开始推理**. Predictions start in preview mode. You can pause and resume.
- **初始化姿态** moves both arms and opens the grippers. Model control requires confirmation through **开启真机下发** or **允许模型接管**.
- **停止下发并回位** returns the arms to the initial pose, holds them there and opens both grippers while predictions continue. **停止推理并回位** also stops predictions. Both actions move the robot. Even when both robots stop inference, the workers stay ready and the model stays loaded.
- **退出客户端** ends the current robot's session. The last exit ends the run, including collection. If all Ray nodes are still online, repeat step 3 to start another run.

## Configure transport for RL training

To train a Hugging Face policy, append `+transport=realworld` to your [synchronous](../../../examples/embodiment/run_realworld.sh) or [asynchronous](../../../examples/embodiment/run_realworld_async.sh) training command. The G1 Qwen MMDiT policy supports inference only.

Install `zstandard` on the rollout and robot machines. Use one pipeline stage and at least as many environment workers as rollout workers.

For a new cluster, use `bash ray_utils/realworld/start_head.sh` in place of `ray start --head` with your usual Ray arguments to raise the inline RPC limits. The [transport profile](../../../examples/embodiment/config/transport/realworld.yaml) cannot change these limits on a running head.

Training groups compatible requests for up to 3 ms after the first arrives. Set `rollout.batch_window_ms=0` to serve each immediately. Keep all workers connected. Each training step requires data from every environment worker.

## Use another machine or environment

Override the [cluster settings](cluster.env) in your shell before launch. Ray uses `10.20.19.97:27679`, DDS uses `enx9c69d37c264d` on robot-1, and the camera publisher runs at `192.168.123.164:5555`.

The GPU server uses `$HOME/codes/starVLA/.venv` and the checkpoint paths in [gpu.sh](gpu.sh). Override them with `G1_GPU_VENV`, `G1_CHECKPOINT` and `G1_BASE_VLM`. The default `G1_UNNORM_KEY` is `410_g1_without_ir_rec`. Install a compatible `g1_deploy` package in the robot PC's RLinf `.venv`.

Set `G1_GPU_PYTHONPATH` in both GPU terminals if you need extra Python packages outside the virtual environment. Put the same private Ray token in `$HOME/.local/share/rlinf/g1/token` on each host. To change the runtime directory, set `G1_RUNTIME_DIR`. The launcher reads `$G1_RUNTIME_DIR/token` unless you set `G1_TOKEN_FILE`. Keep the token outside the repository.
