# Run a G1 evaluation on two machines

Run Ray and StarVLA on the GPU server. Use the local dashboard on robot-1 to preview predictions and control execution. [中文](README.zh-CN.md)

## Start the evaluation

Use the same RLinf checkout on both machines. Keep the first two terminals open. Skip either Ray startup step if that node is already running.

**1. GPU server, terminal A.** Start the Ray head with the dependencies and token from the current setup.

```bash
cd /home/jensen/codes/RLinf
export G1_RUNTIME_DIR=/tmp/g1live.8H2e0m3V
export G1_GPU_PYTHONPATH="$G1_RUNTIME_DIR/pkg:/tmp/g1-eval-deps:/tmp/g1-eval-sim"
bash evaluations/realworld/g1/gpu.sh --head-only
```

**2. Robot PC.** Connect to the private network and check that `ip -br -4 addr` lists `10.20.21.26`. If the address changed, set `G1_ROBOT_IP` on both machines. Keep the camera publisher running.

```bash
cd /home/unitree/jensen/RLinf
export G1_RUNTIME_DIR=/tmp/g1live.8H2e0m3V
bash evaluations/realworld/g1/join.sh
```

**3. GPU server, terminal B.** Once robot-1 joins, start the 100k checkpoint with RTC. Check that the startup log shows `runner.rtc.enabled` set to `true` and `rollout.model.action_head_graph` set to `fp32`. The launcher uses FP32 CUDA graphs for the action head with or without RTC.

```bash
cd /home/jensen/codes/RLinf
export G1_RUNTIME_DIR=/tmp/g1live.8H2e0m3V
export G1_GPU_PYTHONPATH="$G1_RUNTIME_DIR/pkg:/tmp/g1-eval-deps:/tmp/g1-eval-sim"
bash evaluations/realworld/g1/gpu.sh --rtc
```

Omit `--rtc` to execute full action chunks. Add `--observe-only` to disable robot commands for the entire run. Exit the current evaluation before switching modes.

## Use the dashboard on robot-1

Open the [dashboard](http://127.0.0.1:8765) on robot-1 once the evaluation creates the environment. Running `join.sh` alone only joins Ray. Check the session with `bash evaluations/realworld/robot_dashboard.sh status`.

- Enter the task, click **应用指令**, then **开始推理**. Predictions start in preview mode. You can pause and resume.
- **初始化姿态** moves both arms and opens the grippers. Model control requires confirmation through **开启真机下发** or **允许模型接管**.
- **停止下发并回位** returns the arms to the initial pose, holds them there and opens both grippers while predictions continue. **停止推理并回位** also stops predictions. Both actions move the robot.
- **退出客户端** ends the evaluation. Repeat step 3 while both Ray nodes stay online.

## Use another machine or environment

Override the [cluster settings](cluster.env) in your shell before launch. Ray uses `10.20.19.97:27679`, DDS uses `enx9c69d37c264d` on robot-1, and the camera publisher runs at `192.168.123.164:5555`.

The GPU server uses `$HOME/codes/starVLA/.venv` and the checkpoint paths in [gpu.sh](gpu.sh). Override them with `G1_GPU_VENV`, `G1_CHECKPOINT` and `G1_BASE_VLM`. The default `G1_UNNORM_KEY` is `410_g1_without_ir_rec`. Install a compatible `g1_deploy` package in the robot PC's RLinf `.venv`.

The example paths under `/tmp` belong to the current setup and may disappear after a reboot. Omit `G1_GPU_PYTHONPATH` when the GPU environment includes all dependencies. Use the same Ray version and private token on both machines. Put the token in `$G1_RUNTIME_DIR/token` or set `G1_TOKEN_FILE` on each host. The default runtime directory is `$HOME/.local/share/rlinf/g1`. Keep the token outside the repository.
