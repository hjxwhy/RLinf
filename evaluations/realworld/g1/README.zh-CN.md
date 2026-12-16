# G1 双机启动

GPU 服务器运行 Ray Head 和 StarVLA 推理，robot-1 读取相机与关节状态，在本机网页控制推理和下发。[English](README.md)

## 启动顺序

两台机器都需要这份 RLinf 代码。保留前两个终端，评测退出后可以只重跑第 3 步。已启动的 Ray 节点可以跳过相应步骤。

**1. GPU 服务器，终端 A**。启动 Ray Head，使用当前联调环境的依赖和令牌。

```bash
cd /home/jensen/codes/RLinf
export G1_RUNTIME_DIR=/tmp/g1live.8H2e0m3V
export G1_GPU_PYTHONPATH="$G1_RUNTIME_DIR/pkg:/tmp/g1-eval-deps:/tmp/g1-eval-sim"
bash evaluations/realworld/g1/gpu.sh --head-only
```

**2. robot-1**。先连接内网，确认 `ip -br -4 addr` 能看到 `10.20.21.26`。如果地址变了，在两端设置相同的 `G1_ROBOT_IP`。保持相机推流服务运行。

```bash
cd /home/unitree/jensen/RLinf
export G1_RUNTIME_DIR=/tmp/g1live.8H2e0m3V
bash evaluations/realworld/g1/join.sh
```

**3. GPU 服务器，终端 B**。等 robot-1 加入后，加载 100k 权重并启用 RTC。检查启动日志，确认 `runner.rtc.enabled` 为 `true`，`rollout.model.action_head_graph` 为 `fp32`。无论是否启用 RTC，脚本都会为动作头开启 FP32 CUDA Graph。

```bash
cd /home/jensen/codes/RLinf
export G1_RUNTIME_DIR=/tmp/g1live.8H2e0m3V
export G1_GPU_PYTHONPATH="$G1_RUNTIME_DIR/pkg:/tmp/g1-eval-deps:/tmp/g1-eval-sim"
bash evaluations/realworld/g1/gpu.sh --rtc
```

省略 `--rtc` 会按完整动作块推理。只看预测时，加上 `--observe-only` 禁用真机下发。切换模式前先退出当前评测。

## 在 robot-1 上操作

评测创建环境后，在 robot-1 打开 [控制台](http://127.0.0.1:8765)。单独运行 `join.sh` 只会加入 Ray。可以用 `bash evaluations/realworld/robot_dashboard.sh status` 查看会话状态。

- 填写任务指令，点击“应用指令”和“开始推理”。默认只预览预测，支持暂停和继续。
- “初始化姿态”会移动双臂并张开夹爪。确认“开启真机下发”或“允许模型接管”后，模型才会控制机器人。
- “停止下发并回位”会让双臂回位并保持，夹爪张开，预测继续。“停止推理并回位”还会停止预测。两个按钮都会触发运动。
- “退出客户端”结束本次评测。只要两个 Ray 节点仍在线，下一次从第 3 步开始。

## 更换机器或运行环境

在启动前用环境变量覆盖 [集群配置](cluster.env)。Ray 默认连接 `10.20.19.97:27679`，机器人通过 `enx9c69d37c264d` 访问 DDS，相机地址为 `192.168.123.164:5555`。

GPU 端默认使用 `$HOME/codes/starVLA/.venv`，权重路径见 [gpu.sh](gpu.sh)。可以设置 `G1_GPU_VENV`、`G1_CHECKPOINT`、`G1_BASE_VLM` 和 `G1_UNNORM_KEY`。当前归一化键为 `410_g1_without_ir_rec`。机器人端默认使用项目的 `.venv`，需要安装兼容的 `g1_deploy`。

上述 `/tmp` 路径仅适用于本次联调环境，重启后可能被清理。使用已装齐依赖的虚拟环境时，省略 `G1_GPU_PYTHONPATH`。两端使用相同版本的 Ray，并将同一份私有令牌放在各自的 `$G1_RUNTIME_DIR/token`，或通过 `G1_TOKEN_FILE` 指定路径。运行目录默认为 `$HOME/.local/share/rlinf/g1`。令牌放在仓库外。
