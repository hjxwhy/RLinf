# 在一台 GPU 服务器上为一台或两台 G1 运行推理

GPU 服务器运行 Ray Head 和 StarVLA 推理，robot-1 读取相机与关节状态，在本机控制台控制推理和下发。[English](README.md)

## 启动单台机器人

两台机器都需要这份 RLinf 代码。保留前两个终端。已启动的 Ray 节点可以跳过相应步骤。

**1. GPU 服务器，终端 A**。启动 Ray 头节点。所有机器需使用相同版本的 Ray 和同一份私有令牌，详见[环境配置](#更换机器或运行环境)。

```bash
cd /home/jensen/codes/RLinf
bash evaluations/realworld/g1/gpu.sh --head-only
```

**2. robot-1**。先连接内网，确认 `ip -br -4 addr` 能看到 `10.20.21.26`。如果地址变了，在两端设置相同的 `G1_ROBOT_IP`。保持相机推流服务运行。

```bash
cd /home/unitree/jensen/RLinf
bash evaluations/realworld/g1/join.sh
```

**3. GPU 服务器，终端 B**。等 robot-1 加入后，加载默认的 50k 权重并启用 RTC。

```bash
cd /home/jensen/codes/RLinf
bash evaluations/realworld/g1/gpu.sh --rtc
```

省略 `--rtc` 会按完整动作块推理。只看预测时，加上 `--observe-only` 禁用真机下发。切换模式前先退出当前评测。

Qwen 主干网络默认使用 `G1_GPU_VENV` 指定的虚拟环境中的 vLLM。如需对比 eager 推理，启动前先执行 `export G1_BACKBONE_BACKEND=eager`。无论选择哪种后端、是否启用 RTC，动作头都默认使用 FP32 CUDA Graph。

在终端 B 运行 `bash evaluations/realworld/g1/gpu.sh --observe-only`，用默认的 FP32 预览预测结果。退出评测后，在命令开头加上 `G1_ACTION_HEAD_GRAPH=tf32` 再跑一次。TF32 可能改变预测指令，开启真机下发前先在控制台对比两次的结果。

## 同时为 robot-1 和 robot-2 推理

沿用第 1 步的 Ray Head。第 2 步改为在两台已配置的机器人上分别执行 `cd /home/unitree/jensen/RLinf && bash joint.sh`。这两个本地脚本分别使用节点编号 1 和 2。仓库中的 `g1/join.sh` 固定使用编号 1。没有本地脚本时，使用 [join_robot.sh](../join_robot.sh) 并分别指定 `--node-rank 1` 和 `--node-rank 2`。

两台机器人都加入后，在终端 B 启动双机推理预览。两台机器人共享同一个推理服务，各自在本机控制台开始和暂停推理。此命令禁用真机下发。

```bash
bash evaluations/realworld/g1/gpu.sh --robots 2 --rtc --observe-only
```

启用 `--rtc` 或只有一个会话时，服务器收到请求就立即推理。双机同步评测或采集时，服务器收到第一个请求后最多等 3 毫秒。第二个请求一到，就合批推理。

评测和采集时，每台机器人都会对相机图像做无损压缩，并记录往返、排队和推理耗时。同步模式还会分别记录主干网络和动作头耗时。估算的传输耗时包含序列化和回包处理时间。

GPU 端按节点编号分配 DDS 网卡。robot-1 使用 `G1_DDS_INTERFACE`，robot-2 使用 `G1_ROBOT_2_DDS_INTERFACE`（默认 `enx9c69d38a75a7`）。两台机器通过各自的有线网络访问同一地址 `192.168.123.164:5555` 的本地相机。省略 `--robots` 时仅使用 robot-1。

## 采集真机数据并标注结果

等两台机器人都加入 Ray 后，在终端 B 启动采集。只采集 robot-1 时，省略 `--robots 2`。

```bash
bash evaluations/realworld/g1/gpu.sh --robots 2 --collect
```

采集采用同步动作块。请勿同时使用 `--rtc`。只需检查连接时，加上 `--observe-only`，机器人不会下发或记录动作。

按下文说明在控制台授权真机下发。关闭下发或暂停后，点击“成功”或“失败”，再开始下一次执行或退出客户端。每段执行只能标注一次。最后一步的奖励按标注结果计算，成功为 1，失败为 0。未标注的片段按截断处理。采集期间模型权重保持不变。

服务器把数据写入 `logs/<run>/episodes/<session>/<episode>/`。每个 NPZ 文件保存模型预测、实际下发的指令、每步前后的状态反馈、执行耗时和动作块首尾的相机图像。下发后读到反馈只能说明控制器返回了数据，不能据此判断机器人是否到位。预览、初始化和回位动作都不计入。worker 突然离线时，服务器只能保留已收到的动作块。

数据目录中出现 `outcome.json` 后，从 `rlinf.data.storage.replay.robot` 导入 `RobotReplay`，将该目录传给 `RobotReplay.read(path)`。迭代器按实际执行长度返回动作块，每步都带有奖励、终止和截断标记。上一级目录的 `session.json` 记录机器人节点编号和 checkpoint 路径。

### 用 PICO 接管并保存 DAgger 数据

两端使用同一版代码。Ray 已启动时，在机器人上用头显当前的 IPv4 地址启动桥接服务，保持终端打开。示例地址需要按实际情况替换。默认使用 `~/miniconda3/envs/tv/bin/python`，可用 `G1_PICO_PYTHON` 指定安装了 TeleVuer 的解释器。

```bash
bash evaluations/realworld/g1/pico.sh 192.168.123.106
```

在 GPU 服务器上启动固定权重推理。该环境需要安装 LeRobot。若机器人上的 Ray 使用另一份代码，可在 GPU 端设置 `G1_ROBOT_PYTHONPATH` 指向机器人上更新后的仓库。

```bash
bash evaluations/realworld/g1/gpu.sh --pico
```

`--pico` 已包含 `--collect`，不支持 `--rtc` 或 `--observe-only`。头显连接桥接服务并进入 VR 后，先松开两侧握把，再按下文操作控制台。左右握把独立接管对应手臂，扳机控制夹爪。两侧都松开时，模型根据最新观测重新推理。

GPU 端保留 NPZ，并按每段一个分片写入 `logs/<run>/online_lerobot/rank_0/id_<n>/`。每个执行帧包含动作前的三路图像和状态、40 维指令、`intervene_flag` 和按左右手排列的 `intervention_mask`。短暂纠正也会保存。标注后末帧的 `done` 为真，未标注退出时整段的 `done` 为假，`outcome.json` 中的 `success` 为 `null`。`outcome.json` 的 `lerobot` 字段给出相对本次运行目录的分片路径。采集不会启动训练。

## 在机器人上操作

评测创建环境后，在每台机器人上打开 [控制台](http://127.0.0.1:8765)。单独运行 `join.sh` 只会加入 Ray。可以用 `bash evaluations/realworld/robot_dashboard.sh status` 查看会话状态。

- 填写任务指令，点击“应用指令”和“开始推理”。默认只预览预测，支持暂停和继续。
- “初始化姿态”会移动双臂并张开夹爪。确认“开启真机下发”或“允许模型接管”后，模型才会控制机器人。
- “停止下发并回位”会让双臂回位并保持，夹爪张开，预测继续。“停止推理并回位”还会停止预测。两个按钮都会触发运动。即使两台机器人都停止推理，worker 也会继续运行，模型仍在显存中。
- “退出客户端”结束当前机器人的会话。最后一个会话退出后，本次评测或采集随之结束。只要 Ray 节点仍在线，下一次从第 3 步开始。

## 配置强化学习训练的数据传输

训练 Hugging Face 策略时，在原有的[同步训练](../../../examples/embodiment/run_realworld.sh)或[异步训练](../../../examples/embodiment/run_realworld_async.sh)命令末尾加上 `+transport=realworld`。G1 的 Qwen MMDiT 策略仅支持推理。

在推理服务器和机器人上安装 `zstandard`。流水线设为一个阶段，环境 worker 数应大于或等于 rollout worker 数。

新建集群时，用 `bash ray_utils/realworld/start_head.sh` 替换 `ray start --head`，保留原有 Ray 参数，即可提高单次 RPC 能直接携带的数据量。头节点启动后，修改[传输配置](../../../examples/embodiment/config/transport/realworld.yaml)无法调整这一上限。

收到第一个请求后，rollout 最多再等 3 毫秒，将兼容的请求合成一批。设置 `rollout.batch_window_ms=0` 可逐个处理请求。每个训练步都要收齐所有环境 worker 的数据，训练期间请保持所有 worker 在线。

## 更换机器或运行环境

在启动前用环境变量覆盖 [集群配置](cluster.env)。Ray 默认连接 `10.20.19.97:27679`，机器人通过 `enx9c69d37c264d` 访问 DDS，相机地址为 `192.168.123.164:5555`。

GPU 端默认使用 `$HOME/codes/starVLA/.venv`，权重路径见 [gpu.sh](gpu.sh)。可以设置 `G1_GPU_VENV`、`G1_CHECKPOINT`、`G1_BASE_VLM` 和 `G1_UNNORM_KEY`。当前归一化键为 `410_g1_without_ir_rec`。机器人端默认使用项目的 `.venv`，需要安装兼容的 `g1_deploy`。

如需加载虚拟环境以外的 Python 包，在 GPU 端的两个终端中设置 `G1_GPU_PYTHONPATH`。将同一份 Ray 私有令牌保存在各台机器的 `$HOME/.local/share/rlinf/g1/token`。如需更改运行目录，设置 `G1_RUNTIME_DIR`。启动脚本默认读取 `$G1_RUNTIME_DIR/token`，也可用 `G1_TOKEN_FILE` 指定令牌路径。令牌放在仓库外。
