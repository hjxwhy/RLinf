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

评测和采集都会对相机图像做无损压缩。评测会记录往返、排队和推理耗时。同步评测还会分别记录主干网络和动作头的耗时。

GPU 端按节点编号分配 DDS 网卡。robot-1 使用 `G1_DDS_INTERFACE`，robot-2 使用 `G1_ROBOT_2_DDS_INTERFACE`（默认 `enx9c69d38a75a7`）。两台机器通过各自的有线网络访问同一地址 `192.168.123.164:5555` 的本地相机。省略 `--robots` 时仅使用 robot-1。

## 采集真机数据并标注结果

等两台机器人都加入 Ray 后，在终端 B 启动采集。只采集 robot-1 时，省略 `--robots 2`。

```bash
bash evaluations/realworld/g1/gpu.sh --robots 2 --collect
```

在 GPU 端安装 LeRobot。用 `--collect` 或等价的 `--lerobot` 启动推理和采集。采集 Actor 只接收和保存 DAgger 轨迹，不加载训练模型，也不更新权重。采集使用同步动作块，不支持 `--rtc`。只检查连接时单独使用 `--observe-only`。

在每台机器人的控制台授权真机下发。暂停或停止下发后，先点击“成功”或“失败”，再授权下一次下发。采集 Actor 只保存已标注的执行记录，预览、初始化和回位动作不计入。

一台机器人掉线，另一台仍可继续采集。掉线的机器人用原节点编号重新加入 Ray 后，需要重新打开控制台并授权下发。恢复时会丢弃这台机器人未完成的轨迹。结束采集时，在每台机器人上点击“退出客户端”。掉线的 worker 可能仍在等待重连。

每段已标注的轨迹默认写入 `logs/<run>/online_lerobot/rank_0/id_<n>/`，其中 `rank_0` 是采集 Actor 的编号。每帧的 `env_rank` 标明来源 EnvWorker。三路图像保存在 Parquet 中。末帧的 `done` 为真，`is_success` 保存整段的标注。旧版 NPZ 仍可用 `RobotReplay.read(path)` 读取。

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

每个执行帧包含动作前的三路图像、状态、实际下发的 40 维指令、`intervene_flag` 和按左右手排列的 `intervention_mask`。短暂纠正和跨动作块接管都会保留。两台机器人同时采集时使用 `--robots 2 --pico`。

## 在机器人上操作

评测创建环境后，在每台机器人上打开 [控制台](http://127.0.0.1:8765)。单独运行 `join.sh` 只会加入 Ray。可以用 `bash evaluations/realworld/robot_dashboard.sh status` 查看会话状态。

- 填写任务指令，点击“应用指令”和“开始推理”。默认只预览预测，支持暂停和继续。
- “初始化姿态”会移动双臂并张开夹爪。确认“开启真机下发”或“允许模型接管”后，模型才会控制机器人。
- “停止下发并回位”会让双臂回位并保持，夹爪张开，预测继续。“停止推理并回位”还会停止预测。两个按钮都会触发运动。即使两台机器人都停止推理，worker 也会继续运行，模型仍在显存中。
- “退出客户端”结束当前机器人的会话。最后一个会话退出后，本次评测或采集随之结束。只要 Ray 节点仍在线，下一次从第 3 步开始。

## 用 EXPO²-FT 微调 StarVLA

G1 版本结合了 [EXPO² 的动作选择方法](https://arxiv.org/pdf/2612.09497#page=6)和 [EXPO-FT 的视觉回放训练方法](https://github.com/pd-perry/expo-ft)。三组网络各有一个 ResNetV2、一个单步动作编辑器和十个 critic。每组 critic 用头部和双腕图像训练本组的编码器。每组先提名一个动作块，再由三组共同评分。编辑器只调整双腕位姿和夹爪。

### 在线训练

两台机器人加入 Ray 后，在 GPU 节点启动在线训练。只有一台机器人时用 `--robots 1`。如需人工接管，先启动 PICO 桥接，再把 `--pico` 加在 `--` 前面。

```bash
bash evaluations/realworld/g1/gpu.sh --online-expo2-ft --robots 2 -- \
    ft.runner.max_steps=10 ft.runner.checkpoint=outputs/expo2_ft/online.pt
```

两台机器人都从预览模式开始。任意一台的轨迹标注完成且包含完整窗口，actor 就能训练，不用等另一台。每台机器人把实际下发的指令和观测回传给 Rollout。Rollout 将预测和执行反馈发到与 `--collect` 共用的 Actor Channel。训练 Actor 复用采集模式的 LeRobot 数据集和归档逻辑，从内存采样，更新后向 Rollout 同步权重。首次更新后启用 EXPO²，同一条轨迹的下一次推理也可能用到新权重。请先在预览中检查新预测，再授权下发指令。

默认 actor 和 rollout 各在 GPU 0 加载一份模型。双卡分开运行时，让 Ray 头节点能看到两张卡，启动头节点时设 `G1_HEAD_GPUS=2`，运行上面的命令时设 `G1_ACTOR_GPU=1`。用 `ft.data.offline` 指定要混采的历史归档。达到训练步数上限后，采集会持续到最后一台机器人退出。续训时加上 `ft.runner.resume=true` 并提高 `ft.runner.max_steps`，在线回放缓冲区会从空开始。

### 用归档数据离线训练

用 `--lerobot` 或 `--pico` 采集并标注轨迹后，把 `data.offline` 指向该次运行的 `online_lerobot` 目录。将下方的 `<run>` 换成实际目录名。单卡训练不需要启动 Ray 或连接机器人。

```bash
bash evaluations/realworld/g1/gpu.sh --train-expo2-ft \
    data.offline=logs/<run>/online_lerobot runner.max_steps=10
```

训练从实际下发的指令中抽取连续 30 步的完整窗口，跳过未标注的轨迹和未写完的分片。成功和失败轨迹都参与 critic 和编辑器训练。MMDiT 解码器默认学习成功轨迹的所有窗口，包括模型自主执行的动作。没有成功样本时，跳过这项更新。Qwen 始终冻结。候选数、批大小和可选的 DiT 微调层数见[训练配置](../../../examples/embodiment/config/ft/expo2_ft.yaml)。

训练和推理使用相同的基础权重和 `G1_UNNORM_KEY`。续训时追加 `runner.resume=true runner.max_steps=20`，累计训练到第 20 步。

两台机器人加入 Ray 后，先预览新权重的预测结果，禁用指令下发。

```bash
bash evaluations/realworld/g1/gpu.sh --robots 2 --observe-only \
    --expo2-ft outputs/expo2_ft/latest.pt
```

独立评测时如需在两次推理之间加载新权重，将 `--expo2-ft` 换成 `--follow-expo2-ft`，并确保训练和推理进程能访问同一文件。权重可能在一条轨迹中途切换，加载时会增加延迟。请先在预览模式下检查端到端耗时。EXPO²-FT 只支持同步动作块，不能与 `--rtc` 同用。

## 配置强化学习训练的数据传输

训练 Hugging Face 策略时，在原有的[同步训练](../../../examples/embodiment/run_realworld.sh)或[异步训练](../../../examples/embodiment/run_realworld_async.sh)命令末尾加上 `+transport=realworld`。

在推理服务器和机器人上安装 `zstandard`。流水线设为一个阶段，环境 worker 数应大于或等于 rollout worker 数。

新建集群时，用 `bash ray_utils/realworld/start_head.sh` 替换 `ray start --head`，保留原有 Ray 参数，即可提高单次 RPC 能直接携带的数据量。头节点启动后，修改[传输配置](../../../examples/embodiment/config/transport/realworld.yaml)无法调整这一上限。

收到第一个请求后，rollout 最多再等 3 毫秒，将兼容的请求合成一批。设置 `rollout.batch_window_ms=0` 可逐个处理请求。默认配置下，每个训练步都要收齐所有环境 worker 的数据。G1 采集和在线微调使用弹性模式，各台机器人独立请求推理。

## 更换机器或运行环境

在启动前用环境变量覆盖 [集群配置](cluster.env)。Ray 默认连接 `10.20.19.97:27679`，机器人通过 `enx9c69d37c264d` 访问 DDS，相机地址为 `192.168.123.164:5555`。

GPU 端默认使用 `$HOME/codes/starVLA/.venv`，权重路径见 [gpu.sh](gpu.sh)。可以设置 `G1_GPU_VENV`、`G1_CHECKPOINT`、`G1_BASE_VLM` 和 `G1_UNNORM_KEY`。当前归一化键为 `410_g1_without_ir_rec`。机器人端默认使用项目的 `.venv`，需要安装兼容的 `g1_deploy`。

如需加载虚拟环境以外的 Python 包，在 GPU 端的两个终端中设置 `G1_GPU_PYTHONPATH`。将同一份 Ray 私有令牌保存在各台机器的 `$HOME/.local/share/rlinf/g1/token`。如需更改运行目录，设置 `G1_RUNTIME_DIR`。启动脚本默认读取 `$G1_RUNTIME_DIR/token`，也可用 `G1_TOKEN_FILE` 指定令牌路径。令牌放在仓库外。
