StarVLA 强化学习
================

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/starvla.png
   :align: center
   :width: 70%

   StarVLA：模块化的 VLM backbone + action head。

使用 RLinf 对 **StarVLA** 模型做强化学习微调。StarVLA 是一个开源的 Vision-Language-Action 工具箱，支持将 VLM backbone 与 action head 模块化组合；本示例采用 **QwenOFT** 设置，在 **LIBERO** 上使用 GRPO 训练。

概览
----------------------------------------

在 LIBERO Spatial 上用 GRPO 微调 StarVLA（QwenOFT）。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 环境
      :text-align: center

      LIBERO

   .. grid-item-card:: 算法
      :text-align: center

      GRPO

   .. grid-item-card:: 任务
      :text-align: center

      LIBERO Spatial

   .. grid-item-card:: 硬件
      :text-align: center

      1 节点 · NVIDIA CUDA · :ref:`华为昇腾 CANN <starvla-hardware>`\ （QwenOFT + LIBERO）

| **你将完成：** 安装 → 下载 StarVLA checkpoint 与 base VLM → 运行 ``rlinf train`` → 观察 ``env/success_once``。
| **前置条件：** :doc:`安装 </rst_source/start/installation>` · 一个 StarVLA LIBERO checkpoint 与 Qwen2.5-VL 基座（见下文）。

任务
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

根据环境、任务族以及配置或权重工件选择对应的模型页面。

.. list-table::
   :header-rows: 1
   :widths: 22 24 30 24

   * - 环境
     - 任务 / 套件
     - 配置 / 权重
     - 重点
   * - LIBERO
     - LIBERO-Spatial
     - ``libero_spatial_grpo_starvla``
     - 在 LIBERO 上使用 GRPO 微调 StarVLA。

观测与动作
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 38

   * - 字段
     - 说明
   * - Observation
     - 按 StarVLA 格式组织的 LIBERO 图像观测与机器人状态。
   * - Action
     - 通过 StarVLA 策略 API 生成的连续机器人控制命令。
   * - Reward
     - GRPO 使用的 LIBERO 任务成功信号或 shaped reward。
   * - Prompt
     - LIBERO 自然语言任务指令。

接口约定
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

在 RLinf 的 StarVLA wrapper 中，``env_obs`` 为 batch-first 的 dict（第 0 维为 batch size ``B``）。

必选字段：

* ``main_images``：主视角 RGB，``torch.uint8``，形状 ``[B, H, W, 3]``\ （常用 ``H=W=224``）。
* ``states``：本体状态，``torch.float32``，形状 ``[B, D_state]``。
* ``task_descriptions``：自然语言任务描述，``list[str]``，长度为 ``B``。

可选字段：

* ``wrist_images``：腕部视角 RGB，``torch.uint8``，形状 ``[B, H, W, 3]``。
* ``extra_view_images``：其他视角 RGB，推荐形状 ``[B, V, H, W, 3]``\ （``V`` 为额外视角数）。若仅提供单个额外视角，也允许 ``[B, H, W, 3]``，等价视为 ``V=1``。

在 LIBERO 的默认实现中，``states`` 的常见定义为末端位置 ``(x, y, z)``\ （3 维）、末端姿态轴角 ``(rx, ry, rz)``\ （3 维）与夹爪状态（原始 2 维），因此常见 ``D_state = 3 + 3 + 2 = 8``。若 checkpoint 期望 7 维状态，wrapper 会将 2 维夹爪状态压缩为 ``[x, y, z, rx, ry, rz, g_mean]``，其中 ``g_mean = 0.5 * (g0 + g1)``。

StarVLA 推理输出动作块 ``[B, T, D_action]``，其中 ``T = actor.model.num_action_chunks``\ （planning horizon），``D_action = actor.model.action_dim``\ （LIBERO 常用 7）。Rollout 采用 receding-horizon：每次 forward 产生长度 ``T`` 的动作序列，环境执行前 ``N`` 步（``1 <= N <= T``）后重新规划。

.. _starvla-hardware:

安装与运行
----------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: NVIDIA CUDA
      :sync: cuda

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model starvla --env maniskill_libero && source .venv/bin/activate

      **2. 下载模型**

      下载 StarVLA checkpoint 与 Qwen2.5-VL 基座模型：

      .. code-block:: bash

         hf download StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1 --local-dir ./Qwen2.5-VL-OFT-LIBERO-4in1
         hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir ./Qwen2.5-VL-3B-Instruct

      下载完成后，将 ``Qwen2.5-VL-OFT-LIBERO-4in1/config.yaml`` 中的 ``framework.qwenvl.base_vlm`` 指向本地 ``Qwen2.5-VL-3B-Instruct`` 目录。

      .. include:: _model_path.rst

      **3. 启动训练**

      StarVLA + GRPO + LIBERO Spatial 使用 ``examples/embodiment/config/libero_spatial_grpo_starvla.yaml``。启动 GRPO 训练：

      .. code-block:: bash

         rlinf train libero_spatial_grpo_starvla

      独立评估详见 :doc:`LIBERO 评测指南 <../../evaluations/guides/libero>`。

   .. tab-item:: 华为昇腾 CANN
      :sync: ascend

      华为昇腾 CANN 支持在 LIBERO 上使用 GRPO 训练 StarVLA（QwenOFT），使用相同的 checkpoint 与任务配置，并通过 OSMesa 在 CPU 上渲染。

      **1. 安装环境**

      RLinf 安装器将 starVLA 固定为 ``starVLA-v1.6``，并在 aarch64 上从源码构建 ``decord``。如果通过 ``STARVLA_PATH`` 复用上游代码目录，也需确保其版本为 ``starVLA-v1.6``。

      使用昇腾 LIBERO 容器，或已安装 CANN 与 NPU 驱动的宿主机：

      .. include:: _ascend_libero.rst

      在容器内使用 RLinf 代码创建 StarVLA 环境，也可以直接在昇腾宿主机上运行相同命令（会安装匹配的 ``torch-npu`` 包并跳过 CUDA flash-attention）：

      .. code-block:: bash

         pip install rlinf-cli
         rlinf install --platform ascend embodied --model starvla --env libero && source .venv/bin/activate

      **2. 下载模型**

      下载 StarVLA checkpoint 与 Qwen2.5-VL 基座模型：

      .. code-block:: bash

         hf download StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1 --local-dir ./Qwen2.5-VL-OFT-LIBERO-4in1
         hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir ./Qwen2.5-VL-3B-Instruct

      将 ``Qwen2.5-VL-OFT-LIBERO-4in1/config.yaml`` 中的 ``framework.qwenvl.base_vlm`` 设置为基座模型的本地路径。

      .. include:: _model_path.rst

      **3. 启动训练**

      在已激活的环境中启用软件渲染：

      .. include:: _libero_osmesa.rst

      默认配置使用一个节点，将 actor、rollout 和环境 worker 放置在所有可用设备上。按 NPU 数量与显存调整 ``examples/embodiment/config/libero_spatial_grpo_starvla.yaml`` 中的 ``cluster.component_placement``、``actor.micro_batch_size``、``actor.global_batch_size``，以及训练和评估的 ``total_num_envs``，然后启动 LIBERO Spatial 训练：

      .. code-block:: bash

         rlinf train libero_spatial_grpo_starvla

      如果使用 Qwen2.5-VL checkpoint，可以在实验配置中启用以下选项，减少 attention 中的数据复制和重复算子下发：

      .. code-block:: yaml

         actor:
           model:
             starvla:
               enable_npu_attention: True

      该选项同时作用于 actor 和 rollout 模型，默认关闭，仅在昇腾上生效。StarVLA 安装器提供所需的 Transformers ``4.57.6`` 版本。

可视化与结果
----------------------------------------

执行 ``tensorboard --logdir ./logs --port 6006`` 启动 TensorBoard，关注任务成功率指标 ``env/success_once``。传入 ``env.eval.video_cfg.save_video=True`` 可保存评估视频，完整指标与日志后端说明见 :doc:`训练指标 <../../reference/metrics>`。

参考曲线（采用的模型来自 `LIBERO_BASELIEN_FORJINHUI_10K_QWENOFT <https://huggingface.co/JasonYang66/LIBERO_BASELIEN_FORJINHUI_10K_QWENOFT>`_）：

.. image:: https://raw.githubusercontent.com/RLinf/misc/main/pic/libero_goal_starvla_baseline.png
   :alt: LIBERO Goal StarVLA baseline result curve
   :width: 95%
   :align: center

.. image:: https://raw.githubusercontent.com/RLinf/misc/main/pic/libero_object_starvla_baseline.png
   :alt: LIBERO Object StarVLA baseline result curve
   :width: 95%
   :align: center

.. image:: https://raw.githubusercontent.com/RLinf/misc/main/pic/libero_spatial_starvla_baseline.png
   :alt: LIBERO Spatial StarVLA baseline result curve
   :width: 95%
   :align: center

.. _unitree-qwen-mmdit:

运行 Unitree QwenMMDiT 推理
---------------------------

RLinf 已内置 QwenMMDiT 推理代码和 Unitree 全身控制器（WBC）适配器。使用该模型时可以跳过克隆 StarVLA 仓库的步骤。

在机器人节点上，按 :doc:`Unitree G1 双节点部署 <unitree_g1>` 的说明安装 Mink、MuJoCo 和 Unitree SDK。以下模型依赖在 GPU 节点上安装。

选择 ``model/starvla_qwen_mmdit.yaml``，将 ``model_path`` 设为训练目录下 ``checkpoints/`` 中的 safetensors 文件，用 ``unnorm_key`` 选择归一化统计量与输入匹配的数据集。

请保留训练目录下的 ``config.yaml`` 和 ``dataset_statistics.json``，并确保 rollout 进程能访问 ``config.yaml`` 中 ``framework.qwenvl.base_vlm`` 指定的 Qwen3-VL 模型。

第 90000 步的 checkpoint 使用 Transformers 5.5.3。如果 RLinf 环境固定使用 Transformers 4，请在启动 rollout 的终端中进入 RLinf 根目录，运行以下命令。推理会复用 ``.venv`` 中已有的 PyTorch、FlashAttention 2 和 vLLM 0.23。

.. code-block:: bash

   uv pip install --python .venv/bin/python --target .venv/lib/starvla --no-deps \
     transformers==5.5.3 huggingface-hub==1.15.0 peft==0.18.1 diffusers==0.35.2 \
     httpx==0.28.1 typer==0.25.1
   export PYTHONPATH="$PWD/.venv/lib/starvla${PYTHONPATH:+:$PYTHONPATH}"

.. list-table::
   :header-rows: 1

   * - 字段
     - 格式
   * - ``main_images`` 和 ``wrist_images``
     - 头部图像形状为 (B, H, W, 3)，左右腕部图像形状为 (B, 2, H, W, 3)，先左后右。图像均采用 uint8 RGB 格式。
   * - ``task_descriptions``
     - 每条样本一条文字指令。
   * - ``states``
     - 35 个值，依次为左右末端位姿（xyz 位置和六维旋转）、左右夹爪、左腿、右腿和腰部关节。
   * - WBC 动作
     - 40 个值，按服务端字段顺序排列，依次为左右末端位姿（xyz 位置和 RPY 欧拉角）、左右夹爪、下半身关节、底盘指令和 pivot。

常规评估每次预测一个新动作块。使用经过 RTC 训练的权重时，将 ``runner.rtc.enabled`` 设为 ``True`` 即可启用异步重规划。第 90000 步的 checkpoint 每次预测 1 秒的动作，共 30 步，按 30 Hz 执行。重规划时最多沿用上一块中 10 个待执行的动作，并将其换算到当前观测的坐标系。

将 ``rollout.model.backbone_backend`` 设为 ``vllm``，即可在 rollout 的 GPU 上用 vLLM 运行 Qwen3-VL，权重来自 rollout 使用的 checkpoint。将 ``rollout.model.vllm_python`` 留空即可复用 rollout 的 Python 解释器。

如果 vLLM 需要不同的 PyTorch 版本，将 ``rollout.model.vllm_python`` 设为已安装 RLinf、vLLM 0.23 和 Transformers 5.5.3 的 Python 解释器绝对路径。该环境还需安装 checkpoint 指定的视觉注意力后端，第 90000 步的模型使用 FlashAttention 2。

批大小为 1 时，启动控制循环前，先按实际相机布局，用不同长度的指令预热模型。首次请求会加载骨干网络。每次遇到新的 token 数，模型都会为常规推理和 RTC 推理分别录制 CUDA 图，最多缓存四种长度。

将 ``STARVLA_MMDIT_CHECKPOINT`` 设为第 90000 步的权重文件路径，在 RLinf 根目录运行以下命令，即可用预先保存的 WBC 服务输出验证常规推理和 RTC 推理。该命令还会在同一环境中比较 vLLM 与 eager 推理的逐 token 特征和最终动作。

.. code-block:: bash

   STARVLA_VLLM_PYTHON="$PWD/.venv/bin/python" uv run --no-sync python -m pytest -q tests/parity_tests/test_starvla_qwen_mmdit.py
