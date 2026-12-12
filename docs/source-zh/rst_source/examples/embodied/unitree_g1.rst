Unitree G1 关节控制
==========================================

在机器人节点安装 G1 依赖，离线验证逆运动学（IK），再用双节点运行 QwenMMDiT 只读评估。

概览
----------------------------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      QwenMMDiT · Qwen3-VL

   .. grid-item-card:: 算法
      :text-align: center

      同步推理或 RTC

   .. grid-item-card:: 任务
      :text-align: center

      双臂操作

   .. grid-item-card:: 硬件
      :text-align: center

      G1 · Dex1 · 3 路相机

GPU 节点（rank 0）负责预测动作块。机器人节点（rank 1）上的 RLinf 环境 worker 直接调用 ``g1_deploy`` 的 Python 库，建立 DDS 连接，接收 ZMQ 相机图像，再用正运动学计算双手位姿。

每执行一帧，环境 worker 都会重新读取关节反馈，在本地解 IK。只有开启写入后才会下发全身和 Dex1 夹爪指令。保持相机推流服务运行，无需另启 ``real_joint.sh`` 或 WebSocket 模型服务。

安装与运行
----------------------------

两台机器使用同一版 RLinf，Python 主次版本和 Ray 版本也要一致。以下命令都在 RLinf 根目录执行，示例采用 Linux x86-64 和 Python 3.12。基础工具见 :doc:`安装指南 <../../start/installation>`。

.. tab-set::

   .. tab-item:: G1 控制机与 GPU 节点

      **1. 安装 G1 客户端**

      在机器人节点将 ``G1_DEPLOY`` 设为 ``g1_deploy`` 源码路径。已有 RLinf 虚拟环境时，跳过第一条命令。

      .. code-block:: bash

         bash requirements/install.sh --python 3.12 --no-flash-attn embodied --env dummy
         source .venv/bin/activate
         export G1_DEPLOY="$PWD/g1_deploy"

      如果只做离线测试，安装基础包后直接跳到第 2 步。包内已包含 G1 的 URDF。Mink 1.4.0 负责逆运动学，MuJoCo 负责正运动学和重力补偿。

      .. code-block:: bash

         uv pip install --python .venv/bin/python "$G1_DEPLOY"

      使用 Python 3.12 连接真机时，先用 curl 下载 CycloneDDS，再用 CMake 和 C 编译器构建 C 库。然后安装 ``robot`` 扩展，uv 会通过 Git 下载 Unitree SDK。

      .. code-block:: bash

         export G1_HOME="$HOME/.local/share/rlinf-g1"
         export CYCLONEDDS_HOME="$G1_HOME/dds"
         mkdir -p "$G1_HOME/cyclonedds"
         curl -fsSL https://codeload.github.com/eclipse-cyclonedds/cyclonedds/tar.gz/refs/tags/0.10.5 \
           | tar -xz --strip-components=1 -C "$G1_HOME/cyclonedds"
         cmake -S "$G1_HOME/cyclonedds" -B "$G1_HOME/build" \
           -DCMAKE_INSTALL_PREFIX="$CYCLONEDDS_HOME" -DCMAKE_BUILD_TYPE=Release
         cmake --build "$G1_HOME/build" --target install -j 4
         uv pip install --python .venv/bin/python "${G1_DEPLOY}[robot]"

      .. dropdown:: 用 wheel 部署

         在开发机上构建 wheel，复制到机器人节点的 RLinf 根目录。保留上面构建 CycloneDDS 的步骤，只把最后一条安装命令换成下面的第二条命令。

         .. code-block:: bash

            uv build --wheel --out-dir dist "$G1_DEPLOY"
            uv pip install --python .venv/bin/python './g1_deploy_client-0.2.0-py3-none-any.whl[robot]'

      **2. 离线验证 IK**

      确认 Python 路径和 Ray 版本后，运行测试。测试使用模拟关节反馈，在 CPU 上实际求解 60 帧动作，全程无需连接 DDS 或相机。

      .. code-block:: bash

         export OPENBLAS_NUM_THREADS=1
         python -c 'import sys, ray; print(sys.executable, ray.__version__)'
         python -c 'import g1_deploy, mink, mujoco; from g1_deploy.joint.ik import WBC_IK; print(g1_deploy.__file__)'
         python -m pytest -q -rs tests/parity_tests/test_unitree_g1.py

      应看到 ``1 passed``。若显示 ``skipped``，先排查导入错误。评估时设置 ``is_dummy=true`` 会跳过 IK。

      在机器人节点新开终端后，先激活虚拟环境，确认能导入 Unitree SDK，再启动 Ray。

      .. code-block:: bash

         source .venv/bin/activate
         export CYCLONEDDS_HOME="$HOME/.local/share/rlinf-g1/dds"
         python -c 'from unitree_sdk2py.core.channel import ChannelSubscriber'

      **3. 配置 G1 并启动 Ray**

      在 GPU 节点按 :ref:`QwenMMDiT 推理说明 <unitree-qwen-mmdit>` 准备权重和推理环境。打开 ``evaluations/realworld/realworld_g1_joint_eval.yaml``，找到 ``g1_robot`` 下的硬件配置。将 ``net`` 设为连接机器人 DDS 的网卡名，``domain_id`` 填机器人的 DDS 域编号。

      .. code-block:: yaml

         hardware:
           type: UnitreeG1
           configs:
             - node_rank: 1
               net: eth0
               domain_id: 0
               image_server: 127.0.0.1
               image_port: 5555

      相机推流服务与机器人节点同机时才用 ``127.0.0.1``。否则填写机器人节点能访问的 ZMQ 服务地址和端口。推流服务需将头部双目和左右腕部画面拼成一张 JPEG。

      .. warning::

         启动 Ray 前先设置各自的 rank 和依赖路径。集群通信和 DDS 若使用不同的网卡，在各节点用 ``RLINF_COMM_NET_DEVICES`` 指定集群网卡。详见 :doc:`真机多节点配置 <../../guides/realworld_robot>`。

      将两台机器上的 ``HEAD_IP`` 都设为机器人节点可访问的 GPU 节点 IP。在已加载模型依赖的 GPU 终端启动主节点。

      .. code-block:: bash

         source .venv/bin/activate
         export RLINF_NODE_RANK=0
         ray start --head --port=6379 --node-ip-address="${HEAD_IP:?}"

      在刚才通过 IK 自检的机器人终端加入集群。运行 ``ray status``，确认两个节点都已上线。

      .. code-block:: bash

         export RLINF_NODE_RANK=1
         ray start --address="${HEAD_IP:?}:6379"
         ray status

      **4. 只读评估**

      只在 GPU 节点启动评估。把 ``CKPT`` 设为 safetensors 权重文件的绝对路径。保持 ``is_dummy=false`` 和 ``dry_run=true``，环境 worker 会读取真实关节、夹爪反馈和相机图像，计算 IK，但不会发送动作。

      .. code-block:: bash

         bash evaluations/run_eval.sh realworld_g1_joint_eval \
           rollout.model.model_path="${CKPT:?}" \
           env.eval.override_cfg.is_dummy=false env.eval.override_cfg.dry_run=true

      使用支持 RTC 的权重时，在命令末尾加上 ``runner.rtc.enabled=true``。机载控制模式由操作员管理。写入模式还要求每个 episode 在机器人节点单独确认，以上检查全程保持只读。

可视化与结果
----------------------------

预热不计入 episode，默认跑满一轮为 300 步。在 GPU 节点查看 ``eval/episode_len``，在机器人节点的运行日志目录下查看 ``collected_data/pickle_episode``。此任务的奖励固定为零，文件名中的 ``fail`` 不能用来判断 IK 是否出错。
