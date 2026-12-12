Unitree G1 Joint Control
==========================================

Set up a G1 controller, verify inverse kinematics (IK) offline, then run QwenMMDiT on two nodes with command publishing disabled.

Overview
----------------------------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Models
      :text-align: center

      QwenMMDiT · Qwen3-VL

   .. grid-item-card:: Algorithms
      :text-align: center

      Synchronous or RTC inference

   .. grid-item-card:: Tasks
      :text-align: center

      Dual-arm manipulation

   .. grid-item-card:: Hardware
      :text-align: center

      G1 · Dex1 · 3 cameras

The GPU node (rank 0) predicts action chunks. The RLinf env worker on the robot node (rank 1) imports ``g1_deploy`` as a Python library. It opens the DDS connection, reads the combined ZMQ camera stream and uses forward kinematics to compute both hand poses.

Before each action, the worker reads the latest joint feedback and solves IK locally. Only writable runs send whole-body and Dex1 commands. Leave the camera publisher running. You can skip ``real_joint.sh`` and the WebSocket policy server.

Setup and Run
----------------------------

Use the same RLinf revision, Python minor version and Ray version on both nodes. Run commands from the RLinf root. This example uses Linux x86-64 and Python 3.12. Follow :doc:`the installation guide <../../start/installation>` for the base tools.

.. tab-set::

   .. tab-item:: G1 controller and GPU head

      **1. Install the G1 package**

      On the robot node, set ``G1_DEPLOY`` to your ``g1_deploy`` checkout. Skip the first command if the RLinf virtual environment already exists.

      .. code-block:: bash

         bash requirements/install.sh --python 3.12 --no-flash-attn embodied --env dummy
         source .venv/bin/activate
         export G1_DEPLOY="$PWD/g1_deploy"

      For offline tests, install the base package and go to step 2. It includes the G1 URDF and uses Mink 1.4.0 for IK and MuJoCo for forward kinematics and gravity compensation.

      .. code-block:: bash

         uv pip install --python .venv/bin/python "$G1_DEPLOY"

      For hardware access on Python 3.12, download CycloneDDS with curl and build its C library with CMake and a C compiler. Then install the ``robot`` extra, which fetches the Unitree SDK via Git.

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

      .. dropdown:: Deploy from a wheel

         Build the wheel on the development machine and copy it to the RLinf root on the robot node. Replace only the last ``uv pip install`` command above with the second command below.

         .. code-block:: bash

            uv build --wheel --out-dir dist "$G1_DEPLOY"
            uv pip install --python .venv/bin/python './g1_deploy_client-0.2.0-py3-none-any.whl[robot]'

      **2. Verify IK offline**

      Check the Python path and Ray version, then run the test. It uses simulated joint feedback and the CPU solver for 60 frames without opening DDS or a camera.

      .. code-block:: bash

         export OPENBLAS_NUM_THREADS=1
         python -c 'import sys, ray; print(sys.executable, ray.__version__)'
         python -c 'import g1_deploy, mink, mujoco; from g1_deploy.joint.ik import WBC_IK; print(g1_deploy.__file__)'
         python -m pytest -q -rs tests/parity_tests/test_unitree_g1.py

      Expect ``1 passed``. If pytest reports ``skipped``, resolve the import error before continuing. Setting ``is_dummy=true`` during evaluation bypasses IK.

      In each new shell on the robot node, activate the environment and verify that the Unitree SDK imports before starting Ray.

      .. code-block:: bash

         source .venv/bin/activate
         export CYCLONEDDS_HOME="$HOME/.local/share/rlinf-g1/dds"
         python -c 'from unitree_sdk2py.core.channel import ChannelSubscriber'

      **3. Configure the G1 and start Ray**

      On the GPU head, prepare the :ref:`QwenMMDiT weights and runtime <unitree-qwen-mmdit>`. In ``evaluations/realworld/realworld_g1_joint_eval.yaml``, find the hardware entry under ``g1_robot``. Set ``net`` to the robot-facing DDS interface and ``domain_id`` to the robot's DDS domain.

      .. code-block:: yaml

         hardware:
           type: UnitreeG1
           configs:
             - node_rank: 1
               net: eth0
               domain_id: 0
               image_server: 127.0.0.1
               image_port: 5555

      Use ``127.0.0.1`` only if the ZMQ publisher runs on the robot node. Otherwise enter its address and port as seen from rank 1. The stream must combine the stereo head and both wrist images into one JPEG.

      .. warning::

         Set each rank and all library paths **before** starting Ray. If the cluster uses a different NIC from DDS, set ``RLINF_COMM_NET_DEVICES`` to the cluster interface on each node. See :doc:`the multi-node robot guide <../../guides/realworld_robot>`.

      Set ``HEAD_IP`` in both shells to the GPU head's reachable address. Start rank 0 in the GPU shell with the model dependencies loaded.

      .. code-block:: bash

         source .venv/bin/activate
         export RLINF_NODE_RANK=0
         ray start --head --port=6379 --node-ip-address="${HEAD_IP:?}"

      Join from the robot shell that passed the IK check. Confirm that ``ray status`` lists both nodes.

      .. code-block:: bash

         export RLINF_NODE_RANK=1
         ray start --address="${HEAD_IP:?}:6379"
         ray status

      **4. Run a read-only evaluation**

      On rank 0 only, set ``CKPT`` to the absolute path of the safetensors file. With ``is_dummy=false`` and ``dry_run=true``, the worker reads live joint and gripper feedback and camera frames, solves IK and suppresses command writes.

      .. code-block:: bash

         bash evaluations/run_eval.sh realworld_g1_joint_eval \
           rollout.model.model_path="${CKPT:?}" \
           env.eval.override_cfg.is_dummy=false env.eval.override_cfg.dry_run=true

      For an RTC checkpoint, append ``runner.rtc.enabled=true``. The operator manages the onboard controller mode. Writable runs also require a fresh local confirmation for each episode. Keep writes disabled for this check.

Visualization and Results
----------------------------

After warmup, expect 300 steps for a full episode. Check ``eval/episode_len`` on the GPU head and the ``collected_data/pickle_episode`` directory under the run log path on the robot node. This task returns zero reward, so a ``fail`` filename alone does not indicate an IK error.
