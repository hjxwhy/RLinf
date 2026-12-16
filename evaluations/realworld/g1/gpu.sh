#!/usr/bin/env bash
set -euo pipefail
umask 077

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here/../../.."
source "$here/cluster.env"

usage() {
    echo "Usage: gpu.sh --head-only | gpu.sh [--rtc] [--observe-only]"
}

for option in "$@"; do
    case "$option" in
        -h|--help) usage; exit 0 ;;
        --head-only) if (( $# != 1 )); then usage >&2; exit 2; fi ;;
        --rtc|--observe-only) ;;
        *) usage >&2; exit 2 ;;
    esac
done

venv=${G1_GPU_VENV:-$HOME/codes/starVLA/.venv}
if [[ ! -x "$venv/bin/python" || ! -s "$G1_TOKEN_FILE" ]]; then
    echo "Expected GPU Python at $venv/bin/python and a Ray token at $G1_TOKEN_FILE." >&2
    exit 1
fi
export PATH="$venv/bin:$PATH" PYTHONPATH="$PWD${G1_GPU_PYTHONPATH:+:$G1_GPU_PYTHONPATH}"
export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH
RAY_AUTH_TOKEN_PATH="$(realpath -e "$G1_TOKEN_FILE")"
export RLINF_NODE_RANK=0 HYDRA_FULL_ERROR=1 RAY_DISABLE_DOCKER_CPU_WARNING=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false TORCH_HOME="$G1_RUNTIME_DIR/torch"
export TRITON_CACHE_DIR="$G1_RUNTIME_DIR/triton" CUDA_CACHE_PATH="$G1_RUNTIME_DIR/cuda"

if [[ ${1:-} == --head-only ]]; then
    exec python -m ray.scripts.scripts start --head --block \
        --node-ip-address="$G1_HEAD_IP" --port="$G1_HEAD_PORT" \
        --include-dashboard=false --dashboard-host=127.0.0.1 \
        --num-cpus=6 --num-gpus=1 --object-store-memory=1073741824 \
        --temp-dir="$G1_RUNTIME_DIR/ray" --min-worker-port=27710 --max-worker-port=27744 \
        --disable-usage-stats
fi

model_dir="$HOME/codes/starVLA/playground/Checkpoints/mmdit_pretrain_unitree_hangzhou_jidi_benchmark_emb_film_cotrain_unibot_only"
checkpoint=${G1_CHECKPOINT:-$model_dir/checkpoints/steps_100000_model.safetensors}
vlm=${G1_BASE_VLM:-$HOME/Documents/model/qwen3_vl_4b_full_er_2_with_action/checkpoint-20000}
exec bash "$here/../start_rollout_server.sh" \
    --head "$G1_HEAD_IP:$G1_HEAD_PORT" --token-file "$RAY_AUTH_TOKEN_PATH" \
    --checkpoint "$checkpoint" --base-vlm "$vlm" \
    --unnorm-key "${G1_UNNORM_KEY:-410_g1_without_ir_rec}" --robots 1 "$@" -- \
    env.eval.data_collection.enabled=false \
    env.eval.max_steps_per_rollout_epoch=108000 env.eval.max_episode_steps=null \
    rollout.model.backbone_backend=eager \
    rollout.model.action_head_graph=fp32 \
    "cluster.node_groups.1.hardware.configs.0.net=$G1_DDS_INTERFACE" \
    "cluster.node_groups.1.hardware.configs.0.image_server=$G1_CAMERA_IP" \
    "cluster.node_groups.1.hardware.configs.0.image_port=$G1_CAMERA_PORT" \
    "env.eval.override_cfg.dashboard_port=$G1_DASHBOARD_PORT" \
    'env.eval.override_cfg.task_description=Observe the scene.'
