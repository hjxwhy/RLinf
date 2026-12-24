#!/usr/bin/env bash
set -euo pipefail
umask 077

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here/../../.."
source "$here/cluster.env"

usage() {
    echo "Usage: gpu.sh --head-only | gpu.sh [--robots 1|2] [--rtc | --collect | --lerobot | --pico] [--observe-only] [--expo2-ft FILE]"
    echo "  --online-expo2-ft [--pico] [--robots 1|2] [-- ft.runner.max_steps=...]  Train via the Actor channel."
    echo "  --train-expo2-ft data.offline=DIR [overrides...]  Fine-tune from LeRobot replay without Ray."
    echo "  --expo2-ft FILE  Load a fixed EXPO²-FT checkpoint for synchronous inference."
    echo "  --follow-expo2-ft FILE  Also pick up newly published weights between predictions."
    echo "  --lerobot  Alias for --collect."
    echo "  --pico     Enable PICO takeover and collect DAgger episodes."
    echo "  --collect  Save DAgger episodes to LeRobot without training."
}

robots=1
flags=()
collect=false
pico=false
head_only=false
expo_checkpoint=
expo_follow=false
train_expo=false
online_expo=false
overrides=()
if [[ ${1:-} == --train-expo2-ft ]]; then
    train_expo=true
    shift
fi
if [[ $# == 1 && $1 == --head-only ]]; then
    head_only=true
    shift
fi
while ! "$train_expo" && (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --robots)
            if [[ ${2:-} != 1 && ${2:-} != 2 ]]; then
                echo "Expected --robots 1 or 2, got ${2:-no value}." >&2
                exit 2
            fi
            robots=$2
            shift ;;
        --online-expo2-ft) online_expo=true; collect=true ;;
        --) shift; overrides=("$@"); break ;;
        --collect|--lerobot) collect=true ;;
        --pico) pico=true; collect=true ;;
        --expo2-ft|--follow-expo2-ft)
            [[ $1 == --follow-expo2-ft ]] && expo_follow=true
            expo_checkpoint=$(realpath -e "${2:?Expected an EXPO²-FT checkpoint}")
            shift ;;
        --rtc|--observe-only) flags+=("$1") ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done
if "$online_expo"; then
    if [[ -n $expo_checkpoint || ${#flags[@]} != 0 ]]; then
        echo "Online EXPO²-FT requires synchronous execution and actor-owned weights." >&2
        exit 2
    fi
    flags+=(--online-expo2-ft)
elif "$collect"; then
    flags+=(--collect)
elif (( ${#overrides[@]} )); then
    usage >&2
    exit 2
fi
if { "$collect" || [[ -n $expo_checkpoint ]]; } && [[ " ${flags[*]} " == *" --rtc "* ]]; then
    echo "Collection and EXPO²-FT require synchronous sessions. Omit --rtc." >&2
    exit 2
fi

if "$collect" && [[ " ${flags[*]} " == *" --observe-only "* ]]; then
    echo "Collection requires execution feedback. Omit --observe-only." >&2
    exit 2
fi

venv=${G1_GPU_VENV:-$HOME/codes/starVLA/.venv}
if [[ ! -x "$venv/bin/python" ]]; then
    echo "Expected GPU Python at $venv/bin/python." >&2
    exit 1
fi
# The split GPU installation keeps Ray outside the StarVLA environment.
if [[ -z ${G1_GPU_PYTHONPATH+x} && -d "$G1_RUNTIME_DIR/eval-cleanup/deps/ray" ]]; then
    G1_GPU_PYTHONPATH="$G1_RUNTIME_DIR/eval-cleanup/deps:$HOME/codes/starVLA"
fi
export PATH="$venv/bin:$PATH" PYTHONPATH="$PWD${G1_GPU_PYTHONPATH:+:$G1_GPU_PYTHONPATH}"
export RLINF_NODE_RANK=0 HYDRA_FULL_ERROR=1 RAY_DISABLE_DOCKER_CPU_WARNING=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false TORCH_HOME="$G1_RUNTIME_DIR/torch"
export TRITON_CACHE_DIR="$G1_RUNTIME_DIR/triton" CUDA_CACHE_PATH="$G1_RUNTIME_DIR/cuda"

model_dir="$HOME/codes/starVLA/playground/Checkpoints/mmdit_unitree_410_replay_cotrain_brainco_50k"
checkpoint=${G1_CHECKPOINT:-$model_dir/final_model/model.safetensors}
vlm=${G1_BASE_VLM:-$HOME/Documents/model/qwen3_vl_4b_full_er_2_with_action/checkpoint-20000}
if "$train_expo"; then
    exec python examples/embodiment/train_expo2_ft.py \
        "model.model_path=$checkpoint" "model.base_vlm=$vlm" \
        "model.unnorm_key=${G1_UNNORM_KEY:-410_g1_without_ir_rec}" "$@"
fi
if [[ ! -s "$G1_TOKEN_FILE" ]]; then
    echo "Expected a Ray token at $G1_TOKEN_FILE." >&2
    exit 1
fi
export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH
RAY_AUTH_TOKEN_PATH="$(realpath -e "$G1_TOKEN_FILE")"

if "$head_only"; then
    exec bash ray_utils/realworld/start_head.sh --block \
        --node-ip-address="$G1_HEAD_IP" --port="$G1_HEAD_PORT" \
        --include-dashboard=false --dashboard-host=127.0.0.1 \
        --num-cpus=6 --num-gpus="${G1_HEAD_GPUS:-1}" --object-store-memory=1073741824 \
        --temp-dir="$G1_RUNTIME_DIR/ray" --min-worker-port=27710 --max-worker-port=27744 \
        --disable-usage-stats
fi

default_backend=vllm
if "$online_expo"; then
    default_backend=eager
fi
backbone=${G1_BACKBONE_BACKEND:-$default_backend}
if [[ "$backbone" != vllm && "$backbone" != eager ]]; then
    echo "Expected G1_BACKBONE_BACKEND=vllm or eager, got $backbone." >&2
    exit 2
fi
action_head_graph=${G1_ACTION_HEAD_GRAPH:-fp32}
if [[ "$action_head_graph" != fp32 && "$action_head_graph" != tf32 ]]; then
    echo "Expected G1_ACTION_HEAD_GRAPH=fp32 or tf32, got $action_head_graph." >&2
    exit 2
fi

# The multi-robot launcher generates one hardware entry per rank with only node_rank.
interfaces=("$G1_DDS_INTERFACE" "$G1_ROBOT_2_DDS_INTERFACE")
hardware=()
if [[ -n $expo_checkpoint ]]; then
    hardware+=("++rollout.model.expo2_ft_checkpoint=$expo_checkpoint"
               "++rollout.model.expo2_ft_follow=$expo_follow")
fi
if ! "$collect"; then
    hardware+=(env.eval.max_steps_per_rollout_epoch=108000 env.eval.max_episode_steps=null)
elif "$pico"; then
    hardware+=("env.eval.teleop=pico" "env.eval.smooth_intervene=true")
fi
if [[ -n ${G1_ROBOT_PYTHONPATH:-} ]]; then
    ranks=1
    [[ $robots == 2 ]] && ranks=1-2
    hardware+=("++cluster.node_groups.1.env_configs=[{node_ranks:$ranks,env_vars:[{PYTHONPATH:'$G1_ROBOT_PYTHONPATH'}]}]")
fi
for ((i=0; i<robots; i++)); do
    entry="cluster.node_groups.1.hardware.configs.$i"
    hardware+=("++$entry.net=${interfaces[i]}" "++$entry.domain_id=0"
               "++$entry.image_server=$G1_CAMERA_IP" "++$entry.image_port=$G1_CAMERA_PORT")
done

exec bash "$here/../start_rollout_server.sh" \
    --head "$G1_HEAD_IP:$G1_HEAD_PORT" --token-file "$RAY_AUTH_TOKEN_PATH" \
    --checkpoint "$checkpoint" --base-vlm "$vlm" \
    --unnorm-key "${G1_UNNORM_KEY:-410_g1_without_ir_rec}" --robots "$robots" "${flags[@]}" -- \
    env.eval.data_collection.enabled=false \
    +transport=realworld \
    "rollout.model.backbone_backend=$backbone" \
    "rollout.model.vllm_python=$venv/bin/python" \
    "rollout.model.action_head_graph=$action_head_graph" \
    "${hardware[@]}" \
    "env.eval.override_cfg.dashboard_port=$G1_DASHBOARD_PORT" \
    'env.eval.override_cfg.task_description=Observe the scene.' \
    "${overrides[@]}"
