#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Run one G1 evaluation on a GPU head with preconfigured robot nodes.
  start_rollout_server.sh --head IP:PORT --checkpoint FILE [options] [-- HYDRA_OVERRIDES...]
  --start-head       Start Ray first. Omit for an existing rank-0 head
  --token-file FILE  Use the same Ray authentication token on all machines
  --robots N         Use N standard G1 nodes, ranks 1 through N (default 1)
  --config FILE      Use a full evaluation YAML with custom hardware and ranks
                     instead of generating the standard layout
  --dataset-dir DIR  Replay this dataset on each robot PC using the dataset YAML
  --observe-only     Lock the G1 dashboard to preview with no command publishers
  --collect         Save G1 DAgger episodes without training
  --online-expo2-ft Train from labeled G1 episodes with an EXPO²-FT actor
  --rtc              Enable RTC replanning
  --base-vlm DIR     Local Qwen model directory
  --unnorm-key KEY   StarVLA normalization key (default 410_g1_without_ir_rec)

RAY_ADDRESS and CKPT supply defaults. The driver waits for cluster.num_nodes
and exits after evaluation. Ray remains running. With a custom YAML, set
runner.eval_node_ranks to the global ranks allowed to rejoin during the run.
Standard G1 nodes started by join_robot.sh open in preview mode. Use
http://127.0.0.1:8765 on each robot PC to start, pause or authorize commands.

  ./start_rollout_server.sh --start-head --head "$HEAD" --checkpoint "$CKPT" --robots 2 --rtc
  ./join_robot.sh --head "$HEAD" --node-rank 1
  ./join_robot.sh --head "$HEAD" --node-rank 2
HELP
}

head="${RAY_ADDRESS:-}"
checkpoint="${CKPT:-}"
key=410_g1_without_ir_rec
vlm=""
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
config=""
online=false
collect=false
robots=""
dataset=""
start=false
rtc=false
observe=false
while (($#)); do
    case "$1" in
        --head) head="${2:?Missing IP:PORT}"; shift 2 ;;
        --checkpoint) checkpoint="${2:?Missing checkpoint}"; shift 2 ;;
        --token-file)
            export RAY_AUTH_MODE=token
            RAY_AUTH_TOKEN_PATH="$(realpath -e "${2:?Missing token path}")"
            export RAY_AUTH_TOKEN_PATH
            shift 2 ;;
        --base-vlm) vlm="${2:?Missing base VLM path}"; shift 2 ;;
        --unnorm-key) key="${2:?Missing normalization key}"; shift 2 ;;
        --start-head) start=true; shift ;;
        --robots) robots="${2:?Missing robot count}"; shift 2 ;;
        --config) config="$(realpath -e "${2:?Missing evaluation YAML}")"; shift 2 ;;
        --dataset-dir) dataset="${2:?Missing dataset directory on robot PC}"; shift 2 ;;
        --collect) collect=true; shift ;;
        --online-expo2-ft) online=true; collect=true; shift ;;
        --rtc) rtc=true; shift ;;
        --observe-only) observe=true; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; break ;;
        *) echo "Unknown option $1" >&2; usage >&2; exit 2 ;;
    esac
done
if [[ ! "$head" =~ ^[^:]+:[0-9]+$ || ! -f "$checkpoint" ]]; then
    echo "Expected a Ray head IP:PORT and a local StarVLA checkpoint file." >&2
    exit 2
fi
args=()
if ! "$collect"; then
    args+=(runner.enable_decoupled_mode=true)
fi
preview=()
if "$observe"; then
    if [[ -n "$dataset" || -n "$config" ]]; then
        echo "--observe-only requires the standard live G1 configuration." >&2
        exit 2
    fi
    preview=(env.eval.override_cfg.observe_only=true env.eval.override_cfg.dry_run=true
             env.eval.data_collection.enabled=false)
    args+=(env.eval.max_steps_per_rollout_epoch=108000 env.eval.max_episode_steps=null)
fi
if [[ -n "$config" ]]; then
    if [[ -n "$robots" || ! -f "$config" || "$config" != *.yaml ]]; then
        echo "Use a full evaluation .yaml with --config and omit --robots." >&2
        exit 2
    fi
else
    robots="${robots:-1}"
    if [[ ! "$robots" =~ ^[1-9][0-9]*$ ]]; then
        echo "Expected a positive integer for --robots." >&2
        exit 2
    fi
    ranks=""
    hardware=""
    for ((rank=1; rank<=robots; rank++)); do
        ranks+="${ranks:+,}$rank"
        hardware+="${hardware:+,}{node_rank:$rank}"
    done
    config="$here/realworld_g1_joint_eval.yaml"
    group="label:g1_robot,node_ranks:1-$robots,hardware:{type:UnitreeG1,configs:[$hardware]}"
    if [[ -n "$dataset" ]]; then
        config="$here/realworld_g1_dataset_joint_eval.yaml"
        group="label:replay,node_ranks:1-$robots,ignore_hardware:true"
        args+=("++runner.rtc.min_exec_horizon=10" "++runner.rtc.initial_delay_steps=4"
               "++runner.rtc.stop_on_chunk_exhaustion=true")
    fi
    if ! "$collect"; then
        args+=("runner.eval_node_ranks=[$ranks]")
    fi
    if ((robots > 1)); then
        args+=("cluster.num_nodes=$((robots + 1))"
               "cluster.node_groups=[{label:gpu_server,node_ranks:0},{$group}]"
               "cluster.component_placement.env.placement=0-$((robots - 1))"
               "env.eval.total_num_envs=$robots")
    fi
fi
if [[ -n "$dataset" ]]; then
    args+=("env.eval.override_cfg.dataset_dir=$dataset")
fi
if "$rtc"; then
    args+=("++runner.rtc.enabled=true")
fi
repo="$(cd "$here/../.." && pwd)"
export RLINF_NODE_RANK=0
export PYTHONPATH="$repo:${PYTHONPATH:-}"
export EMBODIED_PATH="$repo/examples/embodiment"
if "$start"; then
    unset RAY_ADDRESS
    python -m ray.scripts.scripts start --head --node-ip-address="${head%:*}" \
        --port="${head##*:}" --dashboard-host=127.0.0.1
fi
export RAY_ADDRESS="$head"
python -m ray.scripts.scripts status --address="$head" >/dev/null

args+=(
    "rollout.model.model_path=$(realpath "$checkpoint")"
    "rollout.model.unnorm_key=$key"
    "runner.logger.log_path=$repo/logs/$(date +%Y%m%d-%H%M%S)-rollout"
)
if [[ -n "$vlm" ]]; then
    args+=("++rollout.model.base_vlm=$(realpath -e "$vlm")")
fi
entry="$repo/evaluations/eval_embodied_agent.py"
if "$collect"; then
    entry="$repo/examples/embodiment/run_g1_dagger.py"
    args+=("+algorithm=g1_dagger" "runner.enable_decoupled_mode=false")
fi
if "$online"; then
    args+=("+ft=expo2_ft" "+cluster.component_placement.actor={node_group:gpu_server,placement:${G1_ACTOR_GPU:-0}}")
elif "$collect"; then
    args+=("+cluster.component_placement.actor={node_group:node,placement:0}")
fi
exec python "$entry" \
    --config-path "$(dirname "$config")" --config-name "$(basename "$config" .yaml)" "${args[@]}" "$@" "${preview[@]}"
