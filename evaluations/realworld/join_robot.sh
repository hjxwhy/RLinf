#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Join a dedicated robot PC to the Ray cluster configured on the GPU head.
  join_robot.sh --head IP:PORT --node-rank N [options] [-- RAY_START_OPTIONS...]
  --robot-id g1-002    Use the numeric suffix as the rank if --node-rank is omitted
  --node-ip IP         Address reachable from the other Ray nodes
  --network-device IF  Interface for RLinf traffic, separate from the DDS interface
  --token-file FILE    Use the same Ray authentication token as the head

Use a unique positive rank from the head's hardware config. Run this in
the robot environment instead of ray start. Keep the process running.
G1 starts in preview. Open http://127.0.0.1:8765 on this PC to authorize
execution. A server launched with --observe-only stays read-only.
HELP
}

head="${RAY_ADDRESS:-}"
rank=""
robot_id=""
args=()
while (($#)); do
    case "$1" in
        --head) head="${2:?Missing IP:PORT}"; shift 2 ;;
        --node-rank) rank="${2:?Missing node rank}"; shift 2 ;;
        --robot-id) robot_id="${2:?Missing robot ID}"; shift 2 ;;
        --node-ip) args+=("--node-ip-address=${2:?Missing IP}"); shift 2 ;;
        --network-device) export RLINF_COMM_NET_DEVICES="${2:?Missing interface}"; shift 2 ;;
        --token-file)
            RAY_AUTH_TOKEN_PATH="$(realpath -e "${2:?Missing token path}")"
            export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH
            shift 2 ;;
        -h|--help) usage; exit 0 ;;
        --) shift; break ;;
        *) echo "Unknown option $1" >&2; usage >&2; exit 2 ;;
    esac
done
if [[ -z "$rank" && "$robot_id" =~ ([0-9]+)$ ]]; then
    rank="${BASH_REMATCH[1]}"
fi
if [[ ! "$head" =~ ^[^:]+:[0-9]+$ || ! "$rank" =~ ^0*[1-9][0-9]*$ ]]; then
    echo "Expected a Ray head IP:PORT and a positive node rank." >&2
    exit 2
fi
export RLINF_NODE_RANK=$((10#$rank))
export RLINF_G1_LOCAL_DASHBOARD=1
unset RAY_ADDRESS
echo "Joining $head as RLinf node $RLINF_NODE_RANK"
exec python -m ray.scripts.scripts start --address="$head" --block --num-gpus=0 "${args[@]}" "$@"
