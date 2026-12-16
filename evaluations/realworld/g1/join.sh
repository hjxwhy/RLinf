#!/usr/bin/env bash
set -euo pipefail
umask 077

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here/../../.."
source "$here/cluster.env"

if (( $# )); then
    echo "Usage: join.sh    (set G1_ROBOT_IP to the robot PC's Ray address)"
    [[ $1 == -h || $1 == --help ]] && exit 0
    exit 2
fi
if ! ip -o -4 address show up | awk '{split($4, ip, "/"); print ip[1]}' | grep -Fxq "$G1_ROBOT_IP"; then
    echo "G1_ROBOT_IP=$G1_ROBOT_IP is not on an active interface. Check ip -br -4 addr." >&2
    exit 1
fi
venv=${G1_ROBOT_VENV:-$PWD/.venv}
if [[ ! -x "$venv/bin/python" || ! -s "$G1_TOKEN_FILE" ]]; then
    echo "Expected robot Python at $venv/bin/python and a Ray token at $G1_TOKEN_FILE." >&2
    exit 1
fi
export PATH="$venv/bin:$PATH" PYTHONPATH="$PWD"
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
exec bash "$here/../join_robot.sh" \
    --head "$G1_HEAD_IP:$G1_HEAD_PORT" --node-rank 1 --node-ip "$G1_ROBOT_IP" \
    --token-file "$G1_TOKEN_FILE" -- \
    --num-cpus=3 --object-store-memory=536870912 \
    --temp-dir="$G1_RUNTIME_DIR/ray" --disable-usage-stats
