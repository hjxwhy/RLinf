#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || -z $1 ]]; then
    echo "Usage: bash pico.sh <PICO IPv4 address>" >&2
    exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export RLINF_PICO_IP="$1"
exec "${G1_PICO_PYTHON:-$HOME/miniconda3/envs/tv/bin/python}" rlinf/envs/real/unitree_g1/pico.py
