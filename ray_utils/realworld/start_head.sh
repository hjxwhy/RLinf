#!/usr/bin/env bash
# Use the same Ray head for training and evaluation. Keep three camera views
# in one inline RPC even when the images compress poorly.
set -euo pipefail
exec python -m ray.scripts.scripts start --head \
    --system-config='{"max_direct_call_object_size":1572864,"task_rpc_inlined_bytes_limit":2097152}' \
    "$@"
