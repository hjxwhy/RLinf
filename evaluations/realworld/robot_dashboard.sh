#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Control the RLinf dashboard on this robot PC. The EnvWorker must be running.
  bash evaluations/realworld/robot_dashboard.sh status|start|pause|resume|exit [PORT]
  The default dashboard is http://127.0.0.1:8765. Exit ends this evaluation,
  leaving the Ray node connected. Commands take effect between steps.
HELP
}

command="${1:-status}"
port="${2:-8765}"
if [[ "$command" == --help || "$command" == -h ]]; then
    usage
    exit 0
fi
if (( $# > 2 )) || [[ ! "$port" =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
    usage >&2
    exit 2
fi
url="http://127.0.0.1:$port"
client=(curl -q --noproxy '*' --fail-with-body --silent --show-error --max-time 3)
case "$command" in
    status) "${client[@]}" "$url/api/status" ;;
    start|pause|resume|exit)
        if [[ "$command" == resume ]]; then command=start; fi
        "${client[@]}" -H 'Content-Type: application/json' -H "Origin: $url" \
            --data "{\"command\":\"$command\"}" "$url/api/command"
        ;;
    *) usage >&2; exit 2 ;;
esac
echo
