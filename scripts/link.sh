#!/usr/bin/env bash
set -euo pipefail
umask 077
state=${XDG_STATE_HOME:-$HOME/.local/state}/lightskydive
mkdir -p -m 700 "$state"
backend=${2:-cpu}
case "$backend" in
  cpu)
    host=${OSD_SSH_TARGET:?请指定 SSH 主机别名}
    port=${OSD_SSH_PORT:?请指定 SSH 端口}
    socket=$state/session
    local_port=18746
    ;;
  gpu)
    host=${OSD_GPU_SSH_TARGET:?请指定 GPU 服务器的 SSH 别名}
    port=${OSD_GPU_SSH_PORT:?请指定 GPU 服务器的 SSH 端口}
    remote=${OSD_GPU_PORT:?请指定 vLLM 监听的端口}
    if [[ ! "$remote" =~ ^[1-9][0-9]{0,4}$ ]] || (( remote > 65535 )); then
      printf '%s\n' 'vLLM 端口无效' >&2
      exit 1
    fi
    socket=$state/gpu-session
    local_port=8000
    ;;
  *) printf '%s\n' '推理后端应为 cpu 或 gpu' >&2; exit 1 ;;
esac
options=(-S "$socket" -o BatchMode=yes -o ConnectTimeout=12 -p "$port")
health() {
  curl -fsS --max-time 5 -o /dev/null "http://127.0.0.1:$local_port/health"
}
case "${1:-}" in
  start)
    if ssh "${options[@]}" -O check "$host" >/dev/null 2>&1; then
      health
      exit 0
    fi
    if [[ "$backend" == gpu ]]; then
      forwards=(-L "127.0.0.1:$local_port:127.0.0.1:$remote")
    else
      runtime=$(ssh "${options[@]}" "$host" 'printf "%s" "${XDG_DATA_HOME:-$HOME/.local/share}/lightskydive"')
      forwards=(-L "127.0.0.1:$local_port:$runtime/model.sock" -L "127.0.0.1:18747:$runtime/voice.sock")
    fi
    ssh "${options[@]}" -o ControlMaster=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=8 \
      -o ServerAliveCountMax=5 -fN "${forwards[@]}" "$host"
    health
    ;;
  status) ssh "${options[@]}" -O check "$host"; health ;;
  stop) ssh "${options[@]}" -O exit "$host" ;;
  *) printf '%s\n' 'link.sh start | status | stop [cpu | gpu]' >&2; exit 1 ;;
esac
