#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
runtime=${OSD_RUNTIME:-"${XDG_DATA_HOME:-$HOME/.local/share}/lightskydive"}
mkdir -p -m 700 "$runtime"
if [[ $(uname -s) != Linux || $(stat -c %a "$runtime") != 700 || ! -O "$runtime" ]]; then
  printf '%s\n' '需要 Linux 上自己的 0700 运行目录' >&2
  exit 1
fi
cpu=osd-cpu-$(id -u)
voice=osd-voice-$(id -u)
identity=lightskydive.owner=$(id -u)
check_owner() {
  local actual
  actual=$(docker inspect --format '{{index .Config.Labels "lightskydive.owner"}}' "$1")
  [[ "$actual" == "$(id -u)" ]] || { printf '%s\n' "容器名冲突 $1" >&2; exit 1; }
}
stop_one() {
  if docker container inspect "$1" >/dev/null 2>&1; then
    check_owner "$1"
    if [[ $(docker inspect --format '{{.State.Running}}' "$1") == true ]]; then
      docker stop --timeout 20 "$1"
    fi
  fi
}
case "${1:-}" in
  status)
    docker ps -a --filter "label=$identity" --format '{{.Names}} {{.Status}}'
    curl -fsS --unix-socket "$runtime/model.sock" http://localhost/health
    printf '\n'
    ;;
  stop)
    stop_one "$cpu"
    stop_one "$voice"
    ;;
  uninstall)
    stop_one "$cpu"
    stop_one "$voice"
    docker rm "$cpu" "$voice"
    ;;
  start)
    for name in "$cpu" "$voice"; do
      check_owner "$name"
      if [[ $(docker inspect --format '{{.State.Running}}' "$name") != true ]]; then
        docker start "$name"
      fi
    done
    ;;
  install)
    : "${OSD_IMAGE:?请指定本机已有的推理镜像}"
    : "${OSD_VOICE_IMAGE:?请指定本机已有的语音镜像}"
    : "${OSD_WEIGHTS:?请指定服务器上的原版 Qwen3.8-27B 目录}"
    test -s "$OSD_WEIGHTS/model.safetensors.index.json"
    test -s "$runtime/voice/tokens.txt"
    for name in "$cpu" "$voice"; do
      if docker container inspect "$name" >/dev/null 2>&1; then
        printf '%s\n' "容器已存在 $name，请先检查状态" >&2
        exit 1
      fi
    done
    common=(--network none --pull never --user "$(id -u):$(id -g)" --label "$identity"
            --cap-drop ALL --security-opt no-new-privileges
            -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e HOME=/tmp
            -e HF_HUB_OFFLINE=1 -e HF_HUB_DISABLE_PROGRESS_BARS=1
            --mount "type=bind,src=$runtime,dst=/runtime"
            --mount "type=bind,src=$PWD/scripts,dst=/probe,readonly")
    docker run -d --name "$cpu" "${common[@]}" --cpus=12 --memory=150g --pids-limit 512 \
      --shm-size=1g -e OMP_NUM_THREADS=12 -e MKL_NUM_THREADS=12 \
      --mount "type=bind,src=$OSD_WEIGHTS,dst=/weights,readonly" \
      --entrypoint python3 "$OSD_IMAGE" /probe/cpu_probe.py /weights /runtime/model.sock
    docker run -d --name "$voice" "${common[@]}" --cpus=2 --memory=2g \
      -e PYTHONPATH=/work/src --mount "type=bind,src=$PWD/src,dst=/work/src,readonly" \
      --entrypoint /opt/osd/bin/python "$OSD_VOICE_IMAGE" \
      /probe/voice_server.py /runtime/voice /runtime/voice.sock
    ;;
  *) printf '%s\n' 'runtime.sh install | start | status | stop | uninstall' >&2; exit 1 ;;
esac
