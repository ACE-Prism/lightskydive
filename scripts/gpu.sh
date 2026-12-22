#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $(uname -s) != Linux ]]; then
    printf '%s\n' '请在 Linux 推理服务器上运行' >&2
    exit 1
fi
if [[ $# != 1 || ( $1 != check && $1 != serve ) ]]; then
    printf '%s\n' '用法：scripts/gpu.sh check | serve' >&2
    exit 1
fi
: "${OSD_IMAGE:?请指定服务器已有的 vLLM 镜像}"
: "${OSD_WEIGHTS:?请指定服务器已有的 Qwen3.8-27B 权重目录}"
: "${OSD_MTP:?请指定预测头长度，关闭时设为 0}"
weights=$(realpath -e "$OSD_WEIGHTS")
if [[ ! -r "$weights/config.json" || ! -r "$weights/model.safetensors.index.json" ]]; then
    printf '%s\n' '无法读取模型配置或权重索引' >&2
    exit 1
fi
options=(--rm --init --pull never --user "$(id -u):$(id -g)" --cap-drop ALL
         --security-opt no-new-privileges -e HOME=/tmp -e HF_HUB_OFFLINE=1
         -e VLLM_NO_USAGE_STATS=1 -e OSD_MTP -e OSD_PRECISION -e OSD_CONTEXT -e OSD_PORT -e OSD_RETENTION
         -e OSD_GPU_MEMORY -e OSD_SHARED_GPU_UUID -e OSD_EAGER -e OMP_NUM_THREADS=1
         --workdir /tmp --entrypoint python3
         --mount "type=bind,src=$weights,dst=/weights,readonly"
         --mount "type=bind,src=$PWD/scripts/serve_model.py,dst=/serve_model.py,readonly")
# Docker 不继承宿主机的补充组，只传递用户已有的模型目录所属组。
group=$(stat -c %g "$weights")
if [[ "$group" != "$(id -g)" && " $(id -G) " == *" $group "* ]]; then
    options+=(--group-add "$group")
fi
args=(/serve_model.py /weights)
if [[ "$1" == check ]]; then
    options+=(--network none -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=
              -e VLLM_TARGET_DEVICE=cpu --cpus 2 --memory 6g)
    args+=(--check)
else
    : "${CUDA_VISIBLE_DEVICES:?请明确指定已分配的宿主机卡号}"
    if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
        printf '%s\n' '请按宿主机 nvidia-smi 编号选卡' >&2
        exit 1
    fi
    IFS=, read -ra cards <<<"$CUDA_VISIBLE_DEVICES"
    case ${#cards[@]} in
        1|2|4|8) ;;
        *) printf '%s\n' '仅支持 1、2、4、8 张卡' >&2; exit 1 ;;
    esac
    devices=""
    for card in "${cards[@]}"; do
        uid=$(nvidia-smi --id="$card" --query-gpu=uuid --format=csv,noheader)
        if [[ ! "$uid" =~ ^GPU-[0-9a-fA-F-]{36}$ || ",$devices," == *",$uid,"* ]]; then
            printf '%s\n' 'GPU 编号无效或重复' >&2
            exit 1
        fi
        devices="${devices:+$devices,}$uid"
    done
    options+=(--network host --shm-size 8g --gpus "\"device=$devices\""
              -e "CUDA_VISIBLE_DEVICES=$devices" -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
fi
exec docker run "${options[@]}" "$OSD_IMAGE" "${args[@]}"
