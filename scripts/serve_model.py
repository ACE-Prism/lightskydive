"""在部署容器内校验原版权重及卡的可用状态，再启动 vLLM。"""

import argparse
import csv
import json
import os
import re
import subprocess
from pathlib import Path

CAPABILITIES = {"A800": (8, 0), "H800": (9, 0), "H200": (9, 0)}
UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


def validate_precision(config, precision):
    quant = config.get("quantization_config")
    if config["text_config"].get("dtype") != "bfloat16":
        raise ValueError("未量化部分必须为 BF16")
    if precision == "bf16" and not quant:
        return
    if (
        precision == "fp8"
        and quant
        and quant.get("quant_method") == "fp8"
        and quant.get("fmt") == "e4m3"
        and quant.get("activation_scheme") == "dynamic"
        and quant.get("weight_block_size") == [128, 128]
    ):
        return
    raise ValueError("OSD_PRECISION 须与原版 bf16 或 fp8 权重匹配")


def validate(weights, mtp, precision="bf16"):
    config = json.loads((weights / "config.json").read_text())
    text = config["text_config"]
    if (
        config["model_type"] != "qwen3_5"
        or text["hidden_size"] != 5120
        or "vision_config" not in config
    ):
        raise ValueError("需要 Qwen3.8-27B 多模态权重")
    validate_precision(config, precision)
    index = json.loads((weights / "model.safetensors.index.json").read_text())["weight_map"]
    if not any("visual." in key for key in index):
        raise ValueError("缺少视觉编码器")
    targets = [k for k in index if k.startswith("mtp.")]
    if mtp and not targets:
        raise ValueError("开启 MTP 需要原版预测头")
    for path in {
        *index.values(),
        "chat_template.jinja",
        "tokenizer.json",
        "preprocessor_config.json",
    }:
        if not (weights / path).is_file():
            raise FileNotFoundError(path)
    print(
        f"{precision.upper()} · {len(set(index.values()))} 个分片 · {len(targets)} 项 MTP 参数",
        flush=True,
    )


def gpu_budget():
    fraction = float(os.environ.get("OSD_GPU_MEMORY", "0.80"))
    if not 0 < fraction < 1:
        raise ValueError("OSD_GPU_MEMORY 必须是 0 和 1 之间的显存比例")
    return fraction


def select_cards(cards, inventory, busy, *, budget=0.80, shared=None):
    if (
        len(set(cards)) != len(cards)
        or len(cards) not in {1, 2, 4, 8}
        or not all(c.isdecimal() or UUID.fullmatch(c) for c in cards)
    ):
        raise ValueError("CUDA_VISIBLE_DEVICES 需要指定 1、2、4 或 8 张不同的卡")
    devices = {}
    for row in csv.reader(inventory.splitlines(), skipinitialspace=True):
        index, uid, *_ = row
        devices[index] = devices[uid] = row
    selected = []
    expected = None
    for card in cards:
        if card not in devices:
            raise RuntimeError(f"找不到指定的 GPU {card}")
        index, uid, name, free, total, use, driver, capability = devices[card]
        if not UUID.fullmatch(uid) or uid in selected:
            raise ValueError("GPU UUID 无效或重复")
        kind = next((k for k in CAPABILITIES if k in name.replace("-", " ").split()), None)
        if not kind or int(total) < 78000:
            raise RuntimeError(f"GPU {index} 需要 A800 或 H800 80GB")
        if expected and expected != CAPABILITIES[kind]:
            raise RuntimeError("同一组张量并行不能混用 A800 和 H800")
        expected = CAPABILITIES[kind]
        if capability != ".".join(map(str, expected)):
            raise RuntimeError(f"GPU {index} 的计算能力与 {kind} 不匹配")
        # 共享豁免仅限指定的物理设备，仍需给 CUDA 和现有进程留出余量。
        if uid == shared:
            if int(use) > 5 or int(free) < int(total) * (budget + 0.05):
                raise RuntimeError(f"GPU {index} 正在计算或显存余量不足")
            print(f"GPU {index} 已明确允许共享，预算 {budget:.1%}", flush=True)
        elif uid in busy or int(free) < int(total) * max(0.96, budget) or int(use) > 5:
            raise RuntimeError(f"GPU {index} 已有任务，请选择空闲卡")
        selected.append(uid)
        print(f"GPU {index} · {name} · driver {driver} · {free} MiB free", flush=True)
    if shared is not None and shared not in selected:
        raise ValueError("OSD_SHARED_GPU_UUID 须为选中设备的完整 UUID")
    return selected, expected


def verify_cards(cards, precision="bf16"):
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.free,memory.total,utilization.gpu,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    busy = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True
    )
    selected, expected = select_cards(
        cards,
        raw,
        set(busy.splitlines()),
        budget=gpu_budget(),
        shared=os.environ.get("OSD_SHARED_GPU_UUID"),
    )
    if precision == "fp8" and expected != (9, 0):
        raise RuntimeError("本次 FP8 配置需要 H800 或 H200")
    # CUDA 与 nvidia-smi 的编号顺序可能不同，初始化前锁定同一组物理设备。
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(selected)
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != len(cards):
        raise RuntimeError("CUDA 环境与可见卡数量不匹配")
    if not torch.cuda.is_bf16_supported() or any(
        torch.cuda.get_device_capability(i) != expected for i in range(len(cards))
    ):
        raise RuntimeError(f"需要 SM{expected[0]}{expected[1]} BF16 支持")
    print(f"torch {torch.__version__} CUDA {torch.version.cuda}", flush=True)


def arguments(weights, tp, mtp, context, images, retention, port, precision="bf16"):
    args = [
        "serve",
        str(weights),
        "--served-model-name",
        "qwen3.8-27b",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        str(tp),
        "--gpu-memory-utilization",
        str(gpu_budget()),
        "--max-model-len",
        str(context),
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--max-num-seqs",
        "4",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--reasoning-parser",
        "qwen3",
        "--chat-template-content-format",
        "openai",
        "--limit-mm-per-prompt",
        json.dumps({"image": 3, "video": 0}),
    ]
    eager = os.environ.get("OSD_EAGER", "0")
    if eager not in {"0", "1"}:
        raise ValueError("OSD_EAGER 须为 0 或 1")
    if eager == "1":
        args.append("--enforce-eager")
    if precision == "fp8":
        args += ["--quantization", "fp8"]
    if mtp:
        args += ["--speculative-config", json.dumps(dict(method="mtp", num_speculative_tokens=mtp))]
    if retention is not None:
        args += ["--prefix-cache-retention-interval", str(retention)]
    # 试验用的额外参数按空格拆开追加在最后，定下来的再改成有名字的环境变量。
    args += os.environ.get("OSD_VLLM_ARGS", "").split()
    if images:
        images = images.resolve(strict=True)
        if not images.is_dir() or images.stat().st_mode & 0o077:
            raise ValueError("共享图片目录须为专用的 0700 目录")
        args += ["--allowed-local-media-path", str(images)]
    return args


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("--check", action="store_true", help="只检查权重和 vLLM 参数")
    options = p.parse_args()
    mtp = int(os.environ["OSD_MTP"])
    if not 0 <= mtp <= 8:
        raise ValueError("OSD_MTP 须在 0 到 8 之间")
    images = os.environ.get("OSD_SHARED_IMAGES")
    retention = os.environ.get("OSD_RETENTION")
    precision = os.environ.get("OSD_PRECISION", "bf16")
    validate(options.weights, mtp, precision)
    if options.check:
        # 离线解析器会初始化 vLLM 平台，检查时不探测 CUDA。
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["VLLM_TARGET_DEVICE"] = "cpu"
        from vllm.entrypoints.common.cli_args import make_arg_parser
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        parser = make_arg_parser(FlexibleArgumentParser())
        for tp in (1, 2, 4, 8):
            args = arguments(
                options.weights,
                tp,
                mtp,
                int(os.environ.get("OSD_CONTEXT", "262144")),
                Path(images) if images else None,
                retention,
                8000,
                precision,
            )
            parser.parse_args(args[1:])
            print(f"TP{tp} 参数验证通过")
        return
    cards = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    verify_cards(cards, precision)
    command = arguments(
        options.weights,
        len(cards),
        mtp,
        int(os.environ.get("OSD_CONTEXT", "262144")),
        Path(images) if images else None,
        retention,
        int(os.environ.get("OSD_PORT", "8000")),
        precision,
    )
    os.execvp("vllm", ["vllm", *command])


if __name__ == "__main__":
    main()
