# Quickstart

[English](QUICKSTART.md) | 中文

两条路，按手头的条件选一条：没有 GPU 就用托管 API，有 Linux 服务器就用 vLLM 自部署。客户端是 macOS 浮窗。

所有命令都在仓库根目录执行。

## 0. 准备

需要 [uv](https://docs.astral.sh/uv/)、Python 3.12（3.13 也可以）。

```bash
uv sync --frozen --all-extras
```

`uv sync` 会按当前系统装好可选依赖（macOS 浮窗、WebRTC、本地语音）。

## 1. 接托管 API（不用 GPU）

任何支持图片输入、流式输出和工具调用的 OpenAI 兼容接口都可以：OpenAI、Gemini 的 OpenAI 兼容端点、DeepSeek、Qwen 的托管服务，以及本机的 Ollama、LM Studio、vLLM。

复制 [config/api.toml](config/api.toml)，按你的服务改 `endpoint` 和 `model`：

```toml
backend = "api"
endpoint = "https://api.openai.com/v1"
model = "gpt-5"
prefill = false
mode = "low"
multi = true
elements = true
api_max_tokens_field = "max_completion_tokens"
api_temperature = false
api_desktop = true
```

密钥从环境变量读，不写进文件。变量名由 `api_key_env` 指定，默认 `OSD_API_KEY`：

```bash
export OSD_API_KEY=sk-...
```

启动网关：

```bash
scripts/server.sh config/api.toml --port 8789
```

另开一个终端启动浮窗，输入任务：

```bash
scripts/mac.sh --server http://127.0.0.1:8789 --transport ws
```

### 各服务的差异

服务对请求字段的支持不一样，遇到 400 就按报错关掉对应的字段：

| 配置 | 默认 | 什么时候改 |
|---|---|---|
| `api_reasoning_effort` | `true` | 服务不认 `reasoning_effort` 时设 `false` |
| `api_tool_choice` | `"required"` | 服务不支持强制工具调用时改 `"auto"` |
| `api_max_tokens_field` | `"max_tokens"` | 较新的 OpenAI 模型只认 `max_completion_tokens` |
| `api_stream_usage` | `true` | 服务不认 `stream_options` 时设 `false` |
| `api_temperature` | `true` | 推理模型不接受 `temperature = 0` 时设 `false` |
| `api_key_env` | `"OSD_API_KEY"` | 换变量名，或设 `""` 表示不需要密钥 |

Gemini 的 OpenAI 兼容接口：

```toml
endpoint = "https://generativelanguage.googleapis.com/v1beta/openai/"
model = "gemini-2.5-pro"
```

### 托管 API 的边界

- 截图会发给服务。浮窗操作的是真实桌面，所以要在配置里显式设 `api_desktop = true`（[config/api.toml](config/api.toml) 已经设了）。
- `prefill` 必须为 `false`，也不能用 `shared_images`。
- 只支持 HTTPS 地址。
- 思考档位换算成 `reasoning_effort`（`off → none`、`budget → minimal`、`low`、`medium`、`full → high`）。

## 2. 本地部署（vLLM）

需要一台 Linux 服务器，有已分配的 80GB 显卡（A800、H800 或 H200）。我们测过两种模型：

- **Qwen4-35B-A3B**：4 张 H200，官方 FP8 权重，vLLM 0.36，TP4 纯张量并行，MTP 3，CUDA 图捕获到 8192。配置文件 [config/qwen4.toml](config/qwen4.toml)。
- **Qwen3.8-27B**：A800 / H800 / H200，BF16 或 FP8 权重，支持 1、2、4、8 张卡，`scripts/gpu.sh` 负责权重校验和启动。配置文件 [config/gpu.toml](config/gpu.toml)。

### 2.1 Qwen4-35B-A3B（4 张 H200）

用官方 FP8 权重和 vLLM 0.36。下面是我们线上用的参数，按机器改权重路径和 `CUDA_VISIBLE_DEVICES`：

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
vllm serve /path/to/Qwen4-35B-A3B-FP8 \
  --served-model-name qwen4-35b-a3b \
  --host 127.0.0.1 --port 8000 \
  --trust-remote-code \
  --tensor-parallel-size 4 \
  --no-numa-bind \
  -cc.max_cudagraph_capture_size=8192 \
  "-cc.cudagraph_capture_sizes=[1,2,3,4,5,6,8,16,24,32,40,48,56,64,128,256,384,512,768,1024,1280,1536,1792,2048,2304,2560,2816,3072,3584,4096,4608,5120,5632,6144,6656,7168,7680,8192]" \
  --moe-backend triton \
  --gpu-memory-utilization 0.85 \
  --max-model-len 262144 \
  --max-num-seqs 16 \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --limit-mm-per-prompt '{"image": 3, "video": 0}'
```

几个参数的来由：

- 纯张量并行（不开 `--enable-expert-parallel`）比专家并行快：TP4 时每张卡正好分到 128 宽的 FP8 分块，负载均匀。
- CUDA 图捕获上限设到 8192：新画面那一步的预填（1000–3000 token）不再逐个内核跑，首 token 从约 115 毫秒降到 59 毫秒。
- `--no-numa-bind`：NUMA 绑定时工作进程要逐个启动，从共享盘加载很慢。
- MTP 取 3：2 慢，4 在长思考上变慢。
- 日志出现 `Application startup complete` 即就绪。

### 2.2 Qwen3.8-27B

需要 Docker、一个兼容 vLLM 的镜像和原版 BF16 或 FP8 权重目录。

```bash
export OSD_IMAGE=your-vllm-image
export OSD_WEIGHTS=/path/to/Qwen3.8-27B
export OSD_MTP=6 OSD_CONTEXT=32768 OSD_PRECISION=bf16
export OSD_GPU_MEMORY=0.80 OSD_EAGER=0

# 先检查权重和 vLLM 参数（不挂显卡、不联网）
scripts/gpu.sh check

# 指定已分配的宿主机卡号（nvidia-smi 编号），按 UUID 传给容器
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
scripts/gpu.sh serve
```

`gpu.sh serve` 只读挂载权重，前台运行 vLLM，默认监听回环地址的 8000 端口。

- `OSD_MTP`：预测头推测解码的 token 数，0 关闭。Qwen3.8 上取 6。
- `OSD_PRECISION`：`bf16` 或 `fp8`，须与权重匹配。
- `OSD_CONTEXT`：上下文长度，网关配置里的 `context` 要和它一致。
- `OSD_GPU_MEMORY`：每卡显存比例。
- `OSD_EAGER=1`：关闭 CUDA 图捕获。

脚本会检查卡是否空闲（有计算进程、显存占用或使用率过高时拒绝启动）。

### 2.3 本机网关

在 Mac 或工作站上，用 SSH 把服务器的 8000 端口转到本机：

```bash
export OSD_GPU_SSH_TARGET=your-server        # ~/.ssh/config 里的别名
export OSD_GPU_SSH_PORT=22
export OSD_GPU_PORT=8000

scripts/link.sh start gpu
curl -fsS http://127.0.0.1:8000/v1/models

scripts/server.sh config/qwen4.toml --port 8789   # Qwen3.8 用 config/gpu.toml
```

两份配置都打开了思考（`low`）、多动作、交互预设和控件表；`config/qwen4.toml` 还打开了 Gemini Live 实时语音。用完后 `scripts/link.sh stop gpu` 断开隧道。

### 2.4 只用 CPU 验证（可选）

没有 GPU 时也可以用原版 Transformers 在 CPU 上跑一个受限模式（关闭思考、单并发、最多 512 输出 token），适合验证工具和页面结果。需要 Linux 服务器上的 Docker、原版权重和一个含 PyTorch/Transformers 的本地镜像，`scripts/runtime.sh` 末尾列出了用法。

## 3. 使用浮窗

macOS 14+。第一次启动会提示缺少权限，到「系统设置 → 隐私与安全性」给启动程序授予屏幕录制、辅助功能和输入监控，再重新启动。

```bash
scripts/mac.sh --server http://127.0.0.1:8789 --transport ws
```

- 精简外观和麦克风按钮默认开启，`--no-minimal` 回到完整外观，`--no-voice` 关掉麦克风。
- 网关没配语音服务时，点麦克风会在浮窗里提示。
- 浮窗可以拖动，位置会记住；右上角时钟按钮展开最近任务。
- 双击 Esc 停止；点停止会松开助手按住的按键。
- 输入任务，回车或点向上箭头执行。

## 4. 语音输入

三种方式只能选一种。

### Gemini Live 流式转写

```bash
export OSD_GOOGLE_API_KEY=...
```

配置里加：

```toml
live_voice = "google"
```

模型默认 `gemini-transcribe-live-1`，边说边出文字，句末定稿后按指令执行。任务做完后会话不结束，继续听下一句。`live_voice_chunk`（默认 1.0 秒）控制中间结果多久作为草稿指令下发，设 0 只在句末提交。

### OpenAI Realtime 转写

```bash
export OSD_OPENAI_API_KEY=...
```

```toml
live_voice = "openai"
```

模型默认 `gpt-live-transcribe`。OpenAI Realtime 转写不支持服务端 VAD，网关在本地按音量检测说话和停顿，停顿约 0.8 秒后提交这一句。中间的 `delta` 文字拼起来作为草稿指令。

### 本地识别

```toml
voice_endpoint = "http://127.0.0.1:18747/voice"   # 独立识别服务
# 或
speech = "/path/to/sherpa-onnx-model-dir"          # 本地 sherpa-onnx 模型目录
```

用 `scripts/download_voice.sh ~/.local/share/lightskydive/voice` 下载 Sherpa-ONNX 双语模型（校验 SHA-256），再把 `speech` 指向该目录。

### 启动

```bash
scripts/mac.sh --server http://127.0.0.1:8789 --transport ws
```

按住麦克风按钮说话；再按一次结束。实时模式下也可以边说边做。

## 5. 常见问题

**网关起不来，提示环境变量缺失**
`backend = "api"` 时检查 `api_key_env` 指定的变量是否设置；`live_voice` 打开时检查 `OSD_GOOGLE_API_KEY` / `OSD_OPENAI_API_KEY`。

**模型返回 HTTP 400**
按报错关掉对应的兼容开关，见上面「各服务的差异」。

**浮窗提示权限不足**
到系统设置里给启动程序（终端或 uv）授予屏幕录制、辅助功能、输入监控，然后完全退出重开。

**任务一直不结束 / 卡住**
交互模式下连续重复同一动作且画面没变化会暂停，可以补充指令或点继续。检查 `model_idle_seconds`（默认 30 秒无有效输出会暂停）。

**模型看不懂小字**
交互模式下会自动启用 `zoom` 局部高清图；也可以把 `image_format = "webp"` 打开以减小上行体积。

**想改配置**
复制 `config/gpu.toml` 或 `config/api.toml` 为 `config/xxx.local.toml` 再改，`.gitignore` 会忽略 `*.local.toml`。
