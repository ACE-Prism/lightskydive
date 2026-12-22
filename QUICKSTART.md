# Quickstart

English | [中文](QUICKSTART_zh.md)

Two paths—pick one based on what you have: use a hosted API if you have no GPU, or self-host with vLLM if you have a Linux server. The client is the macOS floating panel.

Run all commands from the repository root.

## 0. Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 (3.13 also works).

```bash
uv sync --frozen --all-extras
```

`uv sync` installs the optional dependencies for your current OS (macOS panel, WebRTC, local speech).

## 1. Hosted API (no GPU)

Any OpenAI-compatible endpoint that supports image input, streaming output, and tool calling will work: OpenAI, Gemini's OpenAI-compatible endpoint, DeepSeek, hosted Qwen, as well as local Ollama, LM Studio, or vLLM.

Copy [config/api.toml](config/api.toml) and change `endpoint` and `model` for your service:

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

Keys are read from environment variables, never stored in the file. The variable name is set by `api_key_env` and defaults to `OSD_API_KEY`:

```bash
export OSD_API_KEY=sk-...
```

Start the gateway:

```bash
scripts/server.sh config/api.toml --port 8789
```

Open another terminal, start the floating panel, and enter a task:

```bash
scripts/mac.sh --server http://127.0.0.1:8789 --transport ws
```

### Differences between services

Services differ in which request fields they accept; on a 400, turn off the corresponding field as the error suggests:

| Setting | Default | When to change |
|---|---|---|
| `api_reasoning_effort` | `true` | Set `false` if the service rejects `reasoning_effort` |
| `api_tool_choice` | `"required"` | Change to `"auto"` if the service does not support forced tool calls |
| `api_max_tokens_field` | `"max_tokens"` | Newer OpenAI models only accept `max_completion_tokens` |
| `api_stream_usage` | `true` | Set `false` if the service rejects `stream_options` |
| `api_temperature` | `true` | Set `false` if reasoning models reject `temperature = 0` |
| `api_key_env` | `"OSD_API_KEY"` | Change the variable name, or set `""` when no key is needed |

Gemini's OpenAI-compatible API:

```toml
endpoint = "https://generativelanguage.googleapis.com/v1beta/openai/"
model = "gemini-2.5-pro"
```

### Limits of hosted APIs

- Screenshots are sent to the service. The panel controls your real desktop, so you must explicitly set `api_desktop = true` in the config ([config/api.toml](config/api.toml) already sets it).
- `prefill` must be `false`, and `shared_images` cannot be used.
- Only HTTPS endpoints are supported.
- Thinking levels map to `reasoning_effort` (`off → none`, `budget → minimal`, `low`, `medium`, `full → high`).

## 2. Local deployment (vLLM)

Requires a Linux server with allocated 80GB GPUs (A800, H800, or H200). We tested two models:

- **Qwen4-35B-A3B**: 4× H200, official FP8 weights, vLLM 0.36, TP4 pure tensor parallel, MTP 3, CUDA graph capture up to 8192. Config: [config/qwen4.toml](config/qwen4.toml).
- **Qwen3.8-27B**: A800 / H800 / H200, BF16 or FP8 weights, supports 1, 2, 4, or 8 GPUs; `scripts/gpu.sh` handles weight checks and launch. Config: [config/gpu.toml](config/gpu.toml).

### 2.1 Qwen4-35B-A3B (4× H200)

Uses official FP8 weights and vLLM 0.36. These are the flags we use in production; adjust the weight path and `CUDA_VISIBLE_DEVICES` for your machine:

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

Why these flags:

- Pure tensor parallel (no `--enable-expert-parallel`) is faster than expert parallel: with TP4 each GPU gets exactly a 128-wide FP8 block, so the load is balanced.
- CUDA graph capture up to 8192: prefill for a new screen (1000–3000 tokens) no longer launches kernel by kernel, and first token drops from about 115 ms to 59 ms.
- `--no-numa-bind`: with NUMA binding, worker processes start one by one, which is slow when loading from shared storage.
- MTP 3: 2 is slow, and 4 slows down on long thinking.
- Ready once the log shows `Application startup complete`.

### 2.2 Qwen3.8-27B

Requires Docker, a vLLM-compatible image, and a directory with the original BF16 or FP8 weights.

```bash
export OSD_IMAGE=your-vllm-image
export OSD_WEIGHTS=/path/to/Qwen3.8-27B
export OSD_MTP=6 OSD_CONTEXT=32768 OSD_PRECISION=bf16
export OSD_GPU_MEMORY=0.80 OSD_EAGER=0

# Check weights and vLLM flags first (no GPU, no network)
scripts/gpu.sh check

# Specify the allocated host GPU indices (nvidia-smi numbering); passed to the container by UUID
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
scripts/gpu.sh serve
```

`gpu.sh serve` bind-mounts the weights read-only and runs vLLM in the foreground, listening on loopback port 8000 by default.

- `OSD_MTP`: speculative decoding tokens for the prediction head; 0 disables it. Use 6 for Qwen3.8.
- `OSD_PRECISION`: `bf16` or `fp8`, must match the weights.
- `OSD_CONTEXT`: context length; `context` in the gateway config must match.
- `OSD_GPU_MEMORY`: per-GPU memory fraction.
- `OSD_EAGER=1`: disable CUDA graph capture.

The script checks that the GPUs are idle (refuses to start when there are compute processes, memory in use, or high utilization).

### 2.3 Local gateway

On your Mac or workstation, forward port 8000 of the server to localhost over SSH:

```bash
export OSD_GPU_SSH_TARGET=your-server        # an alias in ~/.ssh/config
export OSD_GPU_SSH_PORT=22
export OSD_GPU_PORT=8000

scripts/link.sh start gpu
curl -fsS http://127.0.0.1:8000/v1/models

scripts/server.sh config/qwen4.toml --port 8789   # use config/gpu.toml for Qwen3.8
```

Both configs enable thinking (`low`), multi-action, the interactive preset, and the element list; `config/qwen4.toml` also enables Gemini Live real-time voice. When done, `scripts/link.sh stop gpu` closes the tunnel.

### 2.4 CPU-only verification (optional)

Without a GPU, you can also run a restricted mode on CPU with the original Transformers (thinking off, single concurrency, at most 512 output tokens), suitable for verifying tools and page results. Requires Docker on a Linux server, the original weights, and a local image with PyTorch/Transformers; usage is listed at the end of `scripts/runtime.sh`.

## 3. Using the panel

macOS 14+. On first launch it warns about missing permissions; grant Screen Recording, Accessibility, and Input Monitoring to the launching program in System Settings → Privacy & Security, then restart.

```bash
scripts/mac.sh --server http://127.0.0.1:8789 --transport ws
```

- Compact appearance and the microphone button are on by default; `--no-minimal` restores the full appearance, and `--no-voice` disables the microphone.
- If no voice service is configured on the gateway, clicking the microphone shows a notice in the panel.
- The panel is draggable and remembers its position; the clock button in the top-right corner expands recent tasks.
- Double-press Esc to stop; clicking stop releases any keys held by the assistant.
- Type a task, then press Enter or click the up arrow to run it.

## 4. Voice input

Choose exactly one of the three.

### Gemini Live streaming transcription

```bash
export OSD_GOOGLE_API_KEY=...
```

Add to the config:

```toml
live_voice = "google"
```

The default model is `gemini-transcribe-live-1`. Text appears as you speak, and the finalized sentence is executed as the instruction. The session stays open after a task and keeps listening. `live_voice_chunk` (default 1.0 s) controls how often interim results are sent as draft instructions; set 0 to submit only at the end of a sentence.

### OpenAI Realtime transcription

```bash
export OSD_OPENAI_API_KEY=...
```

```toml
live_voice = "openai"
```

The default model is `gpt-live-transcribe`. OpenAI Realtime transcription does not support server-side VAD, so the gateway detects speech and pauses locally by volume and submits a sentence after about 0.8 s of silence. Concatenated `delta` text serves as the draft instruction.

### Local recognition

```toml
voice_endpoint = "http://127.0.0.1:18747/voice"   # standalone recognition service
# or
speech = "/path/to/sherpa-onnx-model-dir"          # local sherpa-onnx model directory
```

Use `scripts/download_voice.sh ~/.local/share/lightskydive/voice` to download the Sherpa-ONNX bilingual model (SHA-256 verified), then point `speech` at that directory.

### Starting

```bash
scripts/mac.sh --server http://127.0.0.1:8789 --transport ws
```

Hold the microphone button to speak; press it again to stop. In real-time mode you can also act while speaking.

## 5. Troubleshooting

**Gateway fails to start and reports missing environment variables**
With `backend = "api"`, check that the variable named by `api_key_env` is set; with `live_voice` on, check `OSD_GOOGLE_API_KEY` / `OSD_OPENAI_API_KEY`.

**Model returns HTTP 400**
Turn off the corresponding compatibility switch as the error suggests; see "Differences between services" above.

**Panel reports insufficient permissions**
Grant Screen Recording, Accessibility, and Input Monitoring to the launching program (Terminal or uv) in System Settings, then fully quit and relaunch.

**Task never finishes / hangs**
In interactive mode, the agent pauses when the same action repeats and the screen does not change; you can add an instruction or click continue. Check `model_idle_seconds` (pauses after 30 s without useful output by default).

**Model cannot read small text**
In interactive mode, `zoom` high-resolution crops are enabled automatically; you can also set `image_format = "webp"` to reduce upload size.

**Changing settings**
Copy `config/gpu.toml` or `config/api.toml` to `config/xxx.local.toml` and edit; `.gitignore` ignores `*.local.toml`.
