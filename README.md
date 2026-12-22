# LightSkyDive

English | [中文](README_zh.md)

LightSkyDive is an open-source, lightweight real-time desktop agent: the model looks at the screen, clicks and types, and the user can interrupt or take over at any moment.

It works with any OpenAI-compatible multimodal API (GPT, Gemini, DeepSeek, Qwen, etc.), or you can serve a local multimodal model such as Qwen4-35B-A3B, Qwen3.8-27B, or larger models with vLLM for a better experience. Voice input supports Gemini Live / OpenAI Realtime streaming transcription, or a local recognizer.

| Backend | Model | Reference config |
|---|---|---|
| `backend = "api"` | Any OpenAI-compatible vision model | [config/api.toml](config/api.toml) |
| `backend = "vllm"` | Qwen4-35B-A3B (vLLM 0.36) | [config/qwen4.toml](config/qwen4.toml) |
| `backend = "vllm"` | Qwen3.8-27B | [config/gpu.toml](config/gpu.toml) |
| `backend = "vllm"` | Other local vLLM servers | Change `endpoint` / `model` |

For full instructions see [QUICKSTART.md](QUICKSTART.md) ([中文](QUICKSTART_zh.md)).

## Demo

### 1. Quick execution from a text prompt

<!-- Upload demo01.mp4 through the GitHub web editor and replace VIDEO_1_URL with the resulting user-attachments URL. -->
<video controls src="VIDEO_1_URL"></video>

**Task prompt:**

> Use Chrome to open `~/Documents/LightSkyDive-Tasks/laptops.html` and copy the model, price, memory, and weight of the four laptops into a new Excel workbook: columns A through D, with headers in row 1 (Model / Price / Memory GB / Weight kg). In column E, use a formula to calculate the price per GB of memory (price / memory GB, entering memory as a number); below the table, use formulas to calculate the average price and identify the model with the lowest price per GB, and save it as `~/Documents/LightSkyDive-Tasks/outputs/laptops.xlsx`. Then create a new Word document with a report explaining which laptop is the cheapest (with its price) and which has the best price per GB (with its price per GB), and save it as `~/Documents/LightSkyDive-Tasks/outputs/recommend.docx`.

### 2. Long-horizon task with real-time voice interaction

<!-- Upload demo02.mp4 through the GitHub web editor and replace VIDEO_2_URL with the resulting user-attachments URL. -->
<video controls src="VIDEO_2_URL"></video>

## Installation

Requires [uv](https://docs.astral.sh/uv/), Python 3.12 or 3.13, and macOS 14+.

```bash
uv sync --frozen --all-extras
```

## Quick start

### Hosted API (no GPU)

[config/api.toml](config/api.toml) is an example for OpenAI-compatible endpoints. Keys are read from environment variables only:

```bash
export OSD_API_KEY=sk-...
scripts/server.sh config/api.toml --port 8789
```

Open another terminal and start the floating panel:

```bash
scripts/mac.sh --server http://127.0.0.1:8789 --transport ws
```

Screenshots are sent to the hosted service, and the config explicitly sets `api_desktop = true`. Services differ in which request fields they accept; if you get a 400, adjust the `api_*` switches in `config/api.toml` as the error suggests. Local services that need no key can set `api_key_env` to `""`.

### Local deployment (vLLM)

- **Qwen4-35B-A3B**: 4× H200, official FP8 weights, vLLM 0.36, TP4 pure tensor parallel, MTP 3. Config: [config/qwen4.toml](config/qwen4.toml).
- **Qwen3.8-27B**: A800/H800/H200, BF16 or FP8, launched with `scripts/gpu.sh`. Config: [config/gpu.toml](config/gpu.toml).

Qwen3.8-27B example:

```bash
# Inference server
export OSD_IMAGE=... OSD_WEIGHTS=... OSD_MTP=6 OSD_CONTEXT=32768
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
scripts/gpu.sh serve

# Local machine
scripts/link.sh start gpu
scripts/server.sh config/gpu.toml --port 8789
```

For Qwen4 vLLM launch flags, see section 2 of [QUICKSTART.md](QUICKSTART.md).

## Floating panel client

On first launch, follow the prompts to grant Screen Recording, Accessibility, and Input Monitoring in System Settings → Privacy & Security.

```bash
scripts/mac.sh --server http://127.0.0.1:8789 --transport ws
```

- Press Enter or click the up arrow to run a task
- Double-press Esc or click stop to stop immediately, releasing any keys held by the assistant
- Moving the mouse, typing, or clicking takes over from the assistant; it resumes from the new screen once you go quiet
- The panel is draggable and remembers its position
- Compact appearance and the microphone button are enabled by default (disable with `--no-minimal` / `--no-voice`); if the gateway has no voice service configured or cannot connect, clicking the microphone shows a notice in the panel

## Voice input

| Mode | Config | Requires |
|---|---|---|
| Gemini Live streaming transcription | `live_voice = "google"` | `OSD_GOOGLE_API_KEY` |
| OpenAI Realtime transcription | `live_voice = "openai"` | `OSD_OPENAI_API_KEY` |
| Local recognition | `voice_endpoint` or `speech` | Your own service or a local model |

```toml
live_voice = "google"    # or "openai"
live_voice_chunk = 1.0   # how often interim results are sent as draft instructions
```

Text appears as you speak; interim results are sent as draft instructions every `live_voice_chunk` seconds, and the finalized sentence is executed at the end. The session stays open after an answer and keeps listening. `live_voice = "google-duplex"` uses Gemini as a voice front desk and speaks replies aloud.

## Common settings

See [src/lightskydive/config.py](src/lightskydive/config.py) for the full set of options.

| Setting | Purpose |
|---|---|
| `backend` | `api` / `vllm` / `cpu` |
| `endpoint` / `model` | Model address and name; API endpoints must use HTTPS |
| `mode` | Thinking level: `full` / `low` / `budget` / `adaptive` / `off` |
| `multi` | Emit multiple actions per turn |
| `elements` | Provide the visible control list to the model |
| `interactive` | Interactive panel preset |
| `live_voice` | Real-time voice, see above |

## Comparison with Freefall

| | Freefall | LightSkyDive |
|---|---|---|
| Model | Any hosted or local model, with planning and decision models | One VLM handles planning, grounding, and wrap-up; works with APIs or self-hosted models |
| Inference | Unmodified | Ships vLLM deployment tuning: prefix caching, speculative decoding, idle prefill, thinking levels, etc. |
| Action format | Custom line commands | Native tool calls |
| Risk and staleness | Delegated to the decision model, costing an extra round trip | Local rules decide in milliseconds; landing point is checked pixel-by-pixel before execution |
| Voice | Starts while speaking, local recognition, read-aloud | Gemini Live / OpenAI Realtime streaming transcription, act while speaking, local recognition also supported |
| Deployment | Desktop app | Local gateway + macOS floating panel |

We have also done some exploratory work on the inference side: the same orchestration can switch between turn-based, streaming, multi-action, element list, and thinking levels.

## Citation

If you use LightSkyDive in your work, please cite this repository:

```bibtex
@misc{lightskydive,
  title = {LightSkyDive: A Lightweight Real-Time Desktop Agent},
  author = {Xu, Chenting and Liu, Yichen and Zhang, Tianrui},
  year = {2026},
  howpublished = {\url{https://github.com/ACE-Prism/lightskydive}},
}
```

## License

[MIT](LICENSE). Model weights, voice assets, and APIs are subject to their own terms.
