# LightSkyDive

[English](README.md) | 中文

LightSkyDive 是一个开源的轻量级实时桌面操作助手：模型看屏幕、点击、输入，用户随时可以打断或接管。

可以接入任何 OpenAI 兼容的多模态 API（GPT、Gemini、DeepSeek、Qwen 等），也可以通过 vLLM 等本地部署 Qwen4-35B-A3B、Qwen3.8-27B 或更高参数量的多模态大模型以获得更好的体验。语音输入支持 Gemini Live / OpenAI Realtime 实时转写，也可接本地识别。

| 后端 | 模型 | 参考配置 |
|---|---|---|
| `backend = "api"` | 任意 OpenAI 兼容的视觉模型 | [config/api.toml](config/api.toml) |
| `backend = "vllm"` | Qwen4-35B-A3B（vLLM 0.36） | [config/qwen4.toml](config/qwen4.toml) |
| `backend = "vllm"` | Qwen3.8-27B | [config/gpu.toml](config/gpu.toml) |
| `backend = "vllm"` | 其他本地 vLLM 服务 | 改 `endpoint` / `model` |

完整步骤见 [QUICKSTART_zh.md](QUICKSTART_zh.md)（[English](QUICKSTART.md)）。

## 演示

### 1. 输入任务文本快速执行演示

<!-- 通过 GitHub 网页编辑器上传 demo01.mp4，把 https://github.com/user-attachments/assets/34237725-9ba4-446d-8139-8b8872db4792 替换成生成的 user-attachments 链接。 -->
<video controls src="https://github.com/user-attachments/assets/34237725-9ba4-446d-8139-8b8872db4792"></video>

**任务提示词：**

> 用 Chrome 打开 ~/Documents/LightSkyDive-Tasks/laptops.html，把四款笔记本的型号、价格、内存、重量抄进新建的 Excel 工作簿：A到 D 列，第一行写表头（型号 / 价格 / 内存GB / 重量kg）。在 E 列用公式算每 GB 内存的价格（价格 / 内存GB，内存填数字）；在表下面用公式算平均价格，指出每 GB 价格最低的型号，存成 ~/Documents/LightSkyDive-Tasks/outputs/laptops.xlsx。然后新建一个 Word 文档，写一份报告，说明最便宜的是哪一款（带价格）、每 GB 性价比最高的是哪一款（带每 GB 价格），保存成 ~/Documents/LightSkyDive-Tasks/outputs/recommend.docx。

### 2. 长程任务语音实时交互展示

<!-- 通过 GitHub 网页编辑器上传 demo02.mp4，把 https://github.com/user-attachments/assets/b738f613-a583-4271-a714-4fe818b5d1ed 替换成生成的 user-attachments 链接。 -->
<video controls src="https://github.com/user-attachments/assets/b738f613-a583-4271-a714-4fe818b5d1ed"></video>

## 安装

需要 [uv](https://docs.astral.sh/uv/)、Python 3.12 或 3.13、macOS 14+。

```bash
uv sync --frozen --all-extras
```

## 快速开始

### 接托管 API（不用 GPU）

[config/api.toml](config/api.toml) 是 OpenAI 兼容接口的示例。密钥只从环境变量读取：

```bash
export OSD_API_KEY=sk-...
scripts/server.sh config/api.toml --port 8789
```

另开一个终端启动浮窗：

```bash
scripts/mac.sh --server http://127.0.0.1:8789 --transport ws
```

截图会发给托管服务，配置里显式设置了 `api_desktop = true`。各服务对请求字段的支持不同，遇到 400 按提示调整 `config/api.toml` 里的 `api_*` 开关；不需要密钥的本机服务可以把 `api_key_env` 设为 `""`。

### 本地部署示例（vLLM）

- **Qwen4-35B-A3B**：4 张 H200，官方 FP8 权重，vLLM 0.36，TP4 纯张量并行，MTP 3。配置 [config/qwen4.toml](config/qwen4.toml)。
- **Qwen3.8-27B**：A800/H800/H200，BF16 或 FP8，用 `scripts/gpu.sh` 启动。配置 [config/gpu.toml](config/gpu.toml)。

Qwen3.8-27B 示例：

```bash
# 推理服务器
export OSD_IMAGE=... OSD_WEIGHTS=... OSD_MTP=6 OSD_CONTEXT=32768
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
scripts/gpu.sh serve

# 本机
scripts/link.sh start gpu
scripts/server.sh config/gpu.toml --port 8789
```

Qwen4 的 vLLM 启动参数见 [QUICKSTART_zh.md](QUICKSTART_zh.md) 第 2 节。

## 浮窗客户端

首次启动时按提示在「系统设置 → 隐私与安全性」给启动程序授予屏幕录制、辅助功能和输入监控权限。

```bash
scripts/mac.sh --server http://127.0.0.1:8789 --transport ws
```

- 回车或点向上箭头执行任务
- 双击 Esc 或点停止立刻停止，并松开助手按住的按键
- 用户动鼠标、按键、点击会抢占助手，静默后按新画面继续
- 浮窗可拖动，位置会记住
- 精简外观和麦克风按钮默认开启（`--no-minimal` / `--no-voice` 关闭）；网关没配语音或连不上时，点麦克风会在浮窗里提示

## 语音输入

| 方式 | 配置 | 需要 |
|---|---|---|
| Gemini Live 流式转写 | `live_voice = "google"` | `OSD_GOOGLE_API_KEY` |
| OpenAI Realtime 转写 | `live_voice = "openai"` | `OSD_OPENAI_API_KEY` |
| 本地识别 | `voice_endpoint` 或 `speech` | 自建服务或本地模型 |

```toml
live_voice = "google"    # 或 "openai"
live_voice_chunk = 1.0   # 中间结果多久作为草稿指令下发
```

边说边出文字，中间结果每隔 `live_voice_chunk` 秒作为草稿指令下发，句末定稿后执行；答完不断会话，接着听下一句。`live_voice = "google-duplex"` 可把 Gemini 当语音前台并朗读回复。

## 常用配置

完整配置见 [src/lightskydive/config.py](src/lightskydive/config.py)。

| 配置 | 作用 |
|---|---|
| `backend` | `api` / `vllm` / `cpu` |
| `endpoint` / `model` | 模型地址和名称，API 须 HTTPS |
| `mode` | 思考档位：`full` / `low` / `budget` / `adaptive` / `off` |
| `multi` | 一轮输出多个动作 |
| `elements` | 把可见控件表给模型 |
| `interactive` | 浮窗交互预设 |
| `live_voice` | 实时语音，见上 |

## 和 Freefall 对比

| | Freefall | LightSkyDive |
|---|---|---|
| 模型 | 任意托管或本地模型，规划加决策模型 | 一个 VLM 完成规划、定位和收尾全部工作，可接 API 或自部署模型 |
| 推理 | 无修改 | 带 vLLM 部署参数：前缀缓存、推测解码、空档预填、思考档位等配置 |
| 动作格式 | 自定义行命令 | 原生 tool call |
| 风险与过期 | 交给决策模型，多一次往返 | 本地规则毫秒级判断，执行前逐像素比对落点 |
| 语音 | 边说边开始、本地识别、朗读 | Gemini Live / OpenAI Realtime 实时转写，边说边做，也支持本地识别 |
| 部署 | 桌面应用 | 本机网关 + macOS 浮窗 |

我们在推理侧做了一些简单的探索性工作，同一套编排可切换回合制、流式、多动作、控件表和思考档位。

## 引用

如果 LightSkyDive 对你的工作有帮助，欢迎引用本仓库：

```bibtex
@misc{lightskydive,
  title = {LightSkyDive: A Lightweight Real-Time Desktop Agent},
  author = {Xu, Chenting and Liu, Yichen and Zhang, Tianrui},
  year = {2026},
  howpublished = {\url{https://github.com/ACE-Prism/lightskydive}},
}
```

## 许可

[MIT](LICENSE)。模型权重、语音资产和 API 遵从各自的条款。
