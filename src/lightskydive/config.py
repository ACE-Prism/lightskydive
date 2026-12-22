import tomllib
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator

from .actions import Args

LOCAL = ("localhost", "127.0.0.1", "::1")
GOOGLE_LIVE_URL = "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
GOOGLE_TRANSCRIBE_URL = (
    "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta."
    "GenerativeService.BidiGenerateContent"
)
OPENAI_REALTIME_URL = "wss://api.openai.com/v1/realtime?intent=transcription"
# interactive 打开时，配置里没写的这几项取交互模式的值。显式写了的以配置为准。
# interactive 只在这里起作用，其余代码按各自的开关行事。
LIVE = {
    "greedy": True,
    "model_idle_seconds": 30.0,
    "image_format": "webp",
    "tool_only": True,
    "history_images": 0,
    "strict_frames": True,
    "dynamic_tiles": True,
    "relocate": False,
    "settle": "always",
    "loop_guard": True,
    "on_repeat": "pause",
    "answer_recheck_ms": 1000,
    "live_text": True,
    "zoom": True,
    "mac_assist": True,
    "open_app": True,
    "attended": True,
}


class Settings(Args):
    backend: Literal["vllm", "cpu", "api"] = "vllm"
    endpoint: str = "http://127.0.0.1:8000/v1"
    # 托管 API 的密钥只从这个环境变量读取，不写进配置文件。留空表示服务不需要密钥。
    api_key_env: str = Field("OSD_API_KEY", pattern=r"^([A-Z][A-Z0-9_]{0,63})?$")
    # 托管 API 默认只接收隔离环境的画面，真实桌面须显式允许。
    api_desktop: bool = False
    # 各 OpenAI 兼容服务对请求字段的支持不同，下面几项按服务调整。
    # 思考档位换算成 reasoning_effort 发送；服务不认这个字段时关掉。
    api_reasoning_effort: bool = True
    # 发给服务的 tool_choice。服务不支持 required 时改成 auto。
    api_tool_choice: Literal["required", "auto"] = "required"
    # 输出上限用的字段名。较新的 OpenAI 模型只认 max_completion_tokens。
    api_max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    # 请求里带 stream_options.include_usage 以拿到 token 计数；服务不认时关掉。
    api_stream_usage: bool = True
    # 贪心请求发 temperature = 0；推理模型不接受这个参数时关掉。
    api_temperature: bool = True
    model: str = "qwen3.8-27b"
    review_model: str | None = None
    review_endpoint: str | None = None
    review_seconds: float = Field(4.0, gt=0, le=60)
    # 第二路视觉观察端：off 关闭，shadow 只记结论不介入，active 介入，draft 快车道。见 duplex.py。
    duplex_mode: Literal["off", "shadow", "active", "draft", "race"] = "off"
    duplex_model: str | None = None
    duplex_endpoint: str | None = None
    duplex_seconds: float = Field(4.0, gt=0, le=60)
    duplex_max_age: float = Field(2.0, ge=0, le=30)
    # 下一步开始前，最多等正在跑的这一条观察这么久；等不到就照常往下走。
    duplex_wait: float = Field(0.25, ge=0, le=5)
    # draft 快车道：把控件表放进快车道请求。放进去更准，但 prompt 会大很多。
    duplex_draft_elements: bool = True
    # draft 快车道的截图缩放比例（1.0 = 原图）。
    duplex_draft_scale: float = Field(1.0, gt=0, le=1.0)
    # draft 快车道的上下文形态：summary 是压缩的文字摘要，history 用主路的消息结构（去掉旧截图）。
    duplex_draft_style: Literal["summary", "history"] = "summary"
    # draft 快车道用的思考档位。
    duplex_draft_mode: Literal["off", "budget", "low"] = "off"
    # draft 快车道的第一步（steps == 0）留给主路：任务理解与批量动作。
    duplex_draft_first_main: bool = False
    mode: Literal["full", "adaptive", "budget", "off", "low", "medium"] = "full"
    # adaptive 时难步和例行步各用哪一档。难步是新指令、失败、整屏大变、重来之后的那一步，
    # 以及 adaptive_stall 打开时连续这么多步动作后画面都没有变化。
    adaptive_hard: Literal["full", "medium", "low"] = "full"
    adaptive_easy: Literal["budget", "medium", "low", "off"] = "budget"
    adaptive_stall: int = Field(0, ge=0, le=10)
    # adaptive 时哪些步算难步。all 见上；trouble 只在卡住时升档：上一步有动作失败或被拦下、
    # 回复无效，或者 adaptive_stall 步动作后画面都没变。新指令、整屏大变、重来不再升档。
    adaptive_trigger: Literal["all", "trouble"] = "all"
    baseline: bool = False
    prefill: bool = True
    # 动作执行、等画面稳定期间，先把下一轮请求里已经定下来的历史发出去，见 preupload.py。
    # 历史里旧截图不到 128 KiB 时不发。
    preupload: bool = False
    multi: bool = False
    # 一组预设，见 LIVE。
    interactive: bool = False
    # 不思考时用温度 0。思考时和辅助请求不受影响。
    greedy: bool = False
    # 当前截图的上行格式。webp 时本机模型只转换长边至少 1024 的帧，并缩到 1344 以内；
    # 托管接口总是转换。坐标映射和动作校验始终用原帧。共享图片目录时总用 PNG 文件。
    image_format: Literal["png", "webp"] = "png"
    # 系统提示要求只用工具调用、照抄要输入的文字，并用 answer 结束。
    tool_only: bool = False
    # 把客户端读到的可交互控件随观察一并给模型，并用来校正指针目标。
    elements: bool = False
    # 单显示器时历史里保留几张旧截图。多显示器时总是保留来源屏和最近一张，不看这一项。
    history_images: Literal[0, 1, 2] = 2
    # 旧截图不进上下文时，receipts 把上一步之后画面变了没有写进那一步的回执，
    # glance 另外留上一轮的一张缩小截图。
    receipts: bool = False
    glance: bool = False
    # 模型帧之后前台应用切换或整屏大变时，跳过动作并停下同一批里剩下的动作。
    strict_frames: bool = False
    # 没人操作时反复变化的图块（广告、轮播图）不算画面变化：不让画面算作没稳定、不触发重来，
    # 执行前也不比对。目标本身在这些图块上时照旧拦下。见 frames.Motion。
    dynamic_tiles: bool = False
    # 动作下发前画面变了：true 时另发一次定位请求，找到新位置就执行；false 时交回模型。
    relocate: bool = True
    # 等画面稳定再取帧：last 只在最后一次重来前等，always 每次重来前和失败之后都等。
    settle: Literal["last", "always"] = "last"
    # 滚动之后先等画面稳定再取帧。平滑滚动停下前拍到的画面几乎都要作废重来。
    settle_scroll: bool = False
    # 模型生成期间画面变了何时整轮重来：motion 是截图时画面还在动、随后又变了，major 只在
    # 整屏大变时。major 时小变化留到执行前按落点核对，配合 relocate 在新画面上重新定位目标。
    restart: Literal["motion", "major"] = "motion"
    # 画面只变了一小块时，客户端只传变了的图块，网关贴回上一张整帧。
    frame_delta: bool = True
    # 动作之后画面还没变时，不等满 0.3 秒，先拿当前画面开始推理；等待期内画面变了就换新画面
    # 重来，期满之前不执行动作。
    early_start: bool = False
    # 拦下没有进展的重复动作，见 loops.py。
    loop_guard: bool = False
    # 同一动作连续失败或反复没有进展时，结束任务还是暂停等人处理。
    on_repeat: Literal["stop", "pause"] = "stop"
    # 收下 answer 前，从模型看到的那一帧起最多等这么久。画面明显变了就交回模型再看一次，
    # 每项任务至多一次。0 表示直接收下。
    answer_recheck_ms: int = Field(0, ge=0, le=5000)
    # 连续这么多秒没有有效模型输出时暂停。0 表示不计时。
    model_idle_seconds: float = Field(0.0, ge=0, allow_inf_nan=False)
    # 以下三项还要客户端是 macOS 且声明了相应能力。边生成边输入、zoom 局部高清图，
    # 以及 Spotlight 提示、通知中心误点拦截和 Spotlight 跟踪。
    live_text: bool = False
    zoom: bool = False
    mac_assist: bool = False
    # macOS 客户端声明了 app.open 时，用 open_app 一步打开或切到应用，替代 Spotlight 的
    # 按键、输入名称、核对、回车。名称按英文名、系统语言名和文件名在本机查找。
    open_app: bool = False
    # 有人在旁边看着：浮窗按交互文案提示手动操作、发送画面和编辑指令。
    attended: bool = False
    notes: bool = True
    context: int = Field(262144, ge=4096)
    output: int = Field(8192, ge=256)
    budget: int = Field(128, ge=1)
    steps: int = Field(100, ge=0)
    retries: int = Field(3, ge=0, le=10)
    shared_images: Path | None = None
    preferences: Path | None = None
    transcripts: Path | None = None
    mac_review: Path | None = None
    retention_days: int = Field(0, ge=0)
    speech: Path | None = None
    voice_endpoint: str | None = None
    # 实时语音输入。「off」关闭；「google」用 Gemini Live 流式转写（边说边出文字，逐块当草稿指令）；
    # 「google-duplex」用 gemini-live-duplex-1 语音前台；「openai」用 OpenAI Realtime 转写。
    live_voice: Literal["off", "google", "google-duplex", "openai"] = "off"
    live_voice_model: str = ""
    live_voice_url: str = ""
    live_voice_key_env: str = Field("", pattern=r"^([A-Z][A-Z0-9_]{0,63})?$")
    live_voice_thinking: Literal["low", "medium", "high"] = "low"
    # 边说边做的分块间隔（秒）：中间文本每这么久变化就作为草稿指令交给会话；0 只在句末提交。
    live_voice_chunk: float = Field(1.0, ge=0.0, le=30.0)

    @model_validator(mode="before")
    @classmethod
    def preset(cls, data):
        if isinstance(data, dict) and data.get("interactive") is True:
            return LIVE | data
        return data

    @model_validator(mode="after")
    def verify(self):
        for name in ("endpoint", "review_endpoint", "duplex_endpoint", "voice_endpoint"):
            value = getattr(self, name)
            if value is None:
                continue
            url = urlsplit(value)
            # 只有托管 API 的模型地址可以在本机之外，且必须加密传输。
            hosted = self.backend == "api" and name != "voice_endpoint" and url.scheme == "https"
            if (
                not url.hostname
                or url.username
                or url.query
                or url.fragment
                or not (hosted or (url.scheme == "http" and url.hostname in LOCAL))
            ):
                raise ValueError(
                    "模型只允许本机 HTTP 服务，远端请用 SSH 转发。托管 API 须使用 HTTPS 地址"
                )
        if self.interactive and self.backend == "cpu":
            raise ValueError("交互模式不支持 CPU 验证")
        if self.history_images and (self.receipts or self.glance):
            raise ValueError("receipts 和 glance 只在 history_images = 0 时起作用")
        if self.backend == "api" and (self.prefill or self.shared_images):
            raise ValueError("托管 API 须关闭提前预填，并使用内嵌图片")
        if self.preupload and (self.backend != "vllm" or self.prefill):
            raise ValueError(
                "提前上传历史只用于本机 vLLM，且须关闭提前预填，两者会把同一段历史各传一遍"
            )
        if self.speech and self.voice_endpoint:
            raise ValueError("语音模型目录和独立识别服务不能同时设置")
        if self.live_voice != "off" and (self.speech or self.voice_endpoint):
            raise ValueError("实时语音不能和其它语音识别方式同时设置")
        if not self.live_voice_model:
            self.live_voice_model = {
                "google": "gemini-transcribe-live-1",
                "google-duplex": "gemini-live-duplex-1",
                "openai": "gpt-live-transcribe",
            }.get(self.live_voice, "")
        if not self.live_voice_url:
            self.live_voice_url = {
                "google": GOOGLE_TRANSCRIBE_URL,
                "google-duplex": GOOGLE_LIVE_URL,
                "openai": OPENAI_REALTIME_URL,
            }.get(self.live_voice, "")
        if not self.live_voice_key_env:
            self.live_voice_key_env = (
                "OSD_OPENAI_API_KEY" if self.live_voice == "openai" else "OSD_GOOGLE_API_KEY"
            )
        if self.backend == "cpu" and (
            self.mode != "off"
            or self.prefill
            or self.baseline
            or self.shared_images
            or self.output > 512
            or self.context > 12000
        ):
            raise ValueError(
                "CPU 验证须关闭思考和预填，并使用内嵌图片、12000 以内上下文和最多 512 个输出 token"
            )
        if self.review_endpoint and not self.review_model:
            raise ValueError("缺少复核模型名称")
        if self.duplex_endpoint and not self.duplex_model:
            raise ValueError("缺少观察模型名称")
        if self.duplex_mode != "off" and not self.duplex_model:
            raise ValueError("第二路观察需要设置 duplex_model")
        if self.mac_review and (self.transcripts or not self.retention_days):
            raise ValueError("浮窗复盘需要设置保留天数，且不能同时启用完整文字记录")
        if self.retention_days and not (self.transcripts or self.mac_review):
            raise ValueError("启用文字保留时须设置记录目录")
        if self.preferences and not self.preferences.is_file():
            raise ValueError("用户偏好文件不存在")
        if self.shared_images and (
            not self.shared_images.is_dir() or self.shared_images.stat().st_mode & 0o077
        ):
            raise ValueError("共享图片目录须为 0700 的独占目录")
        return self

    @field_validator(
        "shared_images", "preferences", "speech", "transcripts", "mac_review", mode="before"
    )
    @classmethod
    def path(cls, value):
        return Path(value).expanduser() if value else None

    @classmethod
    def load(cls, path: Path):
        with path.open("rb") as source:
            return cls.model_validate(tomllib.load(source))
