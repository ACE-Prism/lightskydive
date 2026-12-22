import asyncio
import json
import os
import secrets
import time
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
from pydantic import ValidationError

from .actions import MAIN, Call, schemas
from .config import Settings
from .preupload import THRESHOLD, Upload, image_bytes
from .wire import TEXT

LINK_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "link.sh"
EFFORT = {"off": "none", "budget": "minimal", "low": "low", "medium": "medium", "full": "high"}
# 托管服务限流或临时故障时按连接中断处理，由会话有限次重试。
RETRY = {429, 500, 502, 503, 504}
RECORD = os.environ.get("OSD_RECORD")


def record(session, payload):
    with open(RECORD, "a", encoding="utf-8") as out:
        out.write(json.dumps(dict(session=session, payload=payload)) + "\n")


class InvalidTool(ValueError):
    """模型返回了无法执行的工具调用。

    detail 是写给模型的原因，让它照着改，而不是原样再错一次。kind 只有工具名和错误类型，
    不含参数内容，可以记进复盘日志。
    """

    def __init__(self, message, detail="", kind=""):
        super().__init__(message)
        self.detail = detail
        self.kind = kind


ORDER = {"调用序号超出范围", "工具调用 ID 不一致", "工具已结束", "工具调用顺序异常"}
# actions.py 里自定义校验的报错，转成模型看得懂的说法。
HINTS = {
    "组合键不合法": "use lowercase key names, modifiers first, each key once",
    "文本超出限制或包含控制字符": "text is too long or has control characters",
}


def explain(exc, name):
    """把参数校验的报错写成模型能照着改的一句话，返回 (原因, 错误类型)。"""
    if isinstance(exc, ValidationError):
        errors = exc.errors()[:3]
        fields = [".".join(str(p) for p in e["loc"]) or "arguments" for e in errors]
        notes = [e["msg"].removeprefix("Value error, ") for e in errors]
        notes = [HINTS.get(note, note) for note in notes]
        detail = "; ".join(f"{field}: {note}" for field, note in zip(fields, notes, strict=True))
        kind = ",".join(f"{field}:{e['type']}" for field, e in zip(fields, errors, strict=True))
        return f"{name} {detail}", f"{name} {kind}"
    message = str(exc)
    if message == "工具名称或编号异常":
        return f"{name or 'the tool'} is not one of the available tools", "unknown_tool"
    if message == "归一化坐标越界":
        return f"{name} coordinates must be integers from 0 to 1000", f"{name} out_of_range"
    if message in ORDER:
        return "tool calls must come one at a time, each complete", "order"
    if message == "工具参数过长":
        return f"{name} arguments are too long", f"{name} too_long"
    return f"{name or 'the tool call'} is not valid JSON arguments", f"{name} malformed"


class ModelTimeout(TimeoutError):
    """模型连续一段时间没有有效输出。"""

    def __init__(self, stage, idle_seconds):
        super().__init__(stage)
        self.stage = stage
        self.idle_ms = round(idle_seconds * 1000)


def has_output(chunk):
    if not chunk.get("choices"):
        return False
    choice = chunk["choices"][0]
    delta = choice.get("delta") or {}
    if choice.get("finish_reason") or any(
        delta.get(k) for k in ("content", "reasoning", "reasoning_content")
    ):
        return True
    for item in delta.get("tool_calls") or []:
        fn = item.get("function") or {}
        if fn.get("name") or fn.get("arguments"):
            return True
    return False


@dataclass
class Stats:
    start: float = field(default_factory=time.monotonic)
    first: float | None = None
    last: float | None = None
    # 请求发出到收到响应头的秒数，和之后等引擎出字的秒数。见 Engine.chunks。
    net: float | None = None
    infer: float | None = None
    # 推理服务前有计时转发时，它在服务端量出的几段时长。
    server: dict | None = None
    prompt: int | None = None
    completion: int | None = None
    cached: int | None = None
    draft: int | None = None
    accepted: int | None = None
    reasoning: int | None = None

    def update(self, chunk):
        usage = chunk.get("usage")
        if usage:
            self.prompt = usage["prompt_tokens"]
            self.completion = usage["completion_tokens"]
            self.cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            more = usage.get("completion_tokens_details") or {}
            self.accepted = more.get("accepted_prediction_tokens")
            self.draft = more.get("draft_tokens")
            self.reasoning = more.get("reasoning_tokens")

    def report(self):
        ttft = (self.first - self.start) * 1000 if self.first else None
        tpot = None
        if (
            self.first
            and self.last
            and self.last > self.first
            and self.completion
            and self.completion > 1
        ):
            tpot = 1000 * (self.last - self.first) / (self.completion - 1)
        return dict(
            ttft_ms=ttft,
            tpot_ms=tpot,
            net_ms=None if self.net is None else 1000 * self.net,
            infer_ms=None if self.infer is None else 1000 * self.infer,
            server_upload_ms=(self.server or {}).get("upload_ms"),
            server_first_ms=(self.server or {}).get("first_ms"),
            prompt=self.prompt,
            completion=self.completion,
            cached=self.cached,
            draft=self.draft,
            accepted=self.accepted,
            reasoning=self.reasoning,
        )


class Stream:
    def __init__(self, names, notify=None, *, macos=False):
        self.names = names
        self.macos = macos
        self.notify = notify
        self.on_text = None
        self.content = ""
        self.partial = {}
        self.done = set()
        self.ids = set()
        self.finish = None
        self.stats = Stats()
        self.decoding = False

    def push(self, data):
        self.stats.update(data)
        if data.get("cpu_progress", {}).get("stage") == "decode":
            self.decoding = True
            self.stats.last = time.monotonic()
            self.stats.first = self.stats.first or self.stats.last
        if not data["choices"]:
            return []
        choice = data["choices"][0]
        delta = choice.get("delta") or {}
        if not self.decoding and any(
            delta.get(key) for key in ("reasoning", "reasoning_content", "content", "tool_calls")
        ):
            self.stats.last = time.monotonic()
            self.stats.first = self.stats.first or self.stats.last
        self.content += delta.get("content") or ""
        self.finish = choice.get("finish_reason") or self.finish
        completed = []
        for item in delta.get("tool_calls") or []:
            idx = item["index"]
            if type(idx) is not int or not 0 <= idx < 16:
                raise ValueError("调用序号超出范围")
            info = self.partial.setdefault(idx, ["", "", ""])
            function = item.get("function") or {}
            if item.get("id"):
                if info[0] and info[0] != item["id"]:
                    raise ValueError("工具调用 ID 不一致")
                info[0] = item["id"]
            info[1] += function.get("name") or ""
            info[2] += function.get("arguments") or ""
            if len(info[2].encode()) > 65536:
                raise ValueError("工具参数过长")
            if idx in self.done:
                if function.get("name") or (function.get("arguments") or "").strip():
                    raise ValueError("工具已结束")
                continue
            if not all(info) or not info[2].rstrip().endswith("}"):
                continue
            try:
                call = Call.parse(*info, self.names, macos=self.macos)
            except json.JSONDecodeError:
                continue
            if idx != len(self.done) or call.id in self.ids:
                raise ValueError("工具调用顺序异常")
            self.done.add(idx)
            self.ids.add(call.id)
            completed.append(call)
        return completed

    def check(self):
        if (
            self.finish not in {"tool_calls", "stop"}
            or not self.done
            or len(self.partial) != len(self.done)
        ):
            raise ValueError(f"模型未完成有效工具调用，结束原因 {self.finish}")

    def closing(self):
        """不强制工具调用的服务上，模型会直接用一段文字收尾。这段文字按 answer 处理。"""
        if self.finish != "stop" or self.partial or "answer" not in self.names:
            return None
        kept = "".join(c if c == "\n" or ord(c) >= 32 else " " for c in self.content).strip()
        kept = kept.encode()[:TEXT].decode(errors="ignore")
        return Call("text-" + secrets.token_hex(8), "answer", {"text": kept}) if kept else None


def request(
    cfg: Settings, messages, mode, names=MAIN, *, aux=False, pre=False, macos=False, explore=False
):
    think = mode != "off"
    # explore 用在上一次回复无效之后。温度为 0 时同样的输入几乎总得到同样的错误回复。
    greedy = aux or (cfg.greedy and not think and not explore)
    payload = {
        "model": cfg.model,
        "messages": messages,
        "tools": schemas(names, macos=macos),
        "tool_choice": "required",
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 1
        if pre
        else (
            256
            if aux and names[0] in {"review", "review_mac", "locate", "observer"}
            else cfg.output
        ),
    }
    if cfg.backend == "api":
        # 托管接口只收通用字段，各服务的差异用配置里的开关取舍。
        if not cfg.api_stream_usage:
            payload.pop("stream_options")
        if cfg.api_max_tokens_field == "max_completion_tokens":
            payload["max_completion_tokens"] = payload.pop("max_tokens")
        payload["tool_choice"] = cfg.api_tool_choice
        if cfg.api_reasoning_effort:
            payload["reasoning_effort"] = EFFORT[mode]
        if greedy and cfg.api_temperature:
            payload["temperature"] = 0.0
        return payload
    kwargs = {"enable_thinking": think, "preserve_thinking": False}
    if think:
        kwargs["reasoning_effort"] = mode if mode in ("low", "medium") else "xhigh"
    payload.update(
        {
            "chat_template_kwargs": kwargs,
            "temperature": 0.0 if greedy else (1.0 if think else 0.7),
            "top_p": 0.95 if think else 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0 if think or greedy else 1.5,
            "repetition_penalty": 1.0,
        }
    )
    if mode == "budget" and not pre:
        payload["thinking_token_budget"] = cfg.budget
    return payload


class Engine:
    def __init__(self, cfg: Settings, http: aiohttp.ClientSession):
        self.cfg = cfg
        self.http = http
        self.active = {}
        self.reconnecting = asyncio.Lock()
        self.headers = {}
        self.spare = None
        # 每个会话的模型请求累计花在路上和等引擎的秒数，以及最近一次请求的这两个数。
        self.spent = {}
        self.timing = {}
        # 每个会话提前发出的历史，以及最近一次请求用上没有。
        self.uploads = {}
        self.uploaded = {}
        # 每个会话最近一次请求的服务端计时。
        self.servers = {}
        # 加密连接握手要几百毫秒。只有远端服务值得提前备一条空闲连接。
        self.remote = urlsplit(cfg.endpoint).scheme == "https"
        if cfg.backend == "api" and cfg.api_key_env:
            key = os.environ.get(cfg.api_key_env, "").strip()
            if not key:
                raise RuntimeError(f"请先在环境变量 {cfg.api_key_env} 中提供托管 API 的密钥")
            self.headers["Authorization"] = "Bearer " + key

    async def warm(self):
        try:
            # 让正要发出的模型请求先取走现成的连接，再补一条备用的。
            await asyncio.sleep(0.05)
            # 只为建立并保活连接，不关心这个请求返回什么。
            async with self.http.head(
                self.cfg.endpoint.rstrip("/") + "/models", allow_redirects=False
            ) as response:
                await response.read()
        except (aiohttp.ClientError, TimeoutError, OSError, RuntimeError):
            # 包括网关关闭时会话已经关掉的情况。备用连接建不成不影响正常请求。
            pass

    def keep_warm(self):
        """让连接池里始终有一条空闲连接。

        被取消的请求会连同连接一起丢掉，画面变化后的重来和接管之后的下一轮都会遇到。池里
        已有空闲连接时，这次探测只是在它上面往返一次，顺带续期。
        """
        if self.remote and (self.spare is None or self.spare.done()):
            self.spare = asyncio.create_task(self.warm())

    async def reconnect(self):
        if self.cfg.backend == "cpu":
            backend, port = "cpu", 18746
            required = ("OSD_SSH_TARGET", "OSD_SSH_PORT")
        else:
            backend, port = "gpu", 8000
            required = ("OSD_GPU_SSH_TARGET", "OSD_GPU_SSH_PORT", "OSD_GPU_PORT")
        if self.cfg.endpoint != f"http://127.0.0.1:{port}/v1" or not all(
            os.environ.get(k) for k in required
        ):
            return
        async with self.reconnecting:
            child = await asyncio.create_subprocess_exec(
                str(LINK_SCRIPT), "start", backend, stdout=asyncio.subprocess.DEVNULL
            )
            try:
                async with asyncio.timeout(35):
                    if await child.wait():
                        raise ConnectionError("模型服务转发未能恢复")
            finally:
                if child.returncode is None:
                    child.terminate()
                    await child.wait()

    async def preupload(self, session, messages):
        """把下一次请求已经定下来的开头先发出去，见 preupload.py。"""
        await self.discard(session)
        if image_bytes(messages) >= THRESHOLD:
            url = self.cfg.endpoint.rstrip("/") + "/chat/completions"
            self.uploads[session] = Upload(self.http, url, self.headers, messages)

    async def discard(self, session):
        upload = self.uploads.pop(session, None)
        if upload is not None:
            await upload.cancel()

    @asynccontextmanager
    async def post(self, session, payload):
        upload = self.uploads.pop(session, None)
        if upload is not None:
            response, self.uploaded[session] = await upload.complete(payload)
            if response is not None:
                async with response:
                    yield response
                return
        async with self.http.post(
            self.cfg.endpoint.rstrip("/") + "/chat/completions",
            json=payload,
            headers=self.headers,
            allow_redirects=False,
        ) as response:
            yield response

    async def chunks(self, session, payload):
        """逐条给出引擎的流式事件，并把这次请求的耗时分成两段记下来。

        引擎收完请求、做完预处理就回响应头，之后才开始预填。所以发出请求到收到响应头是花在
        路上的时间：上传请求体、一次往返，外加引擎解析请求的一二十毫秒。响应头之后每次等下
        一条事件的时间是引擎在预填和解码。调用方处理事件的时间不算，例如边生成边执行动作。
        被取消的请求按取消时已经花掉的算。
        """
        if session in self.active:
            raise RuntimeError("同一会话已有请求")
        self.active[session] = asyncio.current_task()
        if RECORD:
            # 只在评测时打开：请求原样存下来，供之后重放。
            await asyncio.to_thread(record, session, payload)
        self.keep_warm()
        sent = time.monotonic()
        arrived = None
        waited = 0.0
        ended = None
        server = None
        yielded = False
        try:
            async with self.post(session, payload) as response:
                arrived = time.monotonic()
                if response.status != 200:
                    if self.cfg.backend == "api" and response.status in RETRY:
                        raise ConnectionError(f"托管 API 暂时不可用 HTTP {response.status}")
                    # 服务方的报错说明只进本机日志，便于核对模型名和参数。
                    detail = " ".join((await response.text(errors="replace"))[:300].split())
                    raise RuntimeError(
                        f"模型服务返回 HTTP {response.status}，请检查模型名、工具与思考配置"
                        + (f"：{detail}" if detail else "")
                    )
                lines = aiter(response.content)
                while True:
                    mark = time.monotonic()
                    try:
                        line = await anext(lines)
                    except StopAsyncIteration:
                        break
                    finally:
                        waited += time.monotonic() - mark
                    if not line.strip() or line.startswith(b":"):
                        continue
                    if not line.startswith(b"data:"):
                        raise ValueError("无效的推理事件流")
                    part = line[5:].strip()
                    if part == b"[DONE]":
                        ended = time.monotonic()
                        # 把收尾的字节读完，连接才会回到池里，下一轮不必重新握手。
                        try:
                            async with asyncio.timeout(1):
                                await response.read()
                        except (TimeoutError, aiohttp.ClientError):
                            pass
                        return
                    obj = json.loads(part)
                    if "error" in obj:
                        if not yielded:
                            # 还没有任何输出时按断线处理，会话会重发这一步。vLLM 偶尔在多模态缓存
                            # 两端对不上时这样报错，重发一次即可。
                            raise ConnectionError("模型服务在生成前报错")
                        raise RuntimeError("模型服务在生成中报错")
                    if "osd_server" in obj:
                        server = obj["osd_server"]
                        continue
                    yielded = yielded or any(
                        set(choice.get("delta") or {}) - {"role"}
                        for choice in obj.get("choices") or ()
                    )
                    yield obj
                raise ConnectionError("推理响应提前断开")
        finally:
            self.active.pop(session, None)
            net = (arrived or time.monotonic()) - sent
            if server and ended:
                # 服务端量出的计算时间不含路上的时间。从发出请求到收完回复，其余都花在路上：
                # 上传、往返和传输中的停顿。边生成边执行时，执行的时间也算进了服务端计算。
                waited = server["compute_ms"] / 1000
                net = max(0.0, ended - sent - waited)
                self.servers[session] = server
            self.timing[session] = (net, waited)
            # 只生成一个 token 的是空档预填，不在关键路径上，不计入会话累计。
            if payload.get("max_tokens") != 1:
                total = self.spent.setdefault(session, [0.0, 0.0])
                total[0] += net
                total[1] += waited

    async def events(self, session, payload, stream):
        try:
            async with aclosing(self.watched(session, payload, stream)) as source:
                async for chunk in source:
                    yield chunk
        finally:
            stream.stats.net, stream.stats.infer = self.timing.pop(session, (None, None))
            stream.stats.server = self.servers.pop(session, None)

    async def watched(self, session, payload, stream):
        if not self.cfg.model_idle_seconds:
            async with aclosing(self.chunks(session, payload)) as source:
                async for chunk in source:
                    yield chunk
            return
        # 只累计等待有效增量的时间，空事件不续期，执行动作和人工确认不计时。
        limit = self.cfg.model_idle_seconds
        idle = 0.0
        started = False
        async with aclosing(self.chunks(session, payload)) as source:
            while True:
                start = time.monotonic()
                try:
                    async with asyncio.timeout(limit - idle):
                        chunk = await anext(source)
                except StopAsyncIteration:
                    return
                except TimeoutError as exc:
                    stage = "generating" if started else "first_output"
                    raise ModelTimeout(stage, idle + time.monotonic() - start) from exc
                if has_output(chunk):
                    idle = 0.0
                    if not started and stream.notify:
                        await stream.notify({"stage": "generating"})
                    started = True
                else:
                    idle += time.monotonic() - start
                yield chunk

    async def generate(self, session, messages, mode, stream: Stream, *, aux=False, explore=False):
        payload = request(
            self.cfg, messages, mode, stream.names, aux=aux, macos=stream.macos, explore=explore
        )
        # 上游的流式事件要在这里关掉：无效回复在循环里抛出，或者调用方在执行动作时被取消，
        # 生成器不会立刻收尾，会话就一直算作有请求在跑，下一次请求会被拒绝。
        async with aclosing(self.events(session, payload, stream)) as source:
            async for chunk in source:
                try:
                    calls = stream.push(chunk)
                except (ValueError, KeyError, TypeError) as exc:
                    pending = [
                        stream.partial[i][1] for i in sorted(stream.partial) if i not in stream.done
                    ]
                    detail, kind = explain(exc, pending[0] if pending else "")
                    raise InvalidTool("模型工具参数不符合定义", detail, kind) from exc
                if stream.notify and self.cfg.backend == "cpu" and "cpu_progress" in chunk:
                    await stream.notify(chunk["cpu_progress"])
                for call in calls:
                    yield call
                if stream.on_text:
                    # 只处理排在所有已完成动作之后的下一条文字，不能越过点击或确认。
                    current = stream.partial.get(len(stream.done))
                    if (
                        current
                        and current[1] == "type_text"
                        and current[0]
                        and current[0] not in stream.ids
                        and current[2]
                    ):
                        await stream.on_text(current[0], current[2])
        if final := stream.closing():
            yield final
            return
        try:
            stream.check()
        except ValueError as exc:
            if stream.partial:
                detail, kind = "the tool call was cut off before it was complete", "incomplete"
            else:
                detail, kind = "the reply had no tool call", "no_call"
            raise InvalidTool("模型调用未完整结束", detail, kind) from exc

    async def one(self, session, messages, name):
        stream = Stream((name,))
        calls = [call async for call in self.generate(session, messages, "off", stream, aux=True)]
        if len(calls) != 1:
            raise ValueError("辅助请求须有且仅有一个结果")
        return calls[0].args

    async def prefill(self, session, messages, mode, names, *, macos=False):
        stats = Stats()
        payload = request(self.cfg, messages, mode, names, pre=True, macos=macos)
        async for chunk in self.chunks(session, payload):
            stats.update(chunk)
        stats.net, stats.infer = self.timing.pop(session, (None, None))
        stats.server = self.servers.pop(session, None)
        return stats

    async def cancel(self, session):
        await self.discard(session)
        task = self.active.get(session)
        if task and task != asyncio.current_task():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def close(self, session):
        await self.cancel(session)
        self.uploaded.pop(session, None)
        self.servers.pop(session, None)
        for key in [k for k in self.spent if k == session or k.startswith(session + "-")]:
            del self.spent[key]
        self.timing.pop(session, None)
