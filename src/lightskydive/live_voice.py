"""Google Live（Interactions API）语音输入：把 16 kHz PCM 转成文字，走和本地识别相同的 input.text。

`W` 是 `wss://generativelanguage.googleapis.com/v1beta/interactions/live`，请求头带
`x-goog-api-key`。`interaction.create` 建会话，`input.audio.append` 发音频（base64 的 16 kHz
PCM16），`output.transcript.*` 给用户转写。`output.audio.append` 等其它事件忽略。
"""

import asyncio
import base64
import io
import json
import os
import time

import aiohttp
import numpy as np

from .wire import timestamp

IN_RATE = 16000
SYSTEM = (
    "You are a speech-to-text front end. Transcribe exactly what the user says, in the"
    " user's language. Do not act, do not answer, do not comment."
)


class LiveVoice:
    def __init__(self, cfg, http):
        self.cfg = cfg
        self.http = http
        self.key = os.environ.get(cfg.live_voice_key_env, "").strip()
        self.socket = None
        self.reader = None
        self.interaction_id = None
        self.sources = {}
        self.said = {}
        self.closed = False

    async def open(self, session):
        if not self.key:
            raise RuntimeError(f"请在环境变量 {self.cfg.live_voice_key_env} 里提供 Google API key")
        self.socket = await self.http.ws_connect(
            self.cfg.live_voice_url,
            headers={"x-goog-api-key": self.key},
            heartbeat=20,
            max_msg_size=16 << 20,
        )
        await self.socket.send_json(
            {
                "event_type": "interaction.create",
                "model": self.cfg.live_voice_model,
                "store": False,
                "system_instruction": SYSTEM,
                "generation_config": {
                    "audio_config": {"input_stream": f"audio/pcm;rate={IN_RATE}"}
                },
            }
        )
        self.reader = asyncio.create_task(self.receive(session))

    async def accept(self, pcm, session, flush=False):
        if self.closed:
            return
        if self.socket is None:
            await self.open(session)
        if pcm:
            await self.socket.send_json(
                {"event_type": "input.audio.append", "data": base64.b64encode(pcm).decode()}
            )

    async def receive(self, session):
        async for packet in self.socket:
            if packet.type not in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
                break
            raw = packet.data
            if isinstance(raw, (bytes, bytearray)):
                raw = raw.decode()
            data = json.loads(raw)
            events = data.get("events") if isinstance(data, dict) else None
            for event in events if isinstance(events, list) else [data]:
                if isinstance(event, dict):
                    await self.handle(event, session)

    async def handle(self, event, session):
        kind = event.get("event_type", "")
        if kind == "interaction.created" or kind == "interaction.connected":
            self.interaction_id = event.get("interaction_id") or self.interaction_id
            return
        if kind == "output.transcript.start":
            self.sources[str(event.get("transcript_id", ""))] = event.get("source", "")
            return
        if kind == "output.transcript.delta":
            if event.get("transcription_type") == "interim":
                return
            tid = str(event.get("transcript_id", ""))
            source = event.get("source") or self.sources.get(tid, "")
            text = event.get("text") or ""
            if source != "user" or not text:
                return
            self.said[tid] = self.said.get(tid, "") + text
            await session.event(
                {"type": "input.text", "at": timestamp(), "text": self.said[tid], "final": False}
            )
            return
        if kind == "output.transcript.stop":
            tid = str(event.get("transcript_id", ""))
            source = self.sources.pop(tid, event.get("source", ""))
            said = self.said.pop(tid, "")
            if source == "user" and said:
                await session.event(
                    {"type": "input.text", "at": timestamp(), "text": said, "final": True}
                )
            return
        if kind == "error":
            raise RuntimeError("Google Live 错误")

    async def close(self):
        self.closed = True
        if self.reader:
            self.reader.cancel()
            await asyncio.gather(self.reader, return_exceptions=True)
        if self.socket:
            try:
                async with asyncio.timeout(2):
                    await self.socket.send_json({"event_type": "interaction.complete"})
            except Exception:
                pass
            await self.socket.close()


class LiveTranscribe:
    """gemini-transcribe-live-1（BidiGenerateContent）语音输入：边说边出 interim，句末出 final。

    interim 是当前这句的累计文本；每 google_live_chunk 秒把最新的 interim 当草稿指令交给会话
    （input.text 带 draft=True，会话替换上一份草稿）；final 来到时按正式指令提交。
    """

    def __init__(self, cfg, http):
        self.cfg = cfg
        self.http = http
        self.key = os.environ.get(cfg.live_voice_key_env, "").strip()
        self.socket = None
        self.reader = None
        self.session = None
        self.ready = asyncio.Event()
        self.closed = False
        self.applied = ""
        self.applied_at = 0.0

    async def open(self, session):
        if not self.key:
            raise RuntimeError(f"请在环境变量 {self.cfg.live_voice_key_env} 里提供 Google API key")
        self.session = session
        self.socket = await self.http.ws_connect(
            self.cfg.live_voice_url,
            headers={"x-goog-api-key": self.key},
            heartbeat=20,
            max_msg_size=16 << 20,
        )
        await self.socket.send_json(
            {
                "setup": {
                    "model": f"models/{self.cfg.live_voice_model}",
                    "generationConfig": {"responseModalities": ["TEXT"]},
                    "inputAudioTranscription": {"languageCodes": []},
                }
            }
        )
        self.reader = asyncio.create_task(self.receive())
        self.applied_at = time.monotonic()

    async def accept(self, pcm, session, flush=False):
        if self.closed:
            return
        if self.socket is None:
            await self.open(session)
        if not self.ready.is_set():
            try:
                await asyncio.wait_for(self.ready.wait(), 5)
            except TimeoutError:
                pass
        if pcm:
            await self.socket.send_json(
                {
                    "realtimeInput": {
                        "audio": {
                            "mimeType": f"audio/pcm;rate={IN_RATE}",
                            "data": base64.b64encode(pcm).decode(),
                        }
                    }
                }
            )

    async def receive(self):
        async for packet in self.socket:
            if packet.type not in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
                break
            raw = packet.data
            if isinstance(raw, (bytes, bytearray)):
                raw = raw.decode()
            data = json.loads(raw)
            if "setupComplete" in data:
                self.ready.set()
                continue
            content = data.get("serverContent") or {}
            interim = content.get("interimInputTranscription")
            if interim and (text := (interim.get("text") or "").strip()):
                await self.interim(text)
            final = content.get("inputTranscription")
            if final and (text := (final.get("text") or "").strip()):
                await self.finish(text)

    async def interim(self, text):
        await self.session.link.send("status", message=text, partial=True)
        if self.cfg.live_voice_chunk <= 0 or text == self.applied:
            return
        now = time.monotonic()
        if now - self.applied_at < self.cfg.live_voice_chunk:
            return
        self.applied = text
        self.applied_at = now
        await self.session.event(
            {"type": "input.text", "at": timestamp(), "text": text, "final": True, "draft": True}
        )

    async def finish(self, text):
        self.applied = ""
        self.applied_at = time.monotonic()
        await self.session.event(
            {"type": "input.text", "at": timestamp(), "text": text, "final": True}
        )

    async def close(self):
        self.closed = True
        if self.reader:
            self.reader.cancel()
            await asyncio.gather(self.reader, return_exceptions=True)
        if self.socket:
            await self.socket.close()


# OpenAI Realtime 转写只收 24 kHz 的 PCM16 单声道；客户端送来的是 16 kHz。
OUT_RATE = 24000
# 停顿多久算这句说完（检测到说话之后连续这么久没有声音就 commit）。
PAUSE_SECONDS = 0.8
# 一帧 16 kHz PCM 的均方根超过这个值算有人说话（int16 满量程 32768，安静时通常几十）。
SPEECH_RMS = 300.0


def resample_16k_to_24k(pcm, tail=b""):
    """把 16 kHz PCM16 单声道重采样成 24 kHz。返回 (新数据, 给下一帧用的尾巴)。"""
    if not pcm:
        return b"", tail
    data = tail + pcm
    samples = np.frombuffer(data, dtype="<i2").astype(np.float32)
    if len(samples) < 2:
        return b"", data
    out_len = int(len(samples) * OUT_RATE / IN_RATE)
    positions = np.arange(out_len) * (IN_RATE / OUT_RATE)
    out = np.interp(positions, np.arange(len(samples)), samples).astype("<i2")
    # 下一帧从最后一个样本接着算，避免接缝处跳一下。
    return out.tobytes(), data[-2:]


class OpenAIRealtimeTranscribe:
    """OpenAI Realtime 语音转写（intent=transcription，gpt-live-transcribe）。

    服务端不支持 VAD，所以本地按能量判断：说了一会儿、随后静了 PAUSE_SECONDS 就
    `input_audio_buffer.commit`，句子结束由 `conversation.item.input_audio_transcription.completed`
    给出。中间的 `delta` 是新增文字，拼起来作为草稿发给会话（live_voice_chunk 节流）。
    """

    def __init__(self, cfg, http):
        self.cfg = cfg
        self.http = http
        self.key = os.environ.get(cfg.live_voice_key_env, "").strip()
        self.socket = None
        self.reader = None
        self.session = None
        self.ready = asyncio.Event()
        self.closed = False
        self.tail = b""
        self.said = {}
        self.current = None
        self.spoke = False
        self.silence = 0.0
        self.committed = False
        self.applied = ""
        self.applied_at = 0.0
        self.item = None

    async def open(self, session):
        if not self.key:
            raise RuntimeError(f"请在环境变量 {self.cfg.live_voice_key_env} 里提供 OpenAI API key")
        self.session = session
        self.socket = await self.http.ws_connect(
            self.cfg.live_voice_url,
            headers={"Authorization": "Bearer " + self.key},
            heartbeat=20,
            max_msg_size=16 << 20,
        )
        await self.socket.send_json(
            {
                "type": "session.update",
                "session": {
                    "type": "transcription",
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": OUT_RATE},
                            "transcription": {"model": self.cfg.live_voice_model},
                            "turn_detection": None,
                        }
                    },
                },
            }
        )
        self.reader = asyncio.create_task(self.receive())
        self.applied_at = time.monotonic()

    async def accept(self, pcm, session, flush=False):
        if self.closed:
            return
        if self.socket is None:
            await self.open(session)
        if not self.ready.is_set():
            try:
                await asyncio.wait_for(self.ready.wait(), 5)
            except TimeoutError:
                pass
        rms = (
            float(
                np.sqrt(
                    np.mean(
                        np.square(
                            np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32)
                        )
                    )
                )
            )
            if pcm
            else 0.0
        )
        duration = len(pcm) / 2 / IN_RATE
        if rms >= SPEECH_RMS:
            self.spoke = True
            self.silence = 0.0
            self.committed = False
        elif self.spoke:
            self.silence += duration
        if self.spoke and self.silence >= PAUSE_SECONDS and not self.committed:
            self.committed = True
            self.spoke = False
            await self.socket.send_json({"type": "input_audio_buffer.commit"})
        if pcm:
            data, self.tail = resample_16k_to_24k(pcm, self.tail)
            if data:
                await self.socket.send_json(
                    {"type": "input_audio_buffer.append", "audio": base64.b64encode(data).decode()}
                )

    async def receive(self):
        async for packet in self.socket:
            if packet.type not in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
                break
            raw = packet.data
            if isinstance(raw, (bytes, bytearray)):
                raw = raw.decode()
            data = json.loads(raw)
            kind = data.get("type", "")
            if kind == "session.updated":
                self.ready.set()
            elif kind == "input_audio_buffer.committed":
                self.item = data.get("item_id")
                self.said[self.item] = ""
            elif kind == "conversation.item.input_audio_transcription.delta":
                item = data.get("item_id") or self.item
                if result := data.get("delta"):
                    text = self.said.get(item, "") + result
                    self.said[item] = text
                    await self.interim(text)
            elif kind == "conversation.item.input_audio_transcription.completed":
                item = data.get("item_id") or self.item
                text = (data.get("transcript") or self.said.pop(item, "")).strip()
                if text:
                    await self.finish(text)
            elif kind == "conversation.item.input_audio_transcription.failed" or kind == "error":
                raise RuntimeError("OpenAI Realtime 转写失败")

    async def interim(self, text):
        await self.session.link.send("status", message=text, partial=True)
        if self.cfg.live_voice_chunk <= 0 or text == self.applied:
            return
        now = time.monotonic()
        if now - self.applied_at < self.cfg.live_voice_chunk:
            return
        self.applied = text
        self.applied_at = now
        await self.session.event(
            {"type": "input.text", "at": timestamp(), "text": text, "final": True, "draft": True}
        )

    async def finish(self, text):
        self.applied = ""
        self.applied_at = time.monotonic()
        await self.session.event(
            {"type": "input.text", "at": timestamp(), "text": text, "final": True}
        )

    async def close(self):
        self.closed = True
        if self.reader:
            self.reader.cancel()
            await asyncio.gather(self.reader, return_exceptions=True)
        if self.socket:
            await self.socket.close()


FRAME_EDGE = 1280
# duplex 要求一直有音频，停顿和工具调用期间也要发静音。
KEEPALIVE_S = 0.1
SILENCE = bytes(int(IN_RATE * KEEPALIVE_S) * 2)
TOOLS = [
    {
        "type": "function",
        "name": "task",
        "description": (
            "Hand a desktop task to the acting agent, in the user's words. Use it for anything"
            " that needs clicking, typing, or reading the screen."
        ),
        "parameters": {
            "type": "object",
            "properties": {"instruction": {"type": "string"}},
            "required": ["instruction"],
        },
    },
    {
        "type": "function",
        "name": "stop",
        "description": "Stop the running desktop task (the user interrupted or said stop).",
        "parameters": {"type": "object", "properties": {}},
    },
]
DUPLEX_SYSTEM = (
    "You are the voice front-end of a desktop agent that can see the screen and act on it."
    " The user talks to you; you hear them continuously and see screen frames. When the user"
    " asks for something that needs the desktop, call the task tool with the instruction in"
    " the user's words and say it is working. Call stop when the user interrupts or says stop."
    " Keep spoken replies very short, and never claim a task is done unless a result says so."
)


class LiveDuplex:
    """gemini-live-duplex-1 语音前台：听用户、看屏幕，通过 task/stop 工具交给桌面 agent。"""

    def __init__(self, cfg, http):
        self.cfg = cfg
        self.http = http
        self.key = os.environ.get(cfg.live_voice_key_env, "").strip()
        self.socket = None
        self.reader = None
        self.keepalive = None
        self.session = None
        self.closed = False
        self.last_audio = 0.0
        self.last_frame = 0.0
        self.interaction_id = None
        self.sources = {}
        self.said = {}

    async def open(self, session):
        if not self.key:
            raise RuntimeError(f"请在环境变量 {self.cfg.live_voice_key_env} 里提供 Google API key")
        self.session = session
        self.socket = await self.http.ws_connect(
            self.cfg.live_voice_url,
            headers={"x-goog-api-key": self.key},
            heartbeat=20,
            max_msg_size=16 << 20,
        )
        await self.socket.send_json(
            {
                "event_type": "interaction.create",
                "model": self.cfg.live_voice_model,
                "store": False,
                "system_instruction": DUPLEX_SYSTEM,
                "tools": TOOLS,
                "generation_config": {
                    "thinking_level": self.cfg.live_voice_thinking,
                    "audio_config": {"input_stream": f"audio/pcm;rate={IN_RATE}"},
                },
            }
        )
        self.reader = asyncio.create_task(self.receive())
        self.keepalive = asyncio.create_task(self.keep_alive())

    async def accept(self, pcm, session, flush=False):
        if self.closed:
            return
        if self.socket is None:
            await self.open(session)
        if pcm:
            await self.send_audio(pcm)

    async def send_audio(self, pcm):
        self.last_audio = time.monotonic()
        await self.socket.send_json(
            {"event_type": "input.audio.append", "data": base64.b64encode(pcm).decode()}
        )

    async def keep_alive(self):
        while not self.closed:
            await asyncio.sleep(KEEPALIVE_S)
            if time.monotonic() - self.last_audio >= KEEPALIVE_S and self.socket is not None:
                try:
                    await self.send_audio(SILENCE)
                except Exception:
                    return

    async def on_frame(self, image):
        """serve_link 在 observer.push 之后调用：最多每秒一张 JPEG。image 是 PIL Image。"""
        if self.closed or self.socket is None:
            return
        now = time.monotonic()
        if now - self.last_frame < 1.0:
            return
        self.last_frame = now
        data = await asyncio.to_thread(self.jpeg, image)
        await self.socket.send_json(
            {
                "event_type": "input.video.append",
                "mime_type": "image/jpeg",
                "stream_id": "screen",
                "data": base64.b64encode(data).decode(),
            }
        )

    @staticmethod
    def jpeg(image):
        picture = image.convert("RGB")
        if max(picture.size) > FRAME_EDGE:
            picture = picture.copy()
            picture.thumbnail((FRAME_EDGE, FRAME_EDGE))
        buf = io.BytesIO()
        picture.save(buf, "JPEG", quality=80)
        return buf.getvalue()

    async def receive(self):
        try:
            async for packet in self.socket:
                if packet.type not in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
                    break
                raw = packet.data
                if isinstance(raw, (bytes, bytearray)):
                    raw = raw.decode()
                data = json.loads(raw)
                events = data.get("events") if isinstance(data, dict) else None
                for event in events if isinstance(events, list) else [data]:
                    if isinstance(event, dict):
                        await self.handle(event)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def handle(self, event):
        kind = event.get("event_type", "")
        if kind in ("interaction.created", "interaction.connected"):
            self.interaction_id = event.get("interaction_id") or self.interaction_id
        elif kind == "function_call":
            await self.function_call(
                event.get("call_id") or event.get("id"),
                event.get("name"),
                event.get("arguments"),
            )
        elif kind == "step.start":
            step = event.get("step") or {}
            if step.get("type") == "function_call":
                await self.function_call(step.get("id"), step.get("name"), step.get("arguments"))
        elif kind == "output.transcript.start":
            self.sources[str(event.get("transcript_id", ""))] = event.get("source", "")
        elif kind == "output.transcript.delta":
            if event.get("transcription_type") == "interim":
                return
            tid = str(event.get("transcript_id", ""))
            text = event.get("text") or ""
            if text:
                self.said[tid] = self.said.get(tid, "") + text
        elif kind == "output.audio.append":
            data = event.get("data")
            if data and self.session is not None:
                await self.session.link.send("voice.audio", data=data, rate=24000)

    async def function_call(self, call_id, name, arguments):
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        result = {"ok": False, "error": "unknown tool"}
        try:
            if name == "task":
                instruction = str(arguments.get("instruction", "")).strip()
                if instruction:
                    await self.session.event(
                        {
                            "type": "input.text",
                            "at": timestamp(),
                            "text": instruction,
                            "final": True,
                        }
                    )
                    result = {"ok": True}
                else:
                    result = {"ok": False, "error": "empty instruction"}
            elif name == "stop":
                await self.session.stop_job()
                result = {"ok": True}
        except Exception as exc:
            result = {"ok": False, "error": type(exc).__name__}
        payload = {
            "event_type": "function_result",
            "call_id": call_id or "",
            "name": name or "",
            "result": result,
        }
        if result.get("ok") is False:
            payload["is_error"] = True
        if self.socket is not None:
            await self.socket.send_json(payload)

    async def close(self):
        self.closed = True
        for job in (self.reader, self.keepalive):
            if job:
                job.cancel()
        if self.reader or self.keepalive:
            await asyncio.gather(
                *(j for j in (self.reader, self.keepalive) if j), return_exceptions=True
            )
        if self.socket:
            try:
                async with asyncio.timeout(2):
                    await self.socket.send_json({"event_type": "interaction.complete"})
            except Exception:
                pass
            await self.socket.close()
