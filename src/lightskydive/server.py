import asyncio
import logging
import time
from contextlib import asynccontextmanager

import aiohttp
from aiohttp import web
from PIL import Image

from .engine import Engine
from .frames import apply_patch, decode_png
from .review_log import prune
from .session import Session
from .wire import LIMIT, WS_LIMIT, WebSocket

log = logging.getLogger(__name__)


async def rebuild(session, event, data):
    """把局部帧贴回它所依据的上一张整帧。依据帧已经不是最新的一张时返回 None。"""
    spec = event["delta"]
    if not session.frame_delta or not isinstance(spec, dict):
        raise ValueError("未协商局部帧")
    latest = session.observer.latest
    if latest is None or latest.epoch != spec.get("ref") or latest.gen != event.get("gen"):
        session.metrics.counts["delta_rebased"] += 1
        return None

    def build():
        return apply_patch(latest.image, decode_png(data), spec)

    session.metrics.counts["delta_frames"] += 1
    return await asyncio.to_thread(build)


def voice_hint(exc):
    """语音识别出错时给浮窗的提示。"""
    if isinstance(exc, (aiohttp.ClientError, TimeoutError, OSError)):
        return "语音服务连接失败，请检查网络或 API 密钥"
    message = str(exc).strip()
    return message if isinstance(exc, RuntimeError) and message else "语音服务不可用"


async def serve_link(session, link, asr=None):
    voice_error = None
    try:
        async for event, data in link.events():
            kind = event["type"]
            if kind == "frame":
                received = time.monotonic()
                if session.frame_ack:
                    await link.send("frame.got", at=event["at"])
                if isinstance(data, Image.Image):
                    frame = data
                elif "delta" in event:
                    frame = await rebuild(session, event, data)
                    if frame is None:
                        await link.send("frame.full")
                        continue
                else:
                    frame = await asyncio.to_thread(decode_png, data)
                session.observer.push(event, frame, received)
                if asr is not None and hasattr(asr, "on_frame"):
                    await asr.on_frame(frame)
            elif kind == "frame.same":
                session.observer.push(event, None)
            elif kind in ("detail.image", "detail.unavailable"):
                session.detail_request.receive(event, data)
            elif kind == "ui.elements":
                session.tables.receive(event)
            elif kind == "audio":
                if not asr:
                    if voice_error != "网关未配置语音服务":
                        voice_error = "网关未配置语音服务"
                        await link.send("voice.error", message=voice_error)
                    continue
                try:
                    await asr.accept(data, session, event.get("final", False))
                except Exception as exc:
                    log.error("语音服务错误 %s", type(exc).__name__)
                    hint = voice_hint(exc)
                    if hint != voice_error:
                        voice_error = hint
                        await link.send("voice.error", message=hint)
                    continue
                voice_error = None
            else:
                await session.event(event)
            if session.ended:
                break
    except (ConnectionError, asyncio.CancelledError):
        raise
    except Exception as exc:
        log.error("会话输入错误 %s", type(exc).__name__)
        await session.end("invalid_input")
    finally:
        if asr and hasattr(asr, "close"):
            await asr.close()
        await session.close()
        if session.error:
            exc = session.error
            log.error("模型会话错误 %s", type(exc).__name__, exc_info=exc)


def application(cfg, *, rtc=False):
    app = web.Application(client_max_size=LIMIT)
    state = {}

    async def init(_app):
        if cfg.mac_review:
            await asyncio.to_thread(prune, cfg.mac_review, cfg.retention_days)
        timeout = aiohttp.ClientTimeout(total=900, sock_connect=10, sock_read=900)
        # 用户两次指令之间常隔十几秒，空闲连接多留一会儿，省掉下一次握手。
        connector = aiohttp.TCPConnector(keepalive_timeout=55)
        async with aiohttp.ClientSession(timeout=timeout, connector=connector) as http:
            state["http"] = http
            state["engine"] = Engine(cfg, http)
            if cfg.review_model:
                state["review"] = Engine(
                    cfg.model_copy(
                        update=dict(
                            model=cfg.review_model, endpoint=cfg.review_endpoint or cfg.endpoint
                        )
                    ),
                    http,
                )
            if cfg.duplex_mode != "off" and cfg.duplex_model:
                state["duplex"] = Engine(
                    cfg.model_copy(
                        update=dict(
                            model=cfg.duplex_model, endpoint=cfg.duplex_endpoint or cfg.endpoint
                        )
                    ),
                    http,
                )
            if cfg.speech:
                from .speech import recognizer

                state["asr"] = recognizer(cfg.speech)
            yield

    app.cleanup_ctx.append(init)

    def factory(link):
        speech = None
        if "asr" in state:
            from .speech import Recognition

            speech = Recognition(state["asr"])
        elif cfg.voice_endpoint:
            from .voice_service import VoiceConnection

            speech = VoiceConnection(state["http"], cfg.voice_endpoint)
        elif cfg.live_voice == "google":
            if cfg.live_voice_model.startswith("gemini-transcribe"):
                from .live_voice import LiveTranscribe

                speech = LiveTranscribe(cfg, state["http"])
            else:
                from .live_voice import LiveVoice

                speech = LiveVoice(cfg, state["http"])
        elif cfg.live_voice == "google-duplex":
            from .live_voice import LiveDuplex

            speech = LiveDuplex(cfg, state["http"])
        elif cfg.live_voice == "openai":
            from .live_voice import OpenAIRealtimeTranscribe

            speech = OpenAIRealtimeTranscribe(cfg, state["http"])
        return serve_link(
            Session(cfg, link, state["engine"], state.get("review"), state.get("duplex")),
            link,
            speech,
        )

    async def websocket(request):
        if "Origin" in request.headers:
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(max_msg_size=WS_LIMIT, heartbeat=20)
        await ws.prepare(request)
        try:
            await factory(WebSocket(ws))
        finally:
            await ws.close()
        return ws

    app.router.add_get("/session", websocket)
    if rtc:
        from .rtc import attach

        attach(app, factory)
    return app


@asynccontextmanager
async def temporary_server(cfg, *, rtc=False):
    runner = web.AppRunner(application(cfg, rtc=rtc), access_log=None)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        yield f"http://127.0.0.1:{runner.addresses[0][1]}"
    finally:
        await runner.cleanup()
