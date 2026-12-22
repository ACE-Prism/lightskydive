import asyncio
from pathlib import Path

import aiohttp
from aiohttp import web

from .speech import Recognition, recognizer
from .wire import timestamp


def service(folder: Path):
    engine = recognizer(folder)
    app = web.Application()

    async def listen(request):
        if "Origin" in request.headers:
            raise web.HTTPForbidden()
        link = web.WebSocketResponse(max_msg_size=32001, heartbeat=15)
        await link.prepare(request)
        decoder = Recognition(engine)
        async for packet in link:
            if packet.type != aiohttp.WSMsgType.BINARY:
                break
            result, final = await asyncio.to_thread(
                decoder.transcribe, packet.data, not packet.data
            )
            if final or result != decoder.partial:
                await link.send_json({"text": result, "final": final})
            decoder.partial = "" if final else result
        await link.close()
        return link

    app.router.add_get("/voice", listen)
    return app


class VoiceConnection:
    def __init__(self, http, url):
        self.http = http
        self.url = url
        self.socket = None
        self.reader = None

    async def accept(self, pcm, session, flush=False):
        if not self.socket:
            self.socket = await self.http.ws_connect(self.url, heartbeat=15, max_msg_size=65537)
            self.reader = asyncio.create_task(self.receive(session))
        if self.reader.done():
            self.reader.result()
            raise ConnectionError("语音服务连接中断")
        if pcm:
            await self.socket.send_bytes(pcm)
        if flush:
            await self.socket.send_bytes(b"")

    async def receive(self, session):
        async for packet in self.socket:
            if packet.type != aiohttp.WSMsgType.TEXT:
                raise ConnectionError("语音服务错误")
            event = packet.json()
            if event["text"]:
                if event["final"]:
                    await session.link.send("status", message=event["text"], partial=False)
                await session.event({"type": "input.text", "at": timestamp(), **event})

    async def close(self):
        if self.reader:
            self.reader.cancel()
            await asyncio.gather(self.reader, return_exceptions=True)
        if self.socket:
            await self.socket.close()
