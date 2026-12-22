import asyncio
import time
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import aiohttp

from .client import Client
from .wire import WS_LIMIT, WebSocket


@asynccontextmanager
async def connect(base, desktop, transport="ws", **options):
    url = urlsplit(base)
    if url.hostname not in {"127.0.0.1", "localhost", "::1"} or url.scheme != "http":
        raise ValueError("请使用本机地址或 SSH 转发")
    start = time.monotonic()
    async with aiohttp.ClientSession() as http:
        if transport == "ws":
            socket = await http.ws_connect(base + "/session", max_msg_size=WS_LIMIT, heartbeat=20)
            link = WebSocket(socket)
        elif transport == "rtc":
            from .rtc import open_peer

            socket = link = await open_peer(http, base)
        else:
            raise ValueError("未知传输方式")
        connected = time.monotonic()
        client = Client(link, desktop, **options)
        job = asyncio.create_task(client.run())
        ready = asyncio.create_task(client.ready.wait())
        try:
            await asyncio.wait((job, ready), return_when=asyncio.FIRST_COMPLETED, timeout=15)
            if job.done():
                refusal = job.result()
                raise RuntimeError((refusal or {}).get("answer") or "连接建立即结束")
            if not client.ready.is_set():
                raise TimeoutError("会话建立超时")
            client.startup = dict(
                connect_ms=(connected - start) * 1000,
                ready_ms=(time.monotonic() - connected) * 1000,
            )
            yield client, job
        finally:
            if not job.done() and not client.ctrl.stopped:
                await client.stop()
            await socket.close()
            job.cancel()
            ready.cancel()
            await asyncio.gather(job, ready, return_exceptions=True)
