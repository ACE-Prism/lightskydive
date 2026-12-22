import asyncio
import json
import secrets
import struct
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator

from aiohttp import WSMsgType

LIMIT = 64 * 1024
# aiohttp 的接收上限是开区间，协议本身允许恰好 64 KiB。
WS_LIMIT = LIMIT + 1
TEXT = 8 * 1024
FRAME = 12 * 1024 * 1024
HEADER = struct.Struct("!QHHH")
SLICE = LIMIT - HEADER.size


def timestamp() -> int:
    return time.time_ns() // 1_000_000


def encode(event: dict) -> bytes:
    if not isinstance(event, dict) or not isinstance(event.get("type"), str):
        raise ValueError("事件缺少类型")
    if event["type"] == "input.text":
        message = event["text"]
        if not isinstance(message, str) or len(message.encode()) > TEXT:
            raise ValueError("输入超过 8 KiB")
    data = json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    if len(data) > LIMIT:
        raise ValueError("事件超过 64 KiB")
    return data


def fragments(event: dict, data: bytes) -> Iterator[bytes]:
    meta = encode(event)
    if not data or len(data) > FRAME or len(meta) > 8192:
        raise ValueError("媒体大小或帧头无效")
    ident = secrets.randbits(64)
    blob = meta + data
    count = (len(blob) + SLICE - 1) // SLICE
    for index in range(count):
        yield (
            HEADER.pack(ident, index, count, len(meta)) + blob[index * SLICE : (index + 1) * SLICE]
        )


class Decoder:
    def __init__(self):
        self.current = None
        self.data = bytearray()

    def accept(self, packet: str | bytes) -> tuple[dict, bytes] | None:
        if isinstance(packet, str):
            if len(packet.encode()) > LIMIT:
                raise ValueError("超大事件")
            event = json.loads(packet)
            encode(event)
            return event, b""
        if not HEADER.size < len(packet) <= LIMIT:
            raise ValueError("分片大小无效")
        ident, index, count, size = HEADER.unpack_from(packet)
        if not (0 < size <= 8192 and index < count <= (FRAME + 8192 + SLICE - 1) // SLICE):
            raise ValueError("分片头无效")
        if index == 0:
            self.data.clear()
            self.current = (ident, 0, count, size)
        if self.current != (ident, index, count, size):
            raise ValueError("分片缺失或乱序")
        self.data.extend(packet[HEADER.size :])
        if len(self.data) > FRAME + size:
            raise ValueError("媒体过大")
        if index + 1 < count:
            self.current = (ident, index + 1, count, size)
            return None
        self.current = None
        if len(self.data) <= size:
            raise ValueError("媒体不完整")
        event = json.loads(self.data[:size])
        encode(event)
        data = bytes(memoryview(self.data)[size:])
        self.data.clear()
        return event, data


class Link:
    def __init__(self, transmit: Callable[[str | bytes], Awaitable[None]]):
        self.transmit = transmit
        self.media = asyncio.Lock()

    async def send(self, event_type: str, **fields):
        await self.transmit(encode({"type": event_type, **fields}).decode())

    async def upload(self, event: dict, data: bytes):
        async with self.media:
            for packet in fragments(event, data):
                await self.transmit(packet)
                # 大图分片之间让出事件循环，抢占不能等完整帧发完。
                await asyncio.sleep(0)


class WebSocket(Link):
    def __init__(self, socket):
        self.socket = socket
        super().__init__(self.write)

    async def write(self, data):
        if isinstance(data, str):
            await self.socket.send_str(data)
        else:
            await self.socket.send_bytes(data)

    async def events(self) -> AsyncIterator[tuple[dict, bytes]]:
        decoder = Decoder()
        async for message in self.socket:
            if message.type == WSMsgType.ERROR:
                raise ConnectionError("WebSocket 连接异常") from self.socket.exception()
            if message.type in (WSMsgType.TEXT, WSMsgType.BINARY):
                pair = decoder.accept(message.data)
                if pair:
                    yield pair
