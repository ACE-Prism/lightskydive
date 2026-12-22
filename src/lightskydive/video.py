import asyncio
import json
import re
import sys
from collections import deque
from fractions import Fraction

import av
from aiortc import VideoStreamTrack
from PIL import Image

from .wire import encode

TAG = bytes.fromhex("deed3b869ac34a558cf3965977c8fccd")
CLOCK = Fraction(1, 90000)


def sei(meta):
    body = TAG + encode(meta)
    whole, remaining = divmod(len(body), 255)
    data = bytearray(b"\x05" + b"\xff" * whole + bytes([remaining]) + body + b"\x80")
    # UUID 和 UTF-8 JSON 均不含连续的零字节。
    if b"\x00\x00" in data:
        raise ValueError("SEI 负载需要转义")
    return b"\x00\x00\x00\x01\x06" + data


def read_frame(frame):
    for info in frame.side_data.values():
        if info.type.name == "SEI_UNREGISTERED" and bytes(info).startswith(TAG):
            meta = json.loads(bytes(info)[len(TAG) :])
            width, height = meta.pop("size")
            if not (0 < width <= frame.width <= 1920 and 0 < height <= frame.height <= 1920):
                raise ValueError("视频尺寸异常")
            image = frame.to_image().crop((0, 0, width, height))
            return meta, image
    raise ValueError("H.264 中缺少模型帧时间戳")


class ScreenTrack(VideoStreamTrack):
    def __init__(self):
        super().__init__()
        self.queue = asyncio.Queue(maxsize=1)
        self.context = None
        self.origin = None
        self.metadata = {}
        self.failure = asyncio.Event()
        self.error = None
        self.pending = deque()
        self.last_pts = -90

    def put(self, meta, image):
        if self.queue.full():
            self.queue.get_nowait()
        self.queue.put_nowait((meta, image))

    def configure(self, size):
        codec = "h264_videotoolbox" if sys.platform == "darwin" else "libx264"
        ctx = av.CodecContext.create(codec, "w")
        ctx.width, ctx.height = size
        ctx.pix_fmt = "yuv420p"
        ctx.time_base = CLOCK
        ctx.framerate = Fraction(12, 1)
        ctx.bit_rate = 6_000_000
        ctx.max_b_frames = 0
        ctx.gop_size = 12
        ctx.options = (
            {"realtime": "1", "profile": "baseline", "prio_speed": "1"}
            if sys.platform == "darwin"
            else {"tune": "zerolatency", "preset": "veryfast", "profile": "baseline"}
        )
        ctx.open()
        self.context = ctx
        self.metadata.clear()

    def packet(self, meta, image):
        w, h = image.size
        size = (w + w % 2, h + h % 2)
        if not self.context or (self.context.width, self.context.height) != size:
            self.configure(size)
        if size != image.size:
            rgb = Image.new("RGB", size)
            rgb.paste(image)
            image = rgb
        video = av.VideoFrame.from_image(image)
        self.origin = self.origin or meta["at"]
        video.pts = max(self.last_pts + 90, (meta["at"] - self.origin) * 90)
        self.last_pts = video.pts
        video.time_base = CLOCK
        self.metadata[video.pts] = dict(type="frame", size=(w, h), **meta)
        if len(self.metadata) > 24:
            raise RuntimeError("视频编码延迟超过 24 帧")
        pending = self.context.encode(video)
        for output in pending:
            self.pending.append(self.wrap(output))
        return self.pending.popleft() if self.pending else None

    def wrap(self, output):
        if output.pts not in self.metadata:
            raise RuntimeError(f"编码器时间戳不匹配 {output.pts}, 候选 {tuple(self.metadata)}")
        stream = bytes(output)
        if not stream.startswith((b"\x00\x00\x00\x01", b"\x00\x00\x01")):
            raise RuntimeError("需要 Annex B 格式 H.264")
        vcl = re.search(rb"\x00\x00(?:\x00)?\x01[\x01\x21\x41\x61\x05\x25\x45\x65]", stream)
        if not vcl:
            raise ValueError("未找到图像数据")
        offset = vcl.start()
        packet = av.Packet(stream[:offset] + sei(self.metadata.pop(output.pts)) + stream[offset:])
        packet.pts = packet.dts = output.pts
        packet.time_base = CLOCK
        return packet

    async def recv(self):
        try:
            while True:
                if self.pending:
                    return self.pending.popleft()
                meta, image = await self.queue.get()
                packet = await asyncio.to_thread(self.packet, meta, image)
                if packet:
                    return packet
        except Exception as exc:
            self.error = exc
            self.failure.set()
            raise
