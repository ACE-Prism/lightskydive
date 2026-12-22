import asyncio
from fractions import Fraction

import av
import numpy as np
from aiohttp import web
from aiortc import (
    AudioStreamTrack,
    RTCConfiguration,
    RTCPeerConnection,
    RTCRtpSender,
    RTCSessionDescription,
)
from aiortc.mediastreams import MediaStreamError

from .video import ScreenTrack, read_frame
from .wire import Decoder, Link


class VoiceTrack(AudioStreamTrack):
    def __init__(self):
        super().__init__()
        self.queue = asyncio.Queue(maxsize=100)
        self.pts = 0

    async def recv(self):
        pcm = await self.queue.get()
        frame = av.AudioFrame.from_ndarray(
            np.frombuffer(pcm, dtype="<i2").reshape(1, -1), format="s16", layout="mono"
        )
        frame.sample_rate = 16000
        frame.time_base = Fraction(1, 16000)
        frame.pts = self.pts
        self.pts += frame.samples
        return frame


def codec(transceiver, kind, format):
    choices = [c for c in RTCRtpSender.getCapabilities(kind).codecs if c.mimeType == format]
    if not choices:
        raise RuntimeError(f"不支持 {format}")
    transceiver.setCodecPreferences(choices)


class Peer(Link):
    def __init__(self):
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.channel = self.pc.createDataChannel("events", negotiated=True, id=0, ordered=True)
        self.queue = asyncio.Queue(maxsize=128)
        self.decoder = Decoder()
        self.frames = None
        self.media_jobs = []
        self.ready = asyncio.Event()
        self.writable = asyncio.Event()
        self.channel.bufferedAmountLowThreshold = 131072
        self.channel.on("bufferedamountlow", self.writable.set)
        self.channel.on("open", self.ready.set)
        self.channel.on("message", self.message)
        self.channel.on("close", self.finish)
        self.pc.on("track", self.track)
        self.pc.on("connectionstatechange", self.state)
        super().__init__(self.transmit_packet)

    def state(self):
        if self.pc.connectionState in {"closed", "failed"}:
            self.finish()

    def finish(self):
        if self.queue.full():
            self.queue.get_nowait()
        self.queue.put_nowait(None)

    def message(self, packet):
        try:
            item = self.decoder.accept(packet)
            if item:
                self.queue.put_nowait(item)
        except (ValueError, KeyError, asyncio.QueueFull):
            self.finish()

    async def transmit_packet(self, packet):
        if self.channel.readyState != "open":
            raise ConnectionError("数据通道已关闭")
        async with asyncio.timeout(3):
            while self.channel.bufferedAmount > 262144:
                self.writable.clear()
                await self.writable.wait()
        self.channel.send(packet)

    def track(self, stream):
        self.media_jobs.append(asyncio.create_task(self.read_track(stream)))

    async def read_track(self, stream):
        resample = av.AudioResampler(format="s16", layout="mono", rate=16000)
        try:
            while True:
                frame = await stream.recv()
                if stream.kind == "video":
                    meta, image = await asyncio.to_thread(read_frame, frame)
                    if self.frames is None:
                        await self.queue.put("video")
                    self.frames = (meta, image)
                elif stream.kind == "audio":
                    for pcm in resample.resample(frame):
                        await self.queue.put(({"type": "audio"}, pcm.to_ndarray().tobytes()))
        except MediaStreamError:
            self.finish()
        except Exception as exc:
            await self.queue.put(exc)

    async def events(self):
        while (event := await self.queue.get()) is not None:
            if isinstance(event, Exception):
                raise event
            if event == "video":
                current = self.frames
                self.frames = None
                yield current
            else:
                yield event

    def start(self):
        self.screen = ScreenTrack()
        self.microphone = VoiceTrack()
        codec(self.pc.addTransceiver(self.screen, direction="sendonly"), "video", "video/H264")
        codec(self.pc.addTransceiver(self.microphone, direction="sendonly"), "audio", "audio/opus")

    async def video(self, meta, image):
        if self.screen.failure.is_set():
            raise RuntimeError("H.264 编码异常") from self.screen.error
        self.screen.put(meta, image)

    async def audio(self, pcm):
        await self.microphone.queue.put(pcm)

    async def close(self):
        for job in self.media_jobs:
            job.cancel()
        await asyncio.gather(*self.media_jobs, return_exceptions=True)
        await asyncio.shield(self.pc.close())


def attach(app, factory):
    sessions = set()

    async def run(peer):
        try:
            await factory(peer)
        finally:
            await peer.close()

    async def offer(request):
        if "Origin" in request.headers:
            raise web.HTTPForbidden()
        payload = await request.json()
        peer = Peer()
        try:
            await peer.pc.setRemoteDescription(
                RTCSessionDescription(sdp=payload["sdp"], type="offer")
            )
            await peer.pc.setLocalDescription(await peer.pc.createAnswer())
        except BaseException:
            await peer.close()
            raise
        task = asyncio.create_task(run(peer))
        sessions.add(task)
        task.add_done_callback(sessions.discard)
        return web.json_response({"sdp": peer.pc.localDescription.sdp})

    async def shutdown(_):
        if not sessions:
            return
        _, pending = await asyncio.wait(list(sessions), timeout=2)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

    app.on_shutdown.append(shutdown)
    app.router.add_post("/offer", offer)


async def open_peer(http, base):
    peer = Peer()
    try:
        peer.start()
        await peer.pc.setLocalDescription(await peer.pc.createOffer())
        async with http.post(
            base + "/offer", json={"sdp": peer.pc.localDescription.sdp}, allow_redirects=False
        ) as resp:
            resp.raise_for_status()
            answer = await resp.json()
        await peer.pc.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type="answer"))
        await asyncio.wait_for(peer.ready.wait(), 15)
        return peer
    except BaseException:
        await peer.close()
        raise
