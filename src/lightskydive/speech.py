import asyncio

import numpy as np

from .wire import timestamp


def recognizer(folder):
    import sherpa_onnx

    files = {"tokens": str(folder / "tokens.txt")}
    for key in ("encoder", "decoder", "joiner"):
        files[key] = str(folder / f"{key}-epoch-99-avg-1.int8.onnx")
    for path in files.values():
        from pathlib import Path

        if not Path(path).is_file():
            raise FileNotFoundError(path)
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        **files,
        num_threads=2,
        sample_rate=16000,
        feature_dim=80,
        enable_endpoint_detection=True,
        rule1_min_trailing_silence=2.4,
        rule2_min_trailing_silence=0.8,
        rule3_min_utterance_length=20,
        decoding_method="greedy_search",
        provider="cpu",
    )


class Recognition:
    def __init__(self, engine):
        self.engine = engine
        self.stream = engine.create_stream()
        self.partial = ""

    def transcribe(self, pcm, flush):
        if len(pcm) > 32000 or len(pcm) % 2:
            raise ValueError("语音分片应是最多 1 秒的 16 kHz PCM16 单声道")
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        if len(audio):
            self.stream.accept_waveform(16000, audio)
        if flush:
            self.stream.accept_waveform(16000, np.zeros(12000, dtype=np.float32))
            self.stream.input_finished()
        while self.engine.is_ready(self.stream):
            self.engine.decode_stream(self.stream)
        result = self.engine.get_result(self.stream).strip()
        final = flush or self.engine.is_endpoint(self.stream)
        if final:
            self.stream = self.engine.create_stream()
        return result, final

    async def accept(self, pcm, session, flush=False):
        message, final = await asyncio.to_thread(self.transcribe, pcm, flush)
        if message and (message != self.partial or final):
            if final:
                await session.link.send("status", message=message, partial=False)
            await session.event(
                {"type": "input.text", "at": timestamp(), "text": message, "final": final}
            )
        self.partial = "" if final else message


async def microphone(client, stop):
    import sounddevice as sd

    loop = asyncio.get_running_loop()
    queue = asyncio.Queue(100)
    dropped = asyncio.Event()

    def deliver(pcm, error):
        if error or queue.full():
            dropped.set()
        else:
            queue.put_nowait(pcm)

    def record(data, frames, info, status):
        loop.call_soon_threadsafe(deliver, bytes(data), bool(status))

    async def send(data):
        if client.ctrl.stopped:
            return
        if hasattr(client.link, "audio"):
            await client.link.audio(data)
        else:
            await client.link.upload({"type": "audio"}, data)

    await client.compose(True)
    try:
        with sd.RawInputStream(
            samplerate=16000, blocksize=320, channels=1, dtype="int16", callback=record
        ):
            while not stop.is_set():
                if dropped.is_set():
                    raise RuntimeError("音频输入溢出")
                await send(await asyncio.wait_for(queue.get(), 2))
        if client.ctrl.stopped:
            return
        client.ctrl.composing = False
        client.ctrl.accepting = True
        client.submitted = timestamp()
        client.first = False
        client.refresh()
        if hasattr(client.link, "audio"):
            # Opus 抖动缓冲区必须排空，尾端静音也负责触发断句。
            for _ in range(70):
                await send(bytes(640))
                await asyncio.sleep(0.02)
        else:
            await client.link.upload({"type": "audio", "final": True}, bytes(640))
    finally:
        if not client.ctrl.stopped:
            await client.compose(False)


class Speaker:
    """播放下行语音（Google Live 的 24 kHz PCM16 单声道）。后台线程写给声卡。"""

    def __init__(self):
        import queue

        self.queue = queue.Queue(200)
        self.thread = None

    def play(self, pcm: bytes, rate: int = 24000):
        import queue
        import threading

        if self.thread is None or not self.thread.is_alive():
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()
        try:
            self.queue.put_nowait((pcm, rate))
        except queue.Full:
            pass

    def run(self):
        import sounddevice as sd

        stream = None
        while True:
            pcm, rate = self.queue.get()
            if stream is None or stream.samplerate != rate:
                if stream is not None:
                    stream.close()
                stream = sd.RawOutputStream(samplerate=rate, channels=1, dtype="int16")
                stream.start()
            stream.write(pcm)
