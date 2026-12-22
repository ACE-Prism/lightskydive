"""用原版 Transformers 做隔离桌面的 CPU 验证，限单用户本地套接字。"""

import argparse
import asyncio
import base64
import gc
import io
import json
import os
import time
from threading import Event

import torch
import uvicorn
from cpu_stream import ToolStreamer, progress, record
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    StoppingCriteria,
    StoppingCriteriaList,
)

app = FastAPI(docs_url=None, redoc_url=None)
busy = asyncio.Lock()
model = None
expiry = None


def load_weights():
    return AutoModelForImageTextToText.from_pretrained(
        options.weights,
        device_map=None,
        dtype=torch.float32,
        local_files_only=True,
        attn_implementation="sdpa",
    ).eval()


def release_weights():
    global model
    if not busy.locked():
        model = None
        gc.collect()
        print("weights released", flush=True)


class PrefillCancelled(Exception):
    pass


class Cancelled(StoppingCriteria):
    def __init__(self, stop):
        self.stop = stop

    def __call__(self, input_ids, scores, **kwargs):
        return torch.full((input_ids.shape[0],), self.stop.is_set(), dtype=torch.bool)


def render(messages):
    for msg in messages:
        for call in msg.get("tool_calls", []):
            fn = call["function"]
            if isinstance(fn["arguments"], str):
                fn["arguments"] = json.loads(fn["arguments"])
        if isinstance(msg["content"], list):
            for item in msg["content"]:
                if item["type"] == "image_url":
                    url = item.pop("image_url")["url"]
                    prefix = "data:image/png;base64,"
                    if not url.startswith(prefix):
                        raise ValueError("仅接收内嵌的测试帧")
                    image = Image.open(
                        io.BytesIO(base64.b64decode(url[len(prefix) :], validate=True)),
                        formats=["PNG"],
                    )
                    if max(image.size) > 1920:
                        raise ValueError("测试帧太大")
                    item.update(type="image", image=image.convert("RGB"))
    return messages


@app.get("/health")
def health():
    return {
        "device": "cpu",
        "cuda": torch.cuda.is_available(),
        "model": "qwen3.8-27b",
        "busy": busy.locked(),
        "loaded": model is not None,
    }


@torch.inference_mode()
def infer(body, stop, emit):
    started = time.monotonic()
    messages = render(body["messages"])
    inputs = processor.apply_chat_template(
        messages,
        tools=body["tools"],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        **body["chat_template_kwargs"],
    )
    length = inputs["input_ids"].shape[-1]
    print(f"input={length}", flush=True)
    if length > 12000:
        raise ValueError("超出 CPU 验证窗口")
    if stop.is_set():
        return []

    def check_stop(module, args):
        if stop.is_set():
            raise PrefillCancelled
        index = indices[module]
        if streamer.prompt or not streamer.ids:
            if index % 4 == 0:
                emit(progress("prefill", count=index, total=len(layers)))

    # Transformers 的停止条件只在解码步结束检查，CPU 预填时也要能让路。
    layers = model.model.language_model.layers
    indices = {layer: i for i, layer in enumerate(layers)}
    streamer = ToolStreamer(processor, body["tools"], emit)
    hooks = [layer.register_forward_pre_hook(check_stop) for layer in layers]
    try:
        out = model.generate(
            **inputs,
            max_new_tokens=body["max_tokens"],
            streamer=streamer,
            stopping_criteria=StoppingCriteriaList([Cancelled(stop)]),
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )
    except PrefillCancelled:
        print(f"cancelled=prefill seconds={time.monotonic() - started:.2f}", flush=True)
        return []
    finally:
        for hook in hooks:
            hook.remove()
    ids = out[0, length:]
    if stop.is_set():
        print(f"cancelled={len(ids)} seconds={time.monotonic() - started:.2f}", flush=True)
        return []
    if len(streamer.ids) != len(ids):
        raise RuntimeError("流式输出与生成长度不一致")
    print(
        f"output={len(ids)} tools={streamer.names} seconds={time.monotonic() - started:.2f}",
        flush=True,
    )
    return [
        record(choices=[], usage={"prompt_tokens": length, "completion_tokens": len(ids)}),
        "data: [DONE]\n\n",
    ]


async def run_one(body, stop, emit):
    global model, expiry
    async with busy:
        if stop.is_set():
            return []
        if expiry:
            expiry.cancel()
        try:
            if model is None:
                emit(progress("load"))
                model = await asyncio.to_thread(load_weights)
            if stop.is_set():
                return []
            emit(progress("prepare"))
            return await asyncio.to_thread(infer, body, stop, emit)
        finally:
            expiry = asyncio.get_running_loop().call_later(options.idle, release_weights)


async def stream(body):
    stop = Event()
    queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def emit(item):
        loop.call_soon_threadsafe(queue.put_nowait, item)

    job = asyncio.create_task(run_one(body, stop, emit))
    job.add_done_callback(lambda _: queue.put_nowait(None))
    try:
        if busy.locked():
            yield progress("queued")
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), 1)
            except TimeoutError:
                yield ": processing\n\n"
                continue
            if item is None:
                yield_items = job.result()
                for final in yield_items:
                    yield final
                return
            yield item
    finally:
        # 断开时不取消后台线程的锁，等当前解码真正退出再启动下一项。
        stop.set()
        if not job.done():
            job.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)


@app.post("/v1/chat/completions")
async def chat(body: dict):
    if body.get("model") != "qwen3.8-27b" or body["chat_template_kwargs"]["enable_thinking"]:
        raise HTTPException(400, "CPU 验证只支持指定模型且关闭思考")
    if not 1 <= body["max_tokens"] <= 512:
        raise HTTPException(400, "CPU 验证上限为 512 个输出 token")
    return StreamingResponse(stream(body), media_type="text/event-stream")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("socket")
    parser.add_argument("--idle", type=int, default=300)
    options = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_available():
        raise RuntimeError("须明确禁用 CUDA")
    os.nice(15)
    torch.set_num_interop_threads(1)
    print(f"CPU threads={torch.get_num_threads()}", flush=True)
    processor = AutoProcessor.from_pretrained(options.weights, local_files_only=True)
    uvicorn.run(app, uds=options.socket, access_log=False)
