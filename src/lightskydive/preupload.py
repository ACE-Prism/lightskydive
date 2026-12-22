"""动作执行期间先把下一轮请求里已经定下来的历史发出去。

一轮结束后要等动作执行完、画面稳定，才能拿到新截图发下一次请求。历史里带着旧截图时，请求体有
几百 KB 到几 MB，在慢链路上传输要几百毫秒。这里提前用分块传输发出请求体的开头，连接挂着等尾巴。
新截图到了只补本轮回执、新消息和请求参数，引擎收齐后才开始处理，结果和一次性发送相同。
"""

import asyncio
import json
import time

import aiohttp

# 历史里的图片不到这么大时，提前占一条连接不划算。
THRESHOLD = 128 * 1024
# 挂着等尾巴超过这么久就不用了，例如任务暂停后很久才继续。
MAX_AGE = 20.0


def image_bytes(messages):
    return sum(
        len(part["image_url"]["url"])
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image_url"
    )


class Upload:
    def __init__(self, http, url, headers, messages):
        self.messages = messages
        self.prefix = b'{"messages":' + json.dumps(messages).encode()[:-1]
        self.tail = asyncio.get_running_loop().create_future()
        self.started = time.monotonic()
        self.request = asyncio.create_task(self.send(http, url, headers))

    async def send(self, http, url, headers):
        async def body():
            yield self.prefix
            yield await self.tail

        return await http.post(
            url,
            data=body(),
            headers=dict(headers, **{"Content-Type": "application/json"}),
            allow_redirects=False,
        )

    def fits(self, payload):
        n = len(self.messages)
        messages = payload["messages"]
        return len(messages) > n and messages[:n] == self.messages

    async def complete(self, payload):
        """补上尾巴，返回 (响应, 记录)。用不上时响应为 None，调用方照常发送。"""
        age = time.monotonic() - self.started
        reason = None
        if self.request.done():
            reason = "closed"
        elif age > MAX_AGE:
            reason = "expired"
        elif not self.fits(payload):
            reason = "history_changed"
        if reason:
            await self.cancel()
            return None, dict(used=False, reason=reason)
        n = len(self.messages)
        options = {key: value for key, value in payload.items() if key != "messages"}
        tail = (
            b","
            + json.dumps(payload["messages"][n:]).encode()[1:]
            + b","
            + json.dumps(options).encode()[1:]
        )
        self.tail.set_result(tail)
        record = dict(
            used=True,
            lead_ms=round(1000 * age),
            prefix_bytes=len(self.prefix),
            tail_bytes=len(tail),
        )
        try:
            return await self.request, record
        except (aiohttp.ClientError, OSError) as exc:
            # 引擎还没收齐请求，不会开始生成，照常重发是安全的。
            return None, dict(used=False, reason=type(exc).__name__)

    async def cancel(self):
        self.request.cancel()
        (result,) = await asyncio.gather(self.request, return_exceptions=True)
        if isinstance(result, aiohttp.ClientResponse):
            result.close()
