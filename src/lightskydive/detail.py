import asyncio
import base64
import secrets
from dataclasses import dataclass

import numpy as np

from .actions import Call, Zoom, scale
from .frames import TILE, Frame, decode_png, encode_png


def region(center, size):
    width, height = min(size[0], 512), min(size[1], 320)
    x = scale(center.x, 1000, size[0])
    y = scale(center.y, 1000, size[1])
    return (
        min(max(0, x - width // 2), size[0] - width),
        min(max(0, y - height // 2), size[1] - height),
        width,
        height,
    )


@dataclass
class Detail:
    basis: Frame
    size: tuple
    box: tuple
    png: bytes

    def valid(self, frame):
        prev = self.basis
        if (
            frame.gen != prev.gen
            or frame.version != prev.version
            or frame.app != prev.app
            or frame.major != prev.major
            or frame.image.size != prev.image.size
        ):
            return False
        if frame.epoch == prev.epoch:
            return True
        x, y, w, h = self.box
        sx, sy = self.size
        iw, ih = frame.image.size
        # 只比较取景范围覆盖的原始网格，屏幕其他位置的小变化不影响局部判断。
        area = np.s_[
            (y * ih // sy) // TILE : ((y + h - 1) * ih // sy) // TILE + 1,
            (x * iw // sx) // TILE : ((x + w - 1) * iw // sx) // TILE + 1,
        ]
        return np.array_equal(prev.grid[area], frame.grid[area])

    def url(self):
        return "data:image/png;base64," + base64.b64encode(self.png).decode()

    def to_screen(self, call):
        if "x" not in call.args:
            return call
        args = call.args.copy()
        x, y, w, h = self.box
        for prefix in ("", "end_"):
            if prefix + "x" in args:
                for key, start, length, total in (
                    ("x", x, w, self.size[0]),
                    ("y", y, h, self.size[1]),
                ):
                    pixel = start + scale(args[prefix + key], 1000, length)
                    args[prefix + key] = scale(pixel, total - 1, 1001)
        return Call(call.id, call.name, args)


async def send_detail(client, event):
    ctrl, desktop = client.ctrl, client.desktop
    basis = ctrl.pinned.get(event["at"])
    reply = dict(id=event["id"], at=event["at"], gen=event["gen"], version=event["version"])

    def current():
        return (
            basis is not None
            and basis.gen == event["gen"]
            and basis.version == event["version"] == ctrl.version
            and not ctrl.check(basis, "zoom")
            and not desktop.secure()
        )

    if "frame.detail" not in getattr(desktop, "capabilities", ()) or not current():
        await client.link.send("detail.unavailable", **reply)
        return
    center = Zoom.model_validate(event["center"])
    try:
        pixels = await desktop.capture_detail(region(center, basis.size))
        data = await asyncio.to_thread(encode_png, pixels)
    except (TimeoutError, RuntimeError, OSError, ValueError):
        await client.link.send("detail.unavailable", **reply)
        return
    if not current():
        await client.link.send("detail.unavailable", **reply)
        return
    await client.link.upload(dict(type="detail.image", size=basis.size, **reply), data)


class DetailRequest:
    def __init__(self):
        self.pending = None

    def receive(self, event, data):
        if not self.pending:
            return
        expected, future = self.pending
        if not future.done() and all(event.get(k) == v for k, v in expected.items()):
            future.set_result((event, data))

    async def fetch(self, link, frame, call):
        meta = dict(id=secrets.token_hex(8), at=frame.at, gen=frame.gen, version=frame.version)
        future = asyncio.get_running_loop().create_future()
        self.pending = meta, future
        try:
            async with asyncio.timeout(4):
                await link.send("detail.request", center=call.args, **meta)
                event, data = await future
            if event["type"] != "detail.image":
                return None
            size = tuple(event["size"])
            if len(size) != 2 or not all(type(n) is int and 0 < n <= 65535 for n in size):
                raise ValueError("局部截图屏幕尺寸非法")
            box = region(Zoom.model_validate(call.args), size)
            image = await asyncio.to_thread(decode_png, data)
            if image.width < box[2] or image.width * box[3] != image.height * box[2]:
                raise ValueError("局部截图尺寸不匹配")
            return Detail(frame, size, box, data)
        except TimeoutError:
            return None
        finally:
            self.pending = None
