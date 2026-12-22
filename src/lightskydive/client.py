import asyncio
import time

import numpy as np

from .delivery import ActionBuffer
from .detail import send_detail
from .elements import pack
from .frames import Motion, encode_png, patch, resize, tiles
from .guard import Control, digest
from .wire import timestamp

# 等网关确认收到上一张画面最多这么多秒，超过就当它丢了，免得采集停住。
FLIGHT = 3.0


async def decline(name, args, app):
    return False


class Client:
    def __init__(self, link, desktop, *, confirm=decline, notify=None, preview=None, fps=12):
        self.link = link
        self.desktop = desktop
        self.ctrl = Control(desktop)
        self.confirm = confirm
        self.notify = notify
        self.preview = preview
        self.paused = False
        self.motion_sent = 0.0
        self.motion_task = None
        self.fps = fps
        self.ready = asyncio.Event()
        self.active = asyncio.Event()
        self.force = asyncio.Event()
        self.capture_after = 0
        self.done = asyncio.Event()
        self.report = []
        self.buffer = ActionBuffer()
        self.pending = None
        self.pending_id = None
        self.accepted = None
        self.submitted = None
        self.first = False
        self.last_end = None
        self.result = None
        self.session = None
        self.voice = False
        self.elements = False
        # 已经报过控件表的画面版本。
        self.listed = 0
        self.unlisted = asyncio.Event()
        self.preparing = None
        self.epoch = 0
        self.epoch_grid = None
        self.epoch_size = None
        # 网关确认收到之前不再上传下一张。链路慢时缓冲里会积下几秒的旧画面，动作回执也排在后面。
        self.frame_ack = False
        self.frame_delta = False
        self.in_flight = None
        self.in_flight_since = 0.0
        self.landed = asyncio.Event()

    async def capture(self):
        await self.active.wait()
        layout = None
        sent = 0
        while not self.ctrl.stopped:
            if self.in_flight is not None:
                if time.monotonic() - self.in_flight_since < FLIGHT:
                    self.landed.clear()
                    try:
                        await asyncio.wait_for(self.landed.wait(), 1 / self.fps)
                    except TimeoutError:
                        pass
                    continue
                self.in_flight = None
            self.force.clear()
            version = self.ctrl.version
            gen = self.desktop.gen
            start = time.monotonic()
            at = timestamp()
            # 网关只接收严格晚于指令或动作回执的帧，避免等到静态画面心跳。
            if at <= max(sent, self.capture_after):
                await asyncio.sleep(0.002)
                continue
            image = resize(await self.desktop.capture())
            if at <= self.capture_after:
                continue
            if version != self.ctrl.version or gen != self.desktop.gen or self.ctrl.stopped:
                continue
            if gen != layout:
                await self.link.send("display.changed", gen=gen, layout=self.desktop.layout, at=at)
                self.epoch_grid = None
                layout = gen
            grid = tiles(image)
            self.ctrl.track(grid, version)
            changed = not np.array_equal(grid, self.epoch_grid)
            if (
                changed
                or self.epoch == 0
                or at - sent >= 500
                or self.force.is_set()
                or self.needed
                or hasattr(self.link, "video")
            ):
                self.needed = False
                meta = dict(at=at, gen=gen, version=version, app=self.desktop.app)
                basis, reference = self.epoch_grid, self.epoch
                if changed:
                    self.epoch_digest = digest(grid)
                    self.epoch = at
                    self.epoch_size = (gen, image.size)
                    if self.preview:
                        self.preview(image)
                self.ctrl.remember(at, image, self.epoch_digest)
                if changed or hasattr(self.link, "video"):
                    self.epoch_grid = grid
                    if hasattr(self.link, "video"):
                        await self.link.video(dict(source=self.epoch, **meta), image)
                    else:
                        event, picture = {"type": "frame", **meta}, image
                        # 网关手里一定有上一张整帧：同一连接按序到达，流控时还确认过。
                        if self.frame_delta and basis is not None and reference:
                            if part := patch(basis, grid, image):
                                picture, spec = part
                                event["delta"] = dict(spec, ref=reference)
                        png = await asyncio.to_thread(encode_png, picture)
                        if self.frame_ack:
                            self.in_flight, self.in_flight_since = at, time.monotonic()
                        await self.link.upload(event, png)
                else:
                    await self.link.send("frame.same", ref=self.epoch, **meta)
                sent = at
                if self.elements and self.epoch != self.listed:
                    self.unlisted.set()
            delay = max(0.001, 1 / self.fps - (time.monotonic() - start))
            try:
                await asyncio.wait_for(self.force.wait(), delay)
            except TimeoutError:
                pass

    async def list_elements(self):
        """画面有了新版本就读一次控件表，一次只读一张，不占用采集循环。

        读表要几十到几百毫秒，期间画面可能又变了。读完时画面没变，这张表就和当前画面对得上。
        变了就重读，除非连着两次读到的控件和位置都一样，那说明变的只是光标闪烁、视频这类
        不影响控件的内容。表按读完时的画面版本上报，网关把它用于这个版本和之前还没有表的帧。
        """
        previous = None
        unsettled = 0
        while True:
            await self.unlisted.wait()
            self.unlisted.clear()
            if self.paused or self.ctrl.stopped or self.epoch == self.listed:
                continue
            first, basis = self.epoch, self.epoch_size
            try:
                table = await self.desktop.elements()
            except (RuntimeError, OSError, ValueError, TimeoutError):
                table = None
            at, (gen, size) = self.epoch, self.epoch_size
            layout = table and [
                (e["role"], e["name"], e["x"], e["y"], e["w"], e["h"]) for e in table["elements"]
            ]
            steady = at == first or (layout == previous and basis == (gen, size))
            previous = layout
            if table and not steady:
                # 连着读不稳就先告诉网关这一版没有表，免得它每一步都等到超时，然后接着读。
                unsettled += 1
                if unsettled == 2:
                    await self.link.send(
                        "ui.elements", at=at, gen=gen, size=list(size), elements=None
                    )
                await asyncio.sleep(0.05 if unsettled < 3 else 0.2)
                self.unlisted.set()
                continue
            unsettled = 0
            # 键盘焦点在能打字的输入区里时，按键只是编辑文字，安全规则据此放行。
            self.ctrl.focus = table.get("focus") if table else None
            fields = pack(table, self.desktop.size, size) if table else dict(elements=None)
            await self.link.send("ui.elements", at=at, gen=gen, size=list(size), **fields)
            self.listed = at
            if self.epoch != at:
                self.unlisted.set()

    def prepare(self):
        # 任务开始前让桌面端先做准备，例如让浏览器开始构建网页里的控件树。
        hook = getattr(self.desktop, "prepare", None)
        if self.elements and hook and (self.preparing is None or self.preparing.done()):
            self.preparing = asyncio.create_task(hook())

    def refresh(self):
        self.capture_after = timestamp()
        self.needed = True
        self.force.set()

    async def submit(self, task, final=True):
        await self.ready.wait()
        if self.ctrl.stopped:
            raise RuntimeError("会话已经结束")
        if final:
            self.paused = False
            self.buffer.interrupt()
            if self.ctrl.executing:
                self.ctrl.executing.cancel()
            self.ctrl.accepting = False
            self.accepted = None
            self.ctrl.composing = False
            self.submitted = timestamp()
            self.first = False
            self.last_end = None
            self.active.set()
            self.prepare()
            self.refresh()
        await self.link.send(
            "input.text", text=task, final=final, at=self.submitted if final else timestamp()
        )

    async def pause(self, active):
        if self.paused == active or self.ctrl.stopped:
            return
        self.paused = active
        self.last_end = None
        self.ctrl.accepting = False
        self.buffer.interrupt()
        self.ctrl.interrupt("pointer")
        await self.desktop.release()
        await self.link.send(
            "input.pause", active=active, version=self.ctrl.version, at=timestamp()
        )
        self.refresh()

    async def compose(self, active):
        self.ctrl.composing = active
        if active:
            self.prepare()
        if active and self.buffer.live:
            self.buffer.live.cancel()
            if self.ctrl.executing:
                self.ctrl.executing.cancel()
        await self.link.send("input.compose", active=active)

    async def preempt(self, kind):
        if self.ctrl.stopped or self.paused:
            return
        self.last_end = None
        self.buffer.interrupt()
        self.ctrl.interrupt(kind)
        await self.desktop.release()
        if self.motion_task and not self.motion_task.done():
            self.motion_task.cancel()
        if kind == "motion" and time.monotonic() - self.motion_sent < 0.08:
            # 本地每次立即让路，连续移动只合并发往网关的通知。
            self.motion_task = asyncio.create_task(self.send_motion(self.ctrl.version))
            return
        await self.send_preempt(kind)

    async def send_motion(self, version):
        await asyncio.sleep(max(0, self.motion_sent + 0.08 - time.monotonic()))
        if version == self.ctrl.version and not self.ctrl.stopped and not self.paused:
            await self.send_preempt("motion")

    async def send_preempt(self, kind):
        if kind == "motion":
            self.motion_sent = time.monotonic()
        await self.link.send("user.preempt", kind=kind, version=self.ctrl.version, at=timestamp())
        self.refresh()

    async def stop(self):
        self.buffer.interrupt()
        self.ctrl.stopped = True
        self.ctrl.accepting = False
        self.ctrl.interrupt("pointer")
        await self.desktop.release()
        self.force.set()
        self.active.set()
        await self.link.send("session.stop")

    async def action(self, event, ready):
        ack = await self.ctrl.dispatch(event, self.confirm)
        values = dict(
            capture_ready_ms=ready - event["at"],
            ready_start_ms=ack["start"] - ready,
            execute_ms=ack["end"] - ack["start"],
        )
        # 上一个动作完成到这条指令就绪。用户接管或改口之后的间隔不算模型耗时。
        if self.last_end is not None:
            values["ack_ready_ms"] = ready - self.last_end
        self.last_end = ack["end"]
        if not self.first and self.submitted and self.accepted:
            self.first = True
            values.update(
                submit_accept_ms=self.accepted - self.submitted,
                accept_ready_ms=ready - self.accepted,
                submit_ready_ms=ready - self.submitted,
            )
        await self.link.send("action.result", **ack, **values)
        self.refresh()

    async def reject(self, event):
        self.buffer.interrupt()
        ident, at = event.get("id"), event.get("at")
        if isinstance(ident, str) and len(ident) <= 128 and type(at) is int:
            end = timestamp()
            await self.link.send(
                "action.result",
                id=ident,
                at=at,
                start=end,
                end=end,
                result="failed: invalid action",
            )

    async def receive_action(self, event):
        action = self.buffer.accept(event)
        if event["op"] == "cancel" and self.pending and self.pending_id == event["id"]:
            self.pending.cancel()
            await asyncio.gather(self.pending, return_exceptions=True)
            self.pending = None
            self.pending_id = None
        if action:
            if self.pending:
                if not self.pending.done():
                    raise RuntimeError("同一时间只能有一个动作")
                self.pending.result()
            self.pending_id = action["id"]
            self.pending = asyncio.create_task(self.action(action, timestamp()))

    async def receive(self):
        async for event, _ in self.link.events():
            kind = event["type"]
            if kind == "session.ready":
                self.session = event["session"]
                self.voice = event["voice"]
                self.elements = event.get("elements", False)
                self.frame_ack = event.get("frame_ack", False)
                self.frame_delta = event.get("frame_delta", False)
                if event.get("dynamic"):
                    self.ctrl.motion = Motion()
                self.ready.set()
            elif kind == "input.accepted":
                self.accepted = timestamp()
                self.active.set()
                self.ctrl.accepting = not self.paused
                self.ctrl.composing = False
            elif kind == "input.paused":
                if event["version"] == self.ctrl.version:
                    self.paused = event["active"]
                    self.ctrl.accepting = not self.paused
                    self.refresh()
            elif kind == "action":
                try:
                    await self.receive_action(event)
                except ValueError:
                    # 格式不对的动作只丢掉这一条，不让整个客户端退出。
                    await self.reject(event)
            elif kind == "frame.request":
                self.refresh()
            elif kind == "frame.got":
                if event["at"] == self.in_flight:
                    self.in_flight = None
                    self.landed.set()
            elif kind == "frame.full":
                # 网关拼不回局部帧，下一张发整帧。
                self.epoch_grid = None
                self.refresh()
            elif kind == "frame.pin":
                self.ctrl.pin(event["at"])
            elif kind == "detail.request":
                await send_detail(self, event)
            elif kind == "ping":
                await self.link.send("pong", origin=event["origin"], at=timestamp())
            elif kind == "session.end":
                self.ctrl.accepting = False
                self.result = event
                return
            elif kind == "frame.stats":
                self.report.append(event)
            if self.notify:
                self.notify(event)
        raise ConnectionError("连接在会话结束前关闭")

    async def run(self):
        self.needed = True
        extra = {}
        if home := getattr(self.desktop, "home", None):
            extra["home"] = home
        await self.link.send(
            "hello",
            layout=self.desktop.layout,
            at=timestamp(),
            protocol=1,
            **extra,
            capabilities=[
                "png",
                "repeat",
                "confirm",
                "preempt",
                "action.delta",
                "frame.ack",
                "frame.delta",
                *getattr(self.desktop, "capabilities", ()),
            ],
        )
        capture = asyncio.create_task(self.capture())
        receive = asyncio.create_task(self.receive())
        jobs = [capture, receive]
        listing = asyncio.create_task(self.list_elements())
        try:
            completed, _ = await asyncio.wait(jobs, return_when=asyncio.FIRST_COMPLETED)
            for job in completed:
                job.result()
            if self.result is None and self.ctrl.stopped and not receive.done():
                # 主动停止时 capture 先结束；等 receive 拿到服务端回的 session.end 再收尾，别丢掉回执。
                try:
                    await asyncio.wait_for(receive, 1)
                except (TimeoutError, ConnectionError):
                    pass
        finally:
            self.ctrl.stopped = True
            self.ctrl.accepting = False
            jobs.append(listing)
            for extra in (self.pending, self.motion_task, self.preparing):
                if extra:
                    jobs.append(extra)
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
            await self.desktop.release()
            self.done.set()
        return self.result
