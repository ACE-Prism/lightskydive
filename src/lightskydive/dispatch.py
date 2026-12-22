import asyncio
import json
import secrets
import time

import aiohttp
import numpy as np

from .actions import Call, points
from .delivery import TIMEOUT, packets
from .frames import AFTER, matches
from .history import observation, text
from .safety import MAC_AMBIGUOUS, MAC_CONFIRM, classify, review_prompt, strictest

# 下发动作起暂停计数，最长这么多秒。回执到了以后再等 frames.AFTER 秒。
HOLD = 30.0


def moving(*frames):
    """这几帧里任一帧标成自己会动的图块。都没标时为 None，照常逐块比对。"""
    marks = [f.dynamic for f in frames if f.dynamic is not None]
    if not marks or any(m.shape != marks[0].shape for m in marks):
        return None
    return np.logical_or.reduce(marks)


class Dispatcher:
    def __init__(self, session):
        self.s = session
        self.waiting = {}
        self.ids = []
        self.after = 0
        self.revision = 0
        self.serial = 0
        # 最近一次复核给出的理由，拦下时写进回执。
        self.note = ""
        self.last_ack = {}

    def ack(self, event):
        future = self.waiting.get(event["id"])
        if future and not future.done():
            if event["start"] > event["end"]:
                raise ValueError("动作回执时间非法")
            future.set_result(event)

    async def review(self, call, frame, args):
        s = self.s
        risk = classify(call.name, args, frame.app, macos=s.macos, editing=s.editing)
        # 模型的描述可能和实际控件不符。有控件表时按真实名称再判一次，取更严的结果。
        if actual := s.targets.get(call.id):
            named = dict(args, element=actual)
            risk = strictest(
                risk, classify(call.name, named, frame.app, macos=s.macos, editing=s.editing)
            )
        if (
            s.macos
            and risk == "allow"
            and call.name == "press"
            and args["keys"][-1] in {"enter", "space"}
            and len(args["keys"]) == 1
            and MAC_AMBIGUOUS.search(s.intent)
        ):
            risk = "review"
        if risk in ("allow", "block") or risk in MAC_CONFIRM:
            return risk
        await s.link.send("review", stage="begin", risk=risk)
        decision = "block" if s.macos else "confirm"
        if s.reviewer:
            try:
                async with asyncio.timeout(s.cfg.review_seconds):
                    recent = s.history.recent_actions() if s.macos else None
                    # 独立复核不接收主模型对风险的预测。
                    reviewed_args = {k: v for k, v in args.items() if k != "effect"}
                    prompt = review_prompt(
                        s.intent,
                        frame,
                        s.history.url(frame),
                        call.name,
                        reviewed_args,
                        recent=recent,
                    )
                    tool = "review_mac" if s.macos else "review"
                    outcome = await s.reviewer.one(s.id + "-review", prompt, tool)
                    decision = outcome["decision"]
                    self.note = " ".join(str(outcome.get("reason", "")).split())[:300]
                    if decision == "allow":
                        decision = "confirm" if risk == "confirm" else "reviewed"
            except (TimeoutError, ConnectionError, aiohttp.ClientError, RuntimeError, ValueError):
                s.metrics.counts["review_unavailable"] += 1
        elif s.macos:
            s.metrics.counts["review_unavailable"] += 1
        await s.link.send("review", stage="end", decision=decision)
        return decision

    def stale(self, frame, args, *, typing=False, name=""):
        """动作依据的画面是否已经过时。typing 时是边生成边输入：画面大变多半是自己打的字，不算。"""
        latest = self.s.observer.latest
        if frame.gen != latest.gen:
            return "skipped: display changed"
        if frame.version != latest.version:
            return "skipped: user input"
        if self.s.cfg.strict_frames:
            if frame.app != latest.app:
                return "skipped: app changed"
            if frame.major != latest.major and not typing:
                # 和落点附近的变化分开说，整屏换了页面时不在新画面上重新定位。
                return "skipped: screen changed substantially"
        if not matches(
            frame.grid,
            latest.grid,
            points(args),
            moving(frame, latest),
            moving_target=name == "scroll",
        ):
            return "skipped: screen changed"
        return None

    async def send(self, call, frame):
        s = self.s
        args = call.pixels(frame.image.size)
        if reason := self.stale(frame, args, name=call.name):
            return reason
        self.note = ""
        decision = await self.review(call, frame, args)
        if decision == "block":
            # 告诉模型复核为什么拦下，例如报销单里还有一项没选类别，否则它只会原样重试。
            return "blocked: safety review" + (f". Reviewer: {self.note}" if self.note else "")
        await s.gate.wait()
        # 复核和等待输入期间，界面可能已跳转。
        if reason := self.stale(frame, args, name=call.name):
            return reason
        ident, result = self.begin()
        try:
            for part in packets(ident, frame, call.name, args, decision, s.incremental):
                await s.link.send("action", **part)
            return await self.wait_ack(frame, result)
        except (asyncio.CancelledError, TimeoutError):
            await s.link.send("action", op="cancel", id=ident)
            raise
        finally:
            self.waiting.pop(ident, None)

    def begin(self):
        # 动作执行期间和刚做完时的变化是它引起的，不算画面自己在动。
        self.s.observer.hold(HOLD)
        ident = secrets.token_hex(8)
        if self.s.cfg.steps == 0:
            self.serial += 1
            ident = f"seq-{self.serial}-{ident}"
        self.ids.append(ident)
        result = asyncio.get_running_loop().create_future()
        self.waiting[ident] = result
        return ident, result

    async def wait_ack(self, frame, result):
        try:
            ack = await asyncio.wait_for(result, TIMEOUT)
        finally:
            self.s.observer.hold_until = time.monotonic() + AFTER
        if ack["at"] != frame.at:
            raise ValueError("动作回执的依据帧不匹配")
        self.last_ack = ack
        self.after = ack["end"]
        self.revision = frame.revision
        await self.s.link.send("frame.request")
        return ack["result"]

    async def locate(self, call, frame):
        s = self.s
        await s.link.send("frame.pin", at=frame.at)
        s.metrics.counts["locate"] += 1
        target = json.dumps(call.args["element"], ensure_ascii=False)
        messages = [
            text(
                "user",
                f"Locate the center of {target} in this screenshot. Use locate. Normalize x and y independently from 0 to 1000. Return found=false if ambiguous.",
            ),
            observation(s.history.url(frame)),
        ]
        try:
            pos = await s.engine.one(s.id + "-locate", messages, "locate")
            if pos["found"]:
                return Call(call.id, call.name, dict(call.args, x=pos["x"], y=pos["y"]))
        except (TimeoutError, RuntimeError, ValueError, ConnectionError, aiohttp.ClientError):
            s.metrics.counts["locate_error"] += 1
        return None

    async def action(self, call, frame):
        s = self.s
        result = await self.send(call, frame)
        if result.startswith(("skipped", "blocked")):
            s.metrics.counts["prevented"] += 1
        if not s.cfg.relocate:
            # 旧目标在新页面上可能仍然可见，必须先重新判断原动作是否还需要执行。
            return result
        if result == "skipped: screen changed" and call.name in ("click", "move", "scroll"):
            for _ in range(2):
                await s.link.send("frame.request")
                new = await s.observer.take(frame.at, settle=True)
                if new.gen != frame.gen or new.version != frame.version or new.app != frame.app:
                    break
                updated = await self.locate(call, new)
                if not updated:
                    break
                frame = new
                result = await self.send(updated, frame)
                if result == "ok":
                    s.metrics.counts["relocated"] += 1
                if result != "skipped: screen changed":
                    break
        return result

    async def wait(self, frame, ms):
        s = self.s
        start = time.monotonic()
        now = max(s.observer.latest.at, frame.at + int((start - frame.received) * 1000))
        remaining = max(0.0, (ms - (now - frame.at)) / 1000)
        if remaining > 0:
            try:
                await s.observer.take(
                    frame.at, frame.revision, settle=True, wait=remaining, deadline=remaining
                )
            except TimeoutError:
                pass
        changed = s.observer.latest.revision != frame.revision
        return f"ok: waited {round((time.monotonic() - start) * 1000)} ms, changed={changed}"
