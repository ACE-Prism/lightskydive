import asyncio
import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .actions import LOCAL, MAC_ACTIONS, TOOLS, points, remap
from .delivery import ActionIds
from .frames import AFTER, MAJOR, changed_tiles, matches, resize, tiles
from .safety import MAC_CONFIRM, classify
from .wire import timestamp

QUIET = {"motion": 0.3, "keyboard": 0.5, "pointer": 0.8}
# 这些动作执行后读一下键盘焦点落在哪里，写进回执。
FOCUS_ACTIONS = {"click", "drag", "press", "type_text", "fill", "open_app"}
BLOCKS = {
    "motion": {"click", "drag", "fill"},
    "keyboard": {"press", "type_text", "click", "drag", "fill"},
}


def digest(grid):
    flat = np.ascontiguousarray(grid).reshape(-1, 32 * 32 * 3)
    hashed = np.fromiter(
        (hashlib.blake2b(tile, digest_size=8).digest() for tile in flat),
        dtype="V8",
        count=len(flat),
    )
    return hashed.reshape(*grid.shape[:2], 1, 1, 1)


@dataclass(frozen=True)
class Basis:
    gen: int
    version: int
    size: tuple
    model_size: tuple
    app: str
    focus_pid: int | None
    grid: object


class Control:
    def __init__(self, desktop):
        self.desktop = desktop
        self.version = 0
        self.stopped = False
        self.composing = False
        self.events = {}
        self.quiet_until = 0.0
        self.frames = OrderedDict()
        self.pinned = {}
        self.actions = ActionIds()
        self.executing = None
        self.accepting = False
        self.started = None
        self.typed = None
        # 网关打开 dynamic_tiles 时才记录哪些图块自己会动，执行前比对落点时跳过它们。
        self.motion = None
        # 最近一次读到的控件表说键盘焦点在能打字的输入区里（True/False/None）。
        self.focus = None
        self.dynamic = None
        self.tracked = None
        self.hold_until = 0.0

    def track(self, grid, version):
        """每采一帧更新自己会动的图块。动作执行中、刚做完和用户操作时的变化不计次数。"""
        if self.motion is None:
            return
        now = time.monotonic()
        previous = self.tracked
        self.tracked = (grid, version, self.desktop.gen)
        if previous is None or previous[0].shape != grid.shape or previous[2] != self.desktop.gen:
            self.motion.reset()
            self.dynamic = None
            return
        changed = changed_tiles(previous[0], grid)
        counting = self.executing is None and now >= self.hold_until and version == previous[1]
        dynamic = self.motion.observe(changed, now, counting)
        if dynamic.any() and (changed & ~dynamic).mean() > MAJOR:
            self.motion.reset()
            dynamic = None
        self.dynamic = dynamic

    def remember(self, at: int, image: Image.Image, grid=None):
        self.frames[at] = Basis(
            self.desktop.gen,
            self.version,
            self.desktop.size,
            image.size,
            self.desktop.app,
            getattr(self.desktop, "focus_pid", None),
            digest(tiles(image)) if grid is None else grid,
        )
        while len(self.frames) > 256:
            self.frames.popitem(last=False)

    def pin(self, at):
        # 只保留当前推理帧，长推理期间无需缓存整段视频。
        basis = self.frames.get(at) or self.pinned.get(at)
        self.pinned = {at: basis} if basis else {}

    def interrupt(self, kind):
        self.version += 1
        deadline = time.monotonic() + QUIET[kind]
        self.quiet_until = max(deadline, self.quiet_until)
        self.hold_until = max(self.hold_until, deadline + AFTER)
        self.events[kind] = (self.version, deadline)
        if self.executing:
            self.executing.cancel()

    def check(self, frame, name):
        if self.stopped or not self.accepting:
            return "skipped: stopped"
        if self.composing:
            return "skipped: composing"
        if frame.gen != self.desktop.gen or frame.size != self.desktop.size:
            return "skipped: display changed"
        for kind, (version, until) in self.events.items():
            if (frame.version < version or time.monotonic() < until) and (
                kind == "pointer" or name in BLOCKS[kind]
            ):
                return "skipped: user input"
        if frame.app != self.desktop.app:
            return "skipped: app changed"
        if frame.focus_pid is not None and (
            not frame.focus_pid or frame.focus_pid != self.desktop.foreground_pid()
        ):
            return "skipped: app changed"
        if name in {"type_text", "press", "fill"} and self.desktop.secure():
            return "blocked: secure input"
        return None

    async def execute(self, event, confirm):
        ident = event["id"]
        if ident in self.actions:
            return "blocked: invalid action id"
        self.actions.add(ident)
        frame = self.frames.get(event["at"]) or self.pinned.get(event["at"])
        if not frame or event["gen"] != frame.gen:
            return "skipped: display changed"
        name = event["name"]
        if name not in TOOLS or name in LOCAL:
            return "blocked: invalid action"
        capable = {"fill": "fill", "open_app": "app.open"}
        if name in capable and capable[name] not in getattr(self.desktop, "capabilities", ()):
            return "blocked: invalid action"
        macos = "macos" in getattr(self.desktop, "capabilities", ())
        model = MAC_ACTIONS.get(name, TOOLS[name][0]) if macos else TOOLS[name][0]
        args = model.model_validate(event["args"]).model_dump()
        coords = list(points(args))
        if any(x >= frame.model_size[0] or y >= frame.model_size[1] for x, y in coords):
            return "blocked: invalid coordinates"
        reason = self.check(frame, name)
        if reason:
            return reason
        risk = classify(name, args, frame.app, macos=macos, editing=self.focus is True)
        args.pop("effect", None)
        decision = event["decision"]
        if risk == "block" or decision == "block":
            return "blocked: unsafe"
        if macos:
            reason = risk if risk in MAC_CONFIRM else decision
            if reason in MAC_CONFIRM:
                if not await confirm(name, dict(args, reason=MAC_CONFIRM[reason]), frame.app):
                    return "blocked: confirmation denied"
            elif decision == "confirm" or (risk == "review" and decision != "reviewed"):
                return "blocked: missing review"
        elif (
            risk == "confirm"
            or decision in {"confirm", "delete", "payment"}
            or (risk == "review" and decision != "reviewed")
        ):
            if not await confirm(name, args, frame.app):
                return "blocked: confirmation denied"
        if coords or name in {"type_text", "press"}:
            # 常驻采集流一直在采帧，最新一帧够新就直接用它，省掉执行前的又一次抓屏（Mac 上每次约 0.2 秒）。
            recent = getattr(self.desktop, "recent", None)
            image = recent(0.12) if recent else None
            image = resize(image if image is not None else await self.desktop.capture())
            if frame.model_size != image.size:
                return "skipped: display changed"
            current = digest(tiles(image))
            if coords and not matches(
                frame.grid, current, coords, self.dynamic, moving_target=name == "scroll"
            ):
                return "skipped: screen changed"
            if not coords and not matches_keyboard(frame.grid, current):
                return "skipped: focus may have changed"
        reason = self.check(frame, name)
        if reason:
            return reason
        converted = remap(args, (frame.model_size[0] - 1, frame.model_size[1] - 1), frame.size)
        self.started = timestamp()
        if feed := event.get("feed"):
            if not macos or name != "type_text" or "text.live" not in self.desktop.capabilities:
                return "blocked: invalid live action"
            sent = 0
            async for value in feed.read():
                if reason := self.check(frame, name):
                    return reason
                if frame.version != self.version:
                    return "skipped: user input"
                risk = classify(name, {"text": value}, frame.app, macos=True)
                if risk != "allow" and not (risk == "review" and feed.reviewed):
                    return "blocked: unsafe live text"
                if len(value) > sent:
                    await self.desktop.perform(name, {"text": value[sent:]})
                    sent = self.typed = len(value)
            return "ok"
        return await self.desktop.perform(name, converted) or "ok"

    async def dispatch(self, event, confirm):
        self.started = None
        # 边生成边输入时报告实际打出去的字数，网关据此判断是不是输入了一半。
        self.typed = 0 if event.get("feed") else None
        self.executing = asyncio.create_task(self.execute(event, confirm))
        try:
            result = await self.executing
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                raise
            result = "skipped: user input"
        except TimeoutError:
            result = "failed: capture or action timed out"
        except (ValueError, KeyError, RuntimeError, OSError) as exc:
            result = f"failed: {type(exc).__name__}"
        finally:
            self.executing = None
            self.hold_until = time.monotonic() + AFTER
            await self.desktop.release()
        end = timestamp()
        typed = {} if self.typed is None else {"typed": self.typed}
        focus = {}
        hook = getattr(self.desktop, "focus_label", None)
        if hook and result.startswith("ok") and event.get("name") in FOCUS_ACTIONS:
            try:
                if label := hook():
                    focus = {"focus": label}
            except (RuntimeError, OSError, ValueError):
                focus = {}
        return dict(
            id=event["id"],
            at=event["at"],
            start=self.started or end,
            end=end,
            result=result,
            **typed,
            **focus,
        )


def matches_keyboard(previous, current):
    from .frames import changes

    return changes(previous, current) < 0.15
