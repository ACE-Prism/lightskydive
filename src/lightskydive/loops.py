from collections import deque
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .actions import Call, points


def thumbnail(frame):
    image = frame.image.resize((96, 64), Image.Resampling.BOX).convert("L")
    return np.asarray(image, dtype=np.int16)


def target_thumbnail(frame, call):
    if call.name != "click":
        return None
    args = call.pixels(frame.image.size)
    x, y = args["x"], args["y"]
    patch = frame.image.crop((x - 12, y - 10, x + 12, y + 10))
    return np.asarray(patch.convert("L"), dtype=np.int16)


@dataclass(eq=False)
class Attempt:
    call: Call
    scope: tuple
    screen: np.ndarray
    target: np.ndarray | None
    moving: np.ndarray | None
    # 第几次模型回复。同一次回复里的动作是模型一口气给出的，中间没有再看画面。
    turn: int | None = None

    def same_action(self, other):
        if self.scope != other.scope or self.call.name != other.call.name:
            return False
        a, b = self.call.args, other.call.args
        if "x" in a:
            # 归一化坐标有少量抖动，模型也可能换一种说法描述同一控件。
            if any(
                max(abs(x - u), abs(y - v)) > 12
                for (x, y), (u, v) in zip(points(a), points(b), strict=True)
            ):
                return False
        ignore = {"element", "effect", "x", "y", "end_x", "end_y", "ms"}
        return all(a[k] == b[k] for k in a.keys() - ignore)

    def matches(self, other):
        if not self.same_action(other):
            return False
        # 过滤光标闪烁、计时器和压缩噪声，页面明显变化时允许继续操作同一位置。
        changed = np.abs(self.screen - other.screen) > 16
        # 两次推理期间都在变化的区域更可能是背景动画。
        if self.moving is not None and other.moving is not None:
            changed &= ~(self.moving & other.moving)
        if np.mean(changed) < 0.02:
            return True
        if self.target is None or other.target is None:
            return False
        # 仅一侧面板变化时，另一侧的同一点击目标可能始终没有响应。
        x = self.call.args["x"]
        half = changed.shape[1] // 2
        side = changed[:, half:] if x >= 500 else changed[:, :half]
        return np.mean(side) < 0.02 and np.mean(np.abs(self.target - other.target) > 16) < 0.12


class LoopGuard:
    def __init__(self):
        self.recent = deque(maxlen=8)
        self.blocked = None
        self.latest = None

    def forget(self):
        """刚记下的那次尝试没有真正执行，例如下发前画面变了。它不算重复。"""
        if self.latest is not None and self.recent and self.recent[-1] is self.latest:
            self.recent.pop()
        self.latest = None

    def check(self, call, frame, latest=None, turn=None):
        if call.name == "answer":
            return
        image = thumbnail(frame)
        moving = None
        if latest is not None and latest.epoch != frame.epoch and latest.app == frame.app:
            moving = np.abs(thumbnail(latest) - image) > 16
        current = Attempt(
            call,
            (frame.gen, frame.version, frame.app),
            image,
            target_thumbnail(frame, call),
            moving,
            turn,
        )
        self.latest = None
        if self.blocked and current.matches(self.blocked):
            return "pause"
        previous = self.recent[-1] if self.recent else None
        if turn is not None and previous and previous.turn == turn and current.matches(previous):
            # 同一次回复里连着做同一个动作是模型有意的，例如连按三次方向键。只算一次尝试。
            return
        # 两次相同轨迹后，在第三轮首个动作下发前打断，也能识别来回切换。
        for period in range(1, len(self.recent) // 2 + 1):
            if current.matches(self.recent[-period]) and all(
                self.recent[-i].matches(self.recent[-i - period]) for i in range(1, period + 1)
            ):
                self.blocked = current
                return "replan"
        self.recent.append(current)
        self.latest = current
        if call.name not in {"wait", "release", "read_note", "write_note"}:
            self.blocked = None
