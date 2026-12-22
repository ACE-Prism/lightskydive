import asyncio
import base64
import io
import time
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

TILE = 32
LIMIT = 1920
STABLE = 0.2
MIN_CHANGE = 0.005
MAJOR = 0.15
# 没人操作时，一个图块在 WINDOW 秒里变了 HITS 次就算自己会动，例如广告、轮播图和网页里
# 自动播放的视频。会动多少都标出来：点这类图块仍然会被拦下，滚动则可以用会动区域当落点。
# QUIET 秒不再变就取消标记。
WINDOW = 1.5
HITS = 3
QUIET = 2.0
# 动作做完、用户停手后再过这么久才重新计次数，过渡动画多半已经结束。
AFTER = 0.6


def resize(image: Image.Image) -> Image.Image:
    if max(image.size) > LIMIT:
        ratio = LIMIT / max(image.size)
        image = image.resize(tuple(round(v * ratio) for v in image.size), Image.Resampling.LANCZOS)
    return image if image.mode == "RGB" else image.convert("RGB")


def encode_png(image: Image.Image) -> bytes:
    output = io.BytesIO()
    image.save(output, "PNG", compress_level=1)
    return output.getvalue()


def decode_png(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
        if max(image.size) > LIMIT or image.mode != "RGB":
            raise ValueError("模型帧超出尺寸或颜色要求")
        return image.copy()


def tiles(image: Image.Image) -> np.ndarray:
    # 逐像素比较，避免等亮度的文字变化和哈希碰撞。
    rgb = np.asarray(image)
    h, w = rgb.shape[:2]
    padded = np.pad(rgb, ((0, -h % TILE), (0, -w % TILE), (0, 0)))
    return padded.reshape((h + 31) // TILE, TILE, (w + 31) // TILE, TILE, 3).swapaxes(1, 2)


def changed_tiles(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.any(a != b, axis=(2, 3, 4))


# 变了的图块超过这个比例就照常发整帧，局部帧省不了多少。
PATCH_LIMIT = 0.6


def tile_mask(mask, shape):
    return np.repeat(np.repeat(mask, TILE, 0), TILE, 1)[: shape[0], : shape[1]]


def patch(before: np.ndarray, after: np.ndarray, image: Image.Image):
    """只含变了的图块的局部图和它的位置，没变的图块涂黑。变得太多时返回 None。"""
    if before.shape != after.shape:
        return None
    changed = changed_tiles(before, after)
    if not changed.any() or changed.mean() > PATCH_LIMIT:
        return None
    rows, cols = np.flatnonzero(changed.any(1)), np.flatnonzero(changed.any(0))
    top, bottom, left, right = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    inside = changed[top:bottom, left:right]
    pixels = np.asarray(image)[top * TILE : bottom * TILE, left * TILE : right * TILE].copy()
    pixels[~tile_mask(inside, pixels.shape)] = 0
    spec = dict(
        x=left,
        y=top,
        w=right - left,
        h=bottom - top,
        mask=base64.b64encode(np.packbits(inside).tobytes()).decode(),
    )
    return Image.fromarray(pixels), spec


def apply_patch(base: Image.Image, piece: Image.Image, spec) -> Image.Image:
    """把局部图贴回上一张整帧。位置、大小和掩码对不上时报错。"""
    width, height = base.size
    x, y, w, h = (spec.get(key) for key in ("x", "y", "w", "h"))
    if any(type(v) is not int or v < 0 for v in (x, y, w, h)) or not (w and h):
        raise ValueError("局部帧位置非法")
    if (x + w - 1) * TILE >= width or (y + h - 1) * TILE >= height:
        raise ValueError("局部帧超出画面")
    size = (min(w * TILE, width - x * TILE), min(h * TILE, height - y * TILE))
    if piece.size != size:
        raise ValueError("局部帧大小不符")
    mask = spec.get("mask")
    if not isinstance(mask, str) or len(mask) > 4096:
        raise ValueError("局部帧掩码非法")
    bits = np.unpackbits(np.frombuffer(base64.b64decode(mask, validate=True), np.uint8))
    if len(bits) < w * h:
        raise ValueError("局部帧掩码非法")
    inside = bits[: w * h].reshape(h, w).astype(bool)
    pixels = np.asarray(base).copy()
    region = pixels[y * TILE : y * TILE + size[1], x * TILE : x * TILE + size[0]]
    keep = tile_mask(inside, region.shape)
    region[keep] = np.asarray(piece)[keep]
    return Image.fromarray(pixels)


def changes(a: np.ndarray, b: np.ndarray, ignore=None) -> float:
    """变了的图块占比。ignore 是不计入的图块，例如自己会动的部分。"""
    if a.shape != b.shape:
        return 1.0
    changed = changed_tiles(a, b)
    if ignore is not None and ignore.shape == changed.shape:
        changed &= ~ignore
    return float(changed.mean())


class Motion:
    """记下哪些图块在没人操作时自己反复变化。

    这些图块不再让画面算作没稳定、触发重来或拦下落点附近的动作。助手的动作和用户的输入引起的
    变化不计次数，免得把点开之后的过渡动画当成广告。
    """

    def __init__(self):
        self.times = self.last = self.dynamic = None

    def reset(self):
        self.times = self.last = self.dynamic = None

    def observe(self, changed, now, counting=True):
        if self.times is None or self.times.shape[:2] != changed.shape:
            self.times = np.full((*changed.shape, HITS), -np.inf)
            self.last = np.full(changed.shape, -np.inf)
            self.dynamic = np.zeros(changed.shape, bool)
        if counting and changed.any():
            recent = self.times[changed]
            self.times[changed] = np.concatenate(
                (recent[:, 1:], np.full((len(recent), 1), now)), axis=1
            )
        self.last[changed] = now
        busy = self.times[..., 0] >= now - WINDOW
        dynamic = busy | (self.dynamic & (now - self.last < QUIET))
        self.dynamic = dynamic
        return dynamic


def effect(before: np.ndarray, after: np.ndarray, spots) -> str:
    """两张模型帧之间画面变了多少，写成给模型看的一句话。

    spots 是前一帧上已经执行的指针动作的落点。模型看不到前一张截图时，靠这句话知道
    刚才的动作有没有引起变化。
    """
    if before.shape != after.shape:
        return "the display changed"
    ratio = changes(before, after)
    if not ratio:
        return "nothing changed on screen"
    if ratio > MAJOR:
        return "most of the screen changed"
    small = ratio < MIN_CHANGE
    if spots:
        if not matches(before, after, spots):
            return "the screen changed where you acted"
        if small:
            return "nothing changed where you acted, only small spots elsewhere"
        return "nothing changed where you acted, other parts of the screen did"
    return "only small spots changed" if small else "part of the screen changed"


def matches(a: np.ndarray, b: np.ndarray, points, ignore=None, *, moving_target=False) -> bool:
    """落点周围 3×3 个图块是否没变。ignore 里的图块不比；落点本身在里面时不放行，
    moving_target=True（滚动这类落点不是真正目标的动作）时放行。"""
    if a.shape != b.shape:
        return False
    if ignore is not None and ignore.shape != a.shape[:2]:
        ignore = None
    for x, y in points:
        i, j = y // TILE, x // TILE
        key = np.s_[max(0, i - 1) : i + 2, max(0, j - 1) : j + 2]
        if ignore is None:
            if not np.array_equal(a[key], b[key]):
                return False
            continue
        if ignore[i, j]:
            if not moving_target:
                return False
            continue
        keep = ~ignore[key]
        if not np.array_equal(a[key][keep], b[key][keep]):
            return False
    return True


@dataclass(frozen=True, slots=True, eq=False)
class Frame:
    at: int
    gen: int
    version: int
    app: str
    image: Image.Image
    grid: np.ndarray
    received: float
    revision: int
    stable_at: float
    major: int
    epoch: int
    # 采到这一帧时自己会动的图块。没开 dynamic_tiles 时为 None。
    dynamic: np.ndarray | None = None

    @property
    def stable(self):
        return time.monotonic() >= self.stable_at


class Observer:
    def __init__(self, dynamic=False):
        self.latest: Frame | None = None
        self.changed = asyncio.Event()
        self.received = 0
        self.dropped = 0
        self.last_used = 0
        self.source = None
        self.motion = Motion() if dynamic else None
        # 在这之前的变化可能是助手的动作引起的，不计入自己会动的次数。
        self.hold_until = 0.0

    def hold(self, seconds):
        self.hold_until = max(self.hold_until, time.monotonic() + seconds)

    def push(self, meta: dict, image: Image.Image | None, received: float | None = None):
        prev = self.latest
        at, gen, version = (meta[key] for key in ("at", "gen", "version"))
        if any(type(v) is not int or v < 0 for v in (at, gen, version)):
            raise ValueError("帧时间或代际非法")
        if prev and (at <= prev.at or gen < prev.gen or version < prev.version):
            self.dropped += 1
            return
        app = meta["app"]
        if not isinstance(app, str) or len(app) > 256:
            raise ValueError("前台应用元数据非法")
        now = time.monotonic()
        if "source" in meta:
            # 编码噪声不能把静止界面误判为重新绘制。
            if prev and self.source == meta["source"] and prev.gen == gen:
                image = None
                meta = dict(meta, ref=prev.epoch)
            self.source = meta["source"]
        if image is None:
            # 静态画面也要证明在回执后重新采集过。
            if not prev or meta["ref"] != prev.epoch or gen != prev.gen:
                raise ValueError("重复帧引用失效")
            dynamic = prev.dynamic
            if self.motion is not None and dynamic is not None:
                # 画面没变也要让标记按时过期。
                dynamic = self.motion.observe(np.zeros(dynamic.shape, bool), now)
            frame = replace(
                prev, at=at, version=version, app=app, received=received or now, dynamic=dynamic
            )
        else:
            grid = tiles(image)
            dynamic = None
            if prev and prev.gen == gen and prev.image.size == image.size:
                changed = changed_tiles(prev.grid, grid)
                if self.motion is not None:
                    counting = now >= self.hold_until and version == prev.version
                    dynamic = self.motion.observe(changed, now, counting)
                    changed &= ~dynamic
                ratio = float(changed.mean())
            else:
                ratio = 1.0
            if self.motion is not None and ratio > MAJOR and dynamic is not None and dynamic.any():
                # 换了页面（去掉已知会动的图块后还变了这么多），原来会动的位置不再可信。
                # 还没认出来时（dynamic 全空）先让计数攒够，大面积动画也能学出来。
                self.motion.reset()
                dynamic = None
            frame = Frame(
                at,
                gen,
                version,
                app,
                image,
                grid,
                received or now,
                at if ratio else prev.revision,
                now + STABLE if ratio >= MIN_CHANGE else prev.stable_at,
                at if ratio > MAJOR else prev.major,
                at,
                dynamic,
            )
            if prev and prev.epoch > self.last_used:
                self.dropped += 1
        self.received += 1
        self.latest = frame
        self.changed.set()

    async def take(
        self,
        after: int,
        revision: int = 0,
        *,
        settle=False,
        wait=0.3,
        deadline=8.0,
        version=0,
        gen=0,
    ) -> Frame:
        start = time.monotonic()
        async with asyncio.timeout(deadline):
            while True:
                self.changed.clear()
                frame = self.latest
                now = time.monotonic()
                delay = None
                if frame and frame.at > after and frame.version >= version and frame.gen >= gen:
                    if revision and frame.revision <= revision:
                        delay = start + wait - now
                    elif settle:
                        delay = min(start + 1.5, frame.stable_at) - now
                    if delay is None or delay <= 0:
                        self.last_used = frame.epoch
                        return frame
                try:
                    await asyncio.wait_for(self.changed.wait(), delay)
                except TimeoutError:
                    pass
