import asyncio
import ctypes
import ctypes.util
import os
import subprocess
import tempfile
import time

import AppKit as A
import Quartz as Q
import ScreenCaptureKit as SC
from PIL import Image

carbon = ctypes.CDLL(ctypes.util.find_library("Carbon"))
carbon.IsSecureEventInputEnabled.restype = ctypes.c_bool


class CaptureInterrupted(RuntimeError):
    """系统未能启动或保持采集连接。"""


# 抓屏被瞬时中断（浮窗移动、回答卡片弹出、前台切换）时，在这个时间窗内重试；
# 超过了才当作真的断了。浮窗收起/展开、回答卡片出现都会让 panel_bounds() 变。
RETRY_SECONDS = 0.8
RETRY_PAUSE = 0.05


def permissions():
    return {
        "屏幕录制": bool(Q.CGPreflightScreenCaptureAccess()),
        "辅助功能": bool(Q.CGPreflightPostEventAccess()),
        "输入监控": bool(Q.CGPreflightListenEventAccess()),
    }


async def native_call(method, *args):
    loop = asyncio.get_running_loop()
    deferred = loop.create_future()

    def finish(value, error):
        if deferred.done():
            return
        if error:
            transient = error.domain() == SC.SCStreamErrorDomain and error.code() in {
                SC.SCStreamErrorFailedToStart,
                SC.SCStreamErrorFailedApplicationConnectionInterrupted,
            }
            kind = CaptureInterrupted if transient else RuntimeError
            deferred.set_exception(kind(f"{error.localizedDescription()} ({error.code()})"))
        else:
            deferred.set_result(value)

    def callback(value, error):
        loop.call_soon_threadsafe(finish, value, error)

    method(*args, callback)
    return await asyncio.wait_for(deferred, 5)


def rgb(image):
    w, h = Q.CGImageGetWidth(image), Q.CGImageGetHeight(image)
    if Q.CGImageGetBitsPerPixel(image) != 32:
        raise RuntimeError("屏幕采集未返回 BGRA 数据")
    data = Q.CGDataProviderCopyData(Q.CGImageGetDataProvider(image))
    return Image.frombytes(
        "RGB", (w, h), bytes(data), "raw", "BGRX", Q.CGImageGetBytesPerRow(image), 1
    )


def panel_bounds():
    windows = Q.CGWindowListCopyWindowInfo(Q.kCGWindowListOptionOnScreenOnly, Q.kCGNullWindowID)
    if windows is None:
        raise RuntimeError("无法确定助手窗口位置")
    return [row[Q.kCGWindowBounds] for row in windows if row[Q.kCGWindowOwnerPID] == os.getpid()]


def window_stack(display):
    """一块显示器上的窗口叠放情况，display 是它在屏幕坐标下的范围。

    返回从前到后会挡住画面的窗口（进程号、范围和层级），以及菜单栏此刻是否显示着。
    """
    rows = Q.CGWindowListCopyWindowInfo(
        Q.kCGWindowListOptionOnScreenOnly | Q.kCGWindowListExcludeDesktopElements,
        Q.kCGNullWindowID,
    )
    left, top, width, height = display
    stack, menubar = [], False
    for row in rows or []:
        bounds = row[Q.kCGWindowBounds]
        box = (bounds["X"], bounds["Y"], bounds["Width"], bounds["Height"])
        # 完全透明的窗口看不见，不算遮挡。
        if row.get(Q.kCGWindowAlpha, 1) < 0.05:
            continue
        if row.get(Q.kCGWindowOwnerName) == "Window Server":
            # 指针和菜单栏底板属于窗口服务，不算遮挡。全屏时菜单栏底板不在这块屏幕的顶上。
            if (
                row[Q.kCGWindowLayer] == Q.kCGMainMenuWindowLevel
                and box[1] <= top + 1 < box[1] + box[3]
                and box[0] < left + width
                and box[0] + box[2] > left
            ):
                menubar = True
            continue
        # 高层级又铺满整屏的多半是水印或标注工具的浮层，不遮内容也不拦点击。
        if row[Q.kCGWindowLayer] > 0 and box[2] * box[3] >= 0.9 * width * height:
            continue
        stack.append((int(row[Q.kCGWindowOwnerPID]), box, int(row[Q.kCGWindowLayer])))
    return stack, menubar


def system_frame(bounds, window, *, native=False):
    x, y, width, height = map(round, (*bounds.origin, *bounds.size))
    options = ["-l", str(window), "-o"] if window else [f"-R{x},{y},{width},{height}"]
    before = [] if window else panel_bounds()
    # 系统工具要求可寻址的输出文件，使用独占目录并在解码前解除文件名。
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "frame.png")
        try:
            subprocess.run(
                ["screencapture", "-x", "-t", "png", *options, path],
                timeout=1.6,
                check=True,
                capture_output=True,
            )
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            raise CaptureInterrupted("系统截图失败") from exc
        with Image.open(path) as frame:
            os.unlink(path)
            image = frame.convert("RGB")
    if abs(image.width / width - image.height / height) > 0.01:
        raise CaptureInterrupted("抓屏时窗口尺寸变化")
    if native and (image.width < width or image.height * width != image.width * height):
        raise CaptureInterrupted("局部截图像素比例异常")
    if not native and image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.BILINEAR)
    if not window:
        if before != panel_bounds():
            raise CaptureInterrupted("助手窗口正在移动")
        mask_panels(image, before, x, y, width)
    return image


def mask_panels(image, panels, x, y, width):
    """把助手自己的浮窗涂成灰色：模型不该看到它，也不该点到它。"""
    scale = image.width / width
    for rect in panels:
        left, top = round(rect["X"]) - x, round(rect["Y"]) - y
        right, bottom = left + round(rect["Width"]), top + round(rect["Height"])
        mask = (left - 5, top - 5, right + 5, bottom + 5)
        image.paste((32, 32, 32), tuple(round(v * scale) for v in mask))


def quick_frame(bounds):
    """在进程内用 CoreGraphics 直接抓一块显示器，返回按点（1x）分辨率的图。

    比起一个 screencapture 子进程快一个数量级：本机实测整屏约 20 到 30 毫秒，系统截图工具约 200 毫秒。
    拿不到时返回 None，调用方退回系统截图工具。助手窗口在采集期间移动时抛 CaptureInterrupted。
    """
    x, y, width, height = map(round, (*bounds.origin, *bounds.size))
    before = panel_bounds()
    image = Q.CGWindowListCreateImage(
        bounds,
        Q.kCGWindowListOptionOnScreenOnly,
        Q.kCGNullWindowID,
        Q.kCGWindowImageNominalResolution | Q.kCGWindowImageBoundsIgnoreFraming,
    )
    if image is None:
        return None
    frame = rgb(image)
    if abs(frame.width / width - frame.height / height) > 0.01:
        raise CaptureInterrupted("抓屏时窗口尺寸变化")
    if frame.size != (width, height):
        frame = frame.resize((width, height), Image.Resampling.BILINEAR)
    if before != panel_bounds():
        raise CaptureInterrupted("助手窗口正在移动")
    mask_panels(frame, before, x, y, width)
    return frame


class Capture:
    def __init__(self, *, test_window=None):
        self.gen = 0
        self.active = None
        self.filter = None
        self.app = ""
        self.focus_pid = 0
        self.test_window = test_window
        self.updated = 0
        self.layout = []
        self.origin = (0, 0)
        self.size = (0, 0)
        self.capture_lock = asyncio.Lock()
        # 最近一次采集到的整帧（按点分辨率）和它的时刻，执行前检查可以直接用，不必再等一次抓屏。
        self.latest_frame = None
        self.latest_at = 0.0

    def secure(self):
        return bool(carbon.IsSecureEventInputEnabled())

    def foreground_pid(self):
        if self.test_window:
            return os.getpid()
        front = A.NSWorkspace.sharedWorkspace().frontmostApplication()
        return int(front.processIdentifier()) if front else 0

    async def refresh(self, display=None):
        if self.test_window:
            windows = Q.CGWindowListCopyWindowInfo(
                Q.kCGWindowListOptionIncludingWindow, self.test_window
            )
            if not windows or windows[0][Q.kCGWindowOwnerPID] != self.foreground_pid():
                raise RuntimeError("隔离窗口已关闭或所属进程变化")
            valid, bounds = Q.CGRectMakeWithDictionaryRepresentation(
                windows[0][Q.kCGWindowBounds], None
            )
            if not valid:
                raise RuntimeError("无法获取窗口位置")
            self.active = 1
            layout = [
                dict(display=1, active=True, size=tuple(bounds.size), origin=tuple(bounds.origin))
            ]
        else:
            monitors = [int(s.deviceDescription()["NSScreenNumber"]) for s in A.NSScreen.screens()]
            if display is not None and display not in monitors:
                raise ValueError("指定显示器已断开")
            active = self.active if display is None else display
            if active not in monitors:
                active = Q.CGMainDisplayID()
            bounds = Q.CGDisplayBounds(active)
            layout = []
            for i in monitors:
                rect = Q.CGDisplayBounds(i)
                layout.append(
                    dict(
                        display=i,
                        active=i == active,
                        size=tuple(rect.size),
                        origin=tuple(rect.origin),
                    )
                )
            self.active = active
        if self.layout != layout:
            self.gen += 1
        self.layout = layout
        self.origin = tuple(map(round, bounds.origin))
        self.size = tuple(map(round, bounds.size))
        self.filter = bounds
        self.updated = time.monotonic()

    def grab(self, bounds, window):
        if window and self.foreground_pid() == os.getpid():
            flags = Q.kCGWindowImageBoundsIgnoreFraming | Q.kCGWindowImageNominalResolution
            image = Q.CGWindowListCreateImage(
                Q.CGRectNull, Q.kCGWindowListOptionIncludingWindow, window, flags
            )
            if image is None:
                raise CaptureInterrupted("隔离窗口已不可见")
            return rgb(image)
        if not window:
            quick = quick_frame(bounds)
            if quick is not None:
                return quick
        return system_frame(bounds, window)

    async def capture(self):
        """抓一帧。浮窗移动这类瞬时中断在 RETRY_SECONDS 内重试，过了才放弃。"""
        async with self.capture_lock:
            deadline = time.monotonic() + RETRY_SECONDS
            while True:
                try:
                    return await self.read_screen()
                except (CaptureInterrupted, TimeoutError):
                    self.filter = None
                    if time.monotonic() >= deadline:
                        raise
                    await asyncio.sleep(RETRY_PAUSE)

    async def capture_detail(self, box):
        async with self.capture_lock:
            await self.refresh()
            x, y, width, height = box
            if self.test_window or not (
                0 <= x < x + width <= self.size[0] and 0 <= y < y + height <= self.size[1]
            ):
                raise ValueError("局部截图超出显示区域")
            identity = self.capture_identity()
            gen = self.gen
            bounds = Q.CGRectMake(self.origin[0] + x, self.origin[1] + y, width, height)
            async with asyncio.timeout(2):
                image = await asyncio.to_thread(system_frame, bounds, None, native=True)
            if self.capture_identity() != identity or gen != self.gen:
                raise CaptureInterrupted("局部采集期间前台或显示区域变化")
            return image

    def capture_identity(self):
        if self.test_window:
            return "LightSkyDive Fixture", os.getpid()
        front = A.NSWorkspace.sharedWorkspace().frontmostApplication()
        if front:
            return str(front.localizedName() or ""), int(front.processIdentifier())
        return "", 0

    async def read_screen(self):
        if not self.filter or time.monotonic() - self.updated > 2:
            await self.refresh()
        identity = self.capture_identity()
        generation = self.gen
        async with asyncio.timeout(2):
            pixels = await asyncio.to_thread(self.grab, self.filter, self.test_window)
        if generation != self.gen or pixels.size != self.size:
            self.filter = None
            raise CaptureInterrupted("采集期间显示区域变化")
        if self.capture_identity() != identity:
            raise CaptureInterrupted("采集期间前台应用变化")
        # 采集期间仍可能收到上一帧的动作，抓屏成功后再发布对应的身份。
        self.app, self.focus_pid = identity
        self.latest_frame, self.latest_at = pixels, time.monotonic()
        return pixels

    def recent(self, max_age):
        """最近一次采到的画面，不超过 max_age 秒新时才给；否则返回 None，调用方自己再采一次。"""
        if self.latest_frame is not None and time.monotonic() - self.latest_at <= max_age:
            return self.latest_frame
        return None
